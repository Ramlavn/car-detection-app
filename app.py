# Car Detection Streamlit App
# Upload photo or video. YOLOv8 and/or Faster R-CNN predict cars with boxes.

import hashlib
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import psutil
import streamlit as st
import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator
from ultralytics import YOLO

# Use AMD Ryzen CPU cores for PyTorch and OpenCV
cpu_threads = max(1, (os.cpu_count() or 2) - 1)
torch.set_num_threads(cpu_threads)
try:
    torch.set_num_interop_threads(max(1, cpu_threads // 2))
except RuntimeError:
    pass
cv2.setNumThreads(cpu_threads)


# Page title
st.set_page_config(page_title="Car Detection App", layout="wide")
st.title("Car Detection App")
st.write("Upload a photo or video. YOLOv8, Faster R-CNN and Mask R-CNN will predict cars.")

# Sidebar settings
st.sidebar.header("Settings")

# Always predict with all available models
model_choice = "Both - compare photo"
st.sidebar.success("Models: YOLOv8 + Faster R-CNN + Mask R-CNN")

# Model paths: change these if model files are in another place
yolo_model_path = st.sidebar.text_input(
    "YOLOv8 model path",
    value="yolo.pt",
    help="Put yolo.pt in same folder as app.py, or write full path here."
)

faster_model_path = st.sidebar.text_input(
    "Faster R-CNN model path",
    value="faster_rcnn.pth",
    help="Put faster_rcnn.pth in same folder as app.py, or write full path here."
)

mask_model_path = st.sidebar.text_input(
    "Mask R-CNN model path",
    value="mask_rcnn.pth",
    help="Put mask_rcnn.pth in same folder as app.py, or write full path here."
)

# Confidence slider
confidence = st.sidebar.slider(
    "Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help="Higher value means model must be more sure before drawing a box."
)

# Video speed setting: predict every 3rd frame by default
frame_skip = st.sidebar.slider(
    "Video frame skip",
    min_value=1,
    max_value=10,
    value=5,
    step=1,
    help="5 means predict 1 frame, skip next 4 frames. Faster video processing."
)

video_width = st.sidebar.select_slider(
    "Video width",
    options=[480, 640, 800, 960],
    value=640,
    help="Smaller width is faster. 640 is good for Ryzen CPU."
)

st.sidebar.info(f"Using {cpu_threads} CPU threads. Video with both models is still slower.")


# Load YOLOv8 one time only
@st.cache_resource
def load_yolo_model(path):
    return YOLO(path)


# Load Faster R-CNN one time only
@st.cache_resource
def load_faster_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Same architecture used in Colab training
    model = fasterrcnn_resnet50_fpn_v2(
        weights=None,
        weights_backbone=None,
        min_size=640,
        max_size=640,
        box_detections_per_img=300,
    )

    # Same anchor sizes used in Colab training
    model.rpn.anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )

    # 2 classes: background + car
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)

    # Load trained weights
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, device


# Load Mask R-CNN one time only
@st.cache_resource
def load_mask_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Same architecture used in Colab training
    model = maskrcnn_resnet50_fpn_v2(
        weights=None,
        weights_backbone=None,
        min_size=640,
        max_size=640,
        box_detections_per_img=300,
    )
    model.rpn.anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )

    # 2 classes: background + car
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, 256, 2
    )

    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device


def predict_yolo(image_rgb, model):
    """Predict with YOLOv8. Input and output images are RGB."""
    result = model.predict(image_rgb, conf=confidence, imgsz=640, verbose=False)[0]
    # YOLO plot returns BGR image, convert to RGB for correct colors
    predicted_image = cv2.cvtColor(
        result.plot(labels=True, conf=True), cv2.COLOR_BGR2RGB
    )
    predicted_image = cv2.cvtColor(predicted_image, cv2.COLOR_BGR2RGB)
    scores = [float(box.conf[0]) for box in result.boxes]
    boxes = result.boxes.xyxy.cpu().numpy().tolist() if len(result.boxes) else []
    return predicted_image, scores, boxes


def predict_faster(image_rgb, model, device):
    """Predict with Faster R-CNN. Input and output images are RGB."""
    # Convert image to tensor: height x width x channel -> channel x height x width
    image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    predicted_image = image_rgb.copy()
    scores = []
    predicted_boxes = []

    boxes = prediction["boxes"].cpu().numpy()
    labels = prediction["labels"].cpu().numpy()
    all_scores = prediction["scores"].cpu().numpy()

    for box, label, score in zip(boxes, labels, all_scores):
        if label != 1 or score < confidence:
            continue

        x1, y1, x2, y2 = [int(value) for value in box]

        # Draw blue box with big readable car label and confidence
        image_height, image_width = predicted_image.shape[:2]
        font_scale = max(0.8, image_width / 1400)
        line_thickness = max(2, int(image_width / 900))
        cv2.rectangle(predicted_image, (x1, y1), (x2, y2), (0, 0, 255), line_thickness)

        label = f"car {score:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, line_thickness
        )
        label_x = min(max(x1, 0), max(image_width - text_width - 8, 0))
        label_y = y1 - 8
        if label_y - text_height - baseline < 0:
            label_y = min(y1 + text_height + baseline + 8, image_height - 4)

        # Blue background behind white text, like YOLO label
        cv2.rectangle(
            predicted_image,
            (label_x, label_y - text_height - baseline - 4),
            (label_x + text_width + 8, label_y + 4),
            (0, 0, 255),
            -1,
        )
        cv2.putText(
            predicted_image,
            label,
            (label_x + 4, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            line_thickness,
            cv2.LINE_AA,
        )
        scores.append(float(score))
        predicted_boxes.append([float(x1), float(y1), float(x2), float(y2)])

    return predicted_image, scores, predicted_boxes


def predict_mask(image_rgb, model, device):
    """Predict with Mask R-CNN: coloured mask + red box + confidence."""
    image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    predicted_image = image_rgb.copy().astype(np.float32)
    scores = []
    predicted_boxes = []
    rng = np.random.default_rng(7)

    boxes = prediction["boxes"].cpu().numpy()
    labels = prediction["labels"].cpu().numpy()
    all_scores = prediction["scores"].cpu().numpy()
    masks = prediction["masks"].cpu().numpy()

    for box, label, score, mask in zip(boxes, labels, all_scores, masks):
        if label != 1 or score < confidence:
            continue

        # Mask values were low in training, so 0.1 shows mask clearly
        car_mask = mask[0] > 0.1
        color = rng.integers(50, 255, 3)
        predicted_image[car_mask] = (
            predicted_image[car_mask] * 0.4 + color * 0.6
        )
        scores.append(float(score))
        predicted_boxes.append([float(value) for value in box])

    predicted_image = predicted_image.astype(np.uint8)

    # Draw red boxes and confidence labels
    image_height, image_width = predicted_image.shape[:2]
    font_scale = max(0.8, image_width / 1400)
    line_thickness = max(2, int(image_width / 900))

    for box, score in zip(predicted_boxes, scores):
        x1, y1, x2, y2 = [int(value) for value in box]
        cv2.rectangle(predicted_image, (x1, y1), (x2, y2), (255, 0, 0), line_thickness)
        label = f"car {score:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, line_thickness
        )
        label_x = min(max(x1, 0), max(image_width - text_width - 8, 0))
        label_y = y1 - 8
        if label_y - text_height - baseline < 0:
            label_y = min(y1 + text_height + baseline + 8, image_height - 4)
        cv2.rectangle(
            predicted_image,
            (label_x, label_y - text_height - baseline - 4),
            (label_x + text_width + 8, label_y + 4),
            (255, 0, 0), -1,
        )
        cv2.putText(
            predicted_image, label, (label_x + 4, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            (255, 255, 255), line_thickness, cv2.LINE_AA,
        )

    return predicted_image, scores, predicted_boxes


def predict_with_selected_model(image_rgb):
    """Predict one RGB image with the selected single model."""
    if model_choice == "YOLOv8":
        return predict_yolo(image_rgb, yolo_model)
    return predict_faster(image_rgb, faster_model, faster_device)


def box_iou(box1, box2):
    """Overlap score between two boxes: 0 = no overlap, 1 = same box."""
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0


def read_yolo_label(label_file, image_width, image_height):
    """Read real car boxes from YOLO .txt label file."""
    real_boxes = []
    text = label_file.getvalue().decode("utf-8", errors="ignore")
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, x_center, y_center, box_width, box_height = [float(value) for value in parts]
        real_boxes.append([
            (x_center - box_width / 2) * image_width,
            (y_center - box_height / 2) * image_height,
            (x_center + box_width / 2) * image_width,
            (y_center + box_height / 2) * image_height,
        ])
    return real_boxes


def show_result(model_name, scores, predicted_boxes, real_boxes=None):
    """Show total, correct, wrong and missed cars under each model."""
    if real_boxes is None:
        return

    # Match each predicted box to one real box, best overlap first
    matched_real = set()
    correct = 0
    for predicted_box in predicted_boxes:
        best_index = None
        best_iou = 0.5
        for index, real_box in enumerate(real_boxes):
            if index in matched_real:
                continue
            iou = box_iou(predicted_box, real_box)
            if iou >= best_iou:
                best_iou = iou
                best_index = index
        if best_index is not None:
            matched_real.add(best_index)
            correct += 1

    wrong = len(predicted_boxes) - correct
    missed = len(real_boxes) - correct
    st.success(f"Correctly predicted: {correct}")
    st.error(f"Wrongly predicted: {wrong}")
    st.warning(f"Missed real cars: {missed}")


def download_image_button(predicted_image_rgb, file_name, label):
    success, encoded_image = cv2.imencode(
        ".jpg", cv2.cvtColor(predicted_image_rgb, cv2.COLOR_RGB2BGR)
    )
    if success:
        st.download_button(
            label=label,
            data=encoded_image.tobytes(),
            file_name=file_name,
            mime="image/jpeg",
        )


def performance_text(extra_text=""):
    """Live CPU, RAM and GPU performance text."""
    cpu_percent = psutil.cpu_percent(interval=None)
    ram_percent = psutil.virtual_memory().percent
    process_ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    if torch.cuda.is_available():
        gpu_text = f"GPU: {torch.cuda.get_device_name(0)}"
        try:
            gpu_text += f", {torch.cuda.utilization(0)}% used"
        except Exception:
            pass
    else:
        gpu_text = "GPU: not used, Ryzen CPU prediction"
    return (
        f"CPU: {cpu_percent:.0f}% | RAM: {ram_percent:.0f}% | "
        f"App RAM: {process_ram_mb:.0f} MB | Threads: {cpu_threads} | {gpu_text}"
        + (f" | {extra_text}" if extra_text else "")
    )


def ensure_model_file(path, env_name):
    """Download model from GitHub Release when deploying on Streamlit Cloud."""
    model_path = Path(path)
    if model_path.exists():
        return True
    default_urls = {
        "YOLO_MODEL_URL": "https://github.com/Ramlavn/car-detection-app/releases/download/v1.0/yolo.pt",
        "FASTER_MODEL_URL": "https://github.com/Ramlavn/car-detection-app/releases/download/v1.0/faster_rcnn.pth",
        "MASK_MODEL_URL": "https://github.com/Ramlavn/car-detection-app/releases/download/v1.0/mask_rcnn.pth",
    }
    model_url = os.environ.get(env_name, default_urls.get(env_name))
    if not model_url:
        return False
    with st.spinner(f"Downloading {model_path.name} first time..."):
        urllib.request.urlretrieve(model_url, model_path)
    return model_path.exists()


# Check and load only the model files needed
yolo_model = None
faster_model = None
faster_device = None
mask_model = None
mask_device = None

if model_choice in ["YOLOv8", "Both - compare photo"]:
    if not ensure_model_file(yolo_model_path, "YOLO_MODEL_URL"):
        st.error(f"YOLOv8 model file not found: {yolo_model_path}")
        st.info("Rename best.pt to yolo.pt and put it in same folder as app.py.")
        st.stop()
    yolo_model = load_yolo_model(yolo_model_path)

if model_choice in ["Faster R-CNN", "Both - compare photo"]:
    if not ensure_model_file(faster_model_path, "FASTER_MODEL_URL"):
        st.error(f"Faster R-CNN model file not found: {faster_model_path}")
        st.info("Rename best_faster_rcnn.pth to faster_rcnn.pth and put it in same folder as app.py.")
        st.stop()
    faster_model, faster_device = load_faster_model(faster_model_path)
    st.sidebar.write(f"Faster R-CNN device: {faster_device}")

if not ensure_model_file(mask_model_path, "MASK_MODEL_URL"):
    st.error(f"Mask R-CNN model file not found: {mask_model_path}")
    st.info("Rename best_mask_rcnn.pth to mask_rcnn.pth and put it in same folder as app.py.")
    st.stop()
mask_model, mask_device = load_mask_model(mask_model_path)
st.sidebar.write(f"Mask R-CNN device: {mask_device}")

# Upload photo or video
uploaded_file = st.file_uploader(
    "Upload photo or video",
    type=["jpg", "jpeg", "png", "mp4", "mov", "avi", "mkv"]
)

if uploaded_file is None:
    st.info("Please upload a photo or video.")
    st.stop()

file_suffix = Path(uploaded_file.name).suffix.lower()
image_types = [".jpg", ".jpeg", ".png"]
video_types = [".mp4", ".mov", ".avi", ".mkv"]


# ---------------- PHOTO PREDICTION ----------------
if file_suffix in image_types:
    # Open uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    real_boxes = None

    if model_choice == "Both - compare photo":
        # Predict with both models
        # Cache same photo + same confidence result in this browser session
        image_hash = hashlib.sha256(image_np.tobytes()).hexdigest()
        cache_key = (
            image_hash, image_np.shape, confidence, "confidence-on-boxes-large-label-rgb-mask-v1",
            yolo_model_path, faster_model_path, mask_model_path,
            Path(yolo_model_path).stat().st_mtime,
            Path(faster_model_path).stat().st_mtime,
            Path(mask_model_path).stat().st_mtime,
        )
        photo_cache = st.session_state.setdefault("photo_prediction_cache", {})

        if cache_key in photo_cache:
            cached = photo_cache[cache_key]
            yolo_image = cached["yolo_image"]
            yolo_scores = cached["yolo_scores"]
            yolo_boxes = cached["yolo_boxes"]
            yolo_time_ms = cached["yolo_time_ms"]
            faster_image = cached["faster_image"]
            faster_scores = cached["faster_scores"]
            faster_boxes = cached["faster_boxes"]
            faster_time_ms = cached["faster_time_ms"]
            mask_image = cached["mask_image"]
            mask_scores = cached["mask_scores"]
            mask_boxes = cached["mask_boxes"]
            mask_time_ms = cached["mask_time_ms"]
        else:
            with st.spinner("Predicting with YOLOv8, Faster R-CNN and Mask R-CNN..."):
                start_time = time.perf_counter()
                yolo_image, yolo_scores, yolo_boxes = predict_yolo(image_np, yolo_model)
                yolo_time_ms = (time.perf_counter() - start_time) * 1000

                start_time = time.perf_counter()
                faster_image, faster_scores, faster_boxes = predict_faster(
                    image_np, faster_model, faster_device
                )
                faster_time_ms = (time.perf_counter() - start_time) * 1000

                start_time = time.perf_counter()
                mask_image, mask_scores, mask_boxes = predict_mask(
                    image_np, mask_model, mask_device
                )
                mask_time_ms = (time.perf_counter() - start_time) * 1000

            photo_cache[cache_key] = {
                "yolo_image": yolo_image,
                "yolo_scores": yolo_scores,
                "yolo_boxes": yolo_boxes,
                "yolo_time_ms": yolo_time_ms,
                "faster_image": faster_image,
                "faster_scores": faster_scores,
                "faster_boxes": faster_boxes,
                "faster_time_ms": faster_time_ms,
                "mask_image": mask_image,
                "mask_scores": mask_scores,
                "mask_boxes": mask_boxes,
                "mask_time_ms": mask_time_ms,
            }

        # Show original and both predictions
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Photo")
            st.image(image, use_container_width=True)
            if real_boxes is not None:
                st.write(f"**Real total cars:** {len(real_boxes)}")

        with col2:
            st.subheader("YOLOv8")
            st.image(yolo_image, use_container_width=True)
            show_result("YOLOv8", yolo_scores, yolo_boxes, real_boxes)
            download_image_button(
                yolo_image,
                "yolov8_predicted_car_photo.jpg",
                "Download YOLOv8 Photo",
            )

        col3, col4 = st.columns(2)

        with col3:
            st.subheader("Faster R-CNN")
            st.image(faster_image, use_container_width=True)
            show_result("Faster R-CNN", faster_scores, faster_boxes, real_boxes)
            download_image_button(
                faster_image,
                "faster_rcnn_predicted_car_photo.jpg",
                "Download Faster R-CNN Photo",
            )

        with col4:
            st.subheader("Mask R-CNN")
            st.image(mask_image, use_container_width=True)
            show_result("Mask R-CNN", mask_scores, mask_boxes, real_boxes)
            download_image_button(
                mask_image,
                "mask_rcnn_predicted_car_photo.jpg",
                "Download Mask R-CNN Photo",
            )

    else:
        # Predict with one selected model
        with st.spinner(f"Predicting with {model_choice}..."):
            predicted_image, scores, predicted_boxes = predict_with_selected_model(image_np)

        # Show original and predicted image side by side
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Photo")
            st.image(image, use_container_width=True)
            if real_boxes is not None:
                st.write(f"**Real total cars:** {len(real_boxes)}")

        with col2:
            st.subheader(f"{model_choice} Prediction")
            st.image(predicted_image, use_container_width=True)

        show_result(model_choice, scores, predicted_boxes, real_boxes)
        download_image_button(
            predicted_image,
            "predicted_car_photo.jpg",
            "Download Predicted Photo",
        )


# ---------------- VIDEO PREDICTION ----------------
elif file_suffix in video_types:
    st.subheader("Original Video")
    st.video(uploaded_file)
    original_size_mb = len(uploaded_file.getbuffer()) / (1024 * 1024)
    st.write(f"Original video size: {original_size_mb:.1f} MB")

    # Compress video first for faster Ryzen CPU prediction
    if st.button("Compress Video"):
        with st.spinner("Compressing video to width 640, 15 FPS..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as temp_file:
                temp_file.write(uploaded_file.getbuffer())
                original_video_path = temp_file.name

            compressed_video_path = str(Path(tempfile.gettempdir()) / "compressed_test_video.mp4")
            try:
                import imageio_ffmpeg
                ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
                subprocess.run(
                    [
                        ffmpeg_path, "-y", "-i", original_video_path,
                        "-vf", "scale='min(640,iw)':-2,fps=15",
                        "-vcodec", "libx264", "-crf", "30", "-preset", "veryfast",
                        "-an", "-movflags", "+faststart", compressed_video_path,
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                st.session_state["compressed_video_path"] = compressed_video_path
                st.session_state["compressed_video_name"] = uploaded_file.name
                st.session_state["compressed_video_size"] = Path(compressed_video_path).stat().st_size
            except Exception as error:
                st.error(f"Video compression failed: {error}")

    compressed_video_path = st.session_state.get("compressed_video_path")
    if compressed_video_path and Path(compressed_video_path).exists():
        compressed_size_mb = Path(compressed_video_path).stat().st_size / (1024 * 1024)
        st.success(f"Compressed video size: {compressed_size_mb:.1f} MB")
        with open(compressed_video_path, "rb") as compressed_file:
            compressed_bytes = compressed_file.read()
        st.video(compressed_bytes)
        st.download_button(
            label="Download Compressed Video",
            data=compressed_bytes,
            file_name="compressed_test_video.mp4",
            mime="video/mp4",
        )
        st.info("Prediction will use this compressed video.")

    if st.button("Predict Cars in Video with All Models"):
        # Use compressed video if available, otherwise use uploaded video
        if compressed_video_path and Path(compressed_video_path).exists():
            input_video_path = compressed_video_path
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as temp_file:
                temp_file.write(uploaded_file.getbuffer())
                input_video_path = temp_file.name

        temp_folder = Path(tempfile.gettempdir())
        raw_paths = {
            "YOLOv8": str(temp_folder / "yolov8_predicted_video_raw.mp4"),
            "Faster R-CNN": str(temp_folder / "faster_rcnn_predicted_video_raw.mp4"),
            "Mask R-CNN": str(temp_folder / "mask_rcnn_predicted_video_raw.mp4"),
        }
        output_paths = {
            "YOLOv8": str(temp_folder / "yolov8_predicted_video.mp4"),
            "Faster R-CNN": str(temp_folder / "faster_rcnn_predicted_video.mp4"),
            "Mask R-CNN": str(temp_folder / "mask_rcnn_predicted_video.mp4"),
        }

        # Open video
        cap = cv2.VideoCapture(input_video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Resize video to selected width for faster Ryzen CPU processing
        if width > video_width:
            height = int(height * video_width / width)
            width = video_width

        output_fps = max(fps / frame_skip, 1)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writers = {
            name: cv2.VideoWriter(path, fourcc, output_fps, (width, height))
            for name, path in raw_paths.items()
        }

        progress_bar = st.progress(0)
        status_text = st.empty()
        video_start_time = time.perf_counter()
        yolo_total_time = 0.0
        faster_total_time = 0.0
        frame_number = 0
        processed_frames = 0
        total_cars = {"YOLOv8": 0, "Faster R-CNN": 0, "Mask R-CNN": 0}

        while True:
            success, frame_bgr = cap.read()
            if not success:
                break
            frame_number += 1
            if frame_number % frame_skip != 0:
                continue
            if frame_bgr.shape[1] != width:
                frame_bgr = cv2.resize(frame_bgr, (width, height))

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # Predict same frame with both models and measure time
            start_time = time.perf_counter()
            yolo_rgb, yolo_scores, _ = predict_yolo(frame_rgb, yolo_model)
            yolo_total_time += time.perf_counter() - start_time

            start_time = time.perf_counter()
            faster_rgb, faster_scores, _ = predict_faster(frame_rgb, faster_model, faster_device)
            faster_total_time += time.perf_counter() - start_time

            mask_rgb, mask_scores, _ = predict_mask(frame_rgb, mask_model, mask_device)

            writers["YOLOv8"].write(cv2.cvtColor(yolo_rgb, cv2.COLOR_RGB2BGR))
            writers["Faster R-CNN"].write(cv2.cvtColor(faster_rgb, cv2.COLOR_RGB2BGR))
            writers["Mask R-CNN"].write(cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR))
            total_cars["YOLOv8"] += len(yolo_scores)
            total_cars["Faster R-CNN"] += len(faster_scores)
            total_cars["Mask R-CNN"] += len(mask_scores)
            processed_frames += 1

            if total_frames > 0:
                progress_value = min(frame_number / total_frames, 1.0)
                progress_bar.progress(progress_value)
                status_text.write(f"Processing frame {frame_number} / {total_frames} ({progress_value * 100:.0f}%)")
        cap.release()
        for writer in writers.values():
            writer.release()
        progress_bar.progress(1.0)

        # Convert both videos to H.264 so browser can play them
        for model_name in raw_paths:
            try:
                import imageio_ffmpeg
                ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
                subprocess.run(
                    [ffmpeg_path, "-y", "-i", raw_paths[model_name], "-vcodec", "libx264",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", output_paths[model_name]],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except Exception:
                output_paths[model_name] = raw_paths[model_name]
                st.warning(f"{model_name} browser playback conversion failed. Download and play in VLC.")

        st.success("Video prediction finished with all models.")
        st.write(f"Total frames processed: {processed_frames} out of {frame_number}")

        col1, col2, col3 = st.columns(3)
        for column, model_name in zip([col1, col2, col3], ["YOLOv8", "Faster R-CNN", "Mask R-CNN"]):
            with column:
                st.subheader(model_name)
                st.write(f"Total car detections in all frames: {total_cars[model_name]}")
                with open(output_paths[model_name], "rb") as video_file:
                    video_bytes = video_file.read()
                st.video(video_bytes)
                st.download_button(
                    label=f"Download {model_name} Video",
                    data=video_bytes,
                    file_name=f"{model_name.lower().replace(' ', '_').replace('-', '_')}_predicted_video.mp4",
                    mime="video/mp4",
                )

else:
    st.error("Please upload JPG, PNG, MP4, MOV, AVI, or MKV file.")
