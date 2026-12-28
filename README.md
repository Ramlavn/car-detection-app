# Car Detection Streamlit App

Upload a photo or video. YOLOv8, Faster R-CNN and Mask R-CNN predict automatically.

## Files needed

Put these files in one folder:

```text
app.py
requirements.txt
yolo.pt
faster_rcnn.pth
mask_rcnn.pth
```

Model files from Google Colab:

```text
YOLOv8:       download best.pt, rename to yolo.pt
Faster R-CNN: download best_faster_rcnn.pth, rename to faster_rcnn.pth
Mask R-CNN:   download best_mask_rcnn.pth, rename to mask_rcnn.pth
mask_rcnn.pth
```

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Then open the local link shown in terminal, usually:

```text
http://localhost:8501
```

## Use

1. Upload a photo. Original, YOLOv8, Faster R-CNN, and Mask R-CNN results show in a 2x2 layout.
2. Upload a video, press **Compress Video** first (width 640, 15 FPS, no audio), download it if needed, then press predict. Prediction uses the compressed video and all three model videos are created. Mask R-CNN video is slowest on CPU.
