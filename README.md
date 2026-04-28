# Vision Detection Suite

Real-time computer vision system built with Python, OpenCV, and MediaPipe.
Detects faces, hands, and objects simultaneously via webcam with tracking,
gesture recognition, emotion hints, anonymization, recording, and more.

---

## Features

### Face Detection
- Haar Cascade face, eye, and smile detection
- Persistent face IDs with centroid tracker
- Motion trails per face
- New-face alert (red flash border)
- Per-face presence timer
- Emotion hints — Happy, Winking, Sleepy, Neutral
- Confidence bar and distance indicator (Close / Mid / Far)
- Face zoom panels (live mini previews)
- Anonymize / pixelate mode

### Hand Detection (requires mediapipe)
- 21-point hand landmark skeleton via MediaPipe
- Left / Right hand labeling
- Finger counting (0–5 per hand, up to 2 hands)
- Gesture recognition — Fist, Open Hand, Peace, Point, Rock On, Gun, Pinky, and more
- Bounding box with gesture label overlay

### Object Detection (requires model files)
- MobileNet-SSD via OpenCV DNN (80 COCO classes)
- Confidence threshold adjustable live (`,` / `.`)
- Skips "person" class (handled by face detection)
- Confidence bar under each detected object
- Orange bounding boxes with class label and confidence %

### Modes & Controls
- Night mode — green-tinted low-light display
- Mirror mode — horizontal flip
- Pause / resume — freeze frame
- Anonymize mode — pixelate all faces
- Adjustable face detection sensitivity
- Toggle hands, objects, landmarks, trails, zoom, stats independently

### Recording & Capture
- Screenshot to `screenshots/` (timestamped)
- Video recording to `recordings/` — press `R` to start/stop
- On-screen flash confirmation for screenshots

### HUD
- FPS, face count, hand count, object count, sensitivity, timestamp
- Mode badges (NIGHT, MIRROR, REC, ANON)
- Session stats panel (face frames, unique IDs, current counts, obj threshold)
- Full keyboard hint bar

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `S` | Save screenshot |
| `R` | Start / Stop video recording |
| `P` | Pause / Resume |
| `B` | Toggle anonymize (pixelate faces) |
| `H` | Toggle hand detection |
| `O` | Toggle object detection |
| `N` | Toggle night mode |
| `M` | Toggle mirror mode |
| `T` | Toggle motion trails |
| `Z` | Toggle face zoom panels |
| `L` | Toggle eye & smile landmarks |
| `I` | Toggle session stats panel |
| `+` / `-` | Increase / Decrease face detection sensitivity |
| `,` / `.` | Decrease / Increase object detection confidence threshold |

---

## Requirements

- Python 3.7+
- OpenCV (full GUI build)
- MediaPipe (for hand detection)

```bash
pip install opencv-python mediapipe
```

---

## Object Detection Model Setup

The object detection uses MobileNet-SSD. Download the two model files and place them in the `models/` folder:

```
models/
├── MobileNetSSD_deploy.prototxt
└── MobileNetSSD_deploy.caffemodel
```

Download links:
- https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt
- https://drive.google.com/open?id=0B3gersZ2cHIxRm5PMWRoTkdHdHc

Or via command line:
```bash
curl -o models/MobileNetSSD_deploy.prototxt https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt
```

> If model files are missing, the app still runs — object detection is simply disabled with a warning.

---

## Setup & Run

1. Clone the repo:
```bash
git clone <repo-url>
cd Face-Detection-main
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # macOS / Linux
```

3. Install dependencies:
```bash
pip install opencv-python mediapipe
```

4. (Optional) Add object detection model files to `models/`

5. Run:
```bash
python FaceDetection.py
```

---

## Project Structure

```
Face-Detection-main/
├── FaceDetection.py                     # Main script
├── haarcascade_frontalface_default.xml  # Face detection model
├── models/
│   ├── MobileNetSSD_deploy.prototxt     # Object detection config
│   └── MobileNetSSD_deploy.caffemodel  # Object detection weights
├── screenshots/                         # Auto-created
├── recordings/                          # Auto-created
├── Media/
│   ├── face detection.jpeg
│   └── face detection 2.png
└── README.md
```

---

## How It Works

1. Captures webcam frames
2. Face detection via Haar Cascade + centroid tracker for persistent IDs
3. Hand detection via MediaPipe (21 landmarks) with finger counting and gesture recognition
4. Object detection via OpenCV DNN + MobileNet-SSD (COCO 80 classes)
5. All overlays, HUD, and panels drawn onto the frame
6. Optionally writes frames to video file

---

## Tips

- Hand detection works best with good lighting and clear hand visibility
- Lower object confidence (`,`) to detect more objects; raise (`.`) to reduce false positives
- Press `H` or `O` to toggle detectors off if you want better FPS
- Anonymize mode + recording is useful for privacy-safe demos
