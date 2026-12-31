# Enhancing Academic Integrity: AI-Powered Monitoring System for Remote Examinations

A real-time computer-vision graduation project for remote-exam monitoring. It combines Dlib facial landmarks, face-recognition identity checks, motion/texture heuristics, and YOLOv4 person/phone detection to display immediate warnings during an examination.

> **Verification status:** The original source was recovered and is preserved under `src/original/`. The runnable entry points in `src/a.py` and `src/b.py` keep the original algorithms and default thresholds, with reliability improvements documented below. Syntax and dependency-light unit tests pass locally. A full camera/model run has **not** been claimed in this repository update because the external models, private reference images, camera, and native libraries were not all available in the verification environment.

## Programs

| Program | Purpose | Main signals |
|---|---|---|
| `src/a.py` | Identity and behaviour monitoring | 68 facial landmarks, mouth opening, head pose, face-recognition identity, motion buffer, Laplacian texture |
| `src/b.py` | Object and landmark monitoring | YOLOv4 person/cell-phone detection, NMS, mouth opening, head pose |
| `src/original/a.py`, `src/original/b.py` | Exact recovered originals | Preserved unchanged for audit and rollback |
| `src/common.py` | Shared reliability helpers | Root-relative paths, thresholds, sorted reference pairing, pure warning decisions |

The two programs are complementary prototypes from the graduation project; they are not presented as a single production-integrated service.

## Architecture

```mermaid
flowchart LR
    Camera[Webcam frame] --> Gray[OpenCV grayscale]
    Gray --> Face[Dlib frontal-face detector]
    Face --> Landmarks[68-point landmarks]
    Landmarks --> Mouth[Mouth-open distance]
    Landmarks --> Pose[Head pose via solvePnP]
    Camera --> Identity[face_recognition identity]
    Camera --> Motion[Frame-difference motion]
    Camera --> Texture[Laplacian texture]
    Camera --> YOLO[YOLOv4 OpenCV DNN]
    YOLO --> NMS[Non-maxima suppression]
    NMS --> Objects[Person / cell-phone counts]
    Mouth --> Warnings[Real-time visual warnings]
    Pose --> Warnings
    Identity --> Warnings
    Motion --> Warnings
    Texture --> Warnings
    Objects --> Warnings
```

## Algorithms actually used

- Dlib frontal-face detection and `shape_predictor_68_face_landmarks.dat`.
- Mouth opening from the average of two vertical lip-landmark distances; original default threshold: 30 pixels.
- Head pose from six 2D/3D facial points, an approximate camera matrix, `cv2.solvePnP`, Rodrigues conversion, and Euler angles. Original warning thresholds: yaw/roll 15°, pitch 11°.
- Identity comparison with `face_recognition.compare_faces` and nearest `face_distance`.
- Motion from thresholded absolute frame difference and a 90-frame any-motion buffer; original score threshold 0.9.
- Texture/spoof heuristic from variance of the Laplacian; original threshold 10.
- YOLOv4 through OpenCV DNN at 416×416, confidence > 0.5, NMS score threshold 0.5 and IoU threshold 0.4.
- CUDA is preferred when OpenCV reports a CUDA device; otherwise program B falls back to OpenCV CPU DNN. CPU execution may be substantially slower.

## Project structure

```text
.
├── README.md
├── requirements.txt
├── models/
│   ├── Objects.txt                 # COCO class names used by YOLOv4
│   ├── yolov4.cfg                  # YOLOv4 configuration
│   ├── yolov4.weights              # external, not committed (large)
│   ├── shape_predictor_68_face_landmarks.dat  # external, not committed
│   └── Student_Names.txt           # private/local, not committed
├── images/                         # private reference faces, not committed
├── src/
│   ├── a.py                        # identity/behaviour entry point
│   ├── b.py                        # YOLOv4/landmark entry point
│   ├── common.py                   # tested shared helpers
│   └── original/                   # exact recovered originals
├── tests/test_common.py
└── docs/
    ├── SOURCE-INVENTORY.md
    └── PHASE2-REPORT.md
```

## External models and private data

Place these files locally before running:

- `models/shape_predictor_68_face_landmarks.dat` — required by both programs.
- `models/yolov4.weights` — required by `src/b.py`; `models/yolov4.cfg` and `models/Objects.txt` are included.
- `models/Student_Names.txt` and reference face images in `images/` — required by `src/a.py`.

Reference images are paired with names in sorted filename order. Keep the name order aligned with sorted image filenames. Images with no detected face are skipped together with their corresponding name, preventing later name/encoding drift. Do not commit student names, reference faces, recordings, or biometric encodings to a public repository.

Large model files are intentionally excluded from Git. Obtain them from their official distributors and verify their licences/checksums before redistribution.

## Installation

Python 3.10 or 3.11 is the recommended starting point because Dlib and `face_recognition` depend on native compilation. Exact original package versions were not recorded, so `requirements.txt` intentionally does not fabricate a tested pin set.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux, Dlib may require CMake and a C++ compiler. OpenCV CUDA support requires a CUDA-enabled OpenCV build; the standard `opencv-python` wheel normally uses the CPU fallback in program B.

## Run

From any working directory:

```bash
python src/a.py
python src/b.py
```

Press `q` in the video window to exit. Paths are resolved from the repository root, not the shell's current directory.

## Threshold configuration

Defaults are the original fixed values. Override them with environment variables, for example:

```bash
EXAM_MOUTH_LIP_DISTANCE_PX=25 EXAM_YOLO_CONFIDENCE=0.6 python src/b.py
```

Supported names follow the fields in `src/common.py`, prefixed with `EXAM_`: mouth distance, direction/pitch degrees, motion score/buffer, texture variance, and YOLO confidence/NMS thresholds. Pixel and texture thresholds are environment-sensitive and should be calibrated for camera distance, resolution, lighting, and background.

## Tests

Dependency-light tests cover path resolution, missing-model errors, sorted reference images, name/encoding pairing without drift, mouth/direction/object decisions, CUDA/CPU selection logic, and environment thresholds:

```bash
python -m unittest discover -s tests -v
python -m py_compile src/a.py src/b.py src/common.py src/original/a.py src/original/b.py
```

These tests do not prove camera capture, model accuracy, CUDA execution, or end-to-end detection quality.

## Contribution and limitations

Team graduation project at the College of Telecom & Information, supervised by Dr. Muayyad. The report notes preliminary supervisor guidance/snippets; therefore this repository does not claim sole authorship of every module. Nawaf Mohammed Saad participated in developing and presenting the AI monitoring system and recovered, organized, documented, and reliability-tested this repository version.

Known limitations include lighting/occlusion sensitivity, approximate camera calibration, fixed thresholds, possible false positives, no quantitative accuracy benchmark in the recovered material, and privacy requirements that must be addressed before real deployment.
