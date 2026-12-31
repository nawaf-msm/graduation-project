# Enhancing Academic Integrity: AI-Powered Monitoring System for Remote Examinations

A real-time computer-vision graduation project for remote-exam monitoring. It combines Dlib facial landmarks, face-recognition identity checks, motion/texture heuristics, and YOLOv4 person/phone detection to display immediate warnings during an examination.

> **Verification status:** The original source was recovered and is preserved under `src/original/`. The runnable entry points in `src/a.py` and `src/b.py` keep the original algorithms and default thresholds, with reliability improvements documented below. Syntax and dependency-light unit tests pass locally. A full camera/model run has **not** been claimed in this repository update because the external models, private reference images, camera, and native libraries were not all available in the verification environment.

**Quick links:** [Project showcase (LinkedIn-ready)](PROJECT-SHOWCASE.md) ·
[Architecture](docs/ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md) ·
[Source inventory](docs/SOURCE-INVENTORY.md)

![Architecture diagram](docs/assets/architecture.svg)

*Architecture diagram (hand-drawn, not a runtime screenshot). Both programs
process frames locally and draw warnings on the video window; the audited
code contains no recording, network, or encryption functionality.*

## Programs

| Program | Purpose | Main signals |
|---|---|---|
| `src/a.py` | Identity and behaviour monitoring | 68 facial landmarks, mouth opening, head pose, face-recognition identity, motion buffer, Laplacian texture |
| `src/b.py` | Object and landmark monitoring | YOLOv4 person/cell-phone detection, NMS, mouth opening, head pose |
| `src/original/a.py`, `src/original/b.py` | Exact recovered originals | Preserved unchanged for audit and rollback |
| `src/common.py` | Shared reliability helpers | Root-relative paths, thresholds, sorted reference pairing, pure warning decisions |

The two programs are complementary prototypes from the graduation project; they are not presented as a single production-integrated service.

## Technologies

| Area | Technology |
|---|---|
| Language | Python (3.10/3.11 recommended; unit tests also run on 3.12) |
| Computer vision | OpenCV — capture, grayscale, DNN inference, `solvePnP`, Laplacian |
| Facial landmarks | Dlib frontal-face detector + 68-point shape predictor |
| Identity check | `face_recognition` encodings, comparison, and distances |
| Object detection | YOLOv4 (Darknet configuration, COCO classes) via OpenCV DNN with NMS; CUDA when available, CPU fallback |
| Numerics | NumPy (SciPy is needed only by the preserved originals) |
| Testing / docs | `unittest`, Mermaid diagrams, SVG architecture diagram |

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
├── PROJECT-SHOWCASE.md             # LinkedIn-ready summary and honest role statement
├── CONTRIBUTING.md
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
    ├── ARCHITECTURE.md             # Mermaid architecture + per-frame flowchart
    ├── assets/architecture.svg     # rendered architecture diagram
    ├── SOURCE-INVENTORY.md
    └── PHASE2-REPORT.md
```

## External models and private data

Place these files locally before running:

- `models/shape_predictor_68_face_landmarks.dat` — required by both programs.
- `models/yolov4.weights` — required by `src/b.py`; `models/yolov4.cfg` and `models/Objects.txt` are included.
- `models/Student_Names.txt` and reference face images in `images/` — required by `src/a.py`.

Reference images are paired with names in sorted filename order. Keep the name order aligned with sorted image filenames. Images with no detected face are skipped together with their corresponding name, preventing later name/encoding drift. Do not commit student names, reference faces, recordings, or biometric encodings to a public repository.

Large model files are intentionally excluded from Git. Obtain them legally
from their official distributors, under their own licence terms:

- **Dlib shape predictor** (`shape_predictor_68_face_landmarks.dat`) — from
  the official Dlib project (dlib.net). Check the licence conditions that
  apply to the model and its training data before any commercial or
  redistributed use.
- **YOLOv4 weights** (`yolov4.weights`) — from the official Darknet/YOLOv4
  project distribution (the AlexeyAB/darknet project). The included
  `models/yolov4.cfg` and COCO class list in `models/Objects.txt` must match
  the weights you download.
- Verify any checksum the publisher provides, keep the downloaded files in
  `models/` only on your own machine, and do not re-upload or redistribute
  the weights through this repository. If a licence does not permit your
  intended use, do not use that model for it.

## Installation (Ubuntu)

Python 3.10 or 3.11 is the recommended starting point because Dlib and `face_recognition` depend on native compilation. Exact original package versions were not recorded, so `requirements.txt` intentionally does not fabricate a tested pin set.

```bash
# System build tools for Dlib / face_recognition native compilation
sudo apt update
sudo apt install -y build-essential cmake python3-dev python3-venv

git clone https://github.com/nawaf-msm/graduation-project.git
cd graduation-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Then place the external model files as described above
(`models/shape_predictor_68_face_landmarks.dat` for both programs, plus
`models/yolov4.weights` for program B, plus `models/Student_Names.txt` and
reference images in `images/` for program A). Missing files are reported by
name at startup instead of failing obscurely.

OpenCV CUDA support requires a CUDA-enabled OpenCV build; the standard `opencv-python` wheel normally uses the CPU fallback in program B, which may be substantially slower. A graphical desktop session and a working webcam (index 0) are required for the live window.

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

## Role and authorship

This was a **team graduation project** for the Bachelor in
Telecommunications Engineering at the College of Telecom & Information
(2024), supervised by Dr. Muayyad — not a solo build. The project report
notes preliminary supervisor guidance/snippets; therefore this repository
does not claim sole authorship of every module. Nawaf Mohammed Saad
participated in developing and presenting the AI monitoring system as part
of the team, and later recovered, organised, documented, and
reliability-tested this public repository version without changing the
original algorithms or default thresholds. See
[PROJECT-SHOWCASE.md](PROJECT-SHOWCASE.md) for a copy-ready summary.

## Security and privacy

- **Biometric data is sensitive.** Reference face images, student names, and
  face encodings must stay on the local machine, be collected only with
  informed consent and a lawful basis, and never be committed to Git —
  `.gitignore` covers `images/`, `models/Student_Names.txt`, encodings, and
  recordings, but always check `git status` before committing.
- **Local processing only.** The audited programs make no network calls and
  do not record, upload, encrypt, or persist frames or encodings; warnings
  appear on screen only. Any real deployment would need its own threat
  model, access control, retention/deletion policy, and audit trail — none
  of that exists here and none is claimed.
- **Warnings are not proof.** Heuristic alerts must be reviewed by a human
  and must never be the sole basis for a misconduct decision. Identity and
  behaviour heuristics can be wrong, and can perform unevenly across
  lighting, cameras, and people.
- **Model provenance.** Download external models only from their official
  distributors, verify publisher checksums where provided, and respect
  their licence terms (see "External models and private data").
- **Secrets.** Keep credentials and `.env` files out of the repository;
  none are required to run these programs.

## Limitations

- Lighting, occlusion, camera distance/resolution, and background strongly
  affect the fixed pixel/texture thresholds; false positives and false
  negatives are expected.
- No quantitative accuracy benchmark (precision/recall, false-positive or
  false-negative rate) exists in the recovered material, so none is claimed.
- Head-pose angles use an approximate, uncalibrated camera matrix and are
  indicative only; the initial direction is taken from the first frame.
- The motion and Laplacian-texture checks are simple heuristics, not a
  certified liveness or anti-spoofing system.
- Programs A and B are separate prototypes, not one integrated service;
  running both at once means two processes competing for one camera.
- CPU execution of YOLOv4 may be slow; CUDA requires a CUDA-enabled OpenCV
  build. Package versions are unpinned because the originals were not
  recorded, so installation on a new machine may need adjustment.
- Privacy, consent, accessibility, and institutional-policy requirements
  must be addressed before any real examination use.

## Future work

Ideas for a future iteration — none of these are implemented or claimed:

- Measure accuracy properly on a consented, representative test set and
  publish false-positive/negative rates per signal before tuning thresholds.
- Merge programs A and B into one pipeline with a single camera loop.
- Calibrate the camera properly and make thresholds adaptive to distance
  and lighting instead of fixed pixel values.
- Replace texture/motion heuristics with a validated liveness approach.
- Add privacy-by-design features for any real deployment: consent flow,
  on-device-only processing guarantees, retention limits, and human-review
  workflow with an audit trail.
- Pin and CI-test dependency versions once a full camera run is verified
  on a documented machine.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: never edit
`src/original/`, never commit biometric data or model weights, and do not
change algorithms or default thresholds without measured evidence.
