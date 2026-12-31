# Architecture

This document describes the system **as implemented** in `src/a.py`,
`src/b.py`, and `src/common.py`. The exact recovered originals in
`src/original/` implement the same algorithms; the runnable entry points
only add reliability improvements (repository-relative paths, sorted/paired
reference data, configurable thresholds with original defaults, clear
missing-file errors, camera cleanup, CUDA/CPU selection).

A rendered diagram is available at
[assets/architecture.svg](assets/architecture.svg). It is a hand-drawn
architecture diagram, not a screenshot of the running system.

![Architecture diagram](assets/architecture.svg)

## System context

Two complementary, standalone desktop prototypes share one webcam and one
landmark model. There is no server, database, network call, recording, or
encryption code in the audited programs: frames are processed locally and
warnings are drawn onto the live video window. Nothing is persisted by the
improved entry points.

```mermaid
flowchart TB
    subgraph Local["Candidate machine (local only)"]
        CAM[Webcam - index 0]
        subgraph A["Program A: src/a.py<br/>Identity &amp; behaviour"]
            A1[Dlib face + 68 landmarks]
            A2[Mouth-open check]
            A3[Head pose - solvePnP]
            A4[face_recognition identity]
            A5[Motion buffer]
            A6[Laplacian texture]
        end
        subgraph B["Program B: src/b.py<br/>Objects &amp; landmarks"]
            B1[YOLOv4 - OpenCV DNN]
            B2[NMS + person/phone counts]
            B3[Dlib face + 68 landmarks]
            B4[Mouth-open + head pose]
        end
        UI[Video window with<br/>on-screen warnings]
    end
    subgraph Files["Local files (not committed)"]
        PRED[shape_predictor_68_<br/>face_landmarks.dat]
        WTS[yolov4.weights]
        REF[images/ reference faces<br/>+ Student_Names.txt]
    end
    CAM --> A
    CAM --> B
    PRED --> A1
    PRED --> B3
    WTS --> B1
    REF --> A4
    A --> UI
    B --> UI
```

## Per-frame flow

Both programs follow the same loop shape: capture, analyse, overlay,
display, exit on `q`, and always release the camera (`finally` block).

```mermaid
flowchart TD
    START([Start program]) --> LOAD[Resolve repo-relative paths<br/>verify required local files]
    LOAD -->|missing file| ERR[Raise FileNotFoundError<br/>naming the missing file]
    LOAD --> OPEN[Open camera index 0]
    OPEN -->|cannot open| ERR2[Raise RuntimeError]
    OPEN --> FRAME[Read frame]
    FRAME -->|no frame| DONE([Release camera, exit])
    FRAME --> GRAY[Convert to grayscale]
    GRAY --> FACES{Dlib faces<br/>found?}
    FACES -->|none| WARN0[Overlay: No Face Detected]
    FACES -->|one or more| LM[68-point landmarks per face]
    LM --> MOUTH{Mouth distance<br/>&gt; threshold?}
    LM --> POSE{Head direction<br/>changed vs first frame?}
    FRAME --> EXTRA{Program-specific checks}
    EXTRA -->|A| IDA[Identity, motion, texture]
    EXTRA -->|B| YOLO[YOLOv4 + NMS<br/>person / phone counts]
    MOUTH -->|yes| WARN[Overlay warning text]
    POSE -->|yes| WARN
    IDA --> WARN
    YOLO --> WARN
    WARN0 --> SHOW[Show frame]
    WARN --> SHOW
    SHOW --> KEY{q pressed?}
    KEY -->|no| FRAME
    KEY -->|yes| DONE
```

Note: in program A the identity/motion/texture checks run inside the
per-face loop, and the initial head direction is captured from the first
detected face. These behaviours are preserved from the original.

## Components

| Component | File | Responsibility |
|---|---|---|
| Entry point A | `src/a.py` | Identity comparison, mouth/head-pose, motion buffer, texture heuristic, warnings |
| Entry point B | `src/b.py` | YOLOv4 person/phone detection, mouth/head-pose, warnings, CUDA/CPU backend choice |
| Shared helpers | `src/common.py` | Repo-root paths, `Thresholds` + `EXAM_*` env overrides, sorted reference images, name/encoding pairing, pure warning decisions, backend choice |
| Preserved originals | `src/original/a.py`, `src/original/b.py` | Exact recovered graduation-project source; never edited |
| Class labels | `models/Objects.txt` | COCO class names indexed by YOLOv4 output |
| Network config | `models/yolov4.cfg` | YOLOv4 architecture definition for OpenCV DNN |
| Tests | `tests/test_common.py` | Dependency-light `unittest` coverage of `src/common.py` decisions |

## Algorithms and default thresholds

Defaults are the original fixed values, overridable via `EXAM_*`
environment variables (see README). They were not re-tuned in this
repository version, and no accuracy benchmark exists for them.

| Signal | Method | Default |
|---|---|---|
| Mouth open | Mean of two vertical lip-landmark distances (points 48–67) | > 30 px |
| Head direction | 6-point `solvePnP`, Rodrigues, Euler angles vs first frame | yaw/roll > 15°, pitch > 11° |
| Identity (A) | `face_recognition.compare_faces` + nearest `face_distance` | library default tolerance |
| Motion (A) | Thresholded absolute frame difference; any-motion over buffer | score > 0.9, 90-frame buffer |
| Texture (A) | Variance of Laplacian of grayscale frame | < 10 warns |
| Objects (B) | YOLOv4 416×416 blob, confidence filter, `NMSBoxes` | conf > 0.5, NMS score 0.5, IoU 0.4 |
| Object warnings (B) | Count surviving `person` / `cell phone` labels | > 1 person, ≥ 1 phone |

The camera matrix for head pose is approximate (focal length = frame
width, principal point = frame centre, zero distortion), so angles are
indicative, not calibrated measurements.

## Data handling

- **Reference data (A only):** names from `models/Student_Names.txt` are
  paired with reference images in `images/` in sorted filename order
  before encoding. An image with no detected face is skipped together with
  its own name, so later name/encoding pairs cannot drift.
- **Biometric data:** reference images and face encodings are sensitive.
  They are loaded from local disk, held in memory for the session, and
  must never be committed (`.gitignore` covers the known paths).
- **Frames:** processed in memory and displayed; the improved entry points
  do not write frames, recordings, logs, or encodings to disk and make no
  network calls.
- **External models:** the Dlib shape predictor and YOLOv4 weights are
  large third-party binaries, excluded from Git and obtained from their
  official distributors under their own licences (see README).

## Failure modes and limitations

- Missing model/private files fail fast with a named `FileNotFoundError`
  before the camera opens; an unopenable camera raises `RuntimeError`.
- Lighting, occlusion, camera distance/resolution, and background strongly
  affect the fixed pixel/texture thresholds; false positives and false
  negatives are expected and were never quantified.
- Program B prefers CUDA only when the OpenCV build reports a CUDA device;
  the standard `opencv-python` wheel normally takes the CPU path, which
  may be much slower.
- Warnings are heuristics for a human reviewer, not proof of misconduct,
  and the texture/motion checks are not a certified liveness system.
- The two programs are not integrated: running both means two processes
  competing for one camera. Merging them is future work, not current
  behaviour.

## Verification status

Verified locally: syntax compilation of all programs (including the
preserved originals) and the dependency-light unit tests. Not verified in
this repository version: a full camera run, real model loading, identity
or YOLO accuracy, and CUDA execution — the external models, private
reference images, camera, and native libraries were not all available in
the verification environment. See the README "Tests" section and
[CONTRIBUTING.md](../CONTRIBUTING.md) for the manual camera checklist.
