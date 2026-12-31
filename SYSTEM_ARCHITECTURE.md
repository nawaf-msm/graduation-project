# System Architecture

## 1. What the system is — and is not

The system is a pair of complementary, standalone desktop prototypes for
remote-examination monitoring, built as a team graduation project
(Bachelor in Telecommunications Engineering, College of Telecom &
Information, 2024). Each program opens the default webcam, analyses
frames locally in real time, and draws warning text onto the live video
window for a human observer.

Equally important is what does **not** exist in the audited code:

- No client/server split, web service, API, or network communication.
- No database, file output, recording, screenshot, or audit log.
- No user accounts, authentication, or access control.
- No encryption of frames, encodings, or anything else.
- No integration between the two programs: they are separate processes
  with separate camera loops. Running both at once means two processes
  competing for one webcam.
- No measured accuracy figures: no benchmark, precision/recall, or
  false-positive/negative rates exist in the recovered material.

Any description of this project as a deployed proctoring platform would
be inaccurate. It is a local, single-machine, single-camera prototype
demonstrating several computer-vision signals side by side.

## 2. System context

```mermaid
flowchart TB
    subgraph Machine["Candidate / demo machine (local only)"]
        CAM["Webcam, index 0"]
        subgraph A["Program A — src/a.py<br/>identity &amp; behaviour"]
            A1["Dlib face detection<br/>+ 68 landmarks"]
            A2["Mouth-open check"]
            A3["Head pose (solvePnP)"]
            A4["face_recognition identity"]
            A5["Motion buffer"]
            A6["Laplacian texture"]
        end
        subgraph B["Program B — src/b.py<br/>objects &amp; landmarks"]
            B1["YOLOv4 via OpenCV DNN"]
            B2["NMS + person/phone counts"]
            B3["Dlib face detection<br/>+ 68 landmarks"]
            B4["Mouth-open + head pose"]
        end
        COMMON["src/common.py<br/>paths, thresholds, pure decisions"]
        UI["Desktop video window<br/>annotated frames + warnings"]
        HUMAN["Human observer"]
    end
    subgraph LocalFiles["Local files"]
        PRED["models/shape_predictor_68_<br/>face_landmarks.dat (external)"]
        WTS["models/yolov4.weights (external)<br/>models/yolov4.cfg (included)"]
        LABELS["models/Objects.txt (included)"]
        REF["images/ reference faces +<br/>models/Student_Names.txt (private)"]
    end
    CAM --> A
    CAM --> B
    PRED --> A1
    PRED --> B3
    WTS --> B1
    LABELS --> B2
    REF --> A4
    COMMON --> A
    COMMON --> B
    A --> UI
    B --> UI
    UI --> HUMAN
```

Everything runs in one Python process per program, on one machine, in a
single thread. The only outputs are the annotated video window, one line
printed by program B at startup (`YOLOv4 backend: cuda|cpu`), and any
exception traceback. The only inputs are webcam frames, the local model
files, the private reference data (program A), and optional `EXAM_*`
environment variables.

## 3. Components

| Component | File | Responsibility |
|---|---|---|
| Program A | `src/a.py` (82 lines) | Identity comparison, mouth/head-pose checks, motion buffer, texture heuristic, warning overlay, camera lifecycle. |
| Program B | `src/b.py` (95 lines) | YOLOv4 person/phone detection with NMS, mouth/head-pose checks, warning overlay, CUDA/CPU backend selection, camera lifecycle. |
| Shared helpers | `src/common.py` (119 lines) | Repository-root path resolution, `Thresholds` + `EXAM_*` overrides, missing-file checks, sorted reference images, name/encoding pairing, pure warning decisions (mouth, direction, objects), backend choice. Standard library only. |
| Preserved originals | `src/original/a.py` (195 lines), `src/original/b.py` (223 lines) | Exact recovered graduation-project source, kept unchanged for audit and rollback. Not part of the runnable architecture except as reference. |
| Network configuration | `models/yolov4.cfg` (1,176 lines) | YOLOv4 architecture definition consumed by OpenCV DNN (three `[yolo]` layers, `classes=80`, training size 608×608). |
| Class labels | `models/Objects.txt` (81 lines) | Label per YOLO class id; 80 COCO names plus an inert extra `hand` line a standard 80-class model cannot emit. |
| External models | `models/shape_predictor_68_face_landmarks.dat`, `models/yolov4.weights` | Large third-party binaries, excluded from Git, supplied locally. |
| Private reference data | `images/`, `models/Student_Names.txt` | Reference face photos and names for program A; biometric/personal data, never committed. |
| Tests | `tests/test_common.py` (33 lines, 6 tests) | Dependency-light `unittest` coverage of `common.py` decisions; no camera or models required. |

### Dependency structure

```text
src/a.py ──► src/common.py        (module level)
         └─► cv2, dlib, face_recognition, numpy   (imported inside main)
src/b.py ──► src/common.py        (module level)
         └─► cv2, dlib, numpy                    (imported inside main)
tests/test_common.py ──► src/common.py           (via sys.path insertion)
src/original/*.py ──► cv2, dlib, numpy, scipy (+ face_recognition in a.py)
```

Deferring the native imports into `main()` is deliberate: the modules can
be imported and syntax-checked on machines without OpenCV/Dlib, and
`common.py` can be unit-tested anywhere. There is no dependency-injection
framework; where testability mattered, functions take the library module
as a parameter (for example `get_face_direction(cv2, np, landmarks,
frame)`).

## 4. Runtime architecture

### 4.1 Startup sequence

Both programs follow the same shape:

1. Parse thresholds (`Thresholds.from_env()` — original defaults plus any
   `EXAM_*` overrides).
2. Resolve required file paths from the repository root
   (`common.project_path`), independent of the working directory.
3. Fail fast: `common.require_files` raises `FileNotFoundError` naming
   every missing required file **before** the camera is opened.
4. Load models and reference data:
   - A: reference names/images → face encodings (paired without drift);
     Dlib detector + shape predictor. Raises if no usable encoding.
   - B: Dlib detector + shape predictor; YOLOv4 network via
     `cv2.dnn.readNet`; backend selection (CUDA if the OpenCV build
     reports a CUDA device and backend setup succeeds, else CPU);
     class labels; output-layer indices.
5. Open camera index 0; raise `RuntimeError` if it cannot be opened.
6. Enter the frame loop. A `finally` block guarantees
   `cap.release()` + `cv2.destroyAllWindows()` on every exit path.

### 4.2 Per-frame pipeline — program A

```mermaid
flowchart TD
    F["Read frame (BGR)"] --> G["Grayscale conversion"]
    G --> D{"Dlib faces found?"}
    D -->|"none"| W0["Overlay: No Face Detected"]
    D -->|"one or more"| L["Per face: 68 landmarks, draw dots"]
    L --> M{"Mouth distance &gt; 30 px?"}
    L --> P{"Head direction changed<br/>vs first frame?"}
    L --> I["Identity: encode frame faces,<br/>nearest known encoding,<br/>compare_faces verdict"]
    L --> MO{"Any motion in<br/>last 90 frames?"}
    L --> T{"Laplacian variance &lt; 10?"}
    M -->|"yes"| W["Overlay warnings"]
    P -->|"yes"| W
    I --> W
    MO -->|"no"| W
    T -->|"yes"| W
    W0 --> S["Show frame"]
    W --> S
    S --> K{"q pressed or<br/>no frame?"}
    K -->|"no"| F
    K -->|"yes"| E["Release camera, exit 0"]
```

Architectural notes:

- The identity, motion, and texture stages sit **inside** the per-face
  loop (preserved original structure). Consequences: they do not run on
  faceless frames; identity encoding of the whole frame repeats per
  detected face; the previous-frame reference for motion is updated per
  face, so a second face in one frame is compared against the current
  frame.
- Identity uses the colour frame channel-reversed to RGB, while landmark
  stages use the grayscale frame. The two face detectors involved (Dlib
  frontal-face detector for landmarks, `face_recognition`'s internal
  detection for encodings) are independent and can disagree about how
  many faces are present.
- Warnings are drawn immediately onto the frame buffer; there is no
  warning queue, de-duplication, persistence, or timestamping. A warning
  exists only in the frame(s) where its condition holds.

### 4.3 Per-frame pipeline — program B

```mermaid
flowchart TD
    F["Read frame (BGR)"] --> G["Grayscale + Dlib faces"]
    F --> BL["YOLO blob 416x416,<br/>scale 0.00392, swap RB"]
    BL --> NET["OpenCV DNN forward<br/>(CUDA or CPU)"]
    NET --> FIL["Keep detections with<br/>class score &gt; 0.5"]
    FIL --> NMS["NMSBoxes<br/>score 0.5, IoU 0.4"]
    NMS --> CNT["Count person / cell phone"]
    NMS --> DRAW["Draw all surviving boxes + labels"]
    G --> L["Per face: landmarks,<br/>mouth, head pose"]
    CNT --> W["Overlay person/phone warnings"]
    L --> W
    DRAW --> S["Show frame"]
    W --> S
    S --> K{"q pressed or<br/>no frame?"}
    K -->|"no"| F
    K -->|"yes"| E["Release camera, exit 0"]
```

Architectural notes:

- Object detection runs on every frame, including faceless ones, and
  before the face checks; its warnings are drawn last and can overdraw
  the no-face/mouth warnings at the same screen positions.
- The network input is 416×416 even though `yolov4.cfg` declares a
  608×608 training size; OpenCV DNN resizes via the blob, as in the
  original.
- Only `person` (>1) and `cell phone` (≥1) produce warnings; all other
  detected classes are merely boxed and labelled.

### 4.4 State held during a session

| State | Program | Lifetime / behaviour |
|---|---|---|
| Thresholds | A, B | Fixed at startup from defaults + environment. |
| Known names + encodings | A | Loaded once at startup; held in memory only. |
| Initial head direction | A, B | Set from the first detected face; never updated or recalibrated. Restarting the program is the only reset. |
| Previous grayscale frame | A | Updated inside the per-face loop (see §4.2). |
| Motion buffer | A | Booleans for the last up-to-90 motion comparisons. |
| YOLO network + backend | B | Loaded/configured once at startup. |
| Class labels, output layers | B | Loaded/computed once at startup. |

There is no other state: no session record, no per-student profile, no
history of warnings. Closing the program discards everything.

### 4.5 Concurrency and performance characteristics

- Single-threaded, synchronous loop: capture → analyse → draw → display.
  Frame rate is bounded by the slowest stage. In program A that is
  typically repeated full-frame face encoding; in program B, YOLOv4
  inference (especially on CPU).
- No frame skipping, downscaling (other than the YOLO blob resize),
  batching, or asynchronous capture. If analysis is slower than the
  camera, frames are effectively processed as fast as the loop allows
  and the display lags real time.
- No performance measurements are recorded in the repository; no FPS or
  latency figure is claimed.

## 5. Data architecture and privacy boundaries

| Data | Source | Stored where | Leaves the machine? |
|---|---|---|---|
| Webcam frames | Camera index 0 | Memory only; displayed, then discarded | No |
| Reference face images | `images/` (local, private) | Disk (operator-supplied); read at startup | No |
| Student names | `models/Student_Names.txt` (local, private) | Disk (operator-supplied); memory during session | No |
| Face encodings | Computed from reference images and live frames | Memory only | No |
| Shape predictor / YOLO weights | Operator-downloaded model files | Disk under `models/` | No |
| Warnings | Computed per frame | Drawn on the displayed frame only | No |

Trust boundary: everything is inside one local process. The privacy risk
is therefore concentrated in (a) the reference data on disk — biometric
data requiring consent, a lawful basis, and protection from disclosure —
and (b) the human observer watching the annotated feed. `.gitignore`
blocks the known private paths from being committed, but that is a
guardrail, not a security control; operators must still check
`git status` before committing.

Because there is no recording, logging, retention, access control, or
audit trail, the system as-is cannot support post-exam review or
evidentiary use. Those would be new subsystems, not configuration
options.

## 6. Configuration architecture

Configuration is intentionally minimal:

- Nine numeric thresholds in the frozen `Thresholds` dataclass in
  `src/common.py`, defaulting to the original project's fixed values.
- Each threshold can be overridden by an `EXAM_<FIELD>` environment
  variable at process start (see
  [CODE_DOCUMENTATION.md](CODE_DOCUMENTATION.md) §6 for the full table).
- No configuration files, command-line flags, or runtime reconfiguration.
  Changing a threshold means restarting the program.
- Camera index (0), YOLO input size (416×416), blob scale (0.00392),
  motion pixel threshold (25), warning positions, and model file paths
  are constants in code, not configuration.

## 7. Failure modes

| Failure | Detection point | System response |
|---|---|---|
| External model / names file missing | Startup, `require_files` | `FileNotFoundError` naming all missing files; camera never opens. |
| `images/` folder missing (A) | Startup, `sorted_reference_images` | `FileNotFoundError`. |
| Reference images contain no detectable face (A) | Startup | `RuntimeError: No usable reference face encodings found`. Individual faceless images are skipped with their names. |
| Camera unavailable / busy | Startup | `RuntimeError: Could not open default camera (index 0)`. |
| Camera stops delivering frames | Frame loop | Loop exits cleanly, camera released, exit code 0. |
| `solvePnP` fails for a face | Frame loop | `RuntimeError` propagates; program terminates after camera cleanup. |
| CUDA absent or backend setup fails (B) | Startup | Automatic CPU fallback; chosen backend printed. |
| Invalid `EXAM_*` value | Startup | `ValueError` from numeric parsing. |
| Poor lighting, occlusion, distance, background | Frame loop | No explicit handling: heuristic warnings may false-fire or miss. Expected, unquantified. |
| Multiple people in frame | Frame loop | A: checks run per face, identity label overwritten per encoding; B: person-count warning if YOLO sees >1 person. |
| Both programs run simultaneously | OS/camera | Two processes compete for camera index 0; behaviour depends on the OS/driver. Not a supported mode. |

There is no watchdog, restart logic, health check, or degraded mode
beyond the CUDA→CPU fallback.

## 8. Deployment view

The deployment unit is a source checkout plus locally supplied model and
private data files, run interactively on a desktop with a webcam and a
graphical session (OpenCV `imshow` requires a display):

```text
graduation-project/
├── src/a.py, src/b.py, src/common.py     (runnable code)
├── src/original/                          (reference only)
├── models/yolov4.cfg, Objects.txt         (included)
├── models/shape_predictor_68_face_landmarks.dat   (operator-supplied)
├── models/yolov4.weights                          (operator-supplied, B)
├── models/Student_Names.txt                       (operator-supplied, A)
├── images/                                        (operator-supplied, A)
└── tests/test_common.py
```

No packaging, installer, container image, or service definition exists.
See [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md) for the concrete
setup procedure and its known limitations (unpinned dependencies, native
compilation for Dlib/`face_recognition`).

## 9. Verification status

Verified locally for this documentation:

- Source completeness: originals at 195/223 lines, improved entry points
  and `common.py` present, `models/yolov4.cfg` and `models/Objects.txt`
  present, external weights/predictor/reference images absent by design.
- All five Python source files pass `py_compile` syntax compilation.
- The six dependency-light unit tests in `tests/test_common.py` pass.

Not verified (and not claimed): a full live camera run, real model
loading, identity/YOLO detection quality, CUDA execution, frame rate, or
behaviour on any specific operating system beyond the test environment.
The external models, private reference images, camera, and native
libraries were not all available in the verification environment.

## 10. Architectural limitations and future directions

Limitations that follow directly from the architecture above:

1. Two unintegrated pipelines duplicate landmark/mouth/head-pose logic
   and cannot share one camera loop.
2. Fixed pixel/texture thresholds with an uncalibrated camera model make
   warnings sensitive to distance, resolution, and lighting.
3. The initial head-pose reference is a single first-frame sample with no
   recalibration or drift handling.
4. No persistence means no review, audit, or evidence trail.
5. Heuristic signals (motion, texture) are not a validated liveness or
   anti-spoofing mechanism.
6. Unpinned dependencies and native builds make installation fragile.

Future work (none of it implemented or claimed here): merge A and B into
one pipeline; calibrate the camera and make thresholds adaptive; measure
accuracy on a consented, representative test set before tuning anything;
add privacy-by-design features (consent flow, retention limits,
human-review workflow with audit trail) before any real examination use;
pin and CI-test dependency versions once a full camera run is verified on
a documented machine. See also the README's "Future work" section and
[CONTRIBUTING.md](CONTRIBUTING.md) ground rules: never edit
`src/original/`, never commit biometric data or weights, and never change
algorithms or default thresholds without measured evidence.
