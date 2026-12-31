# Installation Guide

## 1. What you are installing

Two standalone Python desktop programs for local, real-time
remote-examination monitoring prototypes:

- `src/a.py` — identity verification, facial landmarks, mouth/head-pose
  checks, motion and texture heuristics.
- `src/b.py` — YOLOv4 person/cell-phone detection plus landmarks,
  mouth, and head-pose checks.

Both open the default webcam (index 0), process frames locally, and draw
warnings on a desktop video window. There is no server to deploy, no
database to initialise, and no account or API key required. Press `q`
in the video window to exit.

**Honest status:** the dependency-light unit tests and syntax checks are
verified (see §8). A full live camera run depends on external model
files, private reference images, a webcam, a graphical desktop session,
and native libraries that must be built/installed on your machine; it was
not verified in the environment where this guide was written. Package
versions in `requirements.txt` are deliberately **unpinned** because the
original project's versions were not recorded — installation on a new
machine may need adjustment, and pinning versions is only appropriate
after a successful run on a documented machine.

## 2. Prerequisites

| Requirement | Notes |
|---|---|
| Operating system | Ubuntu Linux is the documented path (the project was developed on Linux). Other systems may work but are not documented or verified here. |
| Python | 3.10 or 3.11 recommended, because Dlib and `face_recognition` compile native code and prebuilt wheels lag new Python releases. The unit tests also run on Python 3.12 (verified on 3.12.3), but that does not guarantee the native stack builds there. |
| Webcam | A working camera that the OS exposes as the default device (index 0). No camera selection option exists in the code. |
| Graphical desktop | Required: the programs display frames with OpenCV `imshow`. A headless/SSH session without display forwarding will fail at window creation. |
| Build tools | C++ compiler, CMake, Python headers (for Dlib/`face_recognition` native compilation). |
| Disk space | Room for the virtual environment, native builds, and the external model files (YOLOv4 weights and the Dlib shape predictor are large binaries). |
| Internet | Needed to clone the repository, install packages, and download the external models from their official distributors. The programs themselves make no network calls at runtime. |

## 3. Step 1 — System packages (Ubuntu)

```bash
sudo apt update
sudo apt install -y build-essential cmake python3-dev python3-venv
```

These provide the compiler toolchain and headers that Dlib's build
requires. If your Python is not the system Python (for example, a
`python3.11` from another source), make sure the matching development
headers and `venv` support for **that** interpreter are installed.

## 4. Step 2 — Get the source

```bash
git clone https://github.com/nawaf-msm/graduation-project.git
cd graduation-project
```

Verify the layout you should see (external/private files are absent at
this stage, by design):

```text
.
├── README.md
├── CODE_DOCUMENTATION.md
├── SYSTEM_ARCHITECTURE.md
├── ALGORITHMS_EXPLANATION.md
├── INSTALLATION_GUIDE.md
├── requirements.txt
├── models/
│   ├── Objects.txt        # included: YOLO class labels
│   └── yolov4.cfg         # included: YOLOv4 configuration
├── src/
│   ├── a.py               # program A
│   ├── b.py               # program B
│   ├── common.py          # shared helpers
│   └── original/          # preserved originals (reference only)
└── tests/test_common.py
```

## 5. Step 3 — Python environment and dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` installs:

| Package | Used for | Notes |
|---|---|---|
| `opencv-python` | Capture, image processing, DNN inference, `solvePnP`, display | Standard wheel is CPU-only for DNN purposes; program B will use its CPU fallback (see §7). |
| `dlib` | Frontal-face detector, 68-point shape predictor | Compiles native code; the slowest step. Needs the §3 build tools. |
| `face-recognition` | Face encodings/comparison (program A) | Depends on Dlib native code. |
| `numpy` | Arrays and numerics | — |
| `scipy` | Only to run the preserved originals in `src/original/` unchanged | Not needed by the improved entry points. |

Troubleshooting this step:

- **Dlib build fails with CMake/compiler errors:** confirm §3 packages
  are installed and that `cmake --version` and `g++ --version` work;
  then retry inside the activated virtual environment.
- **Build fails on a very new Python:** switch to Python 3.10/3.11 for
  the virtual environment (`python3.11 -m venv .venv`) rather than
  forcing incompatible versions.
- **`face_recognition` install fails:** it builds on Dlib; fix the Dlib
  build first. Program B does not need `face-recognition` at all, so you
  can still run program B and the tests while resolving it.
- **Slow first install:** expected — Dlib compiles from source and can
  take several minutes.

Because versions are unpinned, record what you actually installed
(`python --version`, `python -m pip freeze`) if you report a successful
run or an issue; that information is what would let the project pin
verified versions later.

## 6. Step 4 — External model files and private data

The large third-party models and all private data are intentionally not
in Git. Place files exactly as follows; the programs resolve paths from
the repository root and refuse to start, naming each missing file, if
they are absent.

### 6.1 Required by both programs

```text
models/shape_predictor_68_face_landmarks.dat
```

Dlib's pre-trained 68-point facial landmark predictor. Obtain it from
the official Dlib project distribution (dlib.net), under its licence
terms — check the conditions that apply to the model and its training
data before any commercial or redistributed use. If the download arrives
compressed (`.bz2`), decompress it so the final file in `models/` is the
`.dat` file itself.

### 6.2 Additionally required by program B

```text
models/yolov4.weights
```

YOLOv4 weights matching the included `models/yolov4.cfg` (80 COCO
classes) and `models/Objects.txt` labels. Obtain them from the official
Darknet/YOLOv4 project distribution (the AlexeyAB/darknet project),
under its licence terms. Do not substitute YOLOv4-tiny or other-variant
weights with this `.cfg`; the configuration and weights must correspond.
(The original project archive also contained `yolov4-tiny.weights`; it is
not used by any code in this repository.)

### 6.3 Additionally required by program A (private data)

```text
models/Student_Names.txt
images/<reference face images>
```

- `images/` contains one reference photograph per student
  (`.jpg`, `.jpeg`, or `.png`), each showing one clearly detectable
  frontal face. Only the first detected face per image is encoded.
- `models/Student_Names.txt` contains one student name per line.
- **Pairing rule:** names are matched to images in **sorted filename
  order** (case-insensitive). Name the images so their sorted order is
  the order of names in the file — for example `01-...jpg`,
  `02-...jpg`, … aligned with lines 1, 2, … of `Student_Names.txt`.
  An image with no detectable face is skipped together with its name,
  so later pairings stay correct, but that student then cannot be
  verified. Extra names or images beyond the shorter list are ignored.
- If no reference image yields a usable face encoding, program A exits
  with `RuntimeError: No usable reference face encodings found`.

**Privacy rules (non-negotiable):** reference images, student names, and
face encodings are biometric/personal data. Collect them only with
informed consent and a lawful basis, keep them on the local machine, and
never commit them to Git. `.gitignore` already covers `images/` and
`models/Student_Names.txt`, but always check `git status` before
committing. The same applies to the model binaries: do not re-upload or
redistribute the weights/predictor through this repository.

### 6.4 Model provenance checklist

- Download only from the official distributors named above.
- Verify any checksum the publisher provides.
- Keep downloaded files in `models/` on your own machine only.
- If a model's licence does not permit your intended use, do not use it
  for that use.

## 7. Step 5 — Run

With the virtual environment activated and the files from §6 in place:

```bash
python src/a.py    # identity + behaviour monitoring
python src/b.py    # YOLOv4 objects + landmark monitoring
```

- Paths are resolved from the repository root, so the improved entry
  points work from any working directory (as long as you invoke the
  script by a correct path). The preserved originals in `src/original/`
  use working-directory-relative paths and must be run from the
  repository root; they also require SciPy, and original program B
  forces the CUDA backend.
- Program B prints its inference backend at startup, for example
  `YOLOv4 backend: cpu`. CUDA is used only when the OpenCV build reports
  a CUDA-enabled device and backend setup succeeds; the standard
  `opencv-python` wheel normally reports none, so expect `cpu` unless
  you built OpenCV with CUDA yourself. CPU YOLOv4 may be substantially
  slower than real time.
- Look at the camera when the program starts: the first detected face
  position becomes the permanent head-direction reference for the
  session.
- Press `q` while the video window has focus to exit. The camera is
  released and windows are closed on every exit path.
- Run one program at a time; both want camera index 0.

### Optional threshold overrides

Defaults are the original fixed values. Override per run with
environment variables, for example:

```bash
EXAM_MOUTH_LIP_DISTANCE_PX=25 EXAM_YOLO_CONFIDENCE=0.6 python src/b.py
```

| Variable | Default | Meaning |
|---|---:|---|
| `EXAM_MOUTH_LIP_DISTANCE_PX` | 30 | Mouth-open lip distance threshold (pixels) |
| `EXAM_DIRECTION_DEGREES` | 15 | Yaw/roll change threshold (degrees) |
| `EXAM_PITCH_DEGREES` | 11 | Pitch change threshold (degrees) |
| `EXAM_MOTION_SCORE` | 0.9 | Per-frame motion score threshold (program A) |
| `EXAM_MOTION_BUFFER_FRAMES` | 90 | Stillness buffer length in frames (program A) |
| `EXAM_TEXTURE_LAPLACIAN_VARIANCE` | 10 | Texture warning threshold (program A) |
| `EXAM_YOLO_CONFIDENCE` | 0.5 | YOLO class-score filter (program B) |
| `EXAM_YOLO_NMS_SCORE` | 0.5 | NMS score threshold (program B) |
| `EXAM_YOLO_NMS_IOU` | 0.4 | NMS IoU suppression threshold (program B) |

Pixel/texture thresholds depend on camera distance, resolution, and
lighting; calibrate them for your setup (see
[ALGORITHMS_EXPLANATION.md](ALGORITHMS_EXPLANATION.md) §12) rather than
assuming the defaults transfer.

## 8. Step 6 — Verify your installation

### 8.1 Automated checks (no camera or models needed)

```bash
python -m unittest discover -s tests -v
python -m py_compile src/a.py src/b.py src/common.py src/original/a.py src/original/b.py
```

Expected: six tests run and pass (`Ran 6 tests ... OK`), and the
`py_compile` command prints nothing and exits successfully. These checks
cover path resolution, missing-file errors, sorted reference images,
name/encoding pairing, mouth/direction/object decisions, CUDA/CPU
selection logic, and environment thresholds. They do **not** prove
camera capture, model loading, detection accuracy, or CUDA execution.

### 8.2 Manual camera check

With models/private data in place, run each program and deliberately
trigger the warnings, noting which appear:

- Program A: leave the frame (No Face), open your mouth (Mouth Open),
  turn/tilt your head (Face Direction Changed), present an unenrolled
  face (Unknown Student), sit completely still (No Motion), and — if
  testing the heuristic — present a printed photo (Texture / identity
  behaviour).
- Program B: bring a second person into frame (More than one person),
  hold up a phone (Phone detected), plus the mouth/head-pose checks.

Record OS, Python and library versions, the backend program B printed,
which warnings fired, and any false warnings under your lighting/camera
conditions. Do not attach screenshots or recordings of real people to
issues or pull requests. If you report results, report conditions with
them — a single setup's observations are not accuracy figures.

## 9. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `FileNotFoundError: Missing required local file(s): ...` | External model/private file not placed yet, or placed with a wrong name | Follow §6 exactly; check spelling, including `shape_predictor_68_face_landmarks.dat`, `yolov4.weights`, `Student_Names.txt` (capital S and N). The error names every missing file. |
| `FileNotFoundError: Reference-image folder does not exist` | `images/` folder missing (program A) | Create `images/` at the repository root and add reference photos (§6.3). |
| `RuntimeError: No usable reference face encodings found` | No reference image contains a detectable frontal face | Use clearer, frontal, well-lit reference photos, one face per image. |
| Wrong name shown for a verified student | Name order does not match sorted image filename order, or a faceless image was skipped | Rename images with sortable prefixes and align `Student_Names.txt` lines to sorted order (§6.3). |
| `RuntimeError: Could not open default camera (index 0)` | No webcam, camera busy (another app/program), or OS permission denied | Close other camera users (including the other program), check OS camera permissions, confirm the camera works in another application. |
| Window never appears / OpenCV display error | Headless session without a display | Run from a graphical desktop session, or with display forwarding correctly configured. |
| `ModuleNotFoundError: cv2 / dlib / face_recognition` | Virtual environment not activated, or install incomplete | `source .venv/bin/activate`, then re-run `python -m pip install -r requirements.txt` and resolve any build errors (§5). |
| Dlib build failure during install | Missing compiler/CMake/headers, or unsupported Python version | Install §3 packages; use Python 3.10/3.11. |
| Program B very slow, laggy video | CPU YOLOv4 inference | Expected with the standard OpenCV wheel. Options: accept lower frame rate for demonstration, use a machine with a CUDA-enabled OpenCV build, or reduce camera resolution at the OS/driver level. The code has no frame-skipping or input-size option. |
| `YOLOv4 backend: cpu` despite having a GPU | OpenCV build without CUDA support | Requires building OpenCV with CUDA; the code automatically falls back and this is not an error. |
| Constant "Face Direction Changed" | Reference captured while not looking at the screen, or thresholds too tight for your camera | Restart the program while looking at the screen centre; adjust `EXAM_DIRECTION_DEGREES` / `EXAM_PITCH_DEGREES` if needed. |
| Constant "Mouth Open" or never triggers | Seating distance/resolution differs from the 30 px assumption | Calibrate `EXAM_MOUTH_LIP_DISTANCE_PX` at your distance (§7). |
| "No Motion Detected" while present | Sitting very still, or motion too subtle for the score threshold | Normal heuristic behaviour; adjust `EXAM_MOTION_SCORE` / `EXAM_MOTION_BUFFER_FRAMES` if demonstrating. |
| "Texture Indicates Statue" for a real person | Blurred/low-light image or plain background lowering Laplacian variance | Improve lighting/focus; adjust `EXAM_TEXTURE_LAPLACIAN_VARIANCE` only with comparison tests (§8.2). |
| Phone/second person not detected | YOLO confidence, distance, occlusion, 416×416 input limits | Bring the object closer/clearer; consider lowering `EXAM_YOLO_CONFIDENCE`, accepting more false alarms. |
| `ValueError` at startup mentioning a float/int conversion | Invalid `EXAM_*` environment variable value | Use plain numbers, e.g. `EXAM_YOLO_CONFIDENCE=0.6`; `EXAM_MOTION_BUFFER_FRAMES` must be an integer. |
| `RuntimeError: Head-pose solvePnP failed` | Degenerate landmark geometry for a frame | Program exits after releasing the camera. Improve lighting/framing and restart; report with conditions if it recurs. |

## 10. Uninstall / cleanup

Everything lives in the checkout and the virtual environment:

```bash
deactivate            # if the environment is active
rm -rf .venv          # remove installed packages
```

Delete the checkout to remove the code. Separately and deliberately
delete the private data (`images/`, `models/Student_Names.txt`) and
downloaded model files when they are no longer needed, in line with the
consent/retention basis under which the reference data was collected.
The programs themselves write no recordings, logs, or encodings to disk,
so there is no application data elsewhere to clean up (Python may leave
`__pycache__` folders inside the checkout; they are covered by
`.gitignore` and safe to delete).

## 11. Further reading

- [README.md](README.md) — project overview, role/authorship, security
  and privacy summary.
- [CODE_DOCUMENTATION.md](CODE_DOCUMENTATION.md) — file-by-file code
  reference and configuration table.
- [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) — components, data
  flow, state, and failure modes.
- [ALGORITHMS_EXPLANATION.md](ALGORITHMS_EXPLANATION.md) — how each
  warning signal is computed and its limitations.
- [CONTRIBUTING.md](CONTRIBUTING.md) — ground rules (never edit
  `src/original/`, never commit biometric data or weights, no silent
  algorithm/threshold changes) and the manual camera checklist.
