# Code Documentation

## 1. Purpose and scope

This document describes the Python code in this repository exactly as it
exists: two standalone, local, real-time computer-vision prototypes for
remote-examination monitoring, a shared helper module, the preserved
original programs, and the unit tests.

It is a code reference, not a claim of production readiness. The audited
code contains **no** server, database, network call, recording, file
output of frames, audit log, authentication, or encryption. Frames are
read from the default webcam, analysed in memory, annotated with warning
text, and shown in a desktop window. Nothing is persisted by the improved
entry points.

Related documents:

- [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) — components, data
  flow, state, and failure modes.
- [ALGORITHMS_EXPLANATION.md](ALGORITHMS_EXPLANATION.md) — the mathematics
  and heuristics behind each warning.
- [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md) — setup, external model
  files, running, and troubleshooting.
- [README.md](README.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
  — project overview and the earlier architecture summary.

## 2. Source inventory (verified)

Line counts below were measured from the files in this working tree.

| File | Lines | Role |
|---|---:|---|
| `src/original/a.py` | 195 | Exact recovered original program A. Never edited. |
| `src/original/b.py` | 223 | Exact recovered original program B. Never edited. |
| `src/a.py` | 82 | Runnable program A: identity, landmarks, motion, texture. |
| `src/b.py` | 95 | Runnable program B: YOLOv4 objects plus landmarks. |
| `src/common.py` | 119 | Shared, dependency-light helpers and thresholds. |
| `tests/test_common.py` | 33 | Six `unittest` tests for `src/common.py`. |
| `models/yolov4.cfg` | 1,176 | YOLOv4 Darknet network configuration (present). |
| `models/Objects.txt` | 81 | Class-label list read by program B (present). |
| `requirements.txt` | 12 | Unpinned runtime dependencies (see §9). |

External/private files that are **intentionally absent** from the
repository and must be supplied locally before a live run:

| Missing local file | Needed by | Why it is excluded |
|---|---|---|
| `models/shape_predictor_68_face_landmarks.dat` | A and B | Large third-party Dlib model binary. |
| `models/yolov4.weights` | B | Large third-party YOLOv4 weights binary. |
| `models/Student_Names.txt` | A | Private student names. |
| `images/` reference face images | A | Private biometric data. |

`.gitignore` covers `*.weights`, `*.dat`, `images/`,
`models/Student_Names.txt`, recordings, `.env` files, and credential-like
filenames. No credentials, API keys, or secrets are required by, or
present in, the code.

## 3. Program A — `src/a.py` (identity and behaviour)

### 3.1 Imports and entry point

Only `pathlib.Path` and helpers from `common` are imported at module
level. The heavy native libraries (`cv2`, `dlib`, `face_recognition`,
`numpy`) are imported inside `main()`, so importing the module (for
example during syntax checks) does not require them to be installed.

Running the file executes:

```python
if __name__ == "__main__":
    raise SystemExit(main())
```

`main()` returns `0` after a normal exit (pressing `q`, or the camera
stopping returning frames).

### 3.2 Functions

#### `mouth_open(landmarks, threshold=30.0) -> bool`

Builds the 20 mouth points `landmarks.part(n)` for `n` in `48..67` as
`(x, y)` tuples and delegates to `common.mouth_is_open`. The default
threshold of 30 pixels is the original fixed value; `main()` passes the
configured threshold instead.

#### `get_face_direction(cv2, np, landmarks, frame) -> (yaw, pitch, roll)`

Estimates head pose with OpenCV `solvePnP`:

- Six fixed 3D model points (nose tip, chin, left/right eye corners,
  left/right mouth corners) — the same coordinates as the original.
- Six corresponding 2D image points from landmarks `30, 8, 36, 45, 48,
  54`.
- An approximate camera matrix: focal length = frame width in pixels,
  principal point = frame centre, zero lens distortion
  (`np.zeros((4, 1))`). This is **not** a calibrated camera.
- `cv2.solvePnP` returns a rotation and translation vector. If it reports
  failure, the improved code raises `RuntimeError("Head-pose solvePnP
  failed")` (the original did not check `success`).
- The rotation is converted with `cv2.Rodrigues`, combined with the
  translation into a projection matrix, and
  `cv2.decomposeProjectionMatrix(...)[6]` yields the Euler angles, which
  the code labels `(yaw, pitch, roll)` and returns as plain floats.

`cv2` and `np` are passed in as parameters rather than imported at module
level; this keeps the module importable without the native libraries.

#### `analyze_texture(cv2, frame) -> float`

Converts the frame to grayscale and returns the variance of its Laplacian
(`cv2.Laplacian(gray, cv2.CV_64F).var()`). Low variance means a smooth,
low-detail image. `main()` warns when the value is below the configured
threshold (default 10).

#### `load_known_faces(face_recognition, names_path, images_folder)`

1. Reads student names from `names_path` (UTF-8), stripping whitespace and
   dropping blank lines.
2. Lists reference images with `common.sorted_reference_images`
   (`.jpg`/`.jpeg`/`.png`, case-insensitive suffix, sorted by
   case-folded filename).
3. For each image, loads it with `face_recognition.load_image_file` and
   computes `face_recognition.face_encodings`. Only the **first** encoding
   per image is kept; an image with no detected face yields `None`.
4. Returns `common.pair_names_with_encodings(names, paths, encodings)`,
   which pairs each name with its own image's encoding **before** dropping
   unusable entries, so a faceless image cannot shift later name/encoding
   pairs (a real defect in the original; see §7).

Consequence for operators: the order of names in `Student_Names.txt` must
match the sorted order of the reference-image filenames. Extra names or
extra images beyond the shorter list are ignored by the `zip` in the
pairing helper.

#### `main()`

Startup sequence:

1. `Thresholds.from_env()` reads any `EXAM_*` overrides (§6).
2. Resolves `models/shape_predictor_68_face_landmarks.dat`,
   `models/Student_Names.txt`, and `images/` relative to the repository
   root via `common.project_path`, independent of the shell's working
   directory.
3. `common.require_files` raises `FileNotFoundError` naming every missing
   required file before anything else happens. (The `images/` folder
   itself is checked inside `sorted_reference_images`.)
4. Loads known faces; raises `RuntimeError` if no usable reference
   encoding was found.
5. Creates the Dlib frontal-face detector and the 68-point shape
   predictor.
6. Opens camera index 0 with `cv2.VideoCapture(0)`; raises
   `RuntimeError` if it cannot be opened.

Per-frame loop (single-threaded, sequential):

1. `cap.read()`; if no frame is returned, the loop ends.
2. Convert to grayscale; run the Dlib frontal-face detector.
3. If no face is found, overlay `Warning: No Face Detected!` at (50, 50).
   Note: in program A the identity/motion/texture checks live **inside**
   the per-face loop, so they do not run at all on faceless frames.
4. For each detected face:
   - Predict 68 landmarks and draw each as a green dot (radius 2).
   - Mouth check → `Warning: Mouth Open!` at (50, 100).
   - Head pose: the first successfully measured direction becomes the
     permanent `initial` reference; later frames warn
     `Warning: Face Direction Changed!` at (50, 150) when
     `common.direction_changed` is true. The reference is never updated
     or recalibrated during the session.
   - Identity: the whole frame is channel-reversed (BGR→RGB,
     `frame[:, :, ::-1]`) and `face_recognition.face_encodings` is run on
     it. For every encoding found, `compare_faces` and `face_distance`
     are computed against all known encodings; the nearest known face
     (`np.argmin` of the distances) is shown as
     `Verified Student: <name>` if `compare_faces` accepts that nearest
     match, otherwise `Unknown Student`, at (50, 200). Because this block
     is inside the per-face loop, identity encoding of the full frame is
     repeated once per Dlib-detected face — preserved original behaviour,
     and a known inefficiency.
   - Motion (only if a previous grayscale frame exists): absolute frame
     difference, binary threshold at 25, score
     `sum(thresholded) / (height * width)`, appended as a boolean
     (`score > motion_score`, default 0.9) to a buffer trimmed to the
     last `motion_buffer_frames` entries (default 90). If **no** entry in
     the buffer is true, overlay `Warning: No Motion Detected!` at
     (50, 250). The buffer is not required to be full first, so a still
     scene can warn from the second frame onward.
   - Texture: `analyze_texture` below the threshold (default 10) →
     `Warning: Texture Indicates Statue!` at (50, 300).
   - `prev = gray` is assigned inside the face loop, so with multiple
     faces the motion comparison for the second face in the same frame
     compares against the current frame.
5. Show the annotated frame in a window titled `Frame`;
   `cv2.waitKey(1) & 0xFF == ord("q")` exits.
6. A `finally` block always runs `cap.release()` and
   `cv2.destroyAllWindows()`, including when an exception escapes the
   loop.

All warning text uses `cv2.FONT_HERSHEY_SIMPLEX`, scale 1, thickness 2,
red `(0, 0, 255)` in BGR, except the identity label, which is green
`(0, 255, 0)` whether verified or unknown.

## 4. Program B — `src/b.py` (objects and landmarks)

### 4.1 Structure

Like program A, only `common` helpers are imported at module level;
`cv2`, `dlib`, and `numpy` are imported inside `main()`. Program B does
not use `face_recognition` or SciPy.

### 4.2 Functions

#### `mouth_open(landmarks, threshold=30.0)` and `get_face_direction(...)`

Identical logic to program A (same landmark indices, same 3D model
points, same approximate camera matrix, same `solvePnP` failure check).
In the original program B, `get_face_direction` took no `frame` argument
and read the module-global `frame`; the improved version takes `frame`
explicitly, as original program A already did.

#### `configure_dnn_backend(cv2, net) -> "cuda" | "cpu"`

1. Tries `cv2.cuda.getCudaEnabledDeviceCount() > 0`; any exception (for
   example, an OpenCV build without CUDA support) is treated as "no
   CUDA".
2. `common.choose_dnn_backend` maps that to `"cuda"` or `"cpu"`.
3. For CUDA, sets `DNN_BACKEND_CUDA` / `DNN_TARGET_CUDA`; if that raises,
   it falls through to the CPU settings instead of crashing.
4. Otherwise sets `DNN_BACKEND_OPENCV` / `DNN_TARGET_CPU`.
5. Returns the backend actually configured; `main()` prints it as
   `YOLOv4 backend: <backend>`.

The original unconditionally selected CUDA, so it could not run on a
CPU-only OpenCV build. The standard `opencv-python` wheel normally takes
the CPU path here, which may be substantially slower.

#### `main()`

Startup:

1. Reads thresholds from the environment.
2. Resolves and requires four files: the shape predictor,
   `models/yolov4.weights`, `models/yolov4.cfg`, and
   `models/Objects.txt` (missing files are named in a
   `FileNotFoundError`).
3. Creates the Dlib detector/predictor and loads the YOLOv4 network with
   `cv2.dnn.readNet(weights, cfg)`, then configures the backend.
4. Reads class labels from `Objects.txt` (stripped, blank lines dropped).
5. Computes the unconnected output layers:
   `[layers[i - 1] for i in net.getUnconnectedOutLayers()]`.
6. Opens camera index 0, raising `RuntimeError` if unavailable.

Per-frame loop:

1. Read frame; convert to grayscale; detect Dlib faces.
2. Build the YOLO input blob:
   `cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True,
   crop=False)` — scale factor 0.00392 (≈ 1/255), resized to 416×416
   (note: `yolov4.cfg` declares `width=608, height=608` for training;
   inference here uses 416×416, as in the original), zero mean
   subtraction, red/blue channels swapped, no centre crop.
3. `net.setInput(blob)` and `net.forward(output_layers)`.
4. For every detection row in every output layer: `scores =
   detection[5:]`, `class_id = argmax(scores)`, `confidence =
   scores[class_id]`. The objectness value at `detection[4]` is **not**
   used — confidence is the class score alone, exactly as in the
   original. Detections with `confidence > yolo_confidence` (default
   0.5) are converted from normalised centre/size to a pixel box
   `[x, y, w, h]` and stored with their confidence and class id.
5. Non-maxima suppression: `cv2.dnn.NMSBoxes(boxes, confidences,
   score_threshold=0.5, nms_threshold=0.4)` (defaults, configurable). If
   there are no candidate boxes, NMS is skipped and the selection is
   empty.
6. `common.object_warnings` counts surviving `person` and `cell phone`
   labels: more than one person, or at least one phone, raises the
   corresponding warning flag. **All** surviving classes are still drawn
   as green boxes with `"<label>: <confidence>"` text; only person/phone
   counts produce warnings.
7. Face checks: no face → `Warning: No Face Detected!`; otherwise per
   face, draw 68 landmarks, mouth check, and head-pose check against the
   first measured direction — same messages and positions as program A.
8. Object warnings are drawn last: `Warning: More than one person
   detected!` at (50, 50) and `Warning: Phone detected!` at (50, 100).
   These positions overlap the no-face and mouth warnings, so simultaneous
   warnings can overdraw each other — preserved original layout.
9. Show the frame in a window titled `Camera`; `q` exits; the `finally`
   block releases the camera and destroys windows.

## 5. Shared helpers — `src/common.py`

This module imports only the Python standard library (`math`, `os`,
`dataclasses`, `pathlib`, `typing`), which is why the tests can run
without OpenCV, Dlib, or a camera.

| Name | Behaviour |
|---|---|
| `PROJECT_ROOT` | `Path(__file__).resolve().parents[1]` — the repository root, derived from this file's location. |
| `IMAGE_SUFFIXES` | `{".jpg", ".jpeg", ".png"}`. |
| `Thresholds` | Frozen dataclass holding the nine original default thresholds (see §6). |
| `Thresholds.from_env(environ=None)` | Builds thresholds, overriding fields from `EXAM_<FIELD_NAME>` environment variables. `motion_buffer_frames` is parsed as `int`, all others as `float`. Invalid values raise `ValueError` from the conversion. |
| `project_path(*parts)` | Joins parts onto `PROJECT_ROOT`; working-directory independent. |
| `require_files(paths)` | Raises `FileNotFoundError` listing every path that is not an existing file, with a pointer to the README's external-models section. |
| `sorted_reference_images(folder)` | Raises `FileNotFoundError` if the folder does not exist; otherwise returns image files sorted by case-folded filename. |
| `pair_names_with_encodings(names, image_paths, encodings)` | Zips names/images/encodings in order, dropping entries whose encoding is `None` together with their name; returns `(paired_names, paired_encodings)`. |
| `mouth_lip_distance(points)` | Requires exactly 20 points (landmarks 48–67) or raises `ValueError`; returns the mean of the Euclidean distances between points 3↔9 and 2↔10 of that list (landmarks 51↔57 and 50↔58). |
| `mouth_is_open(points, threshold=30.0)` | `mouth_lip_distance(points) > threshold` (strictly greater). |
| `direction_changed(initial, current, thresholds)` | True if yaw or roll moved by more than `direction_degrees` (default 15°) or pitch by more than `pitch_degrees` (default 11°), all strict comparisons. |
| `object_warnings(class_names)` | Returns `(person_count, phone_count, person_count > 1, phone_count >= 1)` counting the exact strings `"person"` and `"cell phone"`. |
| `choose_dnn_backend(cuda_available)` | Returns `"cuda"` if true, else `"cpu"`. |

## 6. Configuration reference

Defaults are the original fixed values. Each can be overridden with an
environment variable named `EXAM_` + the upper-cased field name, for
example `EXAM_MOUTH_LIP_DISTANCE_PX=25 python src/b.py`.

| Field | Environment variable | Default | Used by |
|---|---|---:|---|
| `mouth_lip_distance_px` | `EXAM_MOUTH_LIP_DISTANCE_PX` | 30.0 px | A, B |
| `direction_degrees` | `EXAM_DIRECTION_DEGREES` | 15.0° | A, B |
| `pitch_degrees` | `EXAM_PITCH_DEGREES` | 11.0° | A, B |
| `motion_score` | `EXAM_MOTION_SCORE` | 0.9 | A |
| `motion_buffer_frames` | `EXAM_MOTION_BUFFER_FRAMES` | 90 frames | A |
| `texture_laplacian_variance` | `EXAM_TEXTURE_LAPLACIAN_VARIANCE` | 10.0 | A |
| `yolo_confidence` | `EXAM_YOLO_CONFIDENCE` | 0.5 | B |
| `yolo_nms_score` | `EXAM_YOLO_NMS_SCORE` | 0.5 | B |
| `yolo_nms_iou` | `EXAM_YOLO_NMS_IOU` | 0.4 | B |

There is no configuration file, command-line argument parsing, or camera
selection: the camera is always index 0, and thresholds are the only
runtime configuration. Pixel- and texture-based thresholds depend on
camera distance, resolution, and lighting and must be calibrated per
setup; the defaults were not re-tuned or benchmarked in this repository
version.

## 7. Preserved originals vs. improved entry points

`src/original/a.py` (195 lines) and `src/original/b.py` (223 lines) are
the exact recovered graduation-project programs. They run everything at
module level (no `main()`, no `if __name__` guard), use paths relative to
the working directory (`models/...`, `images`), and import SciPy for
`scipy.spatial.distance.euclidean`.

The improved entry points preserve the algorithms and default thresholds
and change only reliability concerns:

| Aspect | Original | Improved (`src/a.py`, `src/b.py`, `src/common.py`) |
|---|---|---|
| Paths | Relative to working directory; must run from repo root | Resolved from repository root; run from anywhere |
| Missing files | Obscure downstream failure | `FileNotFoundError` naming each missing file, before camera opens |
| Reference image order | `os.listdir` order (arbitrary) | Sorted by filename |
| Name/encoding pairing | Encodings appended only when a face was found, so one faceless image shifted every later name | Name dropped together with its faceless image; no drift |
| Identity label | Always printed `Verified Student: <name>`, even when the name was `Unknown Student` | `Verified Student: <name>` only on an accepted match, else `Unknown Student` |
| Head pose (B) | Read the global `frame` | Explicit `frame` parameter |
| `solvePnP` failure | `success` ignored | Raises `RuntimeError` |
| YOLO backend | CUDA forced | CUDA if available, CPU fallback, backend printed |
| Thresholds | Hard-coded literals | Same defaults, overridable via `EXAM_*` variables |
| Camera cleanup | `release()` only on normal loop exit | `finally` block: always released |
| Camera open failure | Not checked | `RuntimeError` with a clear message |
| Mouth distance | SciPy `dist.euclidean` | `math.hypot` in `common.py` (same formula) |
| Structure | Top-level script | Functions + `main()`; native imports deferred |

Behaviours deliberately **preserved**, including their quirks: identity,
motion, and texture checks inside program A's per-face loop; the initial
head direction taken from the first detected face and never recalibrated;
the motion buffer warning before the buffer is full; YOLO confidence
ignoring the objectness term; warning text positions that can overlap;
and every default threshold value.

## 8. Model and data files

### `models/yolov4.cfg` (present, 1,176 lines)

Standard YOLOv4 Darknet configuration: a `[net]` section
(`batch=64`, `subdivisions=8`, `width=608`, `height=608`, `channels=3`,
plus training hyperparameters) followed by convolutional, route,
shortcut, upsample, and three `[yolo]` detection layers, each declaring
`classes=80`. Program B feeds 416×416 blobs at inference time regardless
of the 608×608 training size in the file. The matching
`yolov4.weights` binary is external (see §2).

### `models/Objects.txt` (present, 81 lines)

One class label per line, indexed by the YOLO class id. Lines 1–80 are
the COCO class names in the usual order (`person` first, `cell phone` at
line 68, i.e. zero-based class id 67). Line 81 contains an extra label,
`hand`, which a standard 80-class YOLOv4 model can never output (class
ids 0–79), so it is inert with the expected weights. The code only treats
`person` and `cell phone` specially; every other label is drawn but
never warned on.

### External files (absent by design)

- `models/shape_predictor_68_face_landmarks.dat` — Dlib's pre-trained
  68-point landmark predictor; required by both programs.
- `models/yolov4.weights` — YOLOv4 weights matching the included `.cfg`;
  required by program B.
- `models/Student_Names.txt` — one student name per line, ordered to
  match sorted reference-image filenames; required by program A.
- `images/` — reference face photographs (`.jpg`/`.jpeg`/`.png`), one
  recognisable face each; required by program A.

## 9. Dependencies

`requirements.txt` lists, **unpinned** (the original versions were not
recorded, and no exact pin is claimed as tested):

- `opencv-python` — capture, image processing, DNN inference, `solvePnP`,
  Laplacian, drawing, display windows.
- `dlib` — frontal-face detector and 68-point shape predictor. Requires
  native compilation (CMake, a C++ compiler, Python headers).
- `face-recognition` — face encodings, comparison, and distances
  (program A only). Also depends on native code via Dlib.
- `numpy` — arrays for model/image points, `argmin`, sums.
- `scipy` — only needed to run the preserved originals unchanged.

Python 3.10 or 3.11 is the recommended starting point because of the
native builds; the dependency-light unit tests also run on Python 3.12
(verified locally on 3.12.3). See
[INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md).

## 10. Tests — `tests/test_common.py`

Six `unittest` tests, all passing, covering only `src/common.py` (no
camera, models, or native libraries needed). The test module inserts
`src/` into `sys.path` and imports `common` directly.

| Test | What it proves |
|---|---|
| `test_paths_are_root_relative` | `project_path` resolves under the repository root. |
| `test_missing_model_error` | `require_files` raises `FileNotFoundError` for a missing file. |
| `test_sorted_images_and_pairing_no_drift` | Images are filtered/sorted (`a.png` before `b.jpg`, `.txt` ignored); a `None` encoding drops its own name (`A`) and keeps `B` correctly paired. |
| `test_mouth_threshold` | A synthetic 40 px lip distance is measured as 40 and counts as open; all-zero points do not. |
| `test_direction_and_objects` | 16° yaw change warns; exactly 15°/11°/15° does not (strict `>`); two persons + one phone yields `(2, 1, True, True)`. |
| `test_cuda_choice_and_env_thresholds` | Backend choice maps True→`cuda`, False→`cpu`; `EXAM_*` overrides parse to float/int correctly. |

Run them with:

```bash
python -m unittest discover -s tests -v
python -m py_compile src/a.py src/b.py src/common.py src/original/a.py src/original/b.py
```

What the tests do **not** prove: camera capture, Dlib/`face_recognition`/
YOLO model loading, detection accuracy, CUDA execution, or end-to-end
behaviour. A full camera/model run was not verified in the environment
where this documentation was produced, because the external models,
private reference images, camera, and native libraries were not all
available there. Syntax compilation of all five source files and the six
unit tests were verified.

## 11. Error handling summary

| Condition | Behaviour |
|---|---|
| Required model/name file missing | `FileNotFoundError` naming all missing files (improved entry points, before camera opens). |
| `images/` folder missing (A) | `FileNotFoundError` from `sorted_reference_images`. |
| No usable reference encodings (A) | `RuntimeError`. |
| Camera index 0 cannot be opened | `RuntimeError`. |
| `solvePnP` failure | `RuntimeError` (propagates; camera still released via `finally`). |
| Invalid `EXAM_*` value | `ValueError` from `float()`/`int()` parsing at startup. |
| Camera stops returning frames | Loop ends, cleanup runs, exit code 0. |
| CUDA unavailable or backend setup fails (B) | Silent fallback to CPU backend; chosen backend printed. |

There is no logging framework, retry logic, or graceful degradation
beyond the CUDA→CPU fallback: unexpected exceptions terminate the program
(after camera cleanup in the improved entry points).

## 12. Privacy and safety notes for maintainers

- Reference images, student names, and face encodings are biometric /
  personal data. Keep them local, collect them only with informed consent
  and a lawful basis, and never commit them.
- Warnings are heuristics for a human reviewer, never proof of
  misconduct, and must not be the sole basis for a disciplinary decision.
- Do not edit `src/original/`; fixes belong in the improved entry points
  or `common.py`, with tests.
- Do not change algorithms or default thresholds silently; see
  [CONTRIBUTING.md](CONTRIBUTING.md).
