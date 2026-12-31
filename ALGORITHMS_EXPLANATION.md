# Algorithms Explanation

## 1. Overview

Both programs turn webcam frames into a small set of heuristic warning
signals. This document explains each algorithm as implemented in
`src/a.py`, `src/b.py`, and `src/common.py` (the preserved originals in
`src/original/` implement the same algorithms with the same default
thresholds). For every signal it states the inputs, the exact
computation, the decision rule, and the known limitations.

A framing note that applies to everything below: these are **heuristics
for a human reviewer**, not proof of misconduct. No accuracy benchmark
(precision, recall, false-positive/negative rates) exists in the
recovered project material, so no accuracy figure is claimed anywhere in
this repository. Lighting, occlusion, camera distance and resolution,
and background all affect the fixed thresholds.

| # | Signal | Program | Method in one line | Default decision rule |
|---|---|---|---|---|
| 1 | Face presence | A, B | Dlib frontal-face detector on grayscale frame | 0 faces → warning |
| 2 | Facial landmarks | A, B | Dlib 68-point shape predictor | (input to signals 3–4) |
| 3 | Mouth open | A, B | Mean of two vertical lip-landmark distances | > 30 px → warning |
| 4 | Head direction | A, B | 6-point `solvePnP` pose vs first-frame reference | yaw/roll Δ > 15° or pitch Δ > 11° → warning |
| 5 | Identity | A | `face_recognition` encodings, nearest neighbour + library match test | nearest match accepted → "Verified", else "Unknown" |
| 6 | Motion / stillness | A | Thresholded frame difference, 90-frame any-motion buffer | no motion in buffer → warning |
| 7 | Texture ("statue") | A | Variance of Laplacian of grayscale frame | < 10 → warning |
| 8 | Person / phone presence | B | YOLOv4 (OpenCV DNN) + non-maxima suppression + counting | > 1 person or ≥ 1 phone → warning |

All thresholds are the original project's fixed values, overridable at
startup via `EXAM_*` environment variables (see
[CODE_DOCUMENTATION.md](CODE_DOCUMENTATION.md) §6). They were not
re-tuned in this repository version.

## 2. Face detection (Dlib frontal-face detector)

**Where:** both programs, every frame.
**Code:** `detector = dlib.get_frontal_face_detector()`, then
`faces = detector(gray)` where `gray` is the BGR frame converted with
`cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)`.

The detector is Dlib's built-in frontal-face detector (a
histogram-of-oriented-gradients feature detector with a linear
classifier, in Dlib's standard implementation). The code passes no
upsampling argument, so Dlib's default single pass at native resolution
is used. It returns a list of face rectangles.

**Decision:** if the list is empty, the program overlays
`Warning: No Face Detected!`. Otherwise each rectangle is processed
independently by the landmark-based signals.

**Limitations:**

- Frontal faces only: profile views, strong head turns, occlusion
  (hands, masks, hair), poor lighting, and small/distant faces can all
  produce "no face" even though a person is present — and turning away
  is precisely one of the behaviours being monitored, so signal 4 and
  this signal interact.
- No confidence score is exposed or used; every returned rectangle is
  treated as a face.
- In program A, a faceless frame also skips the identity, motion, and
  texture checks entirely, because they live inside the per-face loop.

## 3. Facial landmarks (Dlib 68-point shape predictor)

**Where:** both programs, per detected face.
**Code:** `predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")`,
then `landmarks = predictor(gray, face)`; individual points are read as
`landmarks.part(n).x / .y` for `n` in `0..67`.

The external `.dat` model is Dlib's pre-trained 68-point landmark
predictor (an ensemble-of-regression-trees model in Dlib's standard
distribution). The code draws all 68 points as green dots and uses
subsets of them for the mouth and head-pose signals:

- Mouth: points 48–67 (the 20 outer/inner lip points).
- Head pose: points 30 (nose tip), 8 (chin), 36 (left eye corner),
  45 (right eye corner), 48 (left mouth corner), 54 (right mouth
  corner).

**Limitations:** landmark accuracy degrades with pose, occlusion, and
image quality, and every downstream geometric signal inherits that
error. The model file is external to the repository (large third-party
binary); without it neither program starts.

## 4. Mouth-open detection

**Where:** both programs, per face. Implemented in
`common.mouth_lip_distance` / `common.mouth_is_open`, called via each
program's `mouth_open` wrapper.

### Computation

Take the 20 mouth landmarks (indices 48–67) as a list `p[0..19]`, where
`p[i]` is landmark `48 + i`. Compute two vertical lip distances and
average them:

```text
top    = Euclidean distance between p[3]  and p[9]    (landmarks 51 and 57)
bottom = Euclidean distance between p[2]  and p[10]   (landmarks 50 and 58)
lip_distance = (top + bottom) / 2                     (pixels)
mouth_open   = lip_distance > threshold               (default 30 px, strict)
```

The original computed the same formula with SciPy's
`scipy.spatial.distance.euclidean`; the improved code uses
`math.hypot`, which is the identical Euclidean distance. Averaging two
measurements is the original's stability measure, noted in its comments.

Note what this is **not**: it is not the normalised mouth-aspect-ratio
(MAR) used in some literature. There is no division by mouth width, so
the measurement is in raw pixels and scales with how large the face
appears in the frame.

### Worked example (from the unit test)

Synthetic points with both measured distances equal to 40 px give
`mouth_lip_distance = 40`, which is > 30, so the mouth counts as open.
All-zero points give distance 0, not open. Exactly 30 px would **not**
warn, because the comparison is strict.

### Limitations

- **Distance/resolution dependence:** the same physical mouth opening
  measures more pixels when the candidate sits closer to the camera or
  uses a higher-resolution camera. The 30 px default implicitly assumes
  a particular framing; `EXAM_MOUTH_LIP_DISTANCE_PX` exists for
  calibration.
- A wide smile, yawning, or landmark jitter can cross the threshold;
  speaking quietly may not. The signal indicates "mouth opened beyond a
  pixel threshold", nothing more specific.
- Only two point pairs are used; if those landmarks are misplaced
  (occlusion, facial hair, lighting), the measurement is wrong with no
  sanity check.

## 5. Head-pose estimation and direction change

**Where:** both programs, per face. Implemented in each program's
`get_face_direction`, with the decision in `common.direction_changed`.

### Computation

This is a perspective-n-point (PnP) pose estimate from six
correspondences between a fixed generic 3D face model and the observed
2D landmarks:

| Landmark | Meaning | 3D model point (x, y, z) |
|---|---|---|
| 30 | Nose tip | (0.0, 0.0, 0.0) |
| 8 | Chin | (0.0, −330.0, −65.0) |
| 36 | Left eye left corner | (−225.0, 170.0, −135.0) |
| 45 | Right eye right corner | (225.0, 170.0, −135.0) |
| 48 | Left mouth corner | (−150.0, −150.0, −125.0) |
| 54 | Right mouth corner | (150.0, −150.0, −125.0) |

The camera model is approximate and uncalibrated:

```text
focal length     = frame width in pixels
principal point  = (frame width // 2, frame height // 2)
camera matrix K  = [[f, 0, cx], [0, f, cy], [0, 0, 1]]
distortion       = zero (np.zeros((4, 1)))
```

Then:

1. `cv2.solvePnP(model_points, image_points, K, distortion)` solves for
   the rotation vector and translation vector that project the 3D model
   onto the observed 2D points. (The improved code checks the returned
   `success` flag and raises on failure; the original ignored it.)
2. `cv2.Rodrigues` converts the rotation vector to a rotation matrix.
3. The rotation matrix and translation vector are stacked into a
   projection matrix, and `cv2.decomposeProjectionMatrix(...)[6]`
   extracts Euler angles, which the code labels `(yaw, pitch, roll)`.

### Decision

The **first** successfully measured direction in the session becomes the
permanent reference (`initial`). Every later measurement is compared
against it:

```text
warn if |yaw − initial_yaw|     > 15°    (direction_degrees)
     or |pitch − initial_pitch| > 11°    (pitch_degrees)
     or |roll − initial_roll|   > 15°    (direction_degrees)
```

All comparisons are strict: a change of exactly 15°/11°/15° does not
warn (this boundary is covered by a unit test). The pitch threshold is
tighter (11°) than yaw/roll (15°), as in the original.

### Limitations

- **Uncalibrated camera:** focal length guessed as frame width, no
  distortion model, and a generic 3D face that matches no individual.
  The angles are indicative, not metrological; the same head turn can
  yield different angles on different cameras.
- **Single-sample reference:** the initial direction is whatever the
  first detected face was doing — including mid-turn or a landmark
  glitch — and is never recalibrated. A bad first frame biases the whole
  session; restarting the program is the only reset.
- **Multiple faces:** the reference comes from the first face processed,
  but every face is compared against it, so a second person's neutral
  pose can warn continuously.
- Euler-angle extraction has the usual singularities (for example near
  ±90° pitch); the code applies no unwrapping or filtering, so angles
  can jump between frames. There is no temporal smoothing: a single
  noisy frame warns immediately, and the warning disappears the next
  frame if the measurement returns within bounds.

## 6. Identity verification (program A)

**Where:** program A only, inside the per-face loop.

### Enrolment (startup)

1. Names are read from `models/Student_Names.txt` (one per line).
2. Reference images in `images/` are listed in sorted filename order
   (`.jpg`/`.jpeg`/`.png`). **Name order must match sorted image
   order** — this pairing convention is part of the algorithm's contract
   with the operator.
3. Each image is encoded with `face_recognition.face_encodings`, which
   returns a numeric embedding (encoding) per detected face; only the
   first encoding per image is kept.
4. An image with no detected face is dropped **together with its name**
   (`common.pair_names_with_encodings`), so later pairs cannot drift.
   The original appended encodings only when found while keeping all
   names, so one faceless reference image shifted every subsequent
   identity — a correctness bug fixed in the improved entry point
   without changing the recognition algorithm itself.
5. If no usable encoding remains, the program refuses to start.

### Per-frame matching

1. The live BGR frame is channel-reversed to RGB (`frame[:, :, ::-1]`),
   as `face_recognition` expects RGB input.
2. `face_recognition.face_encodings(rgb_frame)` detects and encodes
   every face in the frame. Note this is a second, independent face
   detection, separate from the Dlib detector used for landmarks.
3. For each live encoding:
   - `compare_faces(known_encodings, live)` returns a boolean per known
     identity, using the library's default tolerance (the code passes no
     tolerance argument, so the decision threshold is whatever the
     installed `face_recognition` version defaults to).
   - `face_distance(known_encodings, live)` returns the distance to each
     known encoding; `np.argmin` picks the nearest known identity.
   - The overlay shows `Verified Student: <nearest name>` only if
     `compare_faces` accepts that nearest identity; otherwise
     `Unknown Student`. (The original always prefixed
     `Verified Student:`, even for unknowns.)

### Limitations

- **Nearest-neighbour with a library-default threshold:** there is no
  project-specific tolerance tuning, no margin requirement between the
  best and second-best match, and no liveness check attached to the
  identity decision. A photograph of the enrolled student presented to
  the camera is a face-encoding match like any other; the motion/texture
  heuristics (§7–§8) are the only, weak, countermeasures.
- **One reference image per identity** (first encoding only), so pose,
  lighting, glasses, or appearance changes since enrolment directly
  affect matching.
- **Repeated work:** because the block sits inside the per-face loop,
  the full frame is re-encoded once per Dlib-detected face, and the
  label is redrawn each time at the same position.
- **Biometric data:** reference images and encodings are sensitive
  personal data. They are held in memory and on local disk only, never
  committed or transmitted by this code, and require informed consent
  and a lawful basis before any real use.

## 7. Motion detection and stillness warning (program A)

**Where:** program A only, inside the per-face loop, from the second
frame onward.

### Computation

```text
delta  = cv2.absdiff(previous_gray, current_gray)     # per-pixel |difference|
thresh = binary threshold of delta at 25 → 255 where delta > 25, else 0
score  = sum(thresh) / (frame_height * frame_width)
moved  = score > 0.9                                   (motion_score)
```

Because each changed pixel contributes 255 to the sum, the score equals
`255 × (fraction of pixels that changed by more than 25 gray levels)`.
The default threshold of 0.9 therefore corresponds to roughly
`0.9 / 255 ≈ 0.35%` of pixels changing — a deliberately sensitive
setting (the original comment says the threshold was lowered for
sensitivity).

Each frame's `moved` boolean is appended to a buffer trimmed to the most
recent 90 entries (`motion_buffer_frames`). The warning rule is:

```text
if no entry in the buffer is True:
    overlay "Warning: No Motion Detected!"
```

In other words, the system warns about **stillness** — a candidate (or a
photograph/statue in front of the camera) that has not produced any
detectable motion recently — rather than warning about motion itself.

### Limitations

- **Buffer not required to be full:** from the second frame onward, a
  perfectly still scene warns immediately; the 90-frame window only
  determines how long after the last detected motion the warning
  returns. At typical webcam frame rates 90 frames is a few seconds,
  but the code counts frames, not time, so the real duration depends on
  the achieved frame rate.
- **Whole-frame, not face-region:** motion anywhere in the frame
  (background movement, lighting flicker, camera shake, another person)
  counts as motion; conversely a candidate moving subtly in a small
  region may not reach 0.35% of pixels.
- **Interaction with the face loop:** the previous-frame reference is
  updated inside the per-face loop and the check does not run on
  faceless frames, so the comparison baseline can be stale or, with
  multiple faces, the current frame itself.
- **Not liveness detection:** this is a frame-difference heuristic. It
  cannot distinguish a live person from a video replay, and a live but
  very still candidate will trigger it.

## 8. Texture analysis — Laplacian variance (program A)

**Where:** program A only, inside the per-face loop.
**Code:** `analyze_texture` returns
`cv2.Laplacian(grayscale_frame, cv2.CV_64F).var()`.

### Computation and decision

The Laplacian operator responds to rapid intensity changes (edges and
fine detail). The variance of the Laplacian response over the whole
grayscale frame is a classic sharpness/focus measure: detailed, textured
images produce high variance; smooth or blurred images produce low
variance. The decision rule is:

```text
if laplacian_variance < 10:    (texture_laplacian_variance)
    overlay "Warning: Texture Indicates Statue!"
```

The intent, per the original comment, is to flag suspiciously smooth
textures such as a statue or a flat printed image in place of a real
person.

### Limitations

- **Whole frame, not face crop:** background detail dominates the
  statistic. A detailed room behind a photograph raises the variance; a
  plain wall behind a real candidate lowers it.
- **Focus and lighting confounds:** an out-of-focus webcam, low light
  with noise reduction, heavy video compression, or a low-resolution
  camera all reduce variance for a genuine candidate.
- The threshold 10 is an uncalibrated constant with no measured
  separation between "real" and "fake" examples in the recovered
  material. This is a heuristic cue, not a validated anti-spoofing or
  liveness system, and must not be presented as one.

## 9. Object detection — YOLOv4 person/phone (program B)

**Where:** program B only, every frame, independent of face detection.

### Network and input

YOLOv4 is a single-stage object detector: one forward pass over the
image predicts bounding boxes and class scores at three scales (the
three `[yolo]` layers in `models/yolov4.cfg`, each with `classes=80`,
the COCO class set). The code loads the network through OpenCV's DNN
module:

```python
net = cv2.dnn.readNet("models/yolov4.weights", "models/yolov4.cfg")
```

and prefers the CUDA backend/target when the OpenCV build reports a
CUDA device, falling back to the OpenCV CPU backend otherwise (the
original forced CUDA). Each frame is prepared as:

```python
blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0),
                             True, crop=False)
```

- Scale factor `0.00392 ≈ 1/255`: pixel values normalised to roughly
  [0, 1].
- Input size 416×416 (the `.cfg` declares 608×608 training dimensions;
  YOLO networks accept other multiples-of-32 input sizes, and 416 is
  what the original used — faster, with somewhat lower small-object
  sensitivity than 608).
- Zero mean subtraction, red/blue channel swap (OpenCV frames are BGR;
  the network was trained on RGB), no centre crop (the frame is resized
  directly, so aspect ratio is not preserved).

### Decoding detections

`net.forward(output_layers)` returns one array per YOLO output layer.
Each detection row is laid out as:

```text
[center_x, center_y, width, height, objectness, score_class_0, ..., score_class_79]
   └──────── normalised to [0,1] ────────┘            └──── 80 class scores ────┘
```

The code decodes each row as:

```python
scores     = detection[5:]
class_id   = argmax(scores)
confidence = scores[class_id]
if confidence > 0.5:            # yolo_confidence
    cx, cy = int(detection[0] * frame_width),  int(detection[1] * frame_height)
    w, h   = int(detection[2] * frame_width),  int(detection[3] * frame_height)
    box    = [cx - w // 2, cy - h // 2, w, h]   # top-left corner + size
```

Two details matter:

1. **Objectness is ignored.** The value at `detection[4]` is never read,
   and confidence is the winning class score alone, not
   objectness × class score as in the standard YOLO decoding. This is
   preserved original behaviour; it means the effective confidence
   semantics differ from textbook YOLO and the 0.5 threshold was
   (presumably) chosen against this definition.
2. **Only the argmax class survives** per box; a box that is plausibly
   both "person" and something else contributes only its top class.

### Non-maxima suppression (NMS)

Candidate boxes overlap heavily (the same object predicted at multiple
scales/anchors). `cv2.dnn.NMSBoxes` prunes them:

```python
indices = cv2.dnn.NMSBoxes(boxes, confidences,
                           score_threshold=0.5,   # yolo_nms_score
                           nms_threshold=0.4)     # yolo_nms_iou
```

Boxes scoring below 0.5 are discarded, then greedily, the
highest-confidence remaining box suppresses any other box whose
intersection-over-union (IoU) with it exceeds 0.4. Note that NMS here is
**class-agnostic** (OpenCV's `NMSBoxes` does not separate classes), so a
high-confidence box of one class can suppress an overlapping box of
another class. If there are no candidate boxes, NMS is skipped.

### Counting and warnings

Surviving detections are labelled via `models/Objects.txt`
(zero-based class id = line number − 1; `person` is id 0, `cell phone`
is id 67). `common.object_warnings` then applies:

```text
person_warning = (count of "person"     >  1)
phone_warning  = (count of "cell phone" >= 1)
```

All surviving boxes of **all** classes are drawn with
`"<label>: <confidence>"`; only these two counts produce warnings
(`Warning: More than one person detected!`,
`Warning: Phone detected!`). The extra 81st label in `Objects.txt`,
`hand`, can never be produced by an 80-class model and plays no role.

### Limitations

- **COCO-trained general detector:** `cell phone` detection at webcam
  distance, partially occluded, or at odd angles is unreliable; small
  objects suffer further from the 416×416 input. A second person partly
  out of frame may be missed, and posters/screens showing people or
  phones can false-fire.
- **Threshold stacking:** a detection must pass the 0.5 class-score
  filter and then the 0.5 NMS score threshold; both are configurable
  (`EXAM_YOLO_CONFIDENCE`, `EXAM_YOLO_NMS_SCORE`, `EXAM_YOLO_NMS_IOU`)
  but were not benchmarked.
- **No tracking or persistence:** counts are recomputed from scratch
  each frame. A phone visible for one frame warns for one frame; there
  is no temporal confirmation, identity tracking, or event log.
- **Performance:** full YOLOv4 on CPU can be slow enough to make the
  loop noticeably non-real-time; CUDA requires a CUDA-enabled OpenCV
  build, which the standard `opencv-python` wheel is not.

## 10. How the signals combine

There is **no fusion logic**: no weighted score, no voting, no
escalation, no suppression of one warning by another. Each signal
independently draws its text at a fixed screen position whenever its
condition holds in the current frame:

| Position | Program A | Program B |
|---|---|---|
| (50, 50) | No Face Detected | No Face Detected / More than one person |
| (50, 100) | Mouth Open | Mouth Open / Phone detected |
| (50, 150) | Face Direction Changed | Face Direction Changed |
| (50, 200) | Verified/Unknown Student | — |
| (50, 250) | No Motion Detected | — |
| (50, 300) | Texture Indicates Statue | — |

In program B the object warnings share positions with the no-face and
mouth warnings and are drawn last, so simultaneous warnings overdraw
each other (preserved original layout). A human observer watching the
window is the only integrator of these signals — which is the correct
mental model for the whole system: decision support for a reviewer,
never an automated verdict.

## 11. Pseudocode summary

Program A, per frame:

```text
frame ← camera.read();  if none: stop
gray ← grayscale(frame);  faces ← dlib_detector(gray)
if faces is empty: overlay "No Face Detected"
for each face in faces:
    landmarks ← shape_predictor(gray, face);  draw 68 points
    if mean_lip_distance(landmarks) > 30px: overlay "Mouth Open"
    direction ← head_pose(landmarks, frame)          # solvePnP
    if initial is unset: initial ← direction
    elif direction_changed(initial, direction): overlay "Face Direction Changed"
    for encoding in face_recognition.encode(rgb(frame)):
        nearest ← argmin distance to known encodings
        overlay "Verified Student: name[nearest]" if compare_faces accepts
                else "Unknown Student"
    if previous gray exists:
        moved ← frame_difference_score(previous, gray) > 0.9
        push moved onto 90-frame buffer
        if no True in buffer: overlay "No Motion Detected"
    if laplacian_variance(frame) < 10: overlay "Texture Indicates Statue"
    previous ← gray
show frame;  stop if q pressed
```

Program B, per frame:

```text
frame ← camera.read();  if none: stop
gray ← grayscale(frame);  faces ← dlib_detector(gray)
blob ← blobFromImage(frame, 0.00392, 416×416, swapRB, no crop)
outputs ← yolo_net.forward(blob)
candidates ← rows whose max class score > 0.5, decoded to pixel boxes
survivors ← NMS(candidates, score ≥ 0.5, IoU ≤ 0.4)
draw every survivor box + label
if faces is empty: overlay "No Face Detected"
for each face in faces:
    landmarks ← shape_predictor(gray, face);  draw 68 points
    if mean_lip_distance(landmarks) > 30px: overlay "Mouth Open"
    direction ← head_pose(landmarks, frame)
    if initial is unset: initial ← direction
    elif direction_changed(initial, direction): overlay "Face Direction Changed"
if count(survivors labelled "person") > 1: overlay "More than one person"
if count(survivors labelled "cell phone") ≥ 1: overlay "Phone detected"
show frame;  stop if q pressed
```

## 12. Calibration guidance (within the existing design)

If these prototypes are demonstrated on new hardware, calibrate in this
order, changing one `EXAM_*` variable at a time and recording the
conditions (camera, resolution, distance, lighting):

1. **Framing first:** seat the subject so the face occupies a consistent,
   generous portion of the frame; most pixel thresholds assume this.
2. **Mouth (`EXAM_MOUTH_LIP_DISTANCE_PX`):** measure the resting and
   speaking lip distance at the actual seating distance; set the
   threshold between them.
3. **Head pose (`EXAM_DIRECTION_DEGREES`, `EXAM_PITCH_DEGREES`):** start
   the program while looking at the screen centre (this sets the
   reference), then check which natural glances trigger warnings.
4. **Motion (`EXAM_MOTION_SCORE`, `EXAM_MOTION_BUFFER_FRAMES`):** confirm
   that normal seated movement registers and that the stillness warning
   timing (in frames) suits the achieved frame rate.
5. **Texture (`EXAM_TEXTURE_LAPLACIAN_VARIANCE`):** compare the value for
   the real subject against a printed photo under the same lighting
   before trusting any threshold.
6. **YOLO (`EXAM_YOLO_CONFIDENCE`, `EXAM_YOLO_NMS_SCORE`,
   `EXAM_YOLO_NMS_IOU`):** test with an actual phone and a second person
   at realistic positions; lowering confidence increases both detections
   and false alarms.

Calibration observations from a single setup do not generalise; they
should be reported with their conditions, never as accuracy figures.
Any threshold change intended as a new default needs measured evidence
on a consented test set, per [CONTRIBUTING.md](CONTRIBUTING.md).
