# Original Source Inventory

The recovered `Final Project.zip` contained 14 entries (382,041,487 uncompressed bytes).

## Published source
- `src/a.py` — face recognition and identity matching, Dlib facial landmarks, head-pose estimation, mouth-open detection, motion detection, and Laplacian texture analysis.
- `src/b.py` — YOLOv4 object detection for person/phone warnings, Dlib facial landmarks, head-pose estimation, and mouth-open detection.
- `models/yolov4.cfg` — YOLOv4 network configuration.
- `models/Objects.txt` — object class labels.

## Required local assets not committed
Place compatible files locally before running:
- `models/yolov4.weights`
- `models/shape_predictor_68_face_landmarks.dat`
- `models/Student_Names.txt`
- reference face images in `images/`

The original archive also contained `models/yolov4-tiny.weights`. Large pretrained binaries, reference face images, and student names are excluded from the public repository for size, licensing/provenance, privacy, and biometric-data reasons.

## Verification status
Both Python files pass syntax parsing. Full runtime verification requires a camera, the excluded assets, and native OpenCV/Dlib/face-recognition dependencies.
