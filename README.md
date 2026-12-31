# Enhancing Academic Integrity: AI-Powered Monitoring System for Remote Examinations

> **Source-code status:** The original graduation-project source code was not found in the files available for this repository update (searched 2026-12-31). This README documents the system as described and evaluated in the graduation-project report PDF kept in this repository. No reconstructed or placeholder code is presented as the original implementation. See [`docs/SOURCE-STATUS.md`](docs/SOURCE-STATUS.md).

## Project Overview

A real-time AI exam-proctoring system developed as a final graduation project (Aug 6, 2024, College of Telecom & Information; supervisor: Dr. Muayyad). It combines object detection, facial-landmark tracking, face recognition, motion detection, and texture analysis to flag possible cheating behaviour during remote examinations and warn proctors in real time.

## Problem Statement

Remote and online examinations are hard to supervise at scale with manual proctoring alone. Candidates may use mobile phones or notes, communicate with others, leave the camera view, or have another person present. The project set out to detect these signals automatically from a webcam feed and surface immediate warnings.

## System Architecture

```text
Webcam feed
  -> OpenCV capture and preprocessing
  -> YOLOv4 object detection (person, cell phone, prohibited items)
  -> Dlib frontal-face detection + 68-point facial landmarks
       - mouth-open detection (Euclidean distance between lip landmarks)
       - head-pose estimation (2D/3D points, cv2.solvePnP: yaw / pitch / roll)
  -> face_recognition identity verification against pre-registered encodings
  -> motion detection (frame differencing, thresholded-pixel score, 90-frame buffer)
  -> texture analysis (variance of Laplacian; low variance may indicate a photo/statue)
  -> rule-based warnings displayed in real time on the video feed / dashboard
  -> encrypted storage and access control for candidate data (design requirement)
```

## Technologies Used

Documented in the project report:

- **Python** — integration language
- **OpenCV** — video capture, preprocessing, overlaying results, `solvePnP`
- **YOLOv4** (CSPDarknet53 backbone) — real-time object detection, initialized from `yolov4.weights` / `yolov4.cfg`, CUDA GPU acceleration, non-maxima suppression
- **Dlib** — frontal-face detector and `shape_predictor_68_face_landmarks.dat`
- **face_recognition** (built on Dlib) — identity verification against reference encodings
- **Linux** — development/runtime environment

## Detection Pipeline

1. Capture frames from the webcam with OpenCV.
2. Run YOLOv4; warn on a detected phone or more than one person.
3. Detect the face with Dlib; extract 68 landmarks.
4. Warn when no face is detected, the mouth opens beyond a threshold, or head direction deviates significantly from the initial orientation.
5. Verify identity with `face_recognition`; warn on an unidentified person.
6. Score motion from frame differences; warn on sustained inactivity.
7. Measure Laplacian-variance texture; warn on values consistent with a photo or statue (possible spoofing).

Warnings documented in the report: no face detected, mouth open, significant face-direction change, no motion detected, texture indicating a statue, more than one person detected, phone detected.

## Installation

The original source code, model weights (`yolov4.weights`, `yolov4.cfg`, `shape_predictor_68_face_landmarks.dat`), class files, and reference images are **not included** in this repository update because they were not present in the available project files. [`requirements.txt`](requirements.txt) lists the documented Python dependencies for reference only; exact original versions were not recorded.

## Usage

Not runnable from this repository until the original source and model files are added. Once recovered, they should be added in their real structure (for example `src/`, `models/`, `detection/`, `face_recognition/`, `tests/`) only where that matches the actual project — see `docs/SOURCE-STATUS.md` for the recovery checklist.

## Project Contributions

Team graduation project. The report lists the student team (including Nawaf Mohammed Saad) and supervisor Dr. Muayyad, and notes that the supervisor provided preliminary code snippets and guidance as a starting point for the YOLOv4 and Dlib implementations. Individual module ownership is not documented in the available report, so no sole-authorship claim is made here.

## Screenshots

Result figures (head-pose angles, motion score, texture score over frames) are included in the report PDF in this repository. No separate screenshot files were available.

## Documented Results

From the report's Results section: real-time 68-landmark tracking, reliable mouth-open warnings, head-direction deviation detection, motion/inactivity flagging, texture-based spoof indication, face-recognition identity display, and YOLOv4 person/phone detection with real-time warnings, running on a standard laptop with a webcam (CUDA acceleration for YOLOv4). No quantitative accuracy benchmark is reported in the available document.

## Limitations and Future Improvements

- Lighting, occlusion, camera angle, and appearance changes can affect face recognition and detection accuracy.
- Motion and texture heuristics can produce false positives from normal movement.
- Thresholds (mouth, head pose, motion, texture) need per-environment tuning.
- Future work identified in the report: stronger adaptive AI models, multimodal monitoring (behaviour + voice), and privacy-preserving techniques.
- Privacy: candidate video and facial data are sensitive; encryption, access control, consent, and data-protection compliance must be addressed before any real deployment.

## Repository Contents

- Graduation-project report PDF (kept as-is)
- This README
- `requirements.txt` — documented dependencies (reference only)
- `.gitignore`
- `docs/SOURCE-STATUS.md` — source recovery inventory and checklist

Topics: `computer-vision`, `opencv`, `yolov4`, `dlib`, `face-recognition`, `python`, `linux`, `ai`, `exam-proctoring`, `smart-surveillance`
