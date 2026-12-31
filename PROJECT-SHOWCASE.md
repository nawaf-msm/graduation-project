# Project Showcase — AI-Powered Monitoring System for Remote Examinations

A LinkedIn-ready summary of this graduation project. Everything below is
worded to match what the code in this repository actually does; copy the
boxed sections as-is, or adapt the length to the field you are filling.

## One-line summary

Team graduation project that uses Python, OpenCV, Dlib, face recognition,
and YOLOv4 to show real-time, on-screen warnings during a remote exam —
for identity mismatch, mouth opening, head-direction change, missing face,
extra people, and a detected mobile phone.

## LinkedIn "Projects" description (copy-ready)

> **Enhancing Academic Integrity: AI-Powered Monitoring System for Remote Examinations**
>
> Team graduation project for the Bachelor in Telecommunications Engineering
> at the College of Telecom & Information (2024), supervised by Dr. Muayyad.
>
> We built two complementary real-time computer-vision prototypes in Python:
>
> - **Identity & behaviour monitoring** — Dlib 68-point facial landmarks for
>   mouth-opening and head-pose (yaw/pitch/roll via `solvePnP`) checks,
>   face-recognition identity comparison against locally stored reference
>   images, frame-difference motion detection, and a Laplacian-texture
>   heuristic, with immediate on-screen warnings.
> - **Object & landmark monitoring** — YOLOv4 object detection through
>   OpenCV DNN (416×416, non-maxima suppression) to flag more than one
>   person or a mobile phone in frame, combined with the same landmark
>   mouth/head-pose checks. CUDA is used when the OpenCV build reports a
>   CUDA device, with a CPU fallback otherwise.
>
> I later recovered, organised, documented, and reliability-tested this
> public repository version: repository-relative paths, sorted and correctly
> paired reference-image handling, configurable thresholds with the original
> defaults preserved, clear missing-model errors, guaranteed camera cleanup,
> and dependency-light unit tests. The exact recovered original programs are
> preserved unchanged under `src/original/` for audit.
>
> Repository: https://github.com/nawaf-msm/graduation-project

## Short version (CV / portfolio card)

AI remote-exam monitoring prototypes (team graduation project, 2024):
Python, OpenCV, Dlib 68-point landmarks, head-pose estimation, face-recognition
identity checks, motion/texture heuristics, and YOLOv4 person/phone detection
with real-time on-screen warnings. Public repo includes preserved originals,
documented architecture, and unit tests for the shared helpers.

## My role — stated honestly

- This was a **group graduation project**, not a solo build, and the project
  report notes preliminary supervisor guidance/snippets. This repository
  therefore does **not** claim sole authorship of every module.
- Nawaf Mohammed Saad participated in developing and presenting the AI
  monitoring system as part of the team.
- For this public repository version, Nawaf recovered the original source,
  organised it, wrote the documentation, and added the reliability
  improvements and tests described in the README — without changing the
  original detection algorithms or their default thresholds.

## Technologies demonstrated

| Area | Technology |
|---|---|
| Language | Python |
| Computer vision | OpenCV (capture, grayscale, DNN inference, `solvePnP`, Laplacian) |
| Facial landmarks | Dlib frontal-face detector + 68-point shape predictor |
| Identity check | `face_recognition` encodings, comparison, and distances |
| Object detection | YOLOv4 (Darknet configuration, COCO classes) via OpenCV DNN, NMS |
| Numerics | NumPy (SciPy only in the preserved originals) |
| Engineering practice | Unit tests (`unittest`), environment-variable configuration, `.gitignore` hygiene for biometric data and model weights, Mermaid/SVG architecture documentation |

## What it does — and what it does not claim

**It does:** process a live webcam feed locally and overlay warnings in the
video window when a heuristic threshold is crossed.

**It does not claim:**

- Production deployment, institutional adoption, or use in a real exam.
- A measured accuracy, false-positive, or false-negative rate — no
  quantitative benchmark exists in the recovered material.
- Encrypted storage, recording, cloud upload, or alert notifications — the
  audited programs contain no encryption, network, or recording code;
  warnings are on-screen only.
- A single integrated product — programs A and B are complementary
  prototypes, not one merged service.
- Liveness/anti-spoofing proof — the Laplacian-texture and motion checks are
  simple heuristics, not a certified liveness system.

## Suggested LinkedIn skills to attach

Python · OpenCV · Computer Vision · Dlib · YOLOv4 · Face Recognition ·
Head-Pose Estimation · NumPy · Linux/Ubuntu · Technical Documentation ·
Unit Testing

## Links

- Repository: https://github.com/nawaf-msm/graduation-project
- Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Diagram: [docs/assets/architecture.svg](docs/assets/architecture.svg)
