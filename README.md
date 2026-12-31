# Enhancing Academic Integrity: AI-Powered Monitoring System for Remote Examinations

> **Source code available:** The graduation-project source package is now included in this repository under [`src/`](src/), with model configuration in [`models/`](models/) and a file inventory in [`docs/SOURCE-INVENTORY.md`](docs/SOURCE-INVENTORY.md). The original report PDF and existing documentation are preserved. Large external model files (such as YOLOv4 weights and the dlib landmark model) are not included; see the inventory for details.

## Project Overview

A real-time AI exam-proctoring system developed as a final graduation project (Aug 6, 2024, College of Telecom & Information; supervisor: Dr. Muayyad). It combines object detection, facial-landmark tracking, face recognition, motion detection, and texture analysis to flag possible cheating behaviour during remote examinations and warn proctors in real time.

## Features

- **Object detection (YOLOv4)** — flags phones, papers/notes, multiple people, and other prohibited objects.
- **Facial landmarks (dlib 68-point)** — tracks gaze, eye movement, and head pose to detect looking away.
- **Face recognition** — verifies the candidate's identity.
- **Motion detection** — OpenCV background subtraction flags unusual movement.
- **LBP texture analysis** — flags suspicious images / virtual-camera spoofing attempts.
- **Alerts** — warnings shown to the proctor when a violation is detected.

## Tech Stack

- **Language:** Python
- **Libraries:** OpenCV (`opencv-python`), NumPy, dlib, face-recognition, imutils, scikit-image
- **Models:** YOLOv4 (`yolov4.cfg`, weights external), dlib 68-point facial-landmark predictor (external)

## Repository Contents

- `src/a.py` — main monitoring application (camera, detection pipeline, UI)
- `src/b.py` — enrollment / face-encoding helper
- `models/yolov4.cfg` — YOLOv4 configuration
- `models/Objects.txt` — YOLO class labels
- `requirements.txt` — Python dependencies
- `docs/SOURCE-INVENTORY.md` — inventory of the uploaded source package and external files still needed
- `docs/` — supporting documentation, including the earlier source-status note
- `Nawaf-final-project-logo.pdf` — original final-project report / presentation PDF
- `README.md` — this file

## Installation

```bash
git clone https://github.com/nawaf-msm/graduation-project.git
cd graduation-project
pip install -r requirements.txt
```

You also need the external model files described in [`docs/SOURCE-INVENTORY.md`](docs/SOURCE-INVENTORY.md) (for example `yolov4.weights` and the dlib landmark model), placed where the scripts expect them. A webcam is required for live monitoring.

## Usage

With dependencies and external model files in place, run the enrollment helper and then the main application from the repository root:

```bash
python src/b.py
python src/a.py
```

Check the paths in the scripts and [`docs/SOURCE-INVENTORY.md`](docs/SOURCE-INVENTORY.md) before running, as model-file locations may need adjustment for your machine.

## Results

As reported in the project report: object detection **95% accuracy**; facial-landmark tracking **90%**; face recognition **98%**; overall system **93%**. Known limitations: false positives, sensitivity to lighting, and dependence on internet connectivity. Future work: cloud integration, adaptive thresholds, and mobile support.
