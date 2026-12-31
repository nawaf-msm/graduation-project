# Phase 2 local report — not yet published

## Backup and preservation
- Pre-change backup: `graduation-project-phase2-backup-before.tar.gz` beside this package.
- Exact recovered originals preserved in `src/original/a.py` and `src/original/b.py`.
- No repository file was deleted locally; existing PDF remains untouched on GitHub.

## Implemented
- Professional English README with program comparison, Mermaid architecture, structure, algorithms, external models/private data, installation, run, thresholds, tests, contribution, and limitations.
- Repository-root-relative paths independent of working directory.
- Sorted reference images and paired name/encoding handling; unusable images skip their own names, preventing drift.
- Explicit frame argument for program B head pose.
- CUDA detection with OpenCV CPU fallback; backend printed at startup.
- Original thresholds retained by default and configurable through `EXAM_*` environment variables.
- Missing model/private-data errors and guaranteed camera cleanup.
- Dependency-light unit tests.

## Verification actually performed
- `python -m unittest discover -s tests -v`: 6 tests passed.
- `py_compile` passed for improved programs, common helpers, preserved originals, and tests.
- Secret-pattern scan found only documentation/.gitignore keywords, no credential values.
- Environment: Python 3.12.3; NumPy 1.26.4 and SciPy 1.11.4 present; OpenCV, Dlib, face_recognition, and pytest not installed.

## Not verified / not claimed
- Full camera execution, model loading with real external weights, identity accuracy, YOLO accuracy, CUDA execution, and package installation/pinned versions.
- No real screenshot was added because no verified runtime screenshot was available; report figures remain in the existing PDF.

## Proposed publish set
README.md, requirements.txt, .gitignore, src/a.py, src/b.py, src/common.py, src/original/a.py, src/original/b.py, tests/test_common.py, docs/PHASE2-REPORT.md, plus existing models/Objects.txt, models/yolov4.cfg, docs/SOURCE-INVENTORY.md and PDF already on GitHub.
