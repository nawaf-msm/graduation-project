# Contributing

Thanks for your interest. This repository preserves a team graduation
project, so contributions should improve reliability, documentation, and
testing **without silently changing the original detection behaviour**.

## Ground rules

1. **Never modify `src/original/`.** Those files are the exact recovered
   originals, kept for audit and rollback. Any fix belongs in `src/a.py`,
   `src/b.py`, or `src/common.py`, and should be described in the pull
   request.
2. **No algorithm or default-threshold changes without discussion.**
   Defaults in `src/common.py` (`Thresholds`) are the original project
   values. Propose changes with evidence (for example, a consented test
   set and measured false-positive/negative rates), not by feel.
3. **Never commit personal or biometric data.** No reference face images,
   student names, recordings, face encodings, or screenshots showing real
   people. `.gitignore` blocks the known paths, but check `git status`
   before every commit anyway.
4. **Never commit model weights or secrets.** `*.weights`, the Dlib shape
   predictor, `.env` files, and credentials stay local. Document how to
   obtain external models legally instead (see the README).
5. **Honest claims only.** Documentation must not claim accuracy figures,
   deployment, encryption, or features the code does not contain. If a
   result was not measured, say so.

## Development setup (Ubuntu)

```bash
git clone https://github.com/nawaf-msm/graduation-project.git
cd graduation-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dlib and `face_recognition` compile native code; on Ubuntu you may first
need a compiler, CMake, and Python headers:

```bash
sudo apt update
sudo apt install -y build-essential cmake python3-dev python3-venv
```

Python 3.10 or 3.11 is the recommended starting point. Exact original
package versions were not recorded, so `requirements.txt` is deliberately
unpinned — if you get a full camera run working, a pull request recording
the versions you verified (OS, Python, OpenCV, Dlib, `face_recognition`,
NumPy) is especially welcome.

## Running the tests

The unit tests are dependency-light and need no camera or models:

```bash
python -m unittest discover -s tests -v
python -m py_compile src/a.py src/b.py src/common.py src/original/a.py src/original/b.py
```

Please add or update tests in `tests/` for any change to `src/common.py`
helpers or warning decisions, and keep tests free of camera/model
dependencies so they can run anywhere.

## Manual camera check (before claiming a runtime fix)

Automated tests do not prove camera capture or detection quality. If your
change touches the live pipeline, verify manually with the external models
in place (see README, "External models and private data") and report:

- OS, Python, and library versions; CPU or CUDA backend actually used.
- Which program (`src/a.py` / `src/b.py`) you ran and for how long.
- Which warnings you triggered deliberately (mouth open, head turn, second
  person, phone, leaving the frame) and whether each appeared.
- Any false warnings observed under your lighting/camera conditions.

Do not attach screenshots or recordings of real people to issues or pull
requests.

## Pull requests

- Keep each pull request to one logical change.
- Explain **what** changed, **why**, and **how you verified it** (test
  output and, where relevant, the manual camera check above).
- Update the README / `docs/ARCHITECTURE.md` when behaviour, thresholds,
  file layout, or setup steps change.
- Use clear, professional English in code comments and documentation.

## Reporting issues

Include your OS, Python and library versions, the exact command, the full
error message, and whether the external model files are present (names
only — never upload model weights, face images, or student data).
