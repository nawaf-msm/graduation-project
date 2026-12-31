# Source Code Status — Graduation Project

Date checked: 2026-12-31

## What was searched

- `~/workspace/user/files/` (all user-uploaded files)
- `~/workspace/github-portfolio/` (portfolio preparation)
- File types searched: `*.py`, `*.ipynb`, `*.weights`, `*.cfg`, `*.dat`, `*.zip`, `requirements*.txt`

## What was found

| File | Size | Type |
|---|---|---|
| `75EE3BF8-...-Academic Documents + Graduation Project.pdf` | 1,389,627 bytes | PDF bundle |
| `E4D7C43C-...-Nawaf final project.pdf` | 287,879 bytes | Project report (full text reviewed) |
| `E7511E14-...-My final academic project .pdf` | 170,945 bytes | Project report |
| `~/workspace/Nawaf-final-project-logo.pdf` | ~350 KB | Edited cover version for LinkedIn |

The report documents the implementation in detail (YOLOv4 + OpenCV + Dlib 68 landmarks + face_recognition + motion/texture analysis, warnings, results figures) but contains **no source-code appendix**.

## What was NOT found

- No Python source files from the original project
- No `yolov4.weights` / `yolov4.cfg` / class-names file
- No `shape_predictor_68_face_landmarks.dat`
- No reference face images/encodings, UI code, tests, or original `requirements.txt`
- The only `.zip` in user files is `saudi-business-ai-mvp.zip` (a different project)

The original code most likely remains on the owner's laptop (the Saudi Business AI handover referenced `~/Desktop/` on a Lenovo IdeaPad 5, Ubuntu 24.04), which is not accessible from this workspace.

## Decision

No reconstructed, placeholder, or AI-generated code is uploaded as the "original" graduation project. The repository is improved truthfully with documentation only, and the existing report PDF is kept.

## Recovery checklist (when the laptop files are available)

1. Copy the real project folder; record its original path.
2. Inventory every file with sizes; remove virtualenvs, caches, datasets with personal data, and reference face images unless consent/privacy is cleared.
3. Secret-scan before upload (API keys, passwords, tokens, `.env`).
4. Keep the real folder structure; add `src/`, `models/`, `detection/`, `face_recognition/`, `tests/`, `docs/` only if they match reality. Large model files (e.g. `yolov4.weights`, ~245 MB) exceed GitHub's 100 MB file limit — use Git LFS or a documented download link instead.
5. Pin real dependency versions in `requirements.txt`; test run and document hardware needs (webcam, CUDA GPU).
6. Update README Installation/Usage with the verified commands.
