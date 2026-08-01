# Clean-Room Packaging Report

Generated on 2026-08-02 from `codex/winning-router`.

## Result

The solution was packaged with an explicit allowlist, extracted into a new temporary directory, combined only with a copy of the organizer-supplied `dataset/`, and exercised without the development virtual environment, media cache, or generated artifacts.

| Check | Result |
|---|---:|
| Fresh Python version | 3.11.9 |
| Fresh dependency installation | Pass |
| Dependency consistency | Pass |
| Environment and 13-file dataset contract | Pass |
| Tesseract and FFmpeg discovery | Pass |
| Ruff on extracted contents | Pass |
| Tests from extracted contents | 101 passed |
| Fresh uncached production run | Pass |
| Fresh output rows / unique IDs | 110 / 110 |
| Fresh evidence validity | 263 / 263 |
| Fresh output size | 15,418 bytes |
| Fresh output SHA-256 | `6d5de9e1b4a00448c296f7b92c5e7311262672e41ce2f75563721f4a969b9958` |
| Expected output SHA-256 | `6d5de9e1b4a00448c296f7b92c5e7311262672e41ce2f75563721f4a969b9958` |
| Byte-identical output | Pass |
| Second cached clean-room run | Pass, identical hash |
| Archive rebuilt from extraction | Pass, identical hash |

The first clean-room production run took 406 seconds because it installed/downloaded the Whisper model and performed uncached OCR/ASR. The second run took 2.88 seconds with 23/23 media cache hits.

## Archive controls

- Only documented root files plus `code/`, `scripts/`, and `tests/` are eligible.
- `dataset/`, `.env`, virtual environments, caches/models, artifacts, logs, bytecode, and nested ZIP files are excluded.
- Archive paths are checked for traversal, absolute paths, backslashes, duplicates, and forbidden components.
- Text files are scanned for populated environment-style secret assignments.
- ZIP entry timestamps, permissions, ordering, compression, and the per-file SHA-256 manifest are deterministic.

Final deliverable hashes are recorded outside `code.zip` in the submission bundle so documenting a ZIP's digest does not recursively change that digest.
