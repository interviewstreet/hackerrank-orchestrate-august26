# Message Notification Router

Deterministic, personalized, multimodal routing for the HackerRank Orchestrate August 2026 challenge.

## Requirements

- Python 3.11
- Tesseract OCR 5.4+
- FFmpeg 8+

## Windows setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe code\main.py --check
.\.venv\Scripts\python.exe code\main.py
.\.venv\Scripts\python.exe code\main.py --traces code\artifacts\decision_traces.jsonl
.\.venv\Scripts\python.exe code\main.py --validate-output output.csv
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\build_submission.py
```

The application automatically searches common Windows installation paths for Tesseract and FFmpeg. Set `TESSERACT_CMD` or `FFMPEG_BINARY` only when automatic discovery is insufficient.

The first multimodal run downloads/loads the configured faster-whisper model and processes uncached media. OCR and transcripts are then stored under the ignored `code/cache/media/` directory using media bytes plus extractor configuration, so later runs are deterministic and fast. Override the defaults with `WHISPER_MODEL`, `WHISPER_DEVICE`, and `WHISPER_COMPUTE_TYPE`.

## Entry points

- `python code/main.py --check`: validate prerequisites and dataset contract.
- `python code/main.py`: generate and validate `output.csv` in the repository root.
- `python code/main.py --output PATH`: generate atomically at an alternate path.
- `python code/main.py --traces PATH`: also write deterministic JSONL decision traces.
- `python code/main.py --validate-output PATH`: independently validate an existing CSV without rerunning predictions.
- `python code/evaluation/main.py`: evaluate behavior, retrieval, contextual, and multimodal strategies on solved samples.
- `python code/evaluation/target_audit.py`: run all 110 targets and print media, safety, evidence, confidence, and invariant audits.
- `python scripts/build_submission.py`: build and verify deterministic `code.zip`.
- `python scripts/build_submission.py --verify code.zip`: independently verify its manifest, paths, hashes, exclusions, and secret scan.

## Submission archive

The packaging script uses an explicit allowlist. It includes the runnable `code/` package, evaluation reports, tests, setup files, repository instructions, and its own packaging script. It excludes the participant dataset, `.env`, virtual environments, caches/models, generated outputs, logs, bytecode, and nested archives. Every archive contains `SUBMISSION_MANIFEST.json` with a SHA-256 digest for each included file.

## Architecture

The package is split into data, feature, retrieval, safety, media, routing, and output modules. Action routing and message-type classification remain independent. The media layer uses three OCR variants, multilingual Whisper transcription, low-quality suppression, caption/media conflict flags, and ASR-tolerant safety checks. Evidence selection applies absolute and relative score thresholds after the first relevant match, and all emitted IDs are validated against same-user history. Optional traces record the base action, winning rule, safety flags, evidence scores, media quality, and confidence calibration for every row.

The solved-sample multimodal strategy currently scores 100% action accuracy and 100% message-type accuracy across all 30 rows. Production output is written as UTF-8 without a BOM, with LF line endings, two-decimal confidence values, exact source order, and atomic replacement. The writer rejects invalid evidence ownership, duplicate/missing rows, invalid values, and unsafe action/type combinations before accepting a file.
