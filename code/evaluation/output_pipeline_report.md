# Production Output Pipeline Report

Generated on 2026-08-01 from `codex/winning-router`.

## Result

`code/main.py` now builds the production multimodal router, predicts every target in exact `dataset/messages.csv` order, writes the root `output.csv` atomically, reads it back, and enforces the complete submission contract.

| Check | Result |
|---|---:|
| Required columns in exact order | Pass |
| Rows / unique message IDs | 110 / 110 |
| Source-order equality | Pass |
| Allowed action/type values | Pass |
| Non-empty normalized reasons | Pass |
| Confidence parse/range | Pass |
| Same-user evidence validity | 263 / 263 |
| Maximum unique evidence IDs per row | Pass |
| Scam/spam muted | Pass |
| Urgent notified | Pass |
| Promotions non-interrupting | Pass |
| UTF-8 without BOM | Pass |
| LF-only line endings | Pass |
| Atomic write/read-back | Pass |
| Three-run byte determinism | Pass |

Final file:

- Path: `output.csv` at repository root
- Size: 15,418 bytes
- SHA-256: `6d5de9e1b4a00448c296f7b92c5e7311262672e41ce2f75563721f4a969b9958`
- Media cache: 23/23 target media row accesses were cache hits
- Media states: 19 usable, 4 low-quality occurrences with caption/history fallback

## Commands

```powershell
.\.venv\Scripts\python.exe code\main.py
.\.venv\Scripts\python.exe code\main.py --traces code\artifacts\decision_traces.jsonl
.\.venv\Scripts\python.exe code\main.py --validate-output output.csv
```

An alternate output path can be supplied with `--output PATH`. `--traces PATH` writes one deterministic, inspectable JSON record per message without changing the CSV. Validation rejects partial rows, reordered IDs, duplicate IDs/evidence, cross-user or missing evidence, invalid values, invalid confidence, BOM/CRLF formatting, and semantic safety invariant violations.
