# Message Notification Router — Structured Baseline

This directory contains the runnable foundation and structured-context slices for the HackerRank Orchestrate challenge. The system loads and validates the participant-facing dataset, constructs typed recipient and source context, generates deterministic baseline predictions, records inspectable decision traces, validates the exact submission contract, and evaluates against `sample_messages.csv`.

## Requirements

- Python 3.11 or newer
- `pytest` for tests

```bash
python -m pip install -r code/requirements.txt
```

## Generate predictions

Run from the repository root:

```bash
python code/main.py --dataset dataset --output output.csv
```

The command preserves the row order from `dataset/messages.csv` and writes the exact required columns.

## Export decision traces

Use the optional JSONL trace output while developing or reviewing predictions:

```bash
python code/main.py \
  --dataset dataset \
  --output output.csv \
  --trace-output traces.jsonl
```

Each JSON line contains the typed recipient, group, business and sender context; classification factors; decisive routing factors; policy adjustments; and final decision. The trace file is a development artefact and is not part of the required submission.

## Evaluate the baseline

```bash
python code/evaluate.py --dataset dataset
```

This reports action accuracy, message-type accuracy, joint accuracy, macro F1, confidence diagnostics, confusion matrices and individual errors on the solved examples.

## Run tests

```bash
python -m pytest code/tests
```

The current suite covers dataset loading, history/event consistency, safe media references, output validation, DND calculations, notification fatigue, structured business and sender context, decision factors and JSONL trace serialization.

## Current scope

The deterministic baseline now uses explicit typed context and auditable decision traces. It intentionally does not yet:

- analyse image contents;
- transcribe voice notes;
- retrieve historical evidence;
- call an LLM;
- calibrate confidence statistically.

Those capabilities will be added as later vertical slices while preserving the current CLI, trace contract and output contract.
