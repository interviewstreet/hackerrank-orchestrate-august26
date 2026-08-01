# Message Notification Router — Foundation Baseline

This directory contains the first runnable vertical slice for the HackerRank Orchestrate challenge.
It loads and validates the participant-facing dataset, generates deterministic baseline predictions,
validates the exact submission contract, and evaluates the baseline against `sample_messages.csv`.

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

## Evaluate the baseline

```bash
python code/evaluate.py --dataset dataset
```

This reports action accuracy, message-type accuracy, joint accuracy, macro F1, confidence diagnostics,
and confusion matrices on the solved examples.

## Run tests

```bash
python -m pytest code/tests
```

## Current scope

The foundation baseline uses deterministic text and metadata heuristics. It intentionally does not yet:

- analyse image contents;
- transcribe voice notes;
- retrieve historical evidence;
- call an LLM;
- calibrate confidence statistically.

Those capabilities will be added as later vertical slices while preserving the current CLI and output contract.
