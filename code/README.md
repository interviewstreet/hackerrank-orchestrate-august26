# Message Notification Router — Evidence-Aware Baseline

This directory contains the runnable foundation, structured-context, and historical-evidence slices for the HackerRank Orchestrate challenge. The system validates the participant-facing dataset, constructs typed recipient and source context, retrieves relevant recipient-scoped history, generates deterministic baseline predictions, records inspectable decision traces, validates the exact submission contract, and evaluates against `sample_messages.csv`.

## Suggested reading order

To understand the implementation without reading every file at once:

1. `main.py` — the end-to-end batch pipeline;
2. `schemas.py` — the data structures passed between stages;
3. `data_loader.py` — dataset validation and indexing;
4. `context_builder.py` — turning raw tables into actionable context;
5. `text_similarity.py` and `evidence_retriever.py` — finding relevant history;
6. `baseline.py` — semantic classification and final routing policy;
7. `output_validator.py` — final correctness and evidence safeguards;
8. `decision_trace.py` — development audit output;
9. `evaluate.py` — solved-sample system evaluation.

The comments focus on module responsibility and design boundaries rather than restating individual Python statements.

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

The command preserves the row order from `dataset/messages.csv`, writes the exact required columns, and reports how many predictions use historical evidence.

## Export decision traces

```bash
python code/main.py \
  --dataset dataset \
  --output output.csv \
  --trace-output traces.jsonl
```

Each JSON line contains typed recipient, group, business, and sender context; classification and routing factors; ranked evidence candidates and score components; policy adjustments; and the final decision. The trace file is a development artefact and is not part of the required submission.

## Historical evidence retrieval

Evidence retrieval applies hard eligibility rules before scoring:

- the historical message must belong to the same recipient;
- it must predate the incoming message;
- the current message and duplicates are excluded;
- at most three sufficiently relevant IDs are emitted.

Candidates are ranked using source match, TF-IDF text similarity, conversation-type match, historical reaction strength, and recency. Weak candidates are omitted rather than forcing evidence onto every row. Historical reactions are treated as noisy preference signals, not labels.

The baseline uses evidence conservatively. Matching history can strengthen confidence. Strong same-source history may choose the action for media whose content has not yet been normalized, but history cannot override explicit scam, spam, or credible urgency classifications.

## Evaluate the baseline

```bash
python code/evaluate.py --dataset dataset
```

This reports action accuracy, message-type accuracy, joint accuracy, macro F1, confidence diagnostics, confusion matrices, individual errors, evidence hit rate, evidence exact-set match, and correct `none` handling on the solved examples.

## Run tests

```bash
python -m pytest code/tests
```

The suite covers dataset loading, temporal and recipient isolation, safe media references, output validation, DND calculations, notification fatigue, typed context, TF-IDF similarity, evidence ranking and thresholds, decision factors, and JSONL trace serialization.

## Current scope

The deterministic baseline intentionally does not yet:

- analyse image contents;
- transcribe voice notes;
- call an LLM;
- calibrate confidence statistically;
- learn an online preference model.

Those capabilities will be added as later vertical slices while preserving the CLI, trace contract, and output contract.
