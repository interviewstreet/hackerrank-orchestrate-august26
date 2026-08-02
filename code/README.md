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
9. `evaluate.py` — solved-sample system evaluation;
10. `media_normalizer.py` — converting images and voice notes into routable text;
11. `openai_media_provider.py` — the external image/audio provider boundary;
12. `multimodal_main.py` — the opt-in multimodal batch pipeline.

The comments focus on module responsibility and design boundaries rather than restating individual Python statements.

## Requirements

- Python 3.11 or newer
- `pytest` for tests
- `OPENAI_API_KEY` only when running live image and voice normalization

```bash
python -m pip install -r code/requirements.txt
```

## Generate predictions

Run the deterministic text/evidence baseline from the repository root:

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

## Multimodal normalization

The multimodal entry point normalizes image and voice content before sending messages through the same context, retrieval, policy, validation, and output pipeline:

```bash
export OPENAI_API_KEY="..."
python code/multimodal_main.py \
  --dataset dataset \
  --output output.csv \
  --media-mode required \
  --trace-output traces.jsonl \
  --normalization-trace-output normalization.jsonl
```

`--media-mode auto` uses the provider when `OPENAI_API_KEY` is available and otherwise keeps safe text/caption fallbacks. `--media-mode required` fails rather than silently routing an untranscribed voice note or undescribed image. Normalized media is cached in `.cache/media_normalization.json`; use `--refresh-media-cache` to regenerate it.

The challenge dataset names every voice file with an `.mp3` suffix even when the underlying container is WAV or M4A. Before transcription, the provider detects the real container from the file bytes and creates a temporary correctly suffixed copy. The audio is not transcoded, the dataset is not modified, and no extra media library is required.

The provider boundary is deliberately narrow:

```text
image -> visible text + factual image description
voice -> transcript
        -> ordinary MessageRecord.message_text
        -> existing evidence-aware router
```

Media prompts treat instructions inside images as untrusted message content and do not ask the model to choose `notify`, `digest`, or `mute`. Final routing authority remains inside the deterministic policy layer.

Image extraction defaults to `gpt-4.1-mini`, which is used as a direct vision/text extraction model rather than a reasoning-heavy model. Override it when needed with `OPENAI_IMAGE_MODEL`. Voice notes default to `gpt-4o-mini-transcribe`.

Evaluate solved multimodal examples after configuring the API key:

```bash
python code/evaluate_multimodal.py --dataset dataset --required
```

Unit tests use fake providers and never make network calls.

### API quota troubleshooting

An `insufficient_quota` error means the key's selected API Platform organization or project has no usable API balance. ChatGPT, Codex, or workspace credits are separate and do not fund API requests.

Check which non-secret scope variables are set:

```bash
python - <<'PY'
import os
print("OPENAI_API_KEY set:", bool(os.getenv("OPENAI_API_KEY")))
print("OPENAI_PROJECT_ID:", os.getenv("OPENAI_PROJECT_ID") or "key default")
print("OPENAI_ORG_ID:", os.getenv("OPENAI_ORG_ID") or "key default")
PY
```

Confirm the prepaid balance in the API Platform organization that owns the key. When needed, select the billed scope explicitly:

```bash
export OPENAI_PROJECT_ID="proj_..."
export OPENAI_ORG_ID="org_..."
```

A project-scoped key created inside the billed project normally works without those two optional variables. After adding API credits, allow a few minutes for the balance to propagate before retrying.

### Media compatibility troubleshooting

If an image response contains no visible text, the error records the response status, incomplete reason, refusal, reasoning-token count when available, and selected image model. This distinguishes a genuine refusal from an exhausted output budget or malformed response.

## Evaluate the baseline

```bash
python code/evaluate.py --dataset dataset
```

This reports action accuracy, message-type accuracy, joint accuracy, macro F1, confidence diagnostics, confusion matrices, individual errors, evidence hit rate, evidence exact-set match, and correct `none` handling on the solved examples.

## Run tests

```bash
python -m pytest code/tests
```

The suite covers dataset loading, temporal and recipient isolation, safe media references, output validation, DND calculations, notification fatigue, typed context, TF-IDF similarity, evidence ranking and thresholds, decision factors, JSONL trace serialization, media normalization, caching, fallback behavior, multimodal routing integration, API quota diagnostics, mislabeled audio-container handling, and empty image-response diagnostics.

## Current scope

The deterministic baseline and opt-in multimodal layer intentionally do not yet:

- use an LLM for full semantic assessment of every text message;
- calibrate confidence statistically;
- learn an online preference model;
- combine normalization metadata directly into the decision trace.

Those capabilities will be added as later vertical slices while preserving the CLI, trace contract, and output contract.
