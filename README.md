# HackerRank Orchestrate

Starter repository for the **HackerRank Orchestrate** 24-hour hackathon.

## Message Notification Router

Build an AI-powered system for WhatsApp that decides which messages deserve immediate attention, which should wait, and which should be muted.

The system must reason over multimodal messages, including text messages, image posters/screenshots, and voice notes.

WhatsApp is noisy. A user can receive family chats, society notices, school updates, co-worker messages, business account promotions, image posters, voice notes, and scams in the same message stream. Treating every message the same creates two bad outcomes: important messages get missed, and unwanted or risky messages interrupt the user.

Read [`problem_statement.md`](./problem_statement.md) for the full task spec, input/output schema, allowed values, and submission format.

---

## Repository Layout

```text
.
├── AGENTS.md                         # Rules for AI coding tools + transcript logging
├── problem_statement.md              # Full challenge statement
├── README.md                         # You are here
└── dataset/
    ├── messages.csv                  # Messages to route
    ├── output.csv                    # Blank submission template
    ├── sample_messages.csv           # Solved examples
    ├── users.csv                     # User notification behavior
    ├── groups.csv                    # Group metadata
    ├── group_members.csv             # User-group relationships
    ├── business_accounts.csv         # Business sender metadata
    ├── user_business_history.csv     # User-business history
    ├── message_history.csv           # Historical messages
    ├── message_events.csv            # User reactions to historical messages
    ├── images.csv                    # Image IDs and media file paths
    ├── voice_notes.csv               # Voice note IDs and media file paths
    ├── daily_notification_summary.csv
    └── media/
        ├── images/
        └── audio/
```

---

## What You Need to Build

For every row in `dataset/messages.csv`, produce one row in `output.csv` with:

| Column | Meaning |
|---|---|
| `message_id` | Incoming message ID |
| `action` | One of `notify`, `digest`, or `mute` |
| `message_type` | Best-fit message category |
| `reason` | Short human-readable explanation |
| `confidence` | Number from `0` to `1` |
| `evidence_message_ids` | Historical message IDs used as evidence; write `none` if there is no useful evidence |

Your system should make personalized decisions using the provided message, user, group, business, media, and historical interaction data.
For image and voice-note messages, `images.csv` and `voice_notes.csv` only provide file paths; your system should inspect the media files themselves.

---

## Suggested Workflow

1. Inspect `dataset/sample_messages.csv` to understand the expected output format.
2. Load `dataset/messages.csv` and all relevant context files.
3. Build your routing system using any approach: LLMs, retrieval, rules, classifiers, agents, or hybrids.
4. Write predictions to `output.csv`.
5. Evaluate your approach on the solved sample rows before submitting.

You may use any language or runtime. Python, JavaScript, and TypeScript are all reasonable choices.

---

## Getting Started

This repository ships a provider-neutral Python 3.11 CLI: standard-library `argparse` only, zero
runtime dependencies. There is no LLM/OCR/ASR integration or queue/broker wiring — media messages are
validated (file exists, resolves through the correct catalog) but their content evaluation is
explicitly deferred and stated as such in each record's `reason`, never guessed at.

### First-run commands

```bash
# Install project + dev dependencies (creates/updates .venv) using uv
uv sync

# Confirm the resolved interpreter satisfies requires-python = ">=3.11"
uv run python --version

# Run the full test suite
uv run pytest

# CLI help
uv run python code/main.py --help
```

No provider credentials, API keys, or network access are read or required. Only the participant-facing
files under `dataset/` (see Repository Layout above) are used or referenced; organizer-only files are
out of scope.

### CLI usage

Validate the dataset contract only (no output written):

```bash
uv run python code/main.py validate --dataset-path dataset
```

Run ingestion, validation, deterministic evaluation, and write `output.csv`:

```bash
uv run python code/main.py run --dataset-path dataset
```

By default `run` writes `output.csv` to the current working directory and refuses to overwrite an
existing file at that path (or an explicitly passed `--output-path`). Pass `--overwrite` to replace it
intentionally:

```bash
uv run python code/main.py run --dataset-path dataset --output-path output.csv --overwrite
```

Optional flags:

```bash
uv run python code/main.py run \
  --dataset-path dataset \
  --output-path output.csv \
  --policy-file policy.json \            # optional per-user action overrides (JSON)
  --routing-handoff-path handoff.jsonl \  # optional broker-neutral JSONL routing handoff
  --log-file router.log \                # optional application log file (in addition to stderr)
  --verbose \                             # more detailed diagnostics
  --overwrite                             # allow replacing an existing output/handoff target
```

Notes:

- The CLI never prints CSV/JSONL record content to stdout; stdout is reserved for `--help`. Diagnostics
  go to stderr and, if requested, `--log-file`.
- Invalid CLI usage (missing/unknown arguments) exits `2`. A dataset/policy/output contract failure
  exits non-zero with a concise, redacted diagnostic — never a Python traceback.
- `validate` never writes any output artifact. `run` performs input validation first; a fatal
  validation error stops the run before anything is written.
- If a requested output or handoff target already exists, `run` rejects before doing any evaluation or
  writing, unless `--overwrite` is passed.
- The optional routing handoff (`--routing-handoff-path`) is a broker-neutral JSONL file for a future
  queue processor. It never replaces `output.csv` and never contains raw message text, raw media
  content/IDs, or organizer-only labels — only safe, bounded, already-classified fields.
- This is a provider-neutral, offline evaluation: no image/voice content understanding (OCR/ASR/vision)
  is performed. Media messages are validated structurally and their content evaluation is reported as
  deferred in the record's `reason`, not fabricated.

---

## Requirements

Your solution must:

- be runnable from the terminal
- read the provided files from `dataset/`
- produce a valid `output.csv`
- include one prediction for every `message_id` in `dataset/messages.csv`
- not use organizer-only files or hardcoded labels

If you use API keys or secrets, read them from environment variables. Never hardcode secrets in the repo.

---

## Evaluation

Your `output.csv` will be compared against hidden ground-truth labels.

The scoring will consider:

- correctness of `action`
- correctness of `message_type`
- usefulness and consistency of `reason`
- whether `evidence_message_ids` point to relevant historical messages
- reasonable confidence calibration

Strong systems will combine retrieval, structured metadata, behavioral history, safety checks, OCR/ASR handling, and contextual reasoning.

---

## Chat Transcript Logging

This repo includes an [`AGENTS.md`](./AGENTS.md) file for AI coding tools. It asks compatible tools to append conversation summaries to:

| Platform | Path |
|---|---|
| macOS / Linux | `$HOME/hackerrank_orchestrate_august26/log.txt` |
| Windows | `%USERPROFILE%\hackerrank_orchestrate_august26\log.txt` |

Upload this log as your chat transcript at submission time. Do not paste secrets into the chat.

---

## Submission

Submit the following files as instructed by HackerRank:

1. **Code zip**: full runnable solution, prompts/configs, README, and any evaluation files.
2. **Predictions CSV**: final `output.csv` for all rows in `dataset/messages.csv`.
3. **Chat transcript**: the `log.txt` described above.

Before submitting, confirm:

- `output.csv` has one row per row in `dataset/messages.csv`.
- `output.csv` has the exact required columns in the exact required order.
- Your runnable code and setup instructions are included in `code.zip`.
