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

---

## Our Solution

A rule-based Message Notification Router. See [`PLANNING.md`](./PLANNING.md) for
architecture and [`TASK.md`](./TASK.md) for the build checklist.

### Setup (Windows + VS Code)

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install the Tesseract-OCR binary (required by pytesseract for image OCR)
#    Download the Windows installer from:
#    https://github.com/UB-Mannheim/tesseract/wiki
#    Default install path is usually:
#    C:\Program Files\Tesseract-OCR\tesseract.exe
#    If it's not automatically on PATH, set it explicitly in code/config.py:
#      TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# 4. faster-whisper (voice-note transcription) is a pure-pip install with no
#    extra binary needed on Windows. The first run downloads a small "tiny"
#    model (a few hundred MB) which is then cached locally for offline reuse.
```

### Running the pipeline

```powershell
python code\main.py --in dataset\messages.csv --out dataset\output.csv
```

Options:

- `--in` / `--out` — override input/output CSV paths (default to `dataset/messages.csv` / `dataset/output.csv`).
- `--rebuild-cache` — recompute OCR/ASR instead of reusing `.cache/media_text.json`.

### Evaluating against the solved samples (dev-only sanity check)

```powershell
python code\evaluation\score_against_samples.py
```

Prints `action`/`message_type` accuracy against `dataset/sample_messages.csv` and
lists mismatches for manual review. This file is style reference only — it is
never used to hardcode labels.

### Running tests

```powershell
pytest tests/
```

### Known limitations

- **Voice-note transcription requires `faster-whisper`.** In the sandboxed
  environment this solution was drafted in, `faster-whisper` couldn't be
  pip-installed (no network access), so voice-note messages fall back to
  routing on sender/context metadata alone (empty transcript). On a normal
  machine with internet access, `pip install -r requirements.txt` pulls in
  `faster-whisper` and voice notes are transcribed and reasoned over like any
  other text. Re-run `python code\main.py --rebuild-cache` after installing it
  to pick up real transcripts.
- **Rule-based, not ML-trained.** Message-type and action scoring use
  hand-tuned keyword patterns and weighted signals (see
  `code/decision/rules_engine.py` and `code/features/risk_signals.py`), not a
  trained classifier. This keeps the system fully offline and interpretable,
  but keyword coverage is inherently incomplete — content that doesn't match
  any known phrasing pattern falls back to a conservative default rather than
  a confident guess.
- **Ollama reasoner is optional and cosmetic only.** `code/decision/llm_reasoner.py`
  only rephrases the `reason` text when Ollama is detected running locally; it
  never influences `action`, `message_type`, or `confidence`, and is not wired
  into `main.py` by default.
- A repo-provided `AGENTS.md` file asks AI coding assistants to log full chat
  transcripts to a local file and gate work behind a typed agreement. That's
  between you and your AI tool of choice — this solution's code doesn't
  depend on it either way.

