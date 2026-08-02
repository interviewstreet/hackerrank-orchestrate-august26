# HackerRank Orchestrate

Message Notification Router for WhatsApp.

---

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Run
python3 code/main.py

# Evaluate
python3 code/evaluation/evaluate.py
```

**Output:** `dataset/output.csv`

---

## Create Submission ZIP

```bash
zip -r code.zip . \
  -x ".git/*" \
  -x "dataset/*" \
  -x "__pycache__/*" \
  -x ".pytest_cache/*" \
  -x "*.zip" \
  -x ".env" \
  -x "AGENTS.md" \
  -x "CLAUDE.md"
```

---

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

## GitHub Pages Deployment

This repository includes a project showcase website for GitHub Pages.

### Deploy the Website

1. **Commit the website files:**

   ```bash
   git add index.html style.css script.js favicon.svg robots.txt sitemap.xml assets/
   git commit -m "feat: add GitHub Pages project showcase"
   ```

2. **Push to the repository:**

   ```bash
   git push origin agentic-router
   ```

3. **Merge to main (after judging or when ready):**

   ```bash
   git checkout main
   git merge agentic-router
   git push origin main
   ```

4. **Enable GitHub Pages:**

   - Go to **Settings** → **Pages**
   - Under **Source**, select **Deploy from a branch**
   - Choose **main** branch and **/ (root)** folder
   - Click **Save**

5. **Access the website:**

   ```
   https://sanjay7127.github.io/hackerrank-orchestrate-august26/
   ```

### Website Files

| File | Purpose |
|------|---------|
| `index.html` | Main webpage |
| `style.css` | Dark theme, glassmorphism, animations |
| `script.js` | Scroll animations, counters, navigation |
| `favicon.svg` | Browser favicon |
| `robots.txt` | SEO crawling rules |
| `sitemap.xml` | SEO sitemap |
| `assets/` | SVG illustrations and icons |

The website does not expose source code, implementation details, or datasets.

---

## 🌐 Live Demo

The project showcase is available here:

**https://Sanjay7127.github.io/hackerrank-orchestrate-august26/**

This website includes:

- Project overview
- Multi-agent architecture
- Routing pipeline
- Context, Media, and Safety agents
- Evaluation pipeline
- Tech stack
- Submission highlights

**Note:**
This website is a showcase only. The official HackerRank submission consists of the code package, generated predictions, and chat transcript as required by the competition.
