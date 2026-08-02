# PLANNING.md — Message Notification Router (HackerRank Orchestrate)

> Read this file at the start of every new AI-assistant conversation before writing code.
> This is the single source of truth for architecture, scope, and constraints.

---

## 1. Project Vision

Build a system that reads every row in `dataset/messages.csv` and, for each message,
decides:

- **`action`** — `notify` / `digest` / `mute`
- **`message_type`** — `personal / urgent / event / payment / business_update / promotion / greeting / forward / spam / scam / unknown`
- **`reason`** — short human-readable justification
- **`confidence`** — 0–1
- **`evidence_message_ids`** — semicolon-separated `message_history.csv` IDs, or `none`

Output must match `dataset/output.csv`'s schema exactly and cover every `message_id` in
`dataset/messages.csv`. This is the **only hard grading artifact**; everything else in this
plan exists to make that file as accurate as possible.

**Judging criteria to optimize for (in this order of leverage):**
1. Correctness of `action` (biggest weight — this is the core decision)
2. Correctness of `message_type`
3. Reason quality/consistency (must read like a person explaining the call, referencing the *actual* signal used)
4. Evidence relevance (must genuinely be related historical messages, not random IDs)
5. Confidence calibration (high confidence only when signals agree; hedge when signals conflict)

---

## 2. Environment & Constraints

| Item | Decision |
|---|---|
| OS | Windows |
| IDE | VS Code |
| Language | Python 3.11+ |
| Backend/demo framework | Flask (optional dashboard layer, NOT the graded artifact) |
| LLM API access | **None available** — solution must run fully offline / free |
| Reasoning engine | Rule-based scoring engine (primary) + optional local LLM via **Ollama** if installed (fallback: pure rules) |
| OCR (image posters/screenshots) | `pytesseract` + Pillow (requires Tesseract-OCR binary installed on Windows — document install steps) |
| ASR (voice notes) | `faster-whisper` (`tiny`/`base` model, CPU, pure-pip install, no external binary needed) — preferred over `vosk`/`openai-whisper` for Windows-friendliness and no ffmpeg-only hard dependency issues |
| Data handling | `pandas` for all CSV joins/lookups |
| Text similarity / evidence retrieval | `scikit-learn` TF-IDF + cosine similarity (offline, no downloads) or `rapidfuzz` for lightweight fuzzy match |
| Secrets | None required for the core pipeline. If Ollama or any optional API is wired in, key/URL must come from `.env` / environment variables — never hardcoded |
| Must NOT do | Hardcode ground-truth labels, use organizer-only files, call paid APIs without a key the judge doesn't have |

**Why no cloud LLM:** No API key is available for this run. The plan is designed so a cloud
LLM (OpenAI/Anthropic/etc.) can be dropped in later as a drop-in "reasoner" module without
touching the rest of the pipeline — but the system must score well on rules + local models
alone, since that's what will actually run at submission time.

---

## 3. High-Level Architecture

```
                        ┌─────────────────────┐
                        │   dataset/*.csv      │
                        │   dataset/media/*     │
                        └─────────┬────────────┘
                                  │
                     ┌────────────▼─────────────┐
                     │  1. Data Loader           │
                     │  (pandas, indexed joins)  │
                     └────────────┬─────────────┘
                                  │
                     ┌────────────▼─────────────┐
                     │  2. Media Processor       │
                     │  OCR (images) / ASR (voice)│
                     │  → normalized message_text │
                     │  (cached to disk, .cache/) │
                     └────────────┬─────────────┘
                                  │
                     ┌────────────▼─────────────┐
                     │  3. Feature Extractor     │
                     │  sender trust, group state,│
                     │  business verification,   │
                     │  quiet hours, repetition,  │
                     │  scam/keyword signals,     │
                     │  daily load                │
                     └────────────┬─────────────┘
                                  │
                     ┌────────────▼─────────────┐
                     │  4. Evidence Retriever    │
                     │  TF-IDF/fuzzy match against│
                     │  message_history.csv per   │
                     │  user/sender/business      │
                     └────────────┬─────────────┘
                                  │
                     ┌────────────▼─────────────┐
                     │  5. Decision Engine       │
                     │  rule-scorer (primary) +   │
                     │  optional local-LLM re-rank│
                     │  → action, type, reason,   │
                     │    confidence              │
                     └────────────┬─────────────┘
                                  │
                     ┌────────────▼─────────────┐
                     │  6. Output Writer         │
                     │  → dataset/output.csv      │
                     └────────────┬─────────────┘
                                  │
                     ┌────────────▼─────────────┐
                     │  7. Evaluator (dev-only)  │
                     │  score vs sample_messages  │
                     └───────────────────────────┘

        (Optional, non-graded) 8. Flask Review Dashboard
        — lets us click through predictions + evidence during the demo
```

### Module → File Map (target `code/` layout)

```
code/
├── main.py                    # CLI entrypoint: python main.py --in dataset/messages.csv --out dataset/output.csv
├── config.py                  # paths, thresholds, weights (single place to tune)
├── data/
│   ├── loader.py               # load_all_csvs(), builds joined lookup tables
│   └── schemas.py               # column constants, allowed-value enums
├── media/
│   ├── ocr.py                   # image → text via pytesseract
│   ├── asr.py                   # voice note → text via faster-whisper
│   └── cache.py                 # on-disk cache keyed by media_id (avoid recompute)
├── features/
│   ├── sender_trust.py          # business verification/reports/domain age, group role
│   ├── recipient_state.py       # quiet hours, daily load, user engagement history
│   ├── repetition.py             # duplicate/near-duplicate detection vs message_history
│   └── risk_signals.py           # scam/phishing/urgency keyword & pattern rules
├── retrieval/
│   └── evidence.py               # TF-IDF/fuzzy similarity → evidence_message_ids
├── decision/
│   ├── rules_engine.py           # deterministic scoring → action/type/confidence
│   ├── llm_reasoner.py           # optional: local LLM (Ollama) reason/confidence refinement
│   └── policy.py                 # tie-break + safety-override logic (mute always wins on scam)
├── output/
│   └── writer.py                  # writes dataset/output.csv in exact required schema
├── evaluation/
│   └── score_against_samples.py   # compares output vs sample_messages.csv (dev sanity check)
└── app/                            # OPTIONAL Flask demo, not required for grading
    ├── server.py                   # Flask app: view predictions, replay reasoning per message
    └── templates/
```

`code/evaluation/` already exists as an empty folder in the starter repo — reuse it for
`score_against_samples.py`.

---

## 4. Data Model Notes (from dataset inspection)

- `messages.csv` (264 rows) — the file we must route. Columns match the input schema exactly.
- `sample_messages.csv` (70 solved rows) — **style reference only**, not training data to hardcode against. Use to calibrate reason tone and confidence ranges, and as a lightweight regression check.
- `users.csv` — quiet hours (`do_not_disturb_window`), 30-day opens/replies/dismissals/reports → engagement/annoyance baseline per user.
- `groups.csv` + `group_members.csv` — group type (family/society/school/work), role, mute state, per-user read/reply/dismiss history in that group.
- `business_accounts.csv` — verification flag, official vs. actually-used domain (mismatch = phishing signal), account age, reports/30d — core scam/promo signal source.
- `user_business_history.csv` — has this user actually transacted/opted in with this business (legit context vs. cold spam).
- `message_history.csv` + `message_events.csv` — past messages and how the user reacted (opened/replied/dismissed/muted/reported) → repetition detection + evidence source + implicit label signal ("this sender's messages are always dismissed").
- `images.csv` / `voice_notes.csv` — file paths only; **must actually open the media files** in `dataset/media/` and extract text/transcript, not just treat them as opaque.
- `daily_notification_summary.csv` — user's notification load that day (affects digest vs. notify threshold — don't over-notify an already-saturated user).
- `output.csv` — blank template defining exact column order to match.

---

## 5. Decision Logic Principles (policy, refine during build)

1. **Safety override is absolute**: if risk signals (domain mismatch, unverified sender + payment/urgency language, high report count, classic scam patterns) fire, action = `mute`, message_type = `scam` or `spam`, regardless of sender trust otherwise.
2. **Personalization over global rules**: same message text can be `notify` for one user and `digest`/`mute` for another based on that user's relationship to the sender/group/business and their engagement history.
3. **Muted group ≠ auto-mute**: a muted family group can still contain a direct @mention or urgent content — check content, not just container state.
4. **Repetition dampens urgency**: near-duplicate promo/greeting patterns the user has historically ignored/dismissed → `digest` or `mute`, not `notify`, even if superficially "important-sounding."
5. **Respect load & quiet hours**: within do-not-disturb window or high daily load, raise the bar for `notify` unless content is genuinely urgent/safety-critical.
6. **Confidence reflects signal agreement**: high confidence only when multiple independent signals agree (e.g., verified business + user has active order + non-promotional tone). Conflicting signals → mid confidence + hedged reason.
7. **Evidence must be real**: only cite `message_history.csv` IDs that are plausibly related (same sender/business/group, similar content) — never fabricate IDs.

---

## 6. Golden Rules (from team workflow doc, applied to this repo)

- Manage the project via `PLANNING.md` (this file) and `TASK.md` — keep both updated as we go.
- Keep files under ~500 lines; split into modules per the file map above.
- One task per AI-assistant message; don't bundle unrelated fixes.
- Test early: every module in `features/`, `retrieval/`, `decision/` gets a small Pytest file under `tests/` mirroring the structure, with 1 expected-use, 1 edge case, 1 failure case.
- Never hardcode secrets; `.env` + environment variables only, even though nothing is required for the base pipeline.
- Update `README.md` / `TASK.md` after every meaningful change.
- Start a fresh AI conversation if a thread gets long/unproductive; re-anchor with this file.

---

## 7. Definition of Done (for submission)

- [ ] `python code/main.py` runs from a clean checkout on Windows + VS Code terminal and produces `dataset/output.csv`.
- [ ] `output.csv` has exact columns/order: `message_id,action,message_type,reason,confidence,evidence_message_ids`.
- [ ] One row per `message_id` in `messages.csv`, no duplicates, no missing rows.
- [ ] All `action`/`message_type` values are from the allowed enums.
- [ ] Media messages (`image`/`voice`) are actually opened and transcribed/OCR'd, not skipped.
- [ ] `evaluation/score_against_samples.py` run against `sample_messages.csv` and results reviewed before final submission.
- [ ] No organizer-only files or ground-truth labels referenced/hardcoded.
- [ ] `README.md` has setup + run instructions a judge can follow on a clean machine.
- [ ] `code.zip` + final `output.csv` + `log.txt` chat transcript packaged per submission instructions.
