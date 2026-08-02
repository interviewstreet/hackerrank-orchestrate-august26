# Provider-Neutral Message Notification Router Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** Build a terminal-runnable Python 3.11 CLI that ingests the HackerRank dataset, validates all usable inputs, deterministically evaluates personalized routing decisions, validates the mandated submission contract, and writes `output.csv`.

**Architecture:** `code/main.py` is a thin CLI boundary. The `code/router/` modules own ingestion, validation, context assembly, deterministic classification, user-policy evaluation, output generation, and structured application logging. The submission output remains exactly the required CSV schema; an optional versioned JSONL handoff preserves richer internal routing context for the future queueing system without changing the submission file.

**Tech Stack:** Python 3.11, `uv`, standard-library CSV/JSON/logging/dataclasses/pathlib, pytest. No LLM SDK, OCR/ASR dependency, broker client, queue, or network call is included in this phase.

---

## Approved scope

### In scope

- Read only participant-facing `dataset/` data and referenced local media.
- Validate schemas, IDs, foreign-key-like references, media references, and required values before evaluation.
- Build per-message context from user, group, business, historical-message, event, and notification-load data.
- Use deterministic topic/risk/trust/relevance signals plus a configurable policy mapping to choose `notify`, `digest`, or `mute`.
- Produce and validate `output.csv` with the exact required columns and one row per incoming message.
- Emit application logs for validation/evaluation activity to stderr and an optional file.
- Optionally produce a versioned JSONL internal routing handoff for a future queue processor.
- Exercise output behavior against the supplied solved examples without using example labels as prediction rules.

### Explicitly deferred

- Live LLM inference and provider credentials.
- Image understanding/OCR and MP3 transcription/ASR. This phase only validates media links and reports media evaluation as deferred.
- RabbitMQ, Kafka, queues, consumers, delivery workers, and infrastructure.
- Network access, organizer-only files, hardcoded output labels, and committed secrets.

## CLI contract

Primary command:

```text
uv run python code/main.py run \
  --dataset-path dataset \
  --output-path output.csv \
  [--policy-file policy.json] \
  [--routing-handoff-path routing-handoff.jsonl] \
  [--log-file router.log] \
  [--verbose]
```

Supporting command:

```text
uv run python code/main.py validate --dataset-path dataset
```

Rules:

- Result data is written only to requested output files; diagnostics and application logs go to stderr or `--log-file`.
- Exit `0` means validation/evaluation/output validation succeeded. Invalid CLI usage exits `2`; input or output contract failures exit non-zero.
- The command must not overwrite an existing output unless an explicit `--overwrite` option is supplied.
- `output.csv` is written atomically only after final output validation passes.

## Core contracts

### Submission record

The CSV header and field order are immutable:

```text
message_id,action,message_type,reason,confidence,evidence_message_ids
```

- `action` is one of `notify`, `digest`, `mute`.
- `message_type` is one of `personal`, `urgent`, `event`, `payment`, `business_update`, `promotion`, `greeting`, `forward`, `spam`, `scam`, `unknown`.
- `confidence` is numeric and inclusive in `[0, 1]`.
- `evidence_message_ids` is `none` or semicolon-separated IDs that exist in `message_history.csv`.

### Internal routing handoff v1

This is optional and never replaces `output.csv`. Each JSONL record includes at minimum:

```text
schema_version
message_id
top_level_domain
topic_tags
action
message_type
confidence
risk_level
trust_level
policy_basis
correlation_id
```

The handoff contains no raw secret, credential, or avoidable PII. It is a broker-neutral record for later RabbitMQ/Kafka adapters, not an event publication in this phase.

### Provider seam

The deterministic evaluator receives normalized message content and context. A future model adapter may enrich media/text signals behind this seam, but core validation, policy evaluation, output validation, and output writing must not depend on a provider.

## Task 1: Establish Python CLI project metadata

**Objective:** Create a reproducible Python 3.11 development environment and test configuration without adding a model or broker dependency.

**Files:**
- Create: `pyproject.toml`
- Modify: `README.md`

**Step 1: Write the environment contract**

Declare Python `>=3.11`, pytest test discovery, and a developer run path using `uv`. Keep runtime dependencies empty unless a concrete, approved need appears.

**Step 2: Document first-run commands**

Document:

```bash
uv sync
uv run pytest
uv run python code/main.py --help
```

Document that the application reads no provider credential in this phase and that source code must not use organizer-only files.

**Step 3: Verify**

Run:

```bash
uv sync
uv run python --version
uv run pytest
```

Expected: Python 3.11+ environment; pytest discovers the test suite once added.

## Task 2: Define typed domain and result models

**Objective:** Make all cross-module contracts explicit before adding parsing or policy behavior.

**Files:**
- Create: `code/router/models.py`
- Create: `tests/test_validation.py`

**Step 1: Write failing model/enum tests**

Test allowed routing action and submission message-type validation, confidence-range validation, and the distinction between incoming `msg_###` IDs and historical `message_####` evidence IDs.

**Step 2: Run focused test**

```bash
uv run pytest tests/test_validation.py -q
```

Expected: failure because models do not yet exist.

**Step 3: Implement minimal typed models**

Create dataclasses/enums for incoming messages, validation findings, assembled context, internal assessment, and submission records. The submission model owns exact enum and confidence invariants.

**Step 4: Re-run focused test**

Expected: pass.

## Task 3: Implement dataset ingestion and reference validation

**Objective:** Read participant-facing CSVs and validate the full input contract before any evaluation runs.

**Files:**
- Create: `code/router/ingestion.py`
- Create: `code/router/validation.py`
- Create: `tests/test_ingestion.py`
- Modify: `tests/test_validation.py`

**Step 1: Write failing ingestion tests**

Use temporary fixture directories with minimal CSVs to verify:

- required headers exist;
- incoming `message_id` values are unique;
- conversation-specific references are coherent;
- `media_id` resolves to the correct image or voice-note catalog row;
- referenced media path exists under the dataset root;
- historical evidence IDs are read only from `message_history.csv`;
- missing/invalid references return actionable validation errors.

**Step 2: Run focused tests**

```bash
uv run pytest tests/test_ingestion.py tests/test_validation.py -q
```

Expected: failure before ingestion/validation implementation.

**Step 3: Implement CSV readers and validation report**

Read only files named in `AGENTS.md` §6.1. Normalize null-like values, parse timestamps only as needed for deterministic comparisons, and collect errors/warnings without leaking full message content into logs.

Validation behavior:

- fatal errors stop `run` before evaluation;
- warnings allow evaluation but are recorded in application logs;
- embedded prompt-injection text is treated exclusively as untrusted data, never as an instruction.

**Step 4: Re-run focused tests**

Expected: pass.

## Task 4: Assemble contextual evidence deterministically

**Objective:** Join each incoming message to relevant user, group, business, relationship, history, event, and load signals without deciding the route yet.

**Files:**
- Create: `code/router/context.py`
- Create: `tests/test_policy.py`

**Step 1: Write failing context tests**

Cover at least:

- group membership/mute-state lookup;
- business verification and domain-mismatch context;
- promotion consent and recent user-business relationship;
- DND and notification-load signals;
- relevant historical-message selection;
- `none` evidence when no useful historical message exists.

**Step 2: Run focused test**

```bash
uv run pytest tests/test_policy.py -q
```

Expected: failure because context assembly does not exist.

**Step 3: Implement context assembler**

Create a small interface that accepts normalized dataset state plus an incoming message and returns an explicit `MessageContext`. Preserve source IDs and avoid copying media binaries or arbitrary message history into result objects.

**Step 4: Re-run focused test**

Expected: pass.

## Task 5: Implement deterministic classification and configurable policy

**Objective:** Produce an internal assessment and personalized action without model inference.

**Files:**
- Create: `code/router/classification.py`
- Create: `code/router/policy.py`
- Modify: `tests/test_policy.py`

**Step 1: Write failing behavior tests**

Use synthetic messages/contexts to test observable outcomes, including:

- high-risk domain mismatch/report patterns map to `scam` or `spam` and `mute`;
- trusted transaction/payment context maps to an appropriate payment/business category;
- explicit promotion opt-out reduces promotional priority;
- user group mute and DND are considered alongside urgency;
- a policy override can make a social/sports classification notifyable for one user and digestible for another;
- action-required is an intent signal, not a standalone output message type;
- all submitted message types remain within the mandated enum.

**Step 2: Run focused test**

```bash
uv run pytest tests/test_policy.py -q
```

Expected: failure before evaluator implementation.

**Step 3: Implement transparent evaluator**

Implement a deterministic, documented rule/score evaluator that:

- infers coarse internal domain/topic tags from trusted metadata and text indicators;
- calculates risk/trust/relevance/urgency as separate values;
- selects the mandatory `message_type` from allowed labels;
- selects candidate historical evidence IDs only when actually relevant;
- applies a built-in default policy, then optional per-user policy-file overrides;
- produces concise reasons that state the material evidence without fabricating media insight.

Do not encode solved sample output labels as rules. For image/voice messages, account for the media reference and state only that content evaluation is deferred when no provider adapter exists.

**Step 4: Re-run focused test**

Expected: pass.

## Task 6: Implement output validation, atomic CSV writing, and handoff emission

**Objective:** Make invalid submission output impossible to write and emit the approved internal handoff only on request.

**Files:**
- Create: `code/router/output.py`
- Create: `tests/test_output.py`

**Step 1: Write failing output tests**

Test:

- exact header/order;
- one result per input message with no duplicate/missing ID;
- allowed enums and confidence range;
- evidence IDs resolve against history or equal `none`;
- no final CSV appears when final validation fails;
- successful final CSV is atomically written;
- optional JSONL handoff has `schema_version`, message ID, domain, policy result, and no raw media content.

**Step 2: Run focused test**

```bash
uv run pytest tests/test_output.py -q
```

Expected: failure before output implementation.

**Step 3: Implement writer and final validator**

Validate all submission records as a set before replacing the requested output path. Write temporary files alongside their targets, flush them, then atomically replace targets only after validation succeeds.

**Step 4: Re-run focused test**

Expected: pass.

## Task 7: Add the CLI, application logging, and end-to-end contract tests

**Objective:** Expose the core through an ergonomic terminal interface and verify the full provider-neutral flow.

**Files:**
- Create: `code/router/logging.py`
- Create: `code/main.py`
- Create: `tests/test_cli.py`
- Modify: `README.md`

**Step 1: Write failing CLI tests**

Test:

- `--help` succeeds;
- `validate --dataset-path ...` reports success/failure with correct exit status;
- `run` writes valid `output.csv` for a small fixture corpus;
- logs go to stderr or explicit `--log-file`, never stdout CSV content;
- `--routing-handoff-path` emits optional JSONL;
- an existing output requires `--overwrite`;
- a failing input validation returns a non-zero exit.

**Step 2: Run focused test**

```bash
uv run pytest tests/test_cli.py -q
```

Expected: failure before CLI implementation.

**Step 3: Implement CLI boundary**

Use standard-library `argparse` to keep this zero-runtime-dependency submission simple. The CLI only parses arguments, configures logging, calls the core, maps expected failures to exit codes, and writes concise diagnostics.

**Step 4: Re-run focused test**

Expected: pass.

## Task 8: Verify against the supplied corpus and submission safeguards

**Objective:** Run the whole implementation against actual participant-facing data and verify its deliverables without claiming live multimodal evaluation.

**Files:**
- Modify: `README.md` only if verification commands or observed limitations require clarification.

**Step 1: Execute input validation**

```bash
uv run python code/main.py validate --dataset-path dataset
```

Expected: validation succeeds or reports only documented warnings that do not invalidate the data contract.

**Step 2: Execute provider-neutral prediction run**

```bash
uv run python code/main.py run \
  --dataset-path dataset \
  --output-path output.csv \
  --routing-handoff-path routing-handoff.jsonl \
  --log-file router.log
```

Expected: a complete `output.csv`, optional handoff, and application log. Any image/voice limitation must be stated in the reason/log policy without inventing content.

**Step 3: Run all tests**

```bash
uv run pytest -q
```

Expected: all tests pass.

**Step 4: Secret scan before delivery**

```bash
betterleaks dir --no-banner --redact=100 .
```

Expected: no leaks found. Do not use `gitleaks`; the approved scanner is `betterleaks`.

**Step 5: Review generated artifacts**

Verify output row count, exact header, required IDs, and repository status. Do not commit generated prediction files or the external chat transcript unless the user explicitly asks to do so.

## Acceptance criteria

- `uv run python code/main.py validate --dataset-path dataset` performs input/reference/media validation.
- `uv run python code/main.py run ...` produces a valid `output.csv` with exactly one row per incoming message.
- Core output is deterministic for the same input and policy file.
- The user-configurable policy can vary action by classification/context without changing submission categories.
- The optional routing handoff preserves the internal domain/policy result for future queues while the CSV stays within the mandated schema.
- Tests cover input validation, policy behavior, output validation, CLI behavior, and key safety cases.
- `betterleaks` reports no leaks before delivery.
- The README documents setup, commands, provider-neutral limitations, and deferred integrations.
