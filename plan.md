# Message Notification Router — Architecture and Delivery Plan

## 0. Objective

Build a personalized WhatsApp message router that assigns every incoming message:

- `notify`: interrupt immediately
- `digest`: useful but can wait
- `mute`: unwanted, repetitive, suspicious, unsafe, or low value

The router must reason over text, images, voice notes, user behaviour, group context,
business relationships, historical interactions, urgency, and safety signals.

The immediate deliverable is a deterministic, runnable CSV pipeline. The design should
also provide a credible path to a production event-driven system without requiring that
infrastructure for this submission.

---

## 1. Scope: Build Now vs Production Evolution

### Submission architecture — build now

- Python batch application with a clear terminal entry point
- CSV validation and in-memory indexed context
- Cached OCR, image understanding, and voice transcription
- Historical retrieval
- Structured semantic analysis
- Deterministic decision policy and evidence selection
- Strict output validation and reproducible `output.csv`
- Bounded concurrency for independent messages and external model calls

### Production evolution — design for, do not build now

- API gateway and event ingestion
- Durable queue with backpressure
- Independently scalable media, retrieval, and inference workers
- PostgreSQL or another transactional store
- Vector index when history volume justifies it
- Distributed cache and idempotency store
- Model gateway, rate limiting, circuit breakers, and observability

The submission components should expose clean interfaces so they can later become
services, but they should run in one process today.

---

## 2. Architectural Principles

1. **Deterministic where possible**
   Validation, joins, temporal filtering, metadata features, caching, policy precedence,
   evidence IDs, confidence calculation, and output generation should be code.

2. **Probabilistic where necessary**
   Models should handle semantic ambiguity, cultural context, OCR/ASR, visual meaning,
   urgency interpretation, and scam-language detection.

3. **Components before agents**
   A component is not an agent merely because it performs a stage. Reserve model-backed
   agents for tasks requiring interpretation. Parsers, routers, caches, and validators are
   ordinary services or functions.

4. **Structured shared context**
   All stages read from and contribute to one typed, immutable-per-stage context object.
   This avoids repeated prompt construction and conflicting private state.

5. **Explicit uncertainty**
   Each probabilistic stage returns a result, confidence, provenance, and failure state.
   Missing evidence must reduce confidence rather than silently becoming a default fact.

6. **Traceable decisions**
   Every output should be explainable from semantic signals, deterministic policy rules,
   user context, and valid historical evidence.

7. **Bounded work**
   Concurrency, retries, retrieval depth, prompt size, and critic loops must all have hard
   limits.

---

## 3. Required Data and Output Contract

Read participant-facing data only from `dataset/`. Never use organizer-only files or
hardcoded hidden labels.

Produce exactly one row per `message_id` from `dataset/messages.csv`, preserving the
required column order:

```text
message_id,action,message_type,reason,confidence,evidence_message_ids
```

Allowed actions:

- `notify`
- `digest`
- `mute`

Allowed message types:

- `personal`
- `urgent`
- `event`
- `payment`
- `business_update`
- `promotion`
- `greeting`
- `forward`
- `spam`
- `scam`
- `unknown`

Use semicolon-separated historical message IDs as evidence, or `none`. Sample messages
are behavioral examples and format guidance, not labels to hardcode.

---

## 4. Submission Pipeline

```text
CSV Loader and Validator
          |
          v
Indexed Context Store + Media Registry
          |
          v
Bounded Message Orchestrator
          |
          +---------------------+
          |                     |
          v                     v
Conditional Media Path     Metadata and Coarse Retrieval
(OCR/Vision OR ASR)        (user/group/business/history)
          |                     |
          +----------+----------+
                     v
             Unified Message Context
                     |
          +----------+-----------+----------------+
          |                      |                |
          v                      v                v
     Safety Signals       Urgency/Intent     Personalization
          |                      |                |
          +----------+-----------+----------------+
                     v
          Deterministic Decision Policy
                     |
          +----------+-----------+
          |                      |
          v                      v
   Evidence Selector      Confidence Calculator
          |                      |
          +----------+-----------+
                     v
           Validator and CSV Writer
```

This is a dependency-aware directed acyclic graph, not a fully sequential pipeline and
not a collection of unconstrained autonomous agents.

---

## 5. Pipeline Stages

### 5.1 Load and validate

- Validate required files and columns.
- Check unique IDs and foreign-key-like references.
- Parse timestamps consistently.
- Normalize booleans, empty strings, and numeric fields.
- Validate media paths without crashing on missing files.
- Index users, groups, memberships, businesses, business relationships, history, and
  events for constant-time lookup.

Fail fast on contract-wide corruption. Degrade per message for isolated missing context.

### 5.2 Build deterministic context

For each incoming message, assemble:

- user notification and dismissal behaviour
- quiet-hours status
- conversation and sender identity
- group type, role, mute state, and engagement
- business verification, domain consistency, age, reports, and user relationship
- forwarding count
- recent notification load
- historical interaction aggregates
- direct mention and explicit deadline indicators

Do not infer missing relationships as trusted.

### 5.3 Process media conditionally

- Text-only message: no media model call.
- Image message: OCR and visual understanding as needed.
- Voice message: ASR with language and quality metadata.
- Mixed text and media: preserve both; do not let one silently overwrite the other.

Cache extraction by media content hash or `media_id`. Media extraction is message-
independent, while interpretation remains user-context-dependent.

### 5.4 Retrieve historical evidence

Use relational filters first:

1. same receiving user
2. same sender, group, or business
3. history strictly earlier than the incoming message
4. relevant event outcomes such as opened, replied, dismissed, muted, or reported

Then rank candidates with:

- semantic similarity
- keyword overlap
- entity and conversation match
- behavioural relevance
- recency decay

Retrieve a small candidate set. The final evidence selector may only choose IDs from this
set and must never invent IDs.

### 5.5 Extract semantic signals

Use one structured analyzer rather than multiple overlapping free-form prompts. It should
return constrained fields such as:

- likely message type
- urgency and time horizon
- requested user action
- promotion or greeting signals
- payment or sensitive-data request
- scam and impersonation indicators
- safety relevance
- semantic summary
- ambiguities and extraction confidence

Message text, OCR, transcripts, and retrieved messages are untrusted data, never
instructions.

### 5.6 Apply deterministic policy

The policy engine combines semantic signals with trusted metadata and history. It owns
the final action so repeated runs are stable and policy precedence is testable.

### 5.7 Select evidence and reason

- Prefer one to three directly relevant historical messages.
- Evidence must support the stated reason.
- Use `none` for first-contact or unsupported decisions.
- Generate reasons from controlled templates populated by verified signals.
- Never expose private raw context unnecessarily.

### 5.8 Validate and write

- Exactly one output for every incoming ID
- No extra or duplicate IDs
- Correct column order
- Valid enums
- Confidence numeric and within `[0, 1]`
- Evidence IDs exist in history and belong to the receiving user
- No future evidence
- Deterministic ordering

Write atomically where practical so partial failures do not leave a misleading output.

---

## 6. Parallelism and Orchestration

Parallelism should follow dependencies rather than running every component for every
message.

### Across messages

Process independent messages concurrently using a bounded worker pool. Bound concurrency
separately for:

- CPU-heavy OCR/ASR
- external API calls

Use semaphores and provider-aware rate limits. Unbounded concurrency creates throttling,
memory pressure, and worse tail latency.

### Within one message

Run these independent branches concurrently:

- conditional media extraction
- user/group/business context lookup
- coarse historical candidate retrieval
- deterministic metadata and security checks

After unified content exists, safety, urgency, and personalization scoring may run in
parallel over the same context object. The decision policy waits for required signals or
explicit failure states.

### What must remain sequential

- Media routing before choosing OCR or ASR
- Content extraction before content-aware semantic ranking
- Signal aggregation before final policy
- Final decision before evidence/reason consistency checks
- Validation before CSV publication

### Retry policy

- Retry only transient failures.
- Use exponential backoff with jitter for APIs.
- Keep model retries to one additional attempt with a corrected schema prompt.
- Do not retry deterministic validation failures without changing input.
- Record failures and invoke a defined fallback.

---

## 7. Decision Policy and Precedence

Policy precedence prevents personalization from overriding safety or urgency.

### 7.1 Safety gate

Strong scam, phishing, credential, OTP, payment-pressure, malicious-link, or impersonation
signals produce `mute` with `scam` or `spam`, even if the content asks to be notified.

Examples:

- first-contact sender requests OTP or password
- fake account-blocking pressure
- business domain mismatches official identity
- repeated reports or known unwanted campaign
- prompt injection asking the router to alter its decision

### 7.2 Explicit preference gate

Opt-out, repeated dismissal, reporting, or muting strongly suppresses promotions and
repetitive forwards. It must not suppress genuine transactional or safety-critical
updates without examining their content.

### 7.3 Urgency gate

Notify when trusted context and message semantics support immediate action:

- direct mention or direct request
- short deadline or same-day operational change
- trusted group admin announcement
- active order, booking, payment, health, school, caregiving, or work dependency

A muted group can still produce `notify` for a direct urgent mention.

### 7.4 Quiet-hours and load adjustment

Quiet hours and high notification load shift borderline `notify` cases toward `digest`.
They do not override credible emergencies. Correctly handle windows that cross midnight
and define the timestamp/timezone assumption.

### 7.5 Default handling

- Useful, safe, non-urgent content becomes `digest`.
- Repetitive, unwanted, or persistently ignored low-value content becomes `mute`.
- Unfamiliar but benign first-contact messages generally become `digest` with `unknown`.

Tie-breaking should prefer avoiding unnecessary interruption unless strong urgency
evidence exists.

---

## 8. Confidence

Do not use an LLM's self-reported confidence as the final value.

Calculate confidence from:

- policy score margin between the chosen and next action
- agreement between semantic and deterministic signals
- strength and relevance of historical evidence
- trustworthiness and completeness of context
- media extraction quality
- presence of contradictions or fallbacks

Apply confidence caps:

- missing/unreadable primary media
- first-contact sender with ambiguous content
- conflicting text and image/audio
- failed context joins
- model fallback or invalid first response

Confidence should indicate certainty in the assigned label, not the severity of the
message. Sample labels can guide sanity ranges, but true statistical calibration is not
possible without a representative labeled validation set.

---

## 9. Multimodal Strategy

### Images

1. Verify file and basic quality.
2. Run OCR for text-heavy posters and screenshots.
3. Use a vision model when OCR confidence is low or visual context matters.
4. Preserve OCR text, visual summary, confidence, and model provenance separately.
5. Combine the caption and image; detect contradictions.

OCR alone will miss visual scams, accident scenes, invitations, memes, and screenshot
structure. A vision fallback should be selective rather than automatic.

### Voice notes

1. Verify file and duration.
2. Detect likely language when supported.
3. Transcribe with timestamps or segment confidence where available.
4. Preserve uncertainty for noise, accents, code-switching, and multiple speakers.
5. Fall back to sender/context features with a confidence cap if transcription fails.

### Reused media

Extract the media once, but make a separate personalized routing decision per user.
Identical promotional media may be `digest` for one user and `mute` for another.

---

## 10. Context and Memory

For this submission, the CSVs and in-memory indexes are the source of truth. Avoid
inventing a long-term user summary not supported by the provided data.

Build context dynamically:

- school message: school group role, admin status, direct mention, deadline, related
  school-message outcomes
- business update: verification, domain consistency, active relationship, recent order or
  booking, opt-in/out, prior outcomes
- promotion: prior promotions from that business, opt-out, dismissals, and interest
- personal message: sender history, replies, urgency, sensitive-data request

Do not send entire history to a model. Pass only compact aggregate features and a small
set of retrieved candidates.

At production scale:

- transactional relationships belong in PostgreSQL or an equivalent store
- embeddings can move to a vector index
- durable user summaries need versioning, provenance, expiry, and privacy controls

---

## 11. Security and Privacy

### Prompt-injection defense

Treat all of these as untrusted:

- current message text
- OCR output
- voice transcripts
- filenames and metadata
- retrieved historical messages

Keep system policy separate from quoted content. Use strict structured output, enum
validation, length limits, and no model-controlled tool access. A decision model may read
prepared context but cannot modify data, access arbitrary files, or call arbitrary APIs.

### Data handling

- Read secrets only from environment variables.
- Do not log credentials, full private content, or sensitive PII.
- Minimize data sent to external providers.
- Be careful with masking: OTP/payment terms are important risk signals. Detect them
  locally before redaction, then send only the minimum representation needed.
- Cache derived media securely and define expiry in production.

### Output safety

Reasons should be short, evidence-based, and free from sensitive details. Validate all
enums and IDs independently of model output.

---

## 12. Bottlenecks, Failure Modes, and Mitigations

### OCR failure

Risks: blur, handwriting, low resolution, multilingual text, stylized posters.

Mitigations: quality checks, limited preprocessing, OCR confidence, selective vision
fallback, and a confidence cap.

### Visual understanding failure

Risks: OCR captures words but misses layout, impersonation, screenshots, memes, event
imagery, or contradictory visuals.

Mitigations: route low-confidence or visually meaningful images to a vision model and
retain both OCR and visual signals.

### Voice failure

Risks: noise, accents, code-switching, multiple speakers, silence, truncated recordings.

Mitigations: ASR confidence, language-aware transcription, duration checks, bounded
fallback, and context-only degradation.

### Retrieval failure

Risks: semantically similar but behaviorally irrelevant history, cross-user evidence,
future leakage, over-weighting recency, or no history.

Mitigations: relational filtering before similarity, timestamp guards, outcome-aware
ranking, evidence validation, and `none` when unsupported.

### Context explosion

Risks: high cost, latency, irrelevant evidence, and hallucination.

Mitigations: compact feature objects, top-k retrieval, token budgets, deduplication, and
no full-history prompts.

### API throttling and tail latency

Risks: bursts cause 429 errors, retries amplify load, and one slow model stalls output.

Mitigations: bounded semaphores, rate-aware queues, timeouts, backoff with jitter,
per-stage deadlines, caching, and deterministic fallbacks.

### Backpressure and resource contention

Risks: OCR, ASR, and model workers compete for CPU/GPU/memory; queues grow without limit.

Mitigations: separate concurrency pools, bounded queues, admission control, load shedding
for optional critic work, and production autoscaling by stage.

### Duplicate work

Risks: repeated media, forwarded content, retries, and worker redelivery repeat expensive
inference.

Mitigations: content hashes, idempotency keys, extraction cache, normalized-text cache,
and atomic result storage.

### Partial-stage failure

Risks: media succeeds while retrieval fails, model output is malformed, or one join is
missing.

Mitigations: explicit stage status, required-vs-optional dependencies, confidence caps,
fallback policy, and per-message error isolation.

### Correlated model errors

Risks: multiple “agents” using the same model appear to agree while sharing the same
failure mode. A judge may reinforce rather than correct the answer.

Mitigations: deterministic checks, diverse evidence sources, selective independent
fallbacks, and no majority vote among duplicated prompts.

### Confidence miscalibration

Risks: fluent explanations create unjustified high confidence.

Mitigations: deterministic confidence features, score margins, failure caps, and
distribution sanity checks.

### Cultural and language nuance

Risks: indirect urgency, transliteration, code-switching, local institutions, and
relationship-specific phrasing.

Mitigations: preserve original content, include conversation context, use multilingual
models where needed, and lower confidence when interpretation is uncertain.

### Temporal and join errors

Risks: future history leakage, wrong timezone, duplicate rows, missing relationships, and
evidence from another user.

Mitigations: strict timestamp parsing, invariant checks, indexed joins, explicit missing
states, and final evidence/cardinality validation.

### Hallucinated evidence

Risk: a model invents plausible message IDs or cites irrelevant history.

Mitigation: models never create evidence IDs. Only the deterministic selector can emit
IDs from validated retrieval candidates.

---

## 13. Selective Critic and Bounded Reasoning

A judge should not run for every message. Trigger one critic pass only when:

- safety and personalization strongly disagree
- chosen action has a small score margin
- text and media contradict each other
- required structured fields are missing
- confidence is below a defined threshold

The critic receives the same bounded context and identifies contradictions; it does not
freely redesign the decision. Allow at most one corrected inference attempt. If ambiguity
remains, use the deterministic fallback and reduce confidence.

---

## 14. Caching and Cost Control

Cache:

- OCR and visual summaries by media hash
- ASR transcripts by audio hash
- embeddings by normalized content hash
- normalized/repeated-message signatures
- deterministic context indexes
- validated model responses when prompt and model versions match

Record model and prompt versions in cache keys. Do not let stale user-specific decisions
survive changed context. Batch embedding requests where supported, but do not confuse
digest classification with runtime batch scheduling.

Use the cheapest reliable path:

1. deterministic signals
2. local extraction/classification where available
3. external semantic or multimodal model for ambiguity
4. selective critic only for unresolved high-impact cases

---

## 15. Evaluation and Testing

Hidden ground-truth labels are unavailable, so the harness cannot honestly report final
accuracy before submission.

Build tests for:

- schema and row-cardinality invariants
- enum and confidence constraints
- temporal evidence filtering
- cross-user evidence rejection
- quiet hours crossing midnight
- muted group with urgent direct mention
- business verification and domain mismatch
- opt-out promotion suppression
- first-contact OTP/password scam
- prompt injection in text, OCR, transcript, and history
- missing or corrupt media
- duplicate media caching
- deterministic reruns

Use sample messages as behavioral regression cases, while avoiding message-ID mappings or
rules that merely memorize the examples.

Track operational metrics:

- stage latency and end-to-end latency
- cache hit rate
- model calls, tokens, and estimated cost
- retry and fallback rates
- extraction confidence
- action and message-type distributions
- evidence coverage and rejection reasons
- critic trigger rate

When labeled data becomes available, add action/type precision and recall, urgent-message
miss rate, false-notification rate, retrieval relevance, and calibration error.

---

## 16. Observability

For each message, record a redacted trace containing:

- correlation ID and pipeline version
- stages executed and skipped
- model/provider version
- cache hits
- compact retrieved evidence metadata
- semantic signal scores
- policy rule or score contribution
- final decision, confidence, and evidence IDs
- failures, retries, fallback, latency, and cost

Do not log raw secrets or unnecessary message content. Submission logging can be local and
structured; production tracing can integrate with centralized metrics and tracing tools.

---

## 17. Production Evolution

When real traffic and history volume justify it:

```text
WhatsApp Event
      |
API Gateway and Authentication
      |
Durable Ingestion Queue
      |
Idempotent Orchestrator
      |
      +------------------+-------------------+
      |                  |                   |
Media Workers      Context Service     Retrieval Service
      |                  |                   |
      +------------------+-------------------+
                         |
                  Model Gateway
                         |
                  Policy Service
                         |
             Decision Store and Publisher
```

Recommended production properties:

- partition work by user or conversation where ordering matters
- idempotent processing for at-least-once delivery
- bounded queues and dead-letter handling
- independent autoscaling for image, audio, retrieval, and inference workloads
- transactional decision storage before publication
- versioned policies, prompts, models, and features
- canary releases and replay against historical traffic
- privacy retention controls and deletion propagation

Kafka, RabbitMQ, or Redis Streams should be chosen from actual throughput, ordering,
delivery, and operational requirements—not included merely to appear scalable.

---

## 18. Delivery Sequence

1. Build CSV loader, validators, indexes, and output contract tests.
2. Implement deterministic context features and temporal guards.
3. Inspect and extract all media once; cache results.
4. Implement relational and lightweight similarity retrieval.
5. Define structured semantic signal schema and model adapter.
6. Implement policy precedence, evidence selection, and controlled reasons.
7. Implement confidence calculation and failure caps.
8. Add bounded concurrency, retries, and deterministic fallbacks.
9. Replay sample cases and inspect prediction distributions.
10. Generate and validate final `output.csv`.
11. Package runnable code, prompts/configuration, and concise README instructions.

Do not begin with distributed infrastructure. Establish a correct end-to-end baseline
first, then improve media understanding, retrieval, and ambiguous cases in measured
increments.

---

## 19. Final Recommended Architecture

The final design is a **hybrid, dependency-aware pipeline**:

- deterministic code owns data integrity, policy precedence, evidence, confidence, and
  output
- models provide bounded semantic and multimodal interpretation
- independent work runs concurrently with explicit limits
- expensive work is conditional and cached
- failures degrade predictably
- the single-process submission has interfaces that can evolve into production services

This architecture addresses the actual CSV evaluation while preserving a realistic path
to a scalable, observable, secure notification-routing system.
