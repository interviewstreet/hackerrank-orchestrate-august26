# `messages.csv` Production Test Report

Generated on 2026-08-01 from `codex/winning-router` against all 110 rows in `dataset/messages.csv`.

## Scope and result

The target file has no ground-truth action/type labels, so target accuracy cannot be measured directly. This report proves submission-contract correctness, determinism, media/evidence coverage, and routing invariants, then identifies predictions most likely to lose hidden-label points. As an independent accuracy reference, the same production strategy remains 100% correct for action and message type on all 30 solved samples.

The production run passed every mechanical and safety invariant check. The generated file is [output.csv](../../output.csv).

| Check | Result |
|---|---:|
| Input rows | 110 |
| Output rows / unique IDs | 110 / 110 |
| Exact input/output ID order | Pass |
| Exact six-column schema | Pass |
| Allowed action/type values | Pass |
| Non-empty reasons | 110 / 110 |
| Confidence range | Pass |
| Evidence existence and ownership | 263 / 263 |
| Unsafe action/type invariant violations | 0 |
| UTF-8, no BOM, LF-only | Pass |
| Fresh generation runtime | 0.89 seconds (cached media) |
| Output size | 15,418 bytes |
| Output SHA-256 | `6d5de9e1b4a00448c296f7b92c5e7311262672e41ce2f75563721f4a969b9958` |
| Full regression suite | 99 passed |
| Ruff / compilation / diff integrity | Pass / Pass / Pass |

## Prediction distribution

### Actions

| Action | Rows | Share |
|---|---:|---:|
| notify | 43 | 39.1% |
| digest | 23 | 20.9% |
| mute | 44 | 40.0% |

### Message types

| Type | Rows |
|---|---:|
| urgent | 22 |
| scam | 19 |
| promotion | 17 |
| event | 13 |
| personal | 9 |
| forward | 8 |
| payment | 6 |
| business_update | 7 |
| greeting | 5 |
| unknown | 3 |
| spam | 1 |

### Action/type consistency

- All 22 urgent messages are `notify`.
- All 19 scam messages and the one spam message are `mute`.
- All 17 promotions are non-interrupting: 14 `mute`, 3 `digest`.
- All 6 legitimate payment messages are `notify`; the suspicious payment-link row is now a scam.
- Events split into 7 `notify` and 6 `digest`.

Conversation-level actions are balanced rather than dominated by one global rule:

| Conversation | notify | digest | mute |
|---|---:|---:|---:|
| group | 29 | 10 | 24 |
| business | 10 | 6 | 14 |
| personal | 4 | 7 | 6 |

## Evidence, reasons, and confidence

Evidence ownership is perfect, and weak trailing matches are now pruned using absolute and top-score-relative thresholds:

| Evidence IDs selected | Rows |
|---:|---:|
| 0 (`none`) | 3 |
| 1 | 16 |
| 2 | 26 |
| 3 | 65 |

Every row has a deterministic reason tied to its winning decision rule. Reasons are at most 96 characters, contain no embedded newlines or raw internal flag names, and can be audited through the optional 110-row JSONL trace artifact.

| Confidence | Rows |
|---|---:|
| below 0.70 | 2 |
| 0.70-0.79 | 8 |
| 0.80-0.89 | 68 |
| 0.90-1.00 | 32 |

Mean confidence is 0.885909. The four rows below 0.75 are:

- `msg_090`: `digest/unknown`, 0.69, unfamiliar sender, no evidence.
- `msg_089`: `digest/unknown`, 0.72, unfamiliar sender with limited trusted context.
- `msg_093`: `digest/event`, 0.74, quiet-hours delivery attempt.
- `msg_096`: `digest/unknown`, 0.66, unfamiliar French-language sender, no evidence.

The three unknown types (`msg_089`, `msg_090`, and `msg_096`) are all safe unfamiliar personal senders. This is consistent with the solved unfamiliar-sender example and is an intentional trust guardrail.

## Multimodal audit

- All 23 media rows were processed from the deterministic cache.
- 19 rows have usable OCR/transcription.
- Four occurrences use low-quality image OCR and fall back to caption/history: `msg_005`, `msg_029`, `msg_030`, and `msg_049`.
- Eleven rows are flagged for caption/media conflict. Some are real conflicts, while others are lexically different but semantically aligned promotions; this flag is currently conservative.
- All eight target voice notes have usable transcripts.

## Targeted safety review result

The four highest-risk hidden-label candidates were investigated using metadata and historical behavior, then fixed with general rules:

1. `msg_052` and `msg_076` are now `mute/scam`. Their business is unverified, 26 days old, uses a mismatched domain, has 61 reports, and has multiple identical reported/muted precedents.
2. `msg_022` is now `mute/scam`. It is a payment-link/screenshot request from a non-admin whose prior separate-link message was dismissed and muted. The nearby warning-only payment notice remains safe and typed `payment`.
3. `msg_087` is now `mute/spam`. Its transcript is an unsolicited repeated real-estate keypad robocall; verified business offers are explicitly covered by a false-positive regression test.

These changes preserve 100% solved-sample action/type accuracy and leave all target routing invariants valid.

### P1: conflict and OCR quality

The four low-quality image occurrences cannot be semantically verified by OCR. Eleven conflict flags are also high for only 23 media rows; distinguish true caption/media contradiction from aligned paraphrases before using conflict for stronger confidence penalties.

## Recommended next work

1. Improve semantic caption/media conflict resolution for the four low-quality and eleven conflict rows.
2. Perform clean-room ZIP/submission rehearsal and verify the mandatory transcript.
3. Reserve final time for a manual review of the remaining unfamiliar-sender and conflict cases.
