# Full Test and Target Audit Report

Generated on 2026-08-01 against `codex/winning-router` after evidence quality, reasons, and confidence calibration.

## Executive result

All implemented modules pass. The cached multimodal system scores 100% action accuracy and 100% message-type accuracy on all 30 solved samples. It processes all 110 target messages deterministically with 100% same-user evidence validity and no routing invariant violations. The production entry point generates and independently validates the final `output.csv`, and the full package has passed a fresh-environment clean-room rehearsal.

## Verification matrix

| Check | Result |
|---|---:|
| Dependency consistency | Pass |
| Unit/integration/regression tests | 101 passed |
| Ruff static analysis | Pass |
| Python bytecode compilation | Pass |
| Git whitespace validation | Pass |
| Environment and 13-file dataset contract | Pass |
| Solved sample action/type accuracy | **100% / 100%** |
| Target rows / unique IDs | 110 / 110 |
| Target evidence ownership validity | 100% |
| Target routing invariant violations | 0 |
| Final target prediction hash | `0195301b78a1c6535b1259da63f83843825b91223bf0bbee0712068c08b378a2` |
| Production `output.csv` generation | Pass |
| Output rows / unique IDs | 110 / 110 |
| Output byte determinism | 3 consecutive identical runs |
| Output SHA-256 | `6d5de9e1b4a00448c296f7b92c5e7311262672e41ce2f75563721f4a969b9958` |
| Clean-room dependency install / tests | Pass / 101 passed |
| Clean-room uncached output reproduction | Pass, byte-identical |

## Solved-sample ablation

| Metric | Behavior | Retrieval | Contextual text | Multimodal |
|---|---:|---:|---:|---:|
| Action accuracy | 86.67% | 90.00% | 96.67% | **100.00%** |
| Message-type accuracy | 13.33% | 13.33% | 90.00% | **100.00%** |
| Expected-evidence hit rate | 50.00% | 89.29% | 89.29% | 92.86% |
| Evidence validity | 100.00% | 100.00% | 100.00% | 100.00% |
| Multiclass Brier score | 0.234917 | 0.187815 | 0.065417 | **0.024105** |

There are no remaining solved-sample action or type errors. The initial uncached media evaluation took about 103 seconds; the cached multimodal evaluation took about 0.2 seconds.

## Multimodal coverage

- All 8 target voice notes were transcribed successfully.
- 9 of 11 distinct target image sources produced usable OCR for the routed rows.
- Four target message occurrences use two low-quality image sources (`img_008` and `img_007`); their OCR is recorded but excluded from routing, so their captions and behavioral context remain authoritative.
- All extraction results, including low-quality/failure states, are cached by media content and extractor configuration.
- Strong caption/media conflicts are flagged and confidence-capped.
- Spoken `OTP` misrecognized by ASR as `OTT` is handled only when credential-request and account-threat context is also present.

The media pass exposed and fixed three safety issues: the spoken bank-block credential scam `msg_085`, the Hinglish OTP scam `msg_079`, and the caption-level wallet/card-detail scam `msg_064`. All now route to `mute/scam`.

## Final unlabeled target audit

Because `dataset/messages.csv` has no ground truth, these are coverage and invariant results, not accuracy claims.

| Dimension | Result |
|---|---|
| Actions | 43 notify, 23 digest, 44 mute |
| Types | 22 urgent, 19 scam, 17 promotion, 13 event, 9 personal, 8 forward, 7 business update, 6 payment, 5 greeting, 3 unknown, 1 spam |
| Confidence | min 0.66, mean 0.885909, max 0.96 |
| Evidence | 263 selected IDs, 263 valid, 3 `none` rows |
| Media without usable extracted content | 4 row occurrences |

Unknown types fell from 18 to 3. The remaining messages—`msg_089`, `msg_090`, and `msg_096`—are all safe messages from unfamiliar personal senders, so retaining `unknown` is an intentional trust guardrail rather than missing lexical coverage.

Targeted safety review subsequently reclassified the high-risk refund-link rows `msg_052`/`msg_076` and the non-admin payment-link screenshot request `msg_022` as scams. The unsolicited real-estate keypad call `msg_087` is now spam. All four remain muted, and the solved benchmark remains perfect.

## Next work

1. **P1 - Media conflict refinement:** distinguish true contradiction from semantically aligned caption/image paraphrases, especially for the eleven flagged target rows.
2. **P0 - Final upload:** verify the prepared three-file submission bundle and upload it with a safe deadline buffer.
