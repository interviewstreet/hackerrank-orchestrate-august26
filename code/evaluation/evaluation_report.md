# Evaluation Report

## Strategy 1: Behavior-only baseline

This baseline uses only the receiving user's historical interaction outcomes and conversation identity. It does not use message-text similarity, safety rules, sender trust, OCR, transcription, or sample labels.

Historical outcomes are inferred deterministically:

- replied messages map to `notify`
- opened but unreplied messages map to `digest`
- dismissed, muted, reported, or unopened messages map to `mute`

Prediction falls back in this order:

1. same user and same group, business, or personal sender
2. same user and same conversation type
3. the user's complete interaction history

### Solved-sample results

| Metric | Result |
|---|---:|
| Rows | 30 |
| Action accuracy | 86.67% |
| Message-type accuracy | 13.33% |
| Expected-evidence hit rate | 50.00% |
| Correct `none` evidence decisions | 0.00% |
| Evidence validity | 100.00% |
| Reason coverage | 100.00% |
| Mean confidence | 0.84 |
| Multiclass Brier score | 0.234917 |
| Expected calibration error | 0.079333 |

### Interpretation

Historical behavior alone is a strong action-routing signal. Its intentional limitations establish the value expected from later ablations: personalized lexical retrieval should improve evidence relevance, while safety, metadata, message-type, and multimodal modules should resolve scam, urgency, category, and media-content errors.

The sample contexts exposed to this strategy contain input columns only. Expected action, type, reason, confidence, and evidence labels are excluded before prediction to prevent evaluation leakage.

## Strategy 2: Personalized hybrid retrieval

This strategy restricts candidates to the receiving user's history, then combines word TF-IDF, character TF-IDF, conversation identity, media type, forwarding similarity, and recency. Group and business messages may use semantically relevant cross-entity history; personal messages require the same sender identity. Evidence selection enforces existence, same-user ownership, uniqueness, relevance, and a maximum of three IDs.

| Metric | Behavior only | Personalized retrieval |
|---|---:|---:|
| Action accuracy | 86.67% | **90.00%** |
| Message-type accuracy | 13.33% | 13.33% |
| Expected-evidence hit rate | 50.00% | **89.29%** |
| Correct `none` evidence decisions | 0.00% | **50.00%** |
| Evidence validity | 100.00% | 100.00% |
| Reason coverage | 100.00% | 100.00% |
| Multiclass Brier score | 0.234917 | **0.187815** |
| Expected calibration error | 0.079333 | **0.031000** |

The remaining expected-evidence misses include a voice message whose useful semantic signal exists only in its transcript. Media augmentation is deliberately deferred to the multimodal ablation. One image-sale sample retrieves three same-user, same-group precedents that are lexically closer than the single labeled precedent; this is kept rather than hardcoding the labeled ID.

## Strategy 3: Contextual text routing

This strategy adds metadata features, high-precision action overrides, safety precedence, and an independent deterministic message-type classifier. Scam or spam risk always forces `mute`; direct response requests and immediate operational dependencies can force `notify`; promotion opt-outs force `mute`; other cases preserve the retrieval decision.

| Metric | Retrieval | Contextual text |
|---|---:|---:|
| Action accuracy | 90.00% | **96.67%** |
| Message-type accuracy | 13.33% | **90.00%** |
| Expected-evidence hit rate | 89.29% | 89.29% |
| Evidence validity | 100.00% | 100.00% |
| Multiclass Brier score | 0.187815 | **0.065417** |

All non-voice solved samples have the correct action and message type. The three remaining type misses are voice notes with empty message text, and the only remaining action miss is the urgent voice note. This creates a clean multimodal acceptance target rather than encouraging text-specific patches.

## Strategy 4: Cached multimodal routing

This strategy runs three deterministic Tesseract preprocessing/layout variants for images, multilingual faster-whisper for voice notes, and caches each result by media bytes plus extractor configuration. Caption, OCR, and transcript remain separately inspectable. Low-quality OCR is excluded from routing, conflicts reduce confidence, and safety evaluates all usable signals before normal action/type routing.

| Metric | Contextual text | Multimodal |
|---|---:|---:|
| Action accuracy | 96.67% | **100.00%** |
| Message-type accuracy | 90.00% | **100.00%** |
| Expected-evidence hit rate | 89.29% | **92.86%** |
| Correct `none` evidence decisions | 50.00% | 50.00% |
| Evidence validity | 100.00% | 100.00% |
| Reason coverage | 100.00% | 100.00% |
| Multiclass Brier score | 0.065417 | **0.024105** |

The three voice transcripts resolve every remaining solved-sample error: a non-urgent personal call, an urgent family medical call, and an unsolicited admissions callback. The latter is classified using a general high-risk marketing-call rule, not a sample identifier. A cached rerun completes the multimodal portion in well under one second on the development machine.

## Strategy 5: Evidence quality and calibrated explanations

Trailing evidence now requires either an absolute score of 0.29 or at least 65% of the top candidate's score. This reduces production evidence from 307 to 263 IDs and maximum-depth rows from 94 to 65 without changing the final 92.86% solved evidence hit rate. Deterministic reasons are generated from the actual winning rule, while structured JSONL traces expose evidence strength, safety flags, media state, and pre/post-media confidence. Final expected calibration error is 0.113 and all 30 solved actions remain correct.
