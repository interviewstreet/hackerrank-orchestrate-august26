# AI Judge Notes

## Architecture

```
Message → ContextAgent → SafetyAgent → RouterAgent → Decision
```

- **ContextAgent**: Builds context with user, sender, group, relationship features
- **SafetyAgent**: Detects scam/spam and priority signals
- **RouterAgent**: Priority overrides + context-based scoring
- **Orchestrator**: Coordinates agents, writes output.csv

## Personalization

- Relationship strength (message frequency, recency, reply rate)
- User preferences (muted groups, opted-out businesses)
- Sender trust (verified status, account age, reports)
- Behavioral history (opens, replies, dismissals)
- Notification load (daily volume)

## Safety Detection

| Signal | Method |
|--------|--------|
| Scam | Keywords + untrusted sender + unknown business |
| Spam | Promo keywords + viral forwards + opted-out |
| OTP | Verified business + OTP keywords |
| Emergency | Hospital, accident, urgent help keywords |

## Routing Priority

1. Scam → MUTE (always)
2. Family emergency → NOTIFY (always)
3. OTP from verified → NOTIFY
4. Payment reminder → NOTIFY
5. Direct mention → NOTIFY
6. Spam → MUTE
7. Muted group → MUTE
8. Fallback → Context scores

## Confidence

Base + safety_boost + relationship_boost + trust_boost (capped at 0.98)

## Evidence

Most recent message from same sender/group/business. Returns `none` if no history.

## Tradeoffs

- Rule-based over LLM: Deterministic, fast, no API costs
- Priority overrides: Safety cannot be overridden by preferences
- Single evidence: Simpler, covers most cases

## Limitations

- No OCR/ASR (metadata only)
- Keyword-based detection
- Basic Hindi support
- Single evidence ID only

## Future

- Vision/audio models for media
- Embedding-based spam detection
- User feedback loop
