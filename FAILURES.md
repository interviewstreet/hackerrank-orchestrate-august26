# Test Failures Analysis

Generated: 2026-08-01

**Summary**: 15 failing tests, all pre-existing issues from Phase 2 (Media Processing).
No regressions introduced by Phase 3.

---

## Image Processor Failures (4)

### 1. TestContentPatterns::test_payment_patterns

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/media/image_processor.py` |
| **Root Cause** | Pattern coverage incomplete. Test expects "Pay using UPI" to match `CONTENT_PATTERNS[MediaContentType.PAYMENT]`. Actual patterns don't include "upi" or "pay" - only `\bpayment\b`, `\btransaction\b`, etc. |
| **Recommended Fix** | Add patterns to CONTENT_PATTERNS[PAYMENT]: `r"\bupi\b"`, `r"\bpay\b"` |

---

### 2. TestScamPatterns::test_urgency_pressure_patterns

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/media/image_processor.py` |
| **Root Cause** | Test-pattern mismatch. Test expects "Expires in 24 hours" to match. Pattern `\bexpir(?:e\|es\|ing\|ed)\s+(?:soon\|today\|now)\b` requires "expires soon/today/now", not "in 24 hours". |
| **Recommended Fix** | Update pattern to: `r"\bexpir(?:e\|es\|ing\|ed)\s+(?:soon\|today\|now\|in\s+\d+)"` or update test case |

---

### 3. TestEntityPatterns::test_upi_pattern

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/tests/test_image_processor.py` |
| **Root Cause** | Wrong dictionary key. Test uses `ENTITY_PATTERNS["upi"]` but actual key is `"upi_id"`. |
| **Recommended Fix** | Change test to use `ENTITY_PATTERNS["upi_id"]` |

---

### 4. TestImageProcessor::test_extract_entities_upi

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/tests/test_image_processor.py` |
| **Root Cause** | Entity type name mismatch. Test checks for `entity_type == "upi"` but processor uses `"upi_id"`. |
| **Recommended Fix** | Change test to check for `entity_type == "upi_id"` |

---

## Voice Processor Failures (11)

### 5. TestVoiceScamPatterns::test_account_threat_patterns

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/media/voice_processor.py` |
| **Root Cause** | Pattern coverage incomplete. Test expects "Your bank account has been compromised" to match. Pattern covers "blocked/suspended/locked/closed" but not "compromised". |
| **Recommended Fix** | Add pattern: `r"\baccount\s+(?:has\s+been\s+)?compromised\b"` to VOICE_SCAM_PATTERNS["account_threat"] |

---

### 6. TestVoiceScamPatterns::test_impersonation_patterns

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/media/voice_processor.py` |
| **Root Cause** | Missing pattern category. Test expects `VOICE_SCAM_PATTERNS["impersonation"]` but this key doesn't exist. Only keys are: "otp_request", "account_threat", "urgency_pressure", "money_request". |
| **Recommended Fix** | Add "impersonation" category to VOICE_SCAM_PATTERNS with patterns like `r"\bcalling\s+from\s+(?:RBI\|bank\|IT)"` |

---

### 7. TestVoiceScamPatterns::test_urgency_pressure_patterns

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/media/voice_processor.py` |
| **Root Cause** | Pattern coverage incomplete. Test expects "Time is running out" to match. Patterns cover "act now", "immediately", "urgently" but not "running out". |
| **Recommended Fix** | Add pattern: `r"\b(?:time\s+is\s+)?running\s+out\b"` to VOICE_SCAM_PATTERNS["urgency_pressure"] |

---

### 8. TestVoiceScamPatterns::test_payment_fraud_patterns

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/tests/test_voice_processor.py` |
| **Root Cause** | Wrong dictionary key. Test uses `VOICE_SCAM_PATTERNS["payment_fraud"]` but actual key is `"money_request"`. |
| **Recommended Fix** | Change test to use `VOICE_SCAM_PATTERNS["money_request"]` |

---

### 9. TestVoiceContentPatterns::test_payment_patterns

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/media/voice_processor.py` |
| **Root Cause** | Pattern coverage incomplete. Test expects "Transaction is complete" to match VOICE_CONTENT_PATTERNS[PAYMENT]. Pattern list has `\bpayment\b`, `\btransfer\b`, `\bmoney\b` but not `\btransaction\b`. |
| **Recommended Fix** | Add `r"\btransaction\b"` to VOICE_CONTENT_PATTERNS[MediaContentType.PAYMENT] |

---

### 10. TestVoiceEntityPatterns::test_phone_patterns

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/media/voice_processor.py` |
| **Root Cause** | Pattern limitation. Test expects spelled-out phone "nine eight seven six five four three two one zero" to match. Pattern `(?:\+91[-\s]?)?[6-9]\d{9}` only matches digit sequences, not words. |
| **Recommended Fix** | Add word-to-digit conversion in `_extract_entities()` before pattern matching, or add spelled-number patterns |

---

### 11. TestVoiceEntityPatterns::test_otp_patterns

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/tests/test_voice_processor.py` |
| **Root Cause** | Wrong dictionary key. Test uses `VOICE_ENTITY_PATTERNS["otp"]` but actual key is `"otp_digits"`. |
| **Recommended Fix** | Change test to use `VOICE_ENTITY_PATTERNS["otp_digits"]` |

---

### 12. TestVoiceProcessor::test_detect_scam_indicators_impersonation

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/media/voice_processor.py` |
| **Root Cause** | Missing pattern category. Same as #6 - no "impersonation" category in VOICE_SCAM_PATTERNS. Test input "I am calling from the Reserve Bank of India" has no matching patterns. |
| **Recommended Fix** | Same as #6 - add "impersonation" category to VOICE_SCAM_PATTERNS |

---

### 13. TestVoiceProcessor::test_extract_entities_phone

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/media/voice_processor.py` |
| **Root Cause** | Same as #10 - pattern doesn't handle spelled-out numbers like "nine eight seven...". |
| **Recommended Fix** | Same as #10 - add word-to-digit conversion or spelled-number patterns |

---

### 14. TestVoiceProcessor::test_extract_entities_otp

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/tests/test_voice_processor.py` |
| **Root Cause** | Entity type name mismatch. Test checks for `entity_type == "otp"` but processor uses `"otp_digits"`. |
| **Recommended Fix** | Change test to check for `entity_type == "otp_digits"` |

---

### 15. TestVoiceLanguageDetection::test_pure_hindi_detection

| Field | Value |
|-------|-------|
| **Classification** | Pre-existing issue (Phase 2) |
| **Owner Module** | `code/media/voice_processor.py` |
| **Root Cause** | Incomplete Hindi coverage. Test expects "Apna khata band ho jayega turant" (Your account will be closed immediately) to match. Pattern `\bblock\s+ho\s+(?:jayega\|gaya)\b` uses English "block" not Hindi "band" (close). |
| **Recommended Fix** | Add Hindi pattern: `r"\bband\s+ho\s+(?:jayega\|gaya)\b"` to VOICE_SCAM_PATTERNS["account_threat"] |

---

## Summary by Category

| Category | Count | Description |
|----------|-------|-------------|
| Wrong dictionary key | 5 | Test uses different key than source code defines |
| Incomplete pattern coverage | 6 | Patterns don't cover all expected test cases |
| Missing pattern category | 2 | Entire pattern category missing (impersonation) |
| Pattern limitation | 2 | Patterns can't handle certain input formats (spelled numbers) |

## Classification Summary

| Classification | Count |
|----------------|-------|
| Pre-existing issue (Phase 2) | **15** |
| Regression from Phase 2 | 0 |
| Regression from Phase 3 | 0 |

**Conclusion**: All 15 failures are test-implementation mismatches introduced during Phase 2 development. Phase 3 (Context Agent) introduced no regressions.
