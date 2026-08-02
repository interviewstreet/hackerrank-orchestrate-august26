# Submission Checklist

Final audit for HackerRank Orchestrate submission.

---

## 1. Output Schema

| Check | Status |
|-------|--------|
| Columns in order: message_id, action, message_type, reason, confidence, evidence_message_ids | PASS |
| Column count: 6 | PASS |
| No extra columns | PASS |

**Verify:** `head -1 dataset/output.csv`

---

## 2. Message Coverage

| Check | Status |
|-------|--------|
| Messages in messages.csv | 110 |
| Predictions in output.csv | 110 |
| Missing IDs | 0 |
| Duplicate IDs | 0 |
| Extra IDs | 0 |

**Verify:** `python3 code/evaluation/evaluate.py`

---

## 3. Action Values

| Check | Status |
|-------|--------|
| All actions in {notify, digest, mute} | PASS |
| Distribution: notify=50, digest=33, mute=27 | PASS |

---

## 4. Confidence Range

| Check | Status |
|-------|--------|
| Min confidence | 0.70 |
| Max confidence | 0.98 |
| All values in [0, 1] | PASS |

---

## 5. Run Instructions

**Entry Point:**
```bash
python3 -m code.main
```

**Options:**
```bash
python3 -m code.main --help        # Show help
python3 -m code.main --stats       # Print dataset statistics
python3 -m code.main --validate-only  # Validate without routing
```

**Evaluate Output:**
```bash
python3 code/evaluation/evaluate.py
```

---

## 6. Dependencies

Required packages (create `requirements.txt`):

```text
pandas>=2.0.0
pydantic>=2.0.0
python-dotenv>=1.0.0
```

**Install:**
```bash
pip install -r requirements.txt
```

---

## 7. Deterministic Execution

| Check | Status |
|-------|--------|
| No random seeds used | PASS |
| No LLM calls in routing path | PASS |
| Same input produces same output | PASS |

---

## 8. Required Files

| File | Purpose | Status |
|------|---------|--------|
| `dataset/output.csv` | Predictions | PRESENT |
| `code/main.py` | Entry point | PRESENT |
| `code/orchestrator.py` | Pipeline coordinator | PRESENT |
| `code/agents/router_agent.py` | Routing logic | PRESENT |
| `code/agents/safety_agent.py` | Safety detection | PRESENT |
| `code/evaluation/evaluate.py` | Output validation | PRESENT |
| `README.md` | Documentation | PRESENT |
| `problem_statement.md` | Challenge spec | PRESENT |

---

## 9. Files to EXCLUDE from Submission ZIP

```text
.git/
.gitignore
*.zip
__pycache__/
*.pyc
.env
.DS_Store
node_modules/
.claude/
*.log
log.txt
hackerrank_orchestrate_august26/
AGENTS.md
CLAUDE.md
```

**Create clean ZIP:**
```bash
zip -r code.zip . \
  -x ".git/*" \
  -x "*.zip" \
  -x "__pycache__/*" \
  -x "*.pyc" \
  -x ".env" \
  -x ".DS_Store" \
  -x "node_modules/*" \
  -x ".claude/*" \
  -x "*.log" \
  -x "AGENTS.md" \
  -x "CLAUDE.md"
```

---

## 10. Submission Package

| Item | File | Notes |
|------|------|-------|
| Code ZIP | `code.zip` | Full runnable solution |
| Predictions | `dataset/output.csv` | 110 rows |
| Chat Transcript | `~/hackerrank_orchestrate_august26/log.txt` | Agent conversation log |

---

## Quick Verification Commands

```bash
# 1. Run the pipeline
python3 -m code.main

# 2. Validate output
python3 code/evaluation/evaluate.py

# 3. Check output schema
head -3 dataset/output.csv

# 4. Count predictions
wc -l dataset/output.csv  # Should be 111 (110 + header)
```

---

## Final Status

| Requirement | Status |
|-------------|--------|
| output.csv valid | PASS |
| All message_ids covered | PASS |
| Actions valid | PASS |
| Confidence in range | PASS |
| Runnable from terminal | PASS |
| Dependencies documented | NEEDS requirements.txt |

**Overall: READY FOR SUBMISSION** (after creating requirements.txt)
