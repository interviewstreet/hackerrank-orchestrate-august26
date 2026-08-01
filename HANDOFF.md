# Project Handoff Document

**Project**: HackerRank Orchestrate - Message Notification Router
**Last Updated**: 2026-08-01
**Current Branch**: `agentic-router`
**Current Commit**: `43be5068fb34ec48fe491742ae8585f8d3967bda`

---

## Project Overview

Build an AI-powered notification routing system for WhatsApp. For each incoming message in `dataset/messages.csv` (110 messages), decide:
- `notify` - interrupt the user now
- `digest` - batch for later
- `mute` - suppress (low-value, spam, scam)

Output: `output.csv` with columns: `message_id,action,message_type,reason,confidence,evidence_message_ids`

---

## Completed Phases

### Phase 1: Foundation ✅
- Configuration system (`code/config.py`)
- Logging utilities (`code/utils/logging.py`)
- Entity models (`code/models/entities.py`)
- Entity graph (`code/models/graph.py`)
- Dataset loader (`code/agents/data_loader.py`)
- Main entry point (`code/main.py`)

### Phase 2: Media Processing ✅
- OCR engine (`code/media/ocr.py`)
- Transcription engine (`code/media/transcription.py`)
- Image processor (`code/media/image_processor.py`)
- Voice processor (`code/media/voice_processor.py`)
- Media models (`code/media/models.py`)
- Agent wrappers (`code/agents/image_agent.py`, `voice_agent.py`, `media_agent.py`)

### Phase 3: Context & Personalization ✅
- Context models (`code/models/context.py`)
- Context agent (`code/agents/context_agent.py`)
- Feature extraction (relationship_strength, interaction_frequency, reply_probability, etc.)
- Context caching with LRU eviction and TTL

---

## Remaining Phases

### Phase 4: Routing Decision Engine (NOT STARTED)
- LLM-based routing decisions
- Evidence retrieval from historical messages
- Scam/spam detection integration
- Final action determination (notify/digest/mute)

### Phase 5: Output Generation (NOT STARTED)
- Generate `output.csv` for all 110 messages
- Confidence scoring
- Evidence message linking

### Phase 6: Evaluation (NOT STARTED)
- Run against evaluation metrics
- Optimize routing accuracy

---

## Architecture

```
code/
├── __init__.py
├── config.py              # Configuration management
├── main.py                # CLI entry point
├── agents/
│   ├── __init__.py        # Public exports
│   ├── context_agent.py   # Context building & feature extraction
│   ├── data_loader.py     # Dataset loading & graph building
│   ├── image_agent.py     # Image analysis wrapper
│   ├── media_agent.py     # Unified media analysis
│   └── voice_agent.py     # Voice analysis wrapper
├── media/
│   ├── __init__.py
│   ├── image_processor.py # OCR + scam detection for images
│   ├── models.py          # Media analysis result models
│   ├── ocr.py             # OCR engine (Tesseract/fallback)
│   ├── transcription.py   # ASR engine (Whisper/fallback)
│   └── voice_processor.py # Transcription + scam detection
├── models/
│   ├── __init__.py
│   ├── context.py         # Context models (UserContext, MessageContext, etc.)
│   ├── entities.py        # Core entities (User, Message, Group, etc.)
│   └── graph.py           # EntityGraph for relationship lookups
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_context_agent.py
│   ├── test_data_loader.py
│   ├── test_image_processor.py
│   ├── test_media_agent.py
│   └── test_voice_processor.py
└── utils/
    ├── __init__.py
    └── logging.py         # Structured logging utilities

dataset/
├── messages.csv           # 110 messages to route
├── users.csv
├── groups.csv
├── group_members.csv
├── business_accounts.csv
├── user_business_history.csv
├── message_history.csv    # Historical messages for evidence
├── message_events.csv     # User interactions with messages
├── daily_notification_summary.csv
├── images.csv
├── voice_notes.csv
└── media/
    ├── images/
    └── audio/
```

---

## Important APIs

### Data Loading
```python
from code.agents.data_loader import load_dataset
graph = load_dataset()  # Returns EntityGraph with all data
```

### Context Building
```python
from code.agents.context_agent import ContextAgent
agent = ContextAgent(graph, enable_cache=True)
context = agent.build_context(message)  # Returns MessageContext
# context.features contains ContextFeatures with all extracted features
```

### Media Analysis
```python
from code.agents.media_agent import MediaAgent
agent = MediaAgent(enable_cache=True)
result = agent.analyze(message, graph)  # Returns MediaAnalysisResult
```

### Entity Graph Lookups
```python
graph.get_user(user_id)
graph.get_group(group_id)
graph.get_business(business_id)
graph.get_message(message_id)
graph.get_user_groups(user_id)
graph.get_user_business_relationships(user_id)
graph.get_user_historical_messages(user_id)
graph.get_user_message_events(user_id)
```

---

## Key Models

### MessageContext (code/models/context.py)
Contains everything needed for routing:
- `message`: The message to route
- `user_context`: User preferences, history, notification load
- `sender_context`: Sender info, trust score, business relationship
- `group_context`: Group membership, mute status (if group message)
- `features`: Extracted ContextFeatures for ML/LLM

### ContextFeatures (code/models/context.py)
Extracted features for routing decisions:
- `relationship_strength`, `interaction_frequency`, `reply_probability`
- `engagement_score`, `business_affinity`
- `group_importance`, `sender_importance`
- `notification_load`, `dismissal_rate`, `sender_trust_score`
- `notify_score`, `digest_score`, `mute_score` (pre-computed action scores)

---

## Test Status

```
Total: 156 tests
Passing: 141 (90.4%)
Failing: 15 (9.6%)
```

All 15 failures are pre-existing Phase 2 test-implementation mismatches (documented in `FAILURES.md`):
- 5 wrong dictionary keys in tests
- 6 incomplete pattern coverage
- 2 missing pattern categories
- 2 pattern limitations (spelled-out numbers)

**Phase 3 tests: 23/23 passing**

---

## Known Issues

1. **FAILURES.md** documents all 15 failing tests with root causes and fixes
2. Cache truthy bug was fixed (empty ContextCache evaluated to False)
3. Entity field names differ from some intuitive names:
   - `created_at` not `timestamp` for messages
   - `message_replied` not `message_reply_sent` for events
   - `upi_id` not `upi` in entity patterns

---

## Implementation Guidelines

From `AGENTS.md` - follow these strictly:

1. **Modify ONLY required files** - minimize git diff
2. **Do NOT reformat unrelated files**
3. **Do NOT rewrite existing modules** unless fixing bugs
4. **Preserve existing APIs**
5. **Reuse existing utilities** (logging, config, etc.)
6. **Before editing, explain which files will change**
7. **Stop after implementation and wait for review**

---

## Coding Conventions

- Python 3.9+
- Pydantic v2 for models
- Type hints required
- Dataclasses for simple data containers
- `from __future__ import annotations` at top of files
- Structured logging via `code/utils/logging.py`
- Tests use pytest with fixtures

---

## Dependencies

```
pydantic>=2.0.0
pandas>=2.0.0
numpy>=1.24.0
openai>=1.0.0
anthropic>=0.20.0
sentence-transformers>=2.2.0
Pillow>=10.0.0
pytesseract>=0.3.10
openai-whisper>=20230918
scikit-learn>=1.3.0
pytest>=7.4.0
```

---

## Git Status

- **Branch**: `agentic-router`
- **Commit**: `43be506` - "feat: add context and personalization engine"
- **Status**: Clean working tree

---

## Next Recommended Task

**Phase 4: Routing Decision Engine**

Implement the core routing logic that takes a `MessageContext` and produces a routing decision.

Suggested approach:
1. Create `code/agents/routing_agent.py`
2. Implement evidence retrieval from historical messages
3. Integrate scam/spam detection signals
4. Use LLM (Claude/GPT) for final routing decision
5. Output: `RoutingDecision` with action, message_type, reason, confidence, evidence_ids

Key inputs available:
- `MessageContext.features` has pre-computed scores
- `MessageContext.user_context` has user preferences
- `MessageContext.sender_context` has trust signals
- Media analysis results available via `MediaAgent`

---

## Quick Start for New Session

```bash
# Verify environment
cd /Users/prakashsanjaypalani/Desktop/hackerrank-orchestrate-august26
git status  # Should be on agentic-router branch
python3 -m pytest code/tests/test_context_agent.py -v  # Should pass 23/23

# Load and explore data
python3 -c "
from code.agents.data_loader import load_dataset
graph = load_dataset()
print(graph.get_stats())
"

# Run full test suite
python3 -m pytest -q  # 141 passed, 15 failed (known issues)
```

---

## Files NOT to Modify

- `dataset/*` - Read-only input data
- `AGENTS.md` - Project rules (read but don't modify)
- `problem_statement.md` - Challenge spec (reference only)
- `code/evaluation/` - Organizer evaluation code
