from __future__ import annotations

from datetime import datetime
from pathlib import Path

from data_loader import load_dataset
from evidence_retriever import retrieve_evidence
from schemas import MessageRecord

DATASET = Path(__file__).resolve().parents[2] / "dataset"


def test_retrieval_is_recipient_scoped_and_temporally_valid() -> None:
    bundle = load_dataset(DATASET)
    incoming = bundle.messages[0]
    result = retrieve_evidence(bundle, incoming)
    for evidence_id in result.selected_message_ids:
        historical = bundle.history_by_id[evidence_id].message
        assert historical.user_id == incoming.user_id
        assert historical.created_at < incoming.created_at
    assert len(result.selected_message_ids) <= 3
    assert len(result.selected_message_ids) == len(set(result.selected_message_ids))


def test_same_source_similar_history_is_selected() -> None:
    bundle = load_dataset(DATASET)
    message = MessageRecord(
        message_id="synthetic-sale",
        user_id="u_032",
        conversation_type="group",
        group_id="group_005",
        business_id=None,
        sender_user_id="u_048",
        created_at=datetime(2026, 7, 31, 12, 0),
        message_text="Selling a jacket with photos. Pickup near the gate this evening.",
        media_type=None,
        media_id=None,
        forwarded_count=0,
    )
    result = retrieve_evidence(bundle, message)
    assert result.selected_message_ids
    assert result.selected_message_ids[0] == "message_0049"
    assert result.candidates[0].source_match == 1.0


def test_novel_user_returns_no_evidence() -> None:
    bundle = load_dataset(DATASET)
    message = MessageRecord(
        message_id="synthetic-novel",
        user_id="u_missing",
        conversation_type="personal",
        group_id=None,
        business_id=None,
        sender_user_id="u_unknown",
        created_at=datetime(2026, 7, 31, 12, 0),
        message_text="A completely new conversation.",
        media_type=None,
        media_id=None,
        forwarded_count=0,
    )
    result = retrieve_evidence(bundle, message)
    assert result.selected_message_ids == ()
    assert result.dominant_action is None
