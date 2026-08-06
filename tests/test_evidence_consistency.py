import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.evidence import (
    align_reason_with_evidence,
    select_supporting_evidence,
)
from notification_router.media import MediaContent
from notification_router.media_intent import analyze_media_intent
from notification_router.reasons import render_reason
from notification_router.retrieval import Evidence


def test_evidence_selector_uses_polarity_matching_policy_rule():
    evidence = Evidence(
        message_ids=("positive", "negative", "reported"),
        positive_message_ids=("positive",),
        negative_message_ids=("negative", "reported"),
        reported_message_ids=("reported",),
    )

    notify = select_supporting_evidence(evidence, "urgency_notify")
    mute = select_supporting_evidence(evidence, "default_mute")
    safety = select_supporting_evidence(evidence, "safety_gate")

    assert notify.message_ids == ("positive",)
    assert mute.message_ids == ("negative", "reported")
    assert safety.message_ids == ("reported",)
    assert "positive engagement" in align_reason_with_evidence(
        "Time-sensitive.",
        notify,
    )
    assert render_reason(
        "safety_gate",
        True,
        safety,
    ) == (
        "The message contains high-risk wording or requests sensitive action."
        " Similar messages from this source were reported."
    )


def test_media_intent_detects_caption_ocr_disagreement():
    media = MediaContent(
        text="Limited time discount offer\nPayment invoice due",
        media_type="image",
        media_id="img1",
        status="ocr_extracted",
        confidence_cap=0.9,
        caption_text="Limited time discount offer",
        extracted_text="Payment invoice due",
        extraction_confidence=0.8,
    )

    analysis = analyze_media_intent(media, "business")

    assert analysis.caption is not None
    assert analysis.extracted is not None
    assert "message_type" in analysis.conflicts
    assert "promotion" in analysis.conflicts
    assert analysis.confidence_cap <= 0.68


def test_low_quality_ocr_does_not_override_clear_caption_intent():
    media = MediaContent(
        text="Payment invoice due\nsale",
        media_type="image",
        media_id="img2",
        status="ocr_extracted",
        confidence_cap=0.85,
        caption_text="Payment invoice due",
        extracted_text="sale",
        extraction_confidence=0.1,
    )

    analysis = analyze_media_intent(media, "personal")

    assert analysis.dominant_source == "caption"
    assert analysis.interpreted_text == "Payment invoice due"
    assert analysis.merged.primary_type == "payment"
    assert not analysis.merged.is_promotion
    assert "low_quality_extracted_content" in analysis.merged.ambiguities
