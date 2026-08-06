import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.features import ContextFeatures
from notification_router.media import MediaContent
from notification_router.media_intent import analyze_media_intent
from notification_router.retrieval import Evidence
from notification_router.uncertainty import assess_uncertainty


def _context(coverage=1.0):
    return ContextFeatures(
        urgency_adjustment=0.0,
        usefulness_adjustment=0.0,
        risk_adjustment=0.0,
        evidence=Evidence(),
        forwarded_count=0,
        promotions_allowed=None,
        context_coverage=coverage,
        in_quiet_hours=False,
        category_affinity=0.0,
    )


def test_conflicting_media_has_explicit_uncertainty_penalty():
    media = MediaContent(
        text="Limited time sale\nPayment due",
        media_type="image",
        media_id="img1",
        status="ocr_extracted",
        confidence_cap=0.9,
        caption_text="Limited time sale",
        extracted_text="Payment due",
        extraction_confidence=0.8,
    )
    analysis = analyze_media_intent(media, "business")

    uncertainty = assess_uncertainty(
        media,
        analysis,
        analysis.merged,
        _context(),
    )

    assert uncertainty.score > 0
    assert uncertainty.confidence_penalty >= 0.1
    assert uncertainty.confidence_cap <= 0.68
    assert "cross_modal_conflict" in uncertainty.reasons


def test_missing_media_and_sparse_context_are_explicit():
    media = MediaContent(
        text="",
        media_type="voice",
        media_id="voice1",
        status="missing",
        confidence_cap=0.55,
    )
    analysis = analyze_media_intent(media, "personal")

    uncertainty = assess_uncertainty(
        media,
        analysis,
        analysis.merged,
        _context(0.25),
    )

    assert uncertainty.confidence_cap <= 0.55
    assert {
        "missing_content",
        "media_fallback",
        "sparse_context",
    }.issubset(uncertainty.reasons)
