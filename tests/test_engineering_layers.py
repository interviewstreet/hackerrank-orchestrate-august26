import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from notification_router.classifier import classify_message_with_trace
from notification_router.context import DATA_DIR, get_context
from notification_router.harness import run_replay_harness
from notification_router.intent import analyze_content
from notification_router.openai_media import interpret_image
import notification_router.openai_media as openai_media
from notification_router.policy import PolicyDecision
from notification_router.review import review_ambiguous_decision
from notification_router.uncertainty import UncertaintyAssessment


def _uncertainty(score=0.6):
    return UncertaintyAssessment(
        score=score,
        confidence_penalty=0.1,
        confidence_cap=0.7,
        reasons=("semantic_ambiguity",),
    )


def test_openai_media_is_disabled_without_explicit_configuration(
    monkeypatch,
    tmp_path,
):
    monkeypatch.delenv("ENABLE_OPENAI_MEDIA", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    image = tmp_path / "image.png"
    image.write_bytes(b"not-called")

    result = interpret_image(str(image), "hash")

    assert result.status == "disabled"
    assert result.text == ""


def test_openai_vision_adapter_parses_bounded_structured_result(
    monkeypatch,
    tmp_path,
):
    class Responses:
        @staticmethod
        def create(**kwargs):
            assert kwargs["model"] == "test-vision"
            return type(
                "Response",
                (),
                {
                    "output_text": (
                        '{"summary":"Urgent payment poster",'
                        '"confidence":0.8,'
                        '"risk_signals":["impersonation"]}'
                    )
                },
            )()

    client = type("Client", (), {"responses": Responses()})()
    monkeypatch.setenv("ENABLE_OPENAI_MEDIA", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_VISION_MODEL", "test-vision")
    monkeypatch.setattr(openai_media, "_client", lambda: client)
    image = tmp_path / "image.png"
    image.write_bytes(b"image")

    result = interpret_image(str(image), "unique-vision-hash")

    assert result.status == "complete"
    assert result.text == "Urgent payment poster"
    assert result.confidence == 0.8
    assert result.risk_signals == ("impersonation",)


def test_bounded_review_defers_unclear_notification():
    semantic = analyze_content("Urgent update now", "personal")
    decision = PolicyDecision(
        action="notify",
        message_type="urgent",
        reason="Time-sensitive.",
        rule_id="urgency_notify",
        urgency=0.5,
        usefulness=0.0,
        risk=0.0,
    )

    reviewed = review_ambiguous_decision(
        decision,
        semantic,
        _uncertainty(),
        True,
    )

    assert reviewed.changed
    assert reviewed.decision.action == "digest"
    assert reviewed.decision.rule_id == "ambiguity_digest"
    assert reviewed.passes == 1


def test_typed_trace_and_harness_expose_bounded_execution():
    messages = pd.read_csv(DATA_DIR / "messages.csv").head(2)
    context = get_context()

    trace = classify_message_with_trace(
        messages.iloc[0].to_dict(),
        context,
    )
    report = run_replay_harness(messages, context)

    assert trace.context.message_id == messages.iloc[0]["message_id"]
    assert trace.review.passes <= 1
    assert report["contract_valid"]
    assert report["deterministic"]
    assert report["review"]["max_passes"] <= 1
