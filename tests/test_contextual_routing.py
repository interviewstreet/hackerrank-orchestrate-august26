"""Metadata, safety, contextual action, and message-type tests."""

from __future__ import annotations

import pandas as pd
import pytest
from evaluation.metrics import evaluate_predictions
from notification_router.config import Settings
from notification_router.data import build_indexes, load_dataset
from notification_router.features.metadata import extract_metadata_features
from notification_router.features.temporal import is_in_quiet_hours, parse_quiet_window
from notification_router.models import Action, MessageType
from notification_router.retrieval import EvidenceSelector, PersonalizedRetriever
from notification_router.routing import ContextualRouter, RetrievalBehaviorRouter
from notification_router.safety.detector import assess_safety
from notification_router.safety.domains import domain_matches, extract_domains


@pytest.fixture(scope="module")
def contextual_data():  # type: ignore[no-untyped-def]
    settings = Settings.from_environment()
    tables = load_dataset(settings)
    indexes = build_indexes(tables, settings)
    retrieval_router = RetrievalBehaviorRouter(
        PersonalizedRetriever(indexes), EvidenceSelector(indexes)
    )
    router = ContextualRouter(retrieval_router)
    predictions = [
        router.predict(indexes.context_for_sample(message_id))
        for message_id in tables.sample_messages["message_id"].astype(str)
    ]
    return tables, indexes, router, predictions


def test_quiet_hours_support_overnight_and_day_windows() -> None:
    assert parse_quiet_window("22:00-07:00")[0].hour == 22
    assert is_in_quiet_hours(pd.Timestamp("2026-08-01 23:30"), "22:00-07:00")
    assert is_in_quiet_hours(pd.Timestamp("2026-08-01 06:59"), "22:00-07:00")
    assert not is_in_quiet_hours(pd.Timestamp("2026-08-01 07:00"), "22:00-07:00")
    assert is_in_quiet_hours(pd.Timestamp("2026-08-01 13:00"), "12:00-14:00")
    with pytest.raises(ValueError, match="Invalid quiet-hours"):
        parse_quiet_window("invalid")


def test_domain_parsing_and_official_matching() -> None:
    assert extract_domains("Use https://secure.example.com/a or fake-login.in now") == (
        "secure.example.com",
        "fake-login.in",
    )
    assert domain_matches("secure.example.com", "example.com")
    assert not domain_matches("example-login.com", "example.com")
    assert extract_domains("OCR version 11.2 and amount 199.00") == ()


@pytest.mark.parametrize(
    ("message_id", "text"),
    [
        (
            "msg_079",
            "Account block ho jayega, OTP abhi batao. Profile band ho jayega, jaldi karo.",
        ),
        (
            "msg_085",
            "Your bank account will be blocked today. Share the OTT for verification now.",
        ),
        (
            "msg_064",
            "Verify wallet and card details before midnight or processing will close.",
        ),
    ],
)
def test_multilingual_and_asr_credential_safety(
    contextual_data, message_id: str, text: str
) -> None:  # type: ignore[no-untyped-def]
    _, indexes, _, _ = contextual_data
    context = indexes.context_for_target(message_id)
    metadata = extract_metadata_features(context, text)
    safety = assess_safety(context, text, metadata)
    assert safety.scam


@pytest.mark.parametrize("message_id", ["msg_052", "msg_076"])
def test_high_risk_refund_business_request_is_scam(
    contextual_data, message_id: str
) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    context = indexes.context_for_target(message_id)
    text = str(context.message["message_text"])
    metadata = extract_metadata_features(context, text)
    safety = assess_safety(context, text, metadata)
    prediction = router.predict(context)
    assert safety.scam
    assert "sender_domain_mismatch" in safety.flags
    assert "high_risk_business_credential_request" in safety.flags
    assert prediction.action == Action.MUTE
    assert prediction.message_type == MessageType.SCAM


def test_non_admin_payment_link_with_negative_precedent_is_scam(
    contextual_data,
) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    context = indexes.context_for_target("msg_022")
    text = str(context.message["message_text"])
    metadata = extract_metadata_features(context, text)
    safety = assess_safety(context, text, metadata)
    prediction = router.predict(context)
    assert safety.scam
    assert "untrusted_payment_link" in safety.flags
    assert "negative_payment_link_precedent" in safety.flags
    assert prediction.action == Action.MUTE
    assert prediction.message_type == MessageType.SCAM


def test_payment_link_warning_is_not_a_scam(contextual_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    context = indexes.context_for_target("msg_021")
    text = str(context.message["message_text"])
    metadata = extract_metadata_features(context, text)
    safety = assess_safety(context, text, metadata)
    prediction = router.predict(context)
    assert not safety.unsafe
    assert prediction.message_type == MessageType.PAYMENT


def test_untrusted_marketing_robocall_is_spam_but_verified_offer_is_not(
    contextual_data,
) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    robocall = (
        "New launch apartments and 3 BHK homes. Dial 1 to know more, "
        "dial 8 to stop receiving messages and unsubscribe."
    )
    robocall_context = indexes.context_for_target("msg_087")
    robocall_metadata = extract_metadata_features(robocall_context, robocall)
    robocall_safety = assess_safety(
        robocall_context, robocall, robocall_metadata
    )
    robocall_prediction = router.predict(robocall_context, augmented_text=robocall)
    assert robocall_safety.spam
    assert robocall_prediction.action == Action.MUTE
    assert robocall_prediction.message_type == MessageType.SPAM

    verified_offer = (
        "These verified partner cards offer cashback. Press 1 now if interested."
    )
    offer_context = indexes.context_for_target("msg_084")
    offer_metadata = extract_metadata_features(offer_context, verified_offer)
    offer_safety = assess_safety(offer_context, verified_offer, offer_metadata)
    assert not offer_safety.unsafe


@pytest.mark.parametrize("message_id", ["msg_005", "msg_037", "msg_045", "msg_080"])
def test_operational_deadlines_beat_group_marketplace_or_event_terms(
    contextual_data, message_id: str
) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    prediction = router.predict(indexes.context_for_target(message_id))
    assert prediction.action == Action.NOTIFY
    assert prediction.message_type == MessageType.URGENT


def test_same_day_internship_form_deadline_is_urgent(contextual_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    prediction = router.predict(indexes.context_for_target("msg_060"))
    assert prediction.action == Action.NOTIFY
    assert prediction.message_type == MessageType.URGENT


@pytest.mark.parametrize(
    "message_id", ["msg_021", "msg_023", "msg_039", "msg_067", "msg_092"]
)
def test_legitimate_dues_statements_and_receipts_keep_payment_type(
    contextual_data, message_id: str
) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    prediction = router.predict(indexes.context_for_target(message_id))
    assert prediction.message_type == MessageType.PAYMENT


@pytest.mark.parametrize(
    "message_id",
    ["sample_msg_019", "sample_msg_020", "sample_msg_052", "sample_msg_053"],
)
def test_known_scam_patterns_force_mute(contextual_data, message_id: str) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    context = indexes.context_for_sample(message_id)
    text = str(context.message["message_text"])
    metadata = extract_metadata_features(context, text)
    safety = assess_safety(context, text, metadata)
    prediction = router.predict(context)
    assert safety.scam
    assert prediction.action == Action.MUTE
    assert prediction.message_type == MessageType.SCAM


def test_safety_advisory_does_not_trigger_scam(contextual_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    context = indexes.context_for_sample("sample_msg_048")
    text = str(context.message["message_text"])
    metadata = extract_metadata_features(context, text)
    safety = assess_safety(context, text, metadata)
    prediction = router.predict(context)
    assert not safety.unsafe
    assert prediction.message_type == MessageType.BUSINESS_UPDATE


def test_direct_request_metadata_and_notify_override(contextual_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    context = indexes.context_for_sample("sample_msg_006")
    metadata = extract_metadata_features(context, str(context.message["message_text"]))
    prediction = router.predict(context)
    assert metadata.direct_mention
    assert metadata.action_request
    assert metadata.negative_urgency
    assert prediction.action == Action.NOTIFY
    assert prediction.message_type == MessageType.PERSONAL


def test_all_non_voice_sample_actions_and_types_are_correct(contextual_data) -> None:  # type: ignore[no-untyped-def]
    tables, _, _, predictions = contextual_data
    prediction_by_id = {prediction.message_id: prediction for prediction in predictions}
    non_voice = tables.sample_messages.loc[tables.sample_messages["media_type"] != "voice"]
    assert len(non_voice) == 27
    for row in non_voice.to_dict(orient="records"):
        prediction = prediction_by_id[str(row["message_id"])]
        assert prediction.action.value == row["action"]
        assert prediction.message_type.value == row["message_type"]


def test_contextual_metric_regression(contextual_data) -> None:  # type: ignore[no-untyped-def]
    tables, indexes, _, predictions = contextual_data
    report = evaluate_predictions(
        tables.sample_messages,
        predictions,
        indexes,
        strategy="contextual_text",
        runtime_seconds=0.0,
    )
    assert report.action_accuracy == pytest.approx(0.966667)
    assert report.message_type_accuracy == pytest.approx(0.9)
    assert report.evidence_hit_rate == pytest.approx(0.892857)
    assert report.evidence_validity_rate == 1.0
    assert report.reason_coverage == 1.0


def test_all_target_messages_route_deterministically_and_safely(contextual_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    first = [
        router.predict(indexes.context_for_target(message_id))
        for message_id in indexes.target_messages
    ]
    second = [
        router.predict(indexes.context_for_target(message_id))
        for message_id in indexes.target_messages
    ]
    assert len(first) == 110
    assert [prediction.model_dump() for prediction in first] == [
        prediction.model_dump() for prediction in second
    ]
    for prediction in first:
        context = indexes.context_for_target(prediction.message_id)
        evidence_ids = tuple(
            value
            for value in prediction.evidence_message_ids.split(";")
            if value != "none"
        )
        assert len(evidence_ids) <= 3
        assert all(
            indexes.historical_messages[value]["user_id"] == context.message["user_id"]
            for value in evidence_ids
        )


def test_decision_trace_exposes_winning_rule_and_safe_reason(contextual_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    prediction, trace = router.predict_with_trace(indexes.context_for_target("msg_052"))
    assert trace.rule == "safety_override"
    assert trace.base_action in {"notify", "digest", "mute"}
    assert trace.final_action == "mute"
    assert "sender_domain_mismatch" in trace.safety_flags
    assert trace.evidence.selected_ids == tuple(
        prediction.evidence_message_ids.split(";")
    )
    assert "sender_domain_mismatch" not in prediction.reason
    assert 0.0 <= trace.final_confidence <= 1.0


def test_direct_request_trace_is_deterministic(contextual_data) -> None:  # type: ignore[no-untyped-def]
    _, indexes, router, _ = contextual_data
    context = indexes.context_for_sample("sample_msg_006")
    first_prediction, first_trace = router.predict_with_trace(context)
    second_prediction, second_trace = router.predict_with_trace(context)
    assert first_prediction == second_prediction
    assert first_trace == second_trace
    assert first_trace.rule == "direct_request"
    assert first_trace.contextual_confidence == 0.9
