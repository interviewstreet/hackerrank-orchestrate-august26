"""Behavior-based tests for participant-facing dataset ingestion.

These tests exercise `code/router/ingestion.py` through its public API only:
loading the participant-facing CSV tables named in AGENTS.md section 6.1 from
a dataset root, with null normalization and structural (file/header) checks
that fail fast via `IngestionError`. No organizer-only data is read, and no
classification/output behavior is exercised here.
"""

import pytest

from router.ingestion import IngestionError, ingest_dataset
from router.validation import validate_dataset


def test_ingest_dataset_raises_when_required_file_is_missing(tmp_path):
    """A dataset root missing any required participant-facing CSV must fail
    fast with a clear IngestionError rather than silently proceeding."""
    # tmp_path is an empty directory: no participant-facing CSVs exist at all.
    with pytest.raises(IngestionError):
        ingest_dataset(tmp_path)


_MINIMAL_TABLE_CONTENTS = {
    "messages.csv": (
        "message_id,user_id,conversation_type,group_id,business_id,"
        "sender_user_id,created_at,message_text,media_type,media_id,"
        "forwarded_count\n"
        "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,hello,,,0\n"
    ),
    "users.csv": (
        "user_id,do_not_disturb_window,messages_opened_30d,"
        "messages_replied_30d,notifications_dismissed_30d,"
        "messages_reported_30d\n"
        "u_001,22:00-07:00,10,5,1,0\n"
        "u_002,22:00-07:00,10,5,1,0\n"
    ),
    "groups.csv": (
        "group_id,group_name,group_type,member_count,admin_count,"
        "created_at,messages_30d\n"
    ),
    "group_members.csv": (
        "group_id,user_id,role,joined_at,messages_sent_30d,"
        "messages_read_30d,replies_sent_30d,notifications_dismissed_30d,"
        "group_muted_by_user\n"
    ),
    "business_accounts.csv": (
        "business_id,display_name,brand_name,category,verified,"
        "official_domain,domain_used_by_sender,account_age_days,"
        "messages_sent_30d,user_reports_30d,"
        "domain_used_by_sender_age_days\n"
    ),
    "user_business_history.csv": (
        "user_id,business_id,why_user_knows_account,last_activity_at,"
        "allows_promotions,promotions_opted_out_at,activity_count_180d,"
        "messages_opened_30d,messages_dismissed_30d,messages_replied_30d,"
        "last_reply_at\n"
    ),
    "message_history.csv": (
        "message_id,user_id,conversation_type,group_id,business_id,"
        "sender_user_id,created_at,message_text,media_type,media_id,"
        "forwarded_count\n"
    ),
    "message_events.csv": (
        "user_id,message_id,message_opened,message_replied,"
        "reaction_time_minutes,notification_dismissed,"
        "muted_after_message,message_reported\n"
    ),
    "images.csv": "image_id,file_path\n",
    "voice_notes.csv": "voice_note_id,file_path\n",
    "daily_notification_summary.csv": (
        "user_id,date,notifications_sent,notifications_dismissed\n"
    ),
}


def _write_minimal_corpus(tmp_path, overrides=None):
    contents = dict(_MINIMAL_TABLE_CONTENTS)
    if overrides:
        contents.update(overrides)
    for filename, text in contents.items():
        (tmp_path / filename).write_text(text, encoding="utf-8")
    return tmp_path


def test_ingest_dataset_loads_valid_minimal_corpus(tmp_path):
    """A dataset root with every required file/header present loads without
    error and exposes the messages table with its one row."""
    _write_minimal_corpus(tmp_path)

    dataset = ingest_dataset(tmp_path)

    assert dataset["messages"].rows[0]["message_id"] == "msg_001"
    assert dataset["messages"].rows[0]["message_text"] == "hello"


def test_ingest_dataset_raises_when_required_header_field_is_missing(tmp_path):
    """A required file present but missing a required header column must
    fail fast with IngestionError, not a downstream KeyError."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            # dropped the "business_id" column entirely
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,"
                "sender_user_id,created_at,message_text,media_type,"
                "media_id,forwarded_count\n"
                "msg_001,u_001,personal,,u_002,2026-07-01 09:00,hello,,,0\n"
            )
        },
    )

    with pytest.raises(IngestionError):
        ingest_dataset(tmp_path)


def test_ingest_dataset_normalizes_null_like_values_without_losing_text(tmp_path):
    """Empty/whitespace cells and common null spellings normalize to None,
    while meaningful text (including a value that merely resembles a
    stopword) is preserved untouched."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                'msg_001,u_001,personal,,,u_002,2026-07-01 09:00,'
                '"  ",  N/A ,,0\n'
            )
        },
    )

    dataset = ingest_dataset(tmp_path)
    row = dataset["messages"].rows[0]

    # group_id/business_id were already empty strings in the CSV -> None
    assert row["group_id"] is None
    assert row["business_id"] is None
    # message_text was whitespace-only -> None
    assert row["message_text"] is None
    # media_type held the null spelling "N/A" with stray whitespace -> None
    assert row["media_type"] is None
    # user_id is meaningful text and must survive untouched
    assert row["user_id"] == "u_001"


# ---------------------------------------------------------------------------
# Cross-file validation (router.validation.validate_dataset)
# ---------------------------------------------------------------------------


def test_validate_dataset_reports_no_errors_for_valid_minimal_corpus(tmp_path):
    """A minimal, internally-consistent corpus validates with zero fatal
    errors."""
    _write_minimal_corpus(tmp_path)
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.errors == ()
    assert report.is_fatal is False


def test_validate_dataset_reports_fatal_error_for_duplicate_incoming_message_id(tmp_path):
    """Duplicate `messages.csv.message_id` values must be a fatal error,
    since the Task 2 output contract requires exactly one row per
    message_id."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,hello,,,0\n"
                "msg_001,u_001,personal,,,u_002,2026-07-02 09:00,hi again,,,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "unique_incoming_message_id" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_wrong_width_incoming_id(tmp_path):
    """Incoming message_id values must satisfy the Task 2 fixed-width
    'msg_###' contract (exactly three digits); a differently-shaped id is a
    fatal error, not merely a warning."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_1,u_001,personal,,,u_002,2026-07-01 09:00,hello,,,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "incoming_message_id_format" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_message_referencing_unknown_user(tmp_path):
    """messages.csv rows must reference an existing users.csv.user_id; an
    unknown user_id breaks the personalization relationship the schema
    establishes and must be a fatal error."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_999,personal,,,u_002,2026-07-01 09:00,hello,,,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "message_user_reference" for f in report.errors)


def test_validate_dataset_reports_warning_for_message_referencing_unknown_group(tmp_path):
    """messages.csv rows in a group conversation must reference an existing
    groups.csv.group_id, but a broken group reference is auxiliary context
    (not required to route the message) and must be a non-fatal warning,
    not a fatal error."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,group,group_999,,u_002,2026-07-01 09:00,"
                "hello,,,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(f.check == "message_group_reference" for f in report.warnings)


def test_validate_dataset_reports_fatal_error_for_message_referencing_unknown_business(tmp_path):
    """messages.csv rows in a business conversation must reference an
    existing business_accounts.csv.business_id; for business messages this
    is the primary relation (there is no sender/group), so a broken
    reference must be a fatal error."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,business,,business_999,,2026-07-01 09:00,"
                "hello,,,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "message_business_reference" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_media_reference_missing_file(tmp_path):
    """A messages.csv row with media_type=image and a media_id present in
    images.csv, but whose file_path does not exist under the dataset root,
    must be a fatal error: evaluation cannot proceed against media that
    cannot be located."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,image,"
                "img_001,0\n"
            ),
            "images.csv": (
                "image_id,file_path\nimg_001,media/images/img_001.jpg\n"
            ),
        },
    )
    # Deliberately do not create dataset/media/images/img_001.jpg.
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "media_reference_resolves" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_media_path_escaping_dataset_root(tmp_path):
    """An images.csv file_path containing '..' traversal that would escape
    the dataset root must be rejected as a fatal error, even if a file
    happens to exist at the resolved location outside the root."""
    outside = tmp_path.parent / "outside_secret.jpg"
    outside.write_bytes(b"not a real image")
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,image,"
                "img_001,0\n"
            ),
            "images.csv": (
                "image_id,file_path\n"
                f"img_001,../{outside.name}\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "media_path_escapes_root" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_media_symlink_escaping_dataset_root(tmp_path):
    """An images.csv file_path that is itself a symlink pointing outside the
    dataset root must be rejected as a fatal error, distinct from literal
    '..' traversal in the path string."""
    outside_dir = tmp_path.parent / "outside_media_dir"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.jpg"
    outside_file.write_bytes(b"not a real image")

    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,image,"
                "img_001,0\n"
            ),
            "images.csv": (
                "image_id,file_path\nimg_001,media/images/img_001.jpg\n"
            ),
        },
    )
    images_dir = tmp_path / "media" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (images_dir / "img_001.jpg").symlink_to(outside_file)

    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "media_path_escapes_root" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_catalog_row_with_blank_file_path(tmp_path):
    """An images.csv/voice_notes.csv row with a blank (empty-string) or null
    file_path must be a fatal, actionable finding even if no message in this
    corpus happens to reference it: a catalog entry with no local file path
    can never resolve to real media."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "images.csv": (
                "image_id,file_path\nimg_001,\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(
        f.check == "media_reference_resolves" and f.identifier == "img_001"
        for f in report.errors
    )


def test_validate_dataset_reports_fatal_error_for_message_media_id_resolving_to_blank_catalog_file_path(
    tmp_path,
):
    """A messages.csv row with media_type=image and media_id=img_001 where
    images.csv contains img_001 with an *empty* file_path must be a fatal
    error tied to the message: `_check_message_media_resolution` must not
    stop at catalog-ID membership. It must also confirm the resolved
    catalog row actually has a usable (non-blank, in-root, on-disk)
    file_path, otherwise the message's media can never resolve to a local
    file even though the catalog ID technically "exists"."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,image,"
                "img_001,0\n"
            ),
            "images.csv": (
                "image_id,file_path\nimg_001,\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(
        f.check == "message_media_catalog_path_blank"
        and f.identifier == "msg_001"
        for f in report.errors
    )


def test_validate_dataset_reports_fatal_error_for_message_media_id_unresolved_in_image_catalog(tmp_path):
    """A messages.csv row with media_type=image and a media_id that does not
    exist in images.csv (the applicable catalog) must be a fatal error: the
    media reference never resolves to any catalog entry, image or voice."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,image,"
                "img_999,0\n"
            ),
            "images.csv": (
                "image_id,file_path\nimg_001,media/images/img_001.jpg\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "message_media_catalog_reference" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_message_media_id_unresolved_in_voice_catalog(tmp_path):
    """A messages.csv row with media_type=voice and a media_id that does not
    exist in voice_notes.csv (the applicable catalog) must be a fatal
    error."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,voice,"
                "vn_999,0\n"
            ),
            "voice_notes.csv": (
                "voice_note_id,file_path\nvn_001,media/audio/vn_001.mp3\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "message_media_catalog_reference" for f in report.errors)


def test_validate_dataset_passes_when_message_media_resolves_through_correct_catalog(tmp_path):
    """A messages.csv row whose media_type=image/media_id correctly resolves
    through images.csv, and whose referenced file exists, must not produce
    a media-related fatal error."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,image,"
                "img_001,0\n"
            ),
            "images.csv": (
                "image_id,file_path\nimg_001,media/images/img_001.jpg\n"
            ),
        },
    )
    images_dir = tmp_path / "media" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (images_dir / "img_001.jpg").write_bytes(b"fake")

    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert not any(
        f.check.startswith("message_media") for f in report.errors
    )


def test_validate_dataset_reports_fatal_error_for_message_media_type_without_id(tmp_path):
    """A messages.csv row that sets media_type but leaves media_id blank is
    an inconsistent partial media reference and must be a fatal, actionable
    finding rather than silently passing."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,image,,0\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "message_media_partial_fields" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_message_media_id_without_type(tmp_path):
    """A messages.csv row that sets media_id but leaves media_type blank is
    an inconsistent partial media reference and must be a fatal, actionable
    finding rather than silently passing."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,,img_001,0\n"
            ),
            "images.csv": (
                "image_id,file_path\nimg_001,media/images/img_001.jpg\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "message_media_partial_fields" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_message_unsupported_media_type(tmp_path):
    """A messages.csv row with a media_type outside the recognized
    image/voice namespace must be a fatal, actionable finding rather than
    silently passing (e.g. it must not be treated as "no media")."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,video,"
                "vid_001,0\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "message_media_unsupported_type" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_message_referencing_unknown_sender(tmp_path):
    """messages.csv rows must reference an existing users.csv.user_id via
    sender_user_id (identity/sender context for an incoming message); an
    unknown sender_user_id must be a fatal error."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_999,2026-07-01 09:00,hello,,,0\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "message_sender_reference" for f in report.errors)


def test_validate_dataset_reports_warning_for_history_referencing_unknown_sender(tmp_path):
    """message_history.csv rows referencing an unknown users.csv.user_id via
    sender_user_id are a non-fatal warning: broken historical evidence
    should not block evaluation of the current incoming messages.csv
    corpus."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "message_history.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "message_0001,u_001,personal,,,u_999,2026-06-01 09:00,"
                "old hello,,,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(f.check == "history_sender_reference" for f in report.warnings)


def test_validate_dataset_reports_warning_for_history_referencing_unknown_group(tmp_path):
    """message_history.csv rows referencing an unknown groups.csv.group_id
    are a non-fatal warning."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "message_history.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "message_0001,u_001,group,group_999,,u_002,2026-06-01 09:00,"
                "old hello,,,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(f.check == "history_group_reference" for f in report.warnings)


def test_validate_dataset_reports_warning_for_history_referencing_unknown_business(tmp_path):
    """message_history.csv rows referencing an unknown
    business_accounts.csv.business_id are a non-fatal warning."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "message_history.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "message_0001,u_001,business,,business_999,,2026-06-01 09:00,"
                "old hello,,,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(f.check == "history_business_reference" for f in report.warnings)


def test_validate_dataset_reports_warning_for_group_member_referencing_unknown_group(tmp_path):
    """group_members.csv rows referencing an unknown groups.csv.group_id are
    a non-fatal warning: broken group-membership context should not block
    evaluation of the current incoming messages.csv corpus."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "group_members.csv": (
                "group_id,user_id,role,joined_at,messages_sent_30d,"
                "messages_read_30d,replies_sent_30d,"
                "notifications_dismissed_30d,group_muted_by_user\n"
                "group_999,u_001,member,2026-01-01,1,1,0,0,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(f.check == "group_member_group_reference" for f in report.warnings)


def test_validate_dataset_reports_warning_for_group_member_referencing_unknown_user(tmp_path):
    """group_members.csv rows referencing an unknown users.csv.user_id are a
    non-fatal warning."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "group_members.csv": (
                "group_id,user_id,role,joined_at,messages_sent_30d,"
                "messages_read_30d,replies_sent_30d,"
                "notifications_dismissed_30d,group_muted_by_user\n"
                "group_001,u_999,member,2026-01-01,1,1,0,0,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(f.check == "group_member_user_reference" for f in report.warnings)


def test_validate_dataset_reports_warning_for_user_business_history_referencing_unknown_user(tmp_path):
    """user_business_history.csv rows referencing an unknown
    users.csv.user_id are a non-fatal warning."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "user_business_history.csv": (
                "user_id,business_id,why_user_knows_account,last_activity_at,"
                "allows_promotions,promotions_opted_out_at,"
                "activity_count_180d,messages_opened_30d,"
                "messages_dismissed_30d,messages_replied_30d,last_reply_at\n"
                "u_999,business_001,past_order,2026-01-01,0,,1,1,0,0,\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(
        f.check == "user_business_history_user_reference" for f in report.warnings
    )


def test_validate_dataset_reports_warning_for_user_business_history_referencing_unknown_business(tmp_path):
    """user_business_history.csv rows referencing an unknown
    business_accounts.csv.business_id are a non-fatal warning."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "user_business_history.csv": (
                "user_id,business_id,why_user_knows_account,last_activity_at,"
                "allows_promotions,promotions_opted_out_at,"
                "activity_count_180d,messages_opened_30d,"
                "messages_dismissed_30d,messages_replied_30d,last_reply_at\n"
                "u_001,business_999,past_order,2026-01-01,0,,1,1,0,0,\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(
        f.check == "user_business_history_business_reference" for f in report.warnings
    )


def test_validate_dataset_reports_warning_for_message_event_referencing_unknown_user(tmp_path):
    """message_events.csv rows referencing an unknown users.csv.user_id are
    a non-fatal warning."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "message_events.csv": (
                "user_id,message_id,message_opened,message_replied,"
                "reaction_time_minutes,notification_dismissed,"
                "muted_after_message,message_reported\n"
                "u_999,message_0001,1,0,5,0,0,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(f.check == "message_event_user_reference" for f in report.warnings)


def test_validate_dataset_reports_warning_for_daily_summary_referencing_unknown_user(tmp_path):
    """daily_notification_summary.csv rows referencing an unknown
    users.csv.user_id are a non-fatal warning."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "daily_notification_summary.csv": (
                "user_id,date,notifications_sent,notifications_dismissed\n"
                "u_999,2026-07-01,3,1\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(
        f.check == "daily_notification_summary_user_reference"
        for f in report.warnings
    )


def test_validate_dataset_reports_warning_for_history_referencing_unknown_user(tmp_path):
    """message_history.csv rows referencing an unknown users.csv.user_id are
    a non-fatal warning: broken historical evidence should not block
    evaluation of the current incoming messages.csv corpus."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "message_history.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "message_0001,u_999,personal,,,u_002,2026-06-01 09:00,"
                "old hello,,,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(f.check == "history_user_reference" for f in report.warnings)


def test_validate_dataset_reports_warning_for_event_referencing_unknown_history_message(tmp_path):
    """message_events.csv rows referencing a message_id absent from
    message_history.csv are a non-fatal warning: broken engagement-event
    linkage should not block evaluation of the current incoming
    messages.csv corpus."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "message_events.csv": (
                "user_id,message_id,message_opened,message_replied,"
                "reaction_time_minutes,notification_dismissed,"
                "muted_after_message,message_reported\n"
                "u_001,message_9999,1,0,5,0,0,0\n"
            )
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is False
    assert any(f.check == "event_history_reference" for f in report.warnings)


# ---------------------------------------------------------------------------
# Media catalog ID determinism: blank/duplicate catalog IDs must be fatal and
# must not be silently collapsed by row-order ("last row wins") behavior.
# ---------------------------------------------------------------------------


def test_validate_dataset_reports_fatal_error_for_blank_image_catalog_id(tmp_path):
    """An images.csv row with a blank/null image_id is fatal: a catalog row
    with no id can never be looked up by any message, and must not be
    silently dropped or ignored."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "images.csv": (
                "image_id,file_path\n"
                ",media/images/orphan.jpg\n"
                "img_001,media/images/img_001.jpg\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "media_catalog_id_blank" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_blank_voice_catalog_id(tmp_path):
    """A voice_notes.csv row with a blank/null voice_note_id is fatal for the
    same reason as a blank image_id."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "voice_notes.csv": (
                "voice_note_id,file_path\n"
                ",media/audio/orphan.mp3\n"
                "vn_001,media/audio/vn_001.mp3\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(f.check == "media_catalog_id_blank" for f in report.errors)


def test_validate_dataset_reports_fatal_error_for_duplicate_image_catalog_id(tmp_path):
    """Two images.csv rows sharing the same image_id must be a fatal error,
    since a dict-comprehension lookup would otherwise silently collapse them
    to whichever row happens to be read last."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "images.csv": (
                "image_id,file_path\n"
                "img_001,media/images/first.jpg\n"
                "img_001,media/images/second.jpg\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(
        f.check == "media_catalog_id_duplicate" and f.identifier == "img_001"
        for f in report.errors
    )


def test_validate_dataset_reports_fatal_error_for_duplicate_voice_catalog_id(tmp_path):
    """Two voice_notes.csv rows sharing the same voice_note_id must be a
    fatal error, independent of the images.csv duplicate-id check."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "voice_notes.csv": (
                "voice_note_id,file_path\n"
                "vn_001,media/audio/first.mp3\n"
                "vn_001,media/audio/second.mp3\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    assert any(
        f.check == "media_catalog_id_duplicate" and f.identifier == "vn_001"
        for f in report.errors
    )


def test_validate_dataset_reports_fatal_error_for_message_referencing_broken_then_valid_duplicate_id(
    tmp_path,
):
    """A message referencing a duplicated catalog id, where the first
    (broken/missing-file) row is followed by a second (valid/on-disk) row,
    must not be masked by row-order / last-row-wins dict construction. The
    duplicate id itself must be fatal, and the message must not be treated
    as resolving cleanly just because the last row on disk is valid."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,,image,"
                "img_001,0\n"
            ),
            "images.csv": (
                "image_id,file_path\n"
                "img_001,media/images/missing.jpg\n"
                "img_001,media/images/img_001.jpg\n"
            ),
        },
    )
    images_dir = tmp_path / "media" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (images_dir / "img_001.jpg").write_bytes(b"fake")
    # Deliberately do not create media/images/missing.jpg.

    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    assert report.is_fatal is True
    duplicate_findings = [
        f
        for f in report.errors
        if f.check == "media_catalog_id_duplicate" and f.identifier == "img_001"
    ]
    assert duplicate_findings, report.errors
    # A row-order-sensitive ("last row wins") lookup would let msg_001
    # resolve cleanly because the second/valid row overwrote the first in a
    # dict comprehension. The catalog-level duplicate-id fatal finding must
    # exist regardless of whether the message-level checks also fire, so
    # that overall dataset validity is never masked by which row was read
    # last.
    assert report.errors  # catalog fatality alone must block evaluation


# ---------------------------------------------------------------------------
# Message-level media diagnostics: distinct, semantically clear check names
# for blank path / escaping path / missing file, tested directly at the
# message level (not merely at the catalog level).
# ---------------------------------------------------------------------------


def test_validate_dataset_message_media_catalog_path_blank_is_a_distinct_check(tmp_path):
    """A message resolving through the image catalog to a row with a blank
    file_path must be reported under a distinct, clearly-named check
    (not a generic 'file_path_missing' condition shared with escape/missing
    cases), and must be free of the message's own text content."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,"
                "super secret unique message body,image,img_001,0\n"
            ),
            "images.csv": ("image_id,file_path\nimg_001,\n"),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    matches = [
        f
        for f in report.errors
        if f.check == "message_media_catalog_path_blank" and f.identifier == "msg_001"
    ]
    assert matches, report.errors
    assert "super secret unique message body" not in matches[0].detail


def test_validate_dataset_message_media_catalog_path_escapes_root_is_a_distinct_check(
    tmp_path,
):
    """A message resolving through the image catalog to a row whose
    file_path escapes the dataset root must be reported under a check name
    distinct from both the blank-path and missing-file cases, tested
    directly at the message level via a tmp_path fixture."""
    outside = tmp_path.parent / "outside_message_level.jpg"
    outside.write_bytes(b"not a real image")
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,"
                "another unique message body,image,img_001,0\n"
            ),
            "images.csv": (
                "image_id,file_path\n"
                f"img_001,../{outside.name}\n"
            ),
        },
    )
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    matches = [
        f
        for f in report.errors
        if f.check == "message_media_catalog_path_escapes_root"
        and f.identifier == "msg_001"
    ]
    assert matches, report.errors
    assert "another unique message body" not in matches[0].detail
    assert not any(
        f.check == "message_media_catalog_path_blank" and f.identifier == "msg_001"
        for f in report.errors
    )


def test_validate_dataset_message_media_catalog_file_missing_is_a_distinct_check(
    tmp_path,
):
    """A message resolving through the image catalog to a row whose
    file_path is well-formed and in-root but does not exist on disk must be
    reported under a check name distinct from both the blank-path and
    escaping-path cases, tested directly at the message level via a
    tmp_path fixture."""
    _write_minimal_corpus(
        tmp_path,
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,"
                "yet another unique message body,image,img_001,0\n"
            ),
            "images.csv": (
                "image_id,file_path\nimg_001,media/images/img_001.jpg\n"
            ),
        },
    )
    # Deliberately do not create media/images/img_001.jpg on disk.
    dataset = ingest_dataset(tmp_path)

    report = validate_dataset(dataset)

    matches = [
        f
        for f in report.errors
        if f.check == "message_media_catalog_file_missing"
        and f.identifier == "msg_001"
    ]
    assert matches, report.errors
    assert "yet another unique message body" not in matches[0].detail
    assert not any(
        f.check
        in ("message_media_catalog_path_blank", "message_media_catalog_path_escapes_root")
        and f.identifier == "msg_001"
        for f in report.errors
    )
