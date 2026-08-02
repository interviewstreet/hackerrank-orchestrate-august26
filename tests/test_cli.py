"""Black-box, subprocess-level contract tests for `code/main.py`.

Every test in this module invokes `code/main.py` as a real subprocess (the
same way an evaluator would run it from the terminal) against a synthetic
fixture dataset built only inside this test module. No repository
`dataset/` files are read, and no repository `output.csv` or other
repository file is ever written by these tests -- every dataset root and
output/handoff/log target is a `tmp_path` fixture path, and every run uses
`cwd=tmp_path` so even the *default* `output.csv` target lands inside the
temporary directory, never the repository root.

These tests exercise only the CLI's public, documented contract (argument
names, exit codes, stdout/stderr/file content); they know nothing about
`code/main.py`'s internal implementation.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MAIN_PY = _REPO_ROOT / "code" / "main.py"


# ---------------------------------------------------------------------------
# Synthetic fixture dataset (self-contained; no repository dataset/ files)
# ---------------------------------------------------------------------------

_VALID_TABLE_CONTENTS: dict[str, str] = {
    "messages.csv": (
        "message_id,user_id,conversation_type,group_id,business_id,"
        "sender_user_id,created_at,message_text,media_type,media_id,"
        "forwarded_count\n"
        "msg_001,u_001,personal,,,u_002,2026-07-01 09:00,"
        "Hi there how are you,,,0\n"
        "msg_002,u_001,personal,,,u_002,2026-07-02 09:00,"
        "\"You have been selected for a reward, click here to claim now!\","
        ",,0\n"
        "msg_003,u_003,personal,,,u_004,2026-07-03 09:00,"
        "Meeting reminder tomorrow at 10am,,,0\n"
    ),
    "users.csv": (
        "user_id,do_not_disturb_window,messages_opened_30d,"
        "messages_replied_30d,notifications_dismissed_30d,"
        "messages_reported_30d\n"
        "u_001,22:00-07:00,10,5,1,0\n"
        "u_002,,10,5,1,0\n"
        "u_003,,10,5,1,0\n"
        "u_004,,10,5,1,0\n"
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
        "message_0001,u_001,personal,,,u_002,2026-06-30 09:00,"
        "previous chat text between these two users,,,0\n"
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

# A "raw fixture body" string that must never leak, verbatim, into any
# written handoff/log artifact (aside from the CSV `reason` field, which is
# allowed to cite classification-derived rationale only, never raw text).
_RAW_SCAM_TEXT = "You have been selected for a reward, click here to claim now!"
_RAW_HISTORY_TEXT = "previous chat text between these two users"


def _write_dataset(root: Path, overrides: dict[str, str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    contents = dict(_VALID_TABLE_CONTENTS)
    if overrides:
        contents.update(overrides)
    for filename, text in contents.items():
        (root / filename).write_text(text, encoding="utf-8")
    return root


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(_MAIN_PY), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=60,
    )


# ---------------------------------------------------------------------------
# --help
# ---------------------------------------------------------------------------


def test_help_exits_zero_and_prints_usage_to_stdout(tmp_path):
    result = _run_cli(["--help"], cwd=tmp_path)
    assert result.returncode == 0
    assert "usage" in result.stdout.lower()
    assert "validate" in result.stdout
    assert "run" in result.stdout


# ---------------------------------------------------------------------------
# Bad argparse usage
# ---------------------------------------------------------------------------


def test_missing_required_argument_exits_two(tmp_path):
    result = _run_cli(["run"], cwd=tmp_path)
    assert result.returncode == 2


def test_unknown_command_exits_two(tmp_path):
    result = _run_cli(["not-a-real-command"], cwd=tmp_path)
    assert result.returncode == 2


def test_no_arguments_exits_nonzero_without_traceback(tmp_path):
    result = _run_cli([], cwd=tmp_path)
    assert result.returncode != 0
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# validate: success and fatal-failure behavior, no output artifact ever
# ---------------------------------------------------------------------------


def test_validate_succeeds_on_a_valid_fixture_dataset(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")

    result = _run_cli(["validate", "--dataset-path", str(dataset_root)], cwd=tmp_path)

    assert result.returncode == 0
    assert "Traceback" not in result.stderr
    # validate never produces a submission artifact.
    assert not (tmp_path / "output.csv").exists()


def test_validate_fails_cleanly_on_fatal_reference_error(tmp_path):
    dataset_root = _write_dataset(
        tmp_path / "dataset",
        overrides={
            # sender_user_id references a user that does not exist in
            # users.csv: a fatal cross-file reference error.
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_999,2026-07-01 09:00,hello,,,0\n"
            )
        },
    )

    result = _run_cli(["validate", "--dataset-path", str(dataset_root)], cwd=tmp_path)

    assert result.returncode != 0
    assert result.returncode != 2  # this is a data-contract failure, not bad CLI usage
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "output.csv").exists()


def test_validate_fails_cleanly_when_dataset_path_missing(tmp_path):
    missing_root = tmp_path / "does-not-exist"

    result = _run_cli(["validate", "--dataset-path", str(missing_root)], cwd=tmp_path)

    assert result.returncode != 0
    assert result.returncode != 2
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# run: writes a valid output.csv (default + explicit target), never CSV to
# stdout, diagnostics on stderr.
# ---------------------------------------------------------------------------


def test_run_writes_valid_csv_to_default_output_path(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")

    result = _run_cli(["run", "--dataset-path", str(dataset_root)], cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    output_path = tmp_path / "output.csv"
    assert output_path.exists()

    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "message_id,action,message_type,reason,confidence,evidence_message_ids"
    body_lines = lines[1:]
    assert len(body_lines) == 3
    message_ids = {line.split(",")[0] for line in body_lines}
    assert message_ids == {"msg_001", "msg_002", "msg_003"}

    # No CSV/record content on stdout; stdout is unused for `run`.
    assert result.stdout.strip() == ""
    assert "message_id" not in result.stdout


def test_run_writes_valid_csv_to_explicit_output_path(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")
    output_path = tmp_path / "custom-output.csv"

    result = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(output_path),
        ],
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert output_path.exists()
    assert not (tmp_path / "output.csv").exists()


def test_run_diagnostics_go_to_stderr_not_stdout(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")

    result = _run_cli(["run", "--dataset-path", str(dataset_root), "--verbose"], cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""
    # Some diagnostic content is expected on stderr with --verbose.
    assert result.stderr.strip() != ""


# ---------------------------------------------------------------------------
# --routing-handoff-path: optional JSONL, safe schema, no raw content
# ---------------------------------------------------------------------------


def test_run_with_handoff_path_creates_valid_safe_jsonl(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")
    handoff_path = tmp_path / "handoff.jsonl"

    result = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--routing-handoff-path",
            str(handoff_path),
        ],
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert handoff_path.exists()

    lines = handoff_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3  # one handoff record per input message

    required_keys = {
        "schema_version",
        "message_id",
        "top_level_domain",
        "topic_tags",
        "action",
        "message_type",
        "confidence",
        "risk_level",
        "trust_level",
        "policy_basis",
        "correlation_id",
    }
    seen_message_ids = set()
    for line in lines:
        record = json.loads(line)
        assert required_keys.issubset(record.keys())
        seen_message_ids.add(record["message_id"])

        # No raw fixture body/media content anywhere in the record.
        serialized = json.dumps(record)
        assert _RAW_SCAM_TEXT not in serialized
        assert _RAW_HISTORY_TEXT not in serialized
        assert "media_id" not in record
        assert "media_content" not in record
        assert "rationale" not in record
        assert "reason" not in record

    assert seen_message_ids == {"msg_001", "msg_002", "msg_003"}

    # No raw fixture content on stdout either.
    assert _RAW_SCAM_TEXT not in result.stdout
    assert _RAW_HISTORY_TEXT not in result.stdout


# ---------------------------------------------------------------------------
# Existing output/handoff requires --overwrite; --overwrite replaces safely.
# ---------------------------------------------------------------------------


def test_run_rejects_existing_output_without_overwrite(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")
    output_path = tmp_path / "output.csv"
    output_path.write_text("pre-existing content that must survive\n", encoding="utf-8")

    result = _run_cli(
        ["run", "--dataset-path", str(dataset_root), "--output-path", str(output_path)],
        cwd=tmp_path,
    )

    assert result.returncode != 0
    assert result.returncode != 2
    assert "Traceback" not in result.stderr
    assert output_path.read_text(encoding="utf-8") == "pre-existing content that must survive\n"


def test_run_overwrite_flag_replaces_existing_output_safely(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")
    output_path = tmp_path / "output.csv"
    output_path.write_text("stale content\n", encoding="utf-8")

    result = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(output_path),
            "--overwrite",
        ],
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    content = output_path.read_text(encoding="utf-8")
    assert "stale content" not in content
    assert content.splitlines()[0] == "message_id,action,message_type,reason,confidence,evidence_message_ids"


def test_run_rejects_existing_handoff_without_overwrite(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")
    handoff_path = tmp_path / "handoff.jsonl"
    handoff_path.write_text('{"pre_existing": true}\n', encoding="utf-8")
    output_path = tmp_path / "output.csv"

    result = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(output_path),
            "--routing-handoff-path",
            str(handoff_path),
        ],
        cwd=tmp_path,
    )

    assert result.returncode != 0
    assert result.returncode != 2
    assert handoff_path.read_text(encoding="utf-8") == '{"pre_existing": true}\n'
    # Reject-before-write means no output.csv is created either.
    assert not output_path.exists()


def test_run_overwrite_flag_replaces_existing_handoff_safely(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")
    handoff_path = tmp_path / "handoff.jsonl"
    handoff_path.write_text('{"pre_existing": true}\n', encoding="utf-8")
    output_path = tmp_path / "output.csv"

    result = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(output_path),
            "--routing-handoff-path",
            str(handoff_path),
            "--overwrite",
        ],
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    content = handoff_path.read_text(encoding="utf-8")
    assert "pre_existing" not in content
    assert output_path.exists()


# ---------------------------------------------------------------------------
# --policy-file: valid policy changes action (never message_type contract);
# malformed policy fails cleanly.
# ---------------------------------------------------------------------------


def test_policy_file_changes_action_but_not_message_type_contract(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")

    baseline_output = tmp_path / "baseline.csv"
    result_baseline = _run_cli(
        ["run", "--dataset-path", str(dataset_root), "--output-path", str(baseline_output)],
        cwd=tmp_path,
    )
    assert result_baseline.returncode == 0, result_baseline.stderr

    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        json.dumps({"user_overrides": {"u_003": {"topics": {"event": "mute"}}}}),
        encoding="utf-8",
    )
    overridden_output = tmp_path / "overridden.csv"
    result_override = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(overridden_output),
            "--policy-file",
            str(policy_path),
        ],
        cwd=tmp_path,
    )
    assert result_override.returncode == 0, result_override.stderr

    def _row_for(path: Path, message_id: str) -> list[str]:
        lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines[1:]:
            fields = line.split(",")
            if fields[0] == message_id:
                return fields
        raise AssertionError(f"{message_id} not found in {path}")

    baseline_row = _row_for(baseline_output, "msg_003")
    overridden_row = _row_for(overridden_output, "msg_003")

    # message_type (the submission enum contract) is unaffected by policy.
    assert baseline_row[2] == overridden_row[2] == "event"
    # action changes due to the explicit per-user override.
    assert overridden_row[1] == "mute"


def test_malformed_policy_json_fails_cleanly(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")
    policy_path = tmp_path / "bad-policy.json"
    policy_path.write_text("{not valid json", encoding="utf-8")
    output_path = tmp_path / "output.csv"

    result = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(output_path),
            "--policy-file",
            str(policy_path),
        ],
        cwd=tmp_path,
    )

    assert result.returncode != 0
    assert result.returncode != 2
    assert "Traceback" not in result.stderr
    assert not output_path.exists()


def test_policy_json_with_invalid_action_value_fails_cleanly(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")
    policy_path = tmp_path / "bad-policy.json"
    policy_path.write_text(
        json.dumps({"default": {"baseline_action": "not_a_real_action"}}),
        encoding="utf-8",
    )
    output_path = tmp_path / "output.csv"

    result = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(output_path),
            "--policy-file",
            str(policy_path),
        ],
        cwd=tmp_path,
    )

    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert not output_path.exists()


# ---------------------------------------------------------------------------
# --log-file: diagnostics land there; no CSV content anywhere but the target
# ---------------------------------------------------------------------------


def test_log_file_receives_diagnostics_and_stdout_has_no_csv(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")
    log_path = tmp_path / "router.log"
    output_path = tmp_path / "output.csv"

    result = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(output_path),
            "--log-file",
            str(log_path),
            "--verbose",
        ],
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert log_path.exists()
    log_content = log_path.read_text(encoding="utf-8")
    assert log_content.strip() != ""
    assert "message_id,action,message_type" not in log_content
    assert result.stdout.strip() == ""
    assert output_path.exists()


# ---------------------------------------------------------------------------
# Determinism: two independent runs on the same input/policy are
# byte-identical (CSV + handoff).
# ---------------------------------------------------------------------------


def test_two_independent_runs_are_byte_identical(tmp_path):
    dataset_root = _write_dataset(tmp_path / "dataset")

    run_a_dir = tmp_path / "run_a"
    run_b_dir = tmp_path / "run_b"
    run_a_dir.mkdir()
    run_b_dir.mkdir()

    output_a = run_a_dir / "output.csv"
    output_b = run_b_dir / "output.csv"
    handoff_a = run_a_dir / "handoff.jsonl"
    handoff_b = run_b_dir / "handoff.jsonl"

    result_a = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(output_a),
            "--routing-handoff-path",
            str(handoff_a),
        ],
        cwd=tmp_path,
    )
    result_b = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(output_b),
            "--routing-handoff-path",
            str(handoff_b),
        ],
        cwd=tmp_path,
    )

    assert result_a.returncode == 0, result_a.stderr
    assert result_b.returncode == 0, result_b.stderr
    assert output_a.read_text(encoding="utf-8") == output_b.read_text(encoding="utf-8")
    assert handoff_a.read_text(encoding="utf-8") == handoff_b.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Fatal input validation during `run` writes no output/handoff target.
# ---------------------------------------------------------------------------


def test_run_input_validation_failure_writes_no_output_or_handoff(tmp_path):
    dataset_root = _write_dataset(
        tmp_path / "dataset",
        overrides={
            "messages.csv": (
                "message_id,user_id,conversation_type,group_id,business_id,"
                "sender_user_id,created_at,message_text,media_type,media_id,"
                "forwarded_count\n"
                "msg_001,u_001,personal,,,u_999,2026-07-01 09:00,hello,,,0\n"
            )
        },
    )
    output_path = tmp_path / "output.csv"
    handoff_path = tmp_path / "handoff.jsonl"

    result = _run_cli(
        [
            "run",
            "--dataset-path",
            str(dataset_root),
            "--output-path",
            str(output_path),
            "--routing-handoff-path",
            str(handoff_path),
        ],
        cwd=tmp_path,
    )

    assert result.returncode != 0
    assert result.returncode != 2
    assert "Traceback" not in result.stderr
    assert not output_path.exists()
    assert not handoff_path.exists()
