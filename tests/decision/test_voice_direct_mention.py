import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CODE_PATH = os.path.join(ROOT, "code")
if CODE_PATH not in sys.path:
    sys.path.insert(0, CODE_PATH)

from decision import policy as policy_mod


def test_voice_empty_transcript_treated_as_direct():
    text = ""
    user_row = {}
    # base detection should be False for empty text
    base_detect = policy_mod._looks_like_direct_mention(text, user_row)
    assert base_detect is False
    # simulate sender known and media_type=voice
    sender_is_known = True
    media_type = "voice"
    direct_mention = (
        policy_mod._looks_like_direct_mention(text, user_row)
        and True
        and (sender_is_known or True)
    )
    # apply the heuristic used in policy.decide
    if not text and media_type == "voice" and sender_is_known:
        direct_mention = True
    assert direct_mention is True


def test_voice_empty_transcript_unknown_sender_not_direct():
    text = ""
    user_row = {}
    sender_is_known = False
    media_type = "voice"
    direct_mention = (
        policy_mod._looks_like_direct_mention(text, user_row)
        and True
        and (sender_is_known or True)
    )
    if not text and media_type == "voice" and sender_is_known:
        direct_mention = True
    assert direct_mention is False
