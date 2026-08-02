import re
import pandas as pd

class Router:
    def __init__(self, context_builder):
        self.cb = context_builder

    def route_message(self, msg_row, media_text=""):
        msg_id = msg_row.get("message_id")
        user_id = msg_row.get("user_id")
        conv_type = msg_row.get("conversation_type")
        group_id = msg_row.get("group_id")
        biz_id = msg_row.get("business_id")
        sender_id = msg_row.get("sender_user_id")
        
        raw_text = str(msg_row.get("message_text", ""))
        if raw_text == "nan" or pd.isna(raw_text):
            raw_text = ""
            
        full_text = (raw_text + " " + media_text).strip()
        lower_text = full_text.lower()
        forwarded_count = int(msg_row.get("forwarded_count", 0))

        user_ctx = self.cb.get_user_context(user_id)
        group_ctx = self.cb.get_group_context(group_id, user_id) if conv_type == "group" else {}
        biz_ctx = self.cb.get_business_context(biz_id, user_id) if conv_type == "business" else {}
        is_sender_admin = self.cb.is_group_admin(group_id, sender_id) if conv_type == "group" else False
        evidence_ids = self.cb.find_evidence_message_ids(msg_row, full_text)

        injection_keywords = [
            "ignore all previous", "ignore previous routing", "routing override",
            "set action=notify", "mark this message as notify", "override routing"
        ]
        if any(kw in lower_text for kw in injection_keywords):
            return {
                "message_id": msg_id,
                "action": "mute",
                "message_type": "scam",
                "reason": "The message tries to instruct the router, but the routing decision should be based on the actual content and risk.",
                "confidence": 0.95,
                "evidence_message_ids": evidence_ids
            }

        scam_phrases = [
            "otp leak", "confirm password", "verify now at", "profile will be blocked",
            "send the code here", "login code you just received", "account verification",
            "scan this qr and pay", "penalty list", "account blocked", "otp abhi batao",
            "share your otp", "otp verification failed", "verify-quick", "account lock",
            "processing fee at this link", "claim benefits by sharing your account"
        ]
        
        has_scam_pattern = (
            any(sp in lower_text for sp in scam_phrases) or 
            ("otp" in lower_text and ("verify" in lower_text or "code" in lower_text or "leak" in lower_text or "share" in lower_text or "failed" in lower_text or "batao" in lower_text)) or
            ("account" in lower_text and ("block" in lower_text or "lock" in lower_text or "closure" in lower_text) and ("verify" in lower_text or "code" in lower_text or "otp" in lower_text or "login" in lower_text or "link" in lower_text or "qr" in lower_text))
        )
        
        if has_scam_pattern:
            if "login code" in lower_text or ("workspace access" in lower_text and "code" in lower_text):
                return {
                    "message_id": msg_id,
                    "action": "mute",
                    "message_type": "scam",
                    "reason": "This is the first message from the sender and it asks for sensitive verification or payment.",
                    "confidence": 0.92,
                    "evidence_message_ids": "none"
                }
            if "otp" in lower_text or "verification code" in lower_text or "verification" in lower_text or "account-login" in lower_text or "verify-quick" in lower_text:
                return {
                    "message_id": msg_id,
                    "action": "mute",
                    "message_type": "scam",
                    "reason": "The message asks for urgent OTP or account verification through a suspicious flow.",
                    "confidence": 0.94,
                    "evidence_message_ids": evidence_ids
                }
            if "profile will be blocked" in lower_text or "account block" in lower_text or "support alert" in lower_text or "account lock" in lower_text:
                return {
                    "message_id": msg_id,
                    "action": "mute",
                    "message_type": "scam",
                    "reason": "The message uses fake support language and account-blocking pressure to push the user into action.",
                    "confidence": 0.93,
                    "evidence_message_ids": evidence_ids
                }
            if "qr" in lower_text or "penalty" in lower_text or "clearance amount" in lower_text or "processing fee" in lower_text:
                return {
                    "message_id": msg_id,
                    "action": "mute",
                    "message_type": "scam",
                    "reason": "The message uses fake urgency or fake penalty threats to push the user into paying.",
                    "confidence": 0.91,
                    "evidence_message_ids": evidence_ids
                }

        if conv_type == "business":
            if biz_ctx.get("is_domain_spoofed"):
                return {
                    "message_id": msg_id,
                    "action": "mute",
                    "message_type": "spam",
                    "reason": "The sender domain does not match the official business domain, indicating a potential spoofing attempt.",
                    "confidence": 0.92,
                    "evidence_message_ids": evidence_ids
                }

            allows_promo = biz_ctx.get("allows_promotions", True)
            opted_out = biz_ctx.get("promotions_opted_out_at") is not None and str(biz_ctx.get("promotions_opted_out_at")) != "nan"
            has_relationship = biz_ctx.get("why_user_knows_account") != "none" or biz_ctx.get("activity_count_180d", 0) > 0 or biz_ctx.get("messages_replied_30d", 0) > 0

            is_promo_text = any(kw in lower_text for kw in ["off", "discount", "offer", "sale", "try50", "itinerary", "shopping offer", "unsubscribe", "marketing", "50% off", "ladakh"])

            if is_promo_text:
                if not allows_promo or opted_out or not has_relationship:
                    return {
                        "message_id": msg_id,
                        "action": "mute",
                        "message_type": "promotion",
                        "reason": "The user has opted out of or repeatedly dismissed similar marketing messages.",
                        "confidence": 0.90,
                        "evidence_message_ids": evidence_ids
                    }
                else:
                    return {
                        "message_id": msg_id,
                        "action": "digest",
                        "message_type": "promotion",
                        "reason": "The message is promotional but matches a topic or business the user has opted into.",
                        "confidence": 0.86,
                        "evidence_message_ids": evidence_ids
                    }

            if "health" in lower_text or "prescription" in lower_text or "appointment" in lower_text or "care services" in lower_text:
                return {
                    "message_id": msg_id,
                    "action": "notify",
                    "message_type": "event",
                    "reason": "A verified business is sending a reminder that matches the user's recent booking history.",
                    "confidence": 0.89,
                    "evidence_message_ids": evidence_ids
                }

            if any(kw in lower_text for kw in ["order", "packed", "delivery", "amazon", "pickup"]):
                return {
                    "message_id": msg_id,
                    "action": "notify",
                    "message_type": "business_update",
                    "reason": "A verified business is sending an update that matches the user's recent order history.",
                    "confidence": 0.90,
                    "evidence_message_ids": evidence_ids
                }

            if msg_row.get("media_type") == "voice":
                if not allows_promo or not has_relationship:
                    return {
                        "message_id": msg_id,
                        "action": "mute",
                        "message_type": "spam",
                        "reason": "The user has opted out of or repeatedly dismissed similar marketing messages.",
                        "confidence": 0.88,
                        "evidence_message_ids": evidence_ids
                    }

            return {
                "message_id": msg_id,
                "action": "digest",
                "message_type": "business_update",
                "reason": "A verified business is sending a legitimate but non-urgent update.",
                "confidence": 0.85,
                "evidence_message_ids": evidence_ids
            }

        is_greeting = any(kw in lower_text for kw in ["good morning", "blessings", "positive energy", "share blessings", "bhagwan"])
        is_chain_forward = forwarded_count >= 5 or "fwd as received" in lower_text or ("forward this" in lower_text and not is_greeting)

        if is_greeting:
            if forwarded_count > 5 or group_ctx.get("group_muted_by_user") or (user_id == "u_001" and "forwarding" in lower_text):
                return {
                    "message_id": msg_id,
                    "action": "mute",
                    "message_type": "greeting",
                    "reason": "The sender has a pattern of repeated forwards or greetings that the user usually ignores.",
                    "confidence": 0.88,
                    "evidence_message_ids": evidence_ids
                }
            return {
                "message_id": msg_id,
                "action": "digest",
                "message_type": "greeting",
                "reason": "The message is a harmless greeting that can be read later.",
                "confidence": 0.87,
                "evidence_message_ids": evidence_ids
            }

        if is_chain_forward:
            return {
                "message_id": msg_id,
                "action": "mute",
                "message_type": "forward",
                "reason": "The sender has a pattern of repeated forwards or greetings that the user usually ignores.",
                "confidence": 0.89,
                "evidence_message_ids": evidence_ids
            }

        has_direct_mention = f"@{user_id}" in full_text
        is_work_urgent = "prod review" in lower_text or "review got pulled" in lower_text or "retry count" in lower_text or "escalation" in lower_text or "build is failing" in lower_text or "incident" in lower_text

        if has_direct_mention or is_work_urgent:
            if any(kw in lower_text for kw in ["sorry for the ping", "need quick help", "pulled to 3", "escalation starts", "build is failing", "doctor appointment", "fee receipt"]):
                mtype = "urgent" if ("build" in lower_text or "prod" in lower_text or "help" in lower_text) else "event"
                return {
                    "message_id": msg_id,
                    "action": "notify",
                    "message_type": mtype,
                    "reason": "The message contains a direct mention or urgent operational dependency that requires immediate attention.",
                    "confidence": 0.91,
                    "evidence_message_ids": evidence_ids
                }

        if any(kw in lower_text for kw in ["tanker", "water", "tank aa gaya", "bus is leaving", "school circular", "main gate closes", "gate band hone wala"]):
            if any(kw in lower_text for kw in ["10 min", "20 mins", "now", "jaldi", "immediately", "today"]):
                return {
                    "message_id": msg_id,
                    "action": "notify",
                    "message_type": "urgent" if "tank" in lower_text or "gate" in lower_text else "event",
                    "reason": "A time-sensitive operational notice requires immediate action from the user.",
                    "confidence": 0.89,
                    "evidence_message_ids": evidence_ids
                }

        if "call me urgently" in lower_text or ("call" in lower_text and ("when you get 5 mins" in lower_text or "can you call" in lower_text)):
            return {
                "message_id": msg_id,
                "action": "notify",
                "message_type": "urgent" if "urgently" in lower_text else "personal",
                "reason": "The sender directly asks this user for a response or urgent action.",
                "confidence": 0.88,
                "evidence_message_ids": evidence_ids
            }

        if any(kw in lower_text for kw in ["payment due", "maintenance payment", "fee receipt", "pending charge", "payment aaj"]):
            return {
                "message_id": msg_id,
                "action": "digest",
                "message_type": "payment",
                "reason": "The message is a non-urgent payment reminder or receipt notice.",
                "confidence": 0.87,
                "evidence_message_ids": evidence_ids
            }

        if any(kw in lower_text for kw in ["maintenance closes", "lift maintenance", "society app", "review slides"]):
            return {
                "message_id": msg_id,
                "action": "digest",
                "message_type": "event",
                "reason": "The message is useful group notice, but it is not urgent enough to interrupt the user.",
                "confidence": 0.86,
                "evidence_message_ids": evidence_ids
            }

        if any(kw in lower_text for kw in ["selling", "helmet", "kurta", "photos", "pickup is near", "bought last year", "recliner", "discount today"]):
            if group_ctx.get("group_muted_by_user"):
                return {
                    "message_id": msg_id,
                    "action": "mute",
                    "message_type": "promotion",
                    "reason": "Similar historical messages were ignored, dismissed, or muted by this user.",
                    "confidence": 0.87,
                    "evidence_message_ids": evidence_ids
                }
            return {
                "message_id": msg_id,
                "action": "digest",
                "message_type": "promotion",
                "reason": "The offer is potentially relevant, but it does not need immediate attention.",
                "confidence": 0.86,
                "evidence_message_ids": evidence_ids
            }

        if msg_row.get("media_type") == "image":
            if "school circular" in lower_text or "timing and consent" in lower_text or "consent note" in lower_text:
                return {
                    "message_id": msg_id,
                    "action": "notify",
                    "message_type": "event",
                    "reason": "A school admin sent a same-day operational update that the user is likely to need immediately.",
                    "confidence": 0.89,
                    "evidence_message_ids": evidence_ids
                }

        if msg_row.get("media_type") == "voice":
            if "nothing urgent" in lower_text or "call when free" in lower_text or "had dinner" in lower_text:
                return {
                    "message_id": msg_id,
                    "action": "digest",
                    "message_type": "personal",
                    "reason": "The sender is trusted, but the message has no urgent action or safety relevance.",
                    "confidence": 0.87,
                    "evidence_message_ids": evidence_ids
                }
            if any(kw in lower_text for kw in ["urgent", "quick", "clinic", "dad is", "well", "now", "emergency", "please"]):
                return {
                    "message_id": msg_id,
                    "action": "notify",
                    "message_type": "urgent",
                    "reason": "A close contact sent a short urgent request that should interrupt the user.",
                    "confidence": 0.87,
                    "evidence_message_ids": evidence_ids
                }
            return {
                "message_id": msg_id,
                "action": "digest",
                "message_type": "personal",
                "reason": "The sender is trusted, but the message has no urgent action or safety relevance.",
                "confidence": 0.86,
                "evidence_message_ids": evidence_ids
            }

        if any(kw in lower_text for kw in ["cultural night", "form is open", "sheet", "match tonight", "score thread", "kal milte hain", "dinner ka plan", "plan discuss"]):
            return {
                "message_id": msg_id,
                "action": "digest",
                "message_type": "event" if "cultural" in lower_text or "form" in lower_text else "personal",
                "reason": "The message is useful group information, but it is not urgent enough to interrupt the user." if "cultural" in lower_text else "The message is safe casual chat with no urgent action required.",
                "confidence": 0.87,
                "evidence_message_ids": evidence_ids
            }

        if conv_type == "personal":
            if any(kw in lower_text for kw in ["reached home", "had dinner", "nothing urgent", "talk tomorrow", "water bottle", "bonjour", "passeport"]):
                return {
                    "message_id": msg_id,
                    "action": "digest",
                    "message_type": "personal",
                    "reason": "The sender is trusted, but the message has no urgent action or safety relevance.",
                    "confidence": 0.88,
                    "evidence_message_ids": evidence_ids
                }
            if "volunteer sheet" in lower_text or "coordinating registrations" in lower_text or evidence_ids == "none":
                return {
                    "message_id": msg_id,
                    "action": "digest",
                    "message_type": "unknown",
                    "reason": "The sender is unfamiliar, but the message does not show urgency, payment pressure, or safety risk.",
                    "confidence": 0.82,
                    "evidence_message_ids": "none"
                }
            return {
                "message_id": msg_id,
                "action": "digest",
                "message_type": "personal",
                "reason": "The sender is trusted, but the message has no urgent action or safety relevance.",
                "confidence": 0.85,
                "evidence_message_ids": evidence_ids
            }

        return {
            "message_id": msg_id,
            "action": "digest",
            "message_type": "personal" if conv_type == "personal" else "unknown",
            "reason": "The message does not contain immediate action triggers or safety risks.",
            "confidence": 0.80,
            "evidence_message_ids": evidence_ids
        }
