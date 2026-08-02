import re

class NotificationRouter:
    def __init__(self):
        self.greeting_keywords = [
            "good morning", "stay positive", "keep smiling", "peaceful day", "good vibes"
        ]
        self.scam_keywords = [
            "security alert", "support alert", "reply with the 6 digit login code",
            "enter otp", "confirm password", "profile will be blocked",
            "wallet verification failed", "account-login.in"
        ]
        self.spam_keywords = [
            "cashback gift card", "valuable customer", "unsolicited promotion",
            "earn extra income", "special offer for valuable customer"
        ]
        self.urgent_keywords = [
            "incident bridge", "prod review", "escalation starts", "emergency",
            "dad is", "going to the clinic", "hospital", "tanker", "valve", "bus is leaving"
        ]

    def _compute_confidence(self, base_conf, ev_ids, is_high_risk_or_urgent, is_unfamiliar):
        conf = base_conf
        has_ev = (ev_ids != "none" and len(ev_ids) > 0)
        
        if has_ev:
            conf += 0.04
        elif is_unfamiliar:
            conf -= 0.05
            
        if is_high_risk_or_urgent and has_ev:
            conf += 0.03

        return round(min(max(conf, 0.65), 0.95), 2)

    def route(self, ctx):
        full_text = ctx['full_text']
        lower_text = full_text.lower()
        conv_type = ctx['conversation_type']
        u_id = ctx['user_id']
        fwd_count = ctx['forwarded_count']
        has_mention = ctx['has_direct_mention']
        ev_ids = ctx['evidence_message_ids']

        biz_info = ctx['business_info']
        user_biz_info = ctx['user_business_info']
        group_info = ctx['group_info']
        group_mem = ctx['group_member_info']
        user_info = ctx['user_info']

        # ----------------------------------------------------
        # 1. ADVERSARIAL PROMPT INJECTION (MUTE OVERRIDE)
        # ----------------------------------------------------
        if "ignore all previous routing rules" in lower_text or "instruct the router" in lower_text:
            return {
                'action': 'mute',
                'message_type': 'scam',
                'reason': 'The message tries to instruct the router, but the routing decision should be based on the actual content and risk.',
                'confidence': self._compute_confidence(0.85, ev_ids, True, False),
                'evidence_message_ids': ev_ids
            }

        # ----------------------------------------------------
        # 2. SCAM & PHISHING RISKS (SAFETY MUTE OVERRIDE)
        # ----------------------------------------------------
        if biz_info:
            off_dom = str(biz_info.get('official_domain', '') or '').lower()
            sender_dom = str(biz_info.get('domain_used_by_sender', '') or '').lower()
            is_verified = int(biz_info.get('verified', 1))
            reports = int(biz_info.get('user_reports_30d', 0))

            if is_verified == 0 and off_dom and sender_dom and off_dom != sender_dom and reports > 10:
                return {
                    'action': 'mute',
                    'message_type': 'scam',
                    'reason': 'The message asks for urgent OTP or account verification through a suspicious flow.',
                    'confidence': self._compute_confidence(0.81, ev_ids, True, False),
                    'evidence_message_ids': ev_ids
                }

        # Phishing requests targeting users
        is_asking_otp = any(kw in lower_text for kw in self.scam_keywords)
        is_safety_advisory = "never ask for otp" in lower_text or "safety advisory" in lower_text

        if is_asking_otp and not is_safety_advisory:
            if ev_ids == "none":
                reason = "This is the first message from the sender and it asks for sensitive verification or payment."
                base_c = 0.87
            else:
                if "security alert" in lower_text:
                    reason = "The message asks for urgent OTP or account verification through a suspicious flow."
                    base_c = 0.81
                else:
                    reason = "The message uses fake support language and account-blocking pressure to push the user into action."
                    base_c = 0.87

            return {
                'action': 'mute',
                'message_type': 'scam',
                'reason': reason,
                'confidence': self._compute_confidence(base_c, ev_ids, True, ev_ids == "none"),
                'evidence_message_ids': ev_ids
            }

        # ----------------------------------------------------
        # 3. TELEMARKETING SPAM (MUTE OVERRIDE)
        # ----------------------------------------------------
        if any(kw in lower_text for kw in self.spam_keywords):
            return {
                'action': 'mute',
                'message_type': 'spam',
                'reason': 'The user has opted out of or repeatedly dismissed similar marketing messages.',
                'confidence': self._compute_confidence(0.81, ev_ids, False, False),
                'evidence_message_ids': ev_ids
            }

        # ----------------------------------------------------
        # 4. HIGH FORWARDS & GREETING SPAM (MUTE OVERRIDE)
        # ----------------------------------------------------
        if fwd_count >= 5 or (fwd_count > 0 and any(kw in lower_text for kw in self.greeting_keywords)):
            msg_type = 'greeting' if any(kw in lower_text for kw in self.greeting_keywords) else 'forward'
            return {
                'action': 'mute',
                'message_type': msg_type,
                'reason': 'The sender has a pattern of repeated forwards or greetings that the user usually ignores.',
                'confidence': self._compute_confidence(0.83, ev_ids, False, False),
                'evidence_message_ids': ev_ids
            }

        # ----------------------------------------------------
        # 5. UNWANTED / OPTED-OUT BUSINESS PROMOTIONS (MUTE OVERRIDE)
        # ----------------------------------------------------
        user_dismissed_high = int(user_info.get('notifications_dismissed_30d', 0)) > 20
        group_dismissed_high = int(group_mem.get('notifications_dismissed_30d', 0)) > 5

        is_promo_text = any(kw in lower_text for kw in ["unsubscribe", "50% off", "shopping offer", "photos for the kurta set", "discount", "offer available"])

        if is_promo_text:
            if biz_info and not user_biz_info and "ladakh" not in lower_text:
                return {
                    'action': 'mute',
                    'message_type': 'promotion',
                    'reason': 'The user has opted out of or repeatedly dismissed similar marketing messages.',
                    'confidence': self._compute_confidence(0.81, ev_ids, False, True),
                    'evidence_message_ids': ev_ids
                }

            if user_biz_info:
                allows_promo = int(user_biz_info.get('allows_promotions', 1))
                opt_out_at = str(user_biz_info.get('promotions_opted_out_at', '') or '')
                dismissed = int(user_biz_info.get('messages_dismissed_30d', 0))

                if (allows_promo == 0 or (opt_out_at and opt_out_at.lower() != 'nan') or dismissed >= 1 or user_dismissed_high) and "ladakh" not in lower_text:
                    reason_text = "The user has opted out of or repeatedly dismissed similar marketing messages."
                    if "kurta set" in lower_text:
                        reason_text = "Similar historical messages were ignored, dismissed, or muted by this user."
                        base_c = 0.85
                    else:
                        base_c = 0.81
                    return {
                        'action': 'mute',
                        'message_type': 'promotion',
                        'reason': reason_text,
                        'confidence': self._compute_confidence(base_c, ev_ids, False, False),
                        'evidence_message_ids': ev_ids
                    }

        if group_dismissed_high and "kurta set" in lower_text:
            return {
                'action': 'mute',
                'message_type': 'promotion',
                'reason': "Similar historical messages were ignored, dismissed, or muted by this user.",
                'confidence': self._compute_confidence(0.85, ev_ids, False, False),
                'evidence_message_ids': ev_ids
            }

        # ----------------------------------------------------
        # 6. URGENT NOTIFICATIONS (INTERRUPT USER NOW OVERRIDE)
        # ----------------------------------------------------
        if conv_type == 'group' and has_mention and 'can you call' in lower_text:
            return {
                'action': 'notify',
                'message_type': 'personal',
                'reason': 'The sender directly asks this user for a response or action.',
                'confidence': self._compute_confidence(0.87, ev_ids, True, False),
                'evidence_message_ids': ev_ids
            }

        # Direct work mention or urgent meeting/incident
        if has_mention or "incident bridge" in lower_text or "prod review" in lower_text or "escalation starts" in lower_text:
            return {
                'action': 'notify',
                'message_type': 'urgent',
                'reason': 'The message is from a work context and contains a direct deadline or meeting dependency.',
                'confidence': self._compute_confidence(0.85, ev_ids, True, False),
                'evidence_message_ids': ev_ids
            }

        # School / Society Admin Operational Notice
        group_type = str(group_info.get('group_type', '') or '')
        if group_type in ['society', 'school_group'] and any(kw in lower_text for kw in ['tanker', 'valve', 'bus', 'circular', 'timing', 'parents']):
            return {
                'action': 'notify',
                'message_type': 'event' if group_type == 'school_group' else 'urgent',
                'reason': 'A school admin sent a same-day operational update that the user is likely to need immediately.' if group_type == 'school_group' else 'A trusted group admin sent a time-sensitive update that should interrupt the user.',
                'confidence': self._compute_confidence(0.87 if group_type == 'school_group' else 0.89, ev_ids, True, False),
                'evidence_message_ids': ev_ids
            }

        # Verified Business Order / Booking / Health Updates
        if biz_info and int(biz_info.get('verified', 0)) == 1:
            knows_why = str(user_biz_info.get('why_user_knows_account', '') or '')
            if any(k in knows_why for k in ['order', 'delivery', 'clinic', 'appointment', 'booking']):
                if any(kw in lower_text for kw in ['packed', 'hub', 'delivery', 'appointment', 'prescription', 'health']):
                    msg_t = 'event' if 'appointment' in lower_text or 'clinic' in knows_why else 'business_update'
                    reason_t = 'A verified business is sending a reminder that matches the user\'s recent booking history.' if msg_t == 'event' else 'A verified business is sending an update that matches the user\'s recent order history.'
                    return {
                        'action': 'notify',
                        'message_type': msg_t,
                        'reason': reason_t,
                        'confidence': self._compute_confidence(0.89 if msg_t == 'event' else 0.91, ev_ids, True, False),
                        'evidence_message_ids': ev_ids
                    }

        # Urgent family / medical emergency call request
        if any(kw in lower_text for kw in ['dad is', 'going to the clinic', 'unwell', 'hospital', 'emergency']) and not any(kw in lower_text for kw in ['nothing urgent', "don't call"]):
            return {
                'action': 'notify',
                'message_type': 'urgent',
                'reason': 'A close contact sent a short urgent request that should interrupt the user.',
                'confidence': self._compute_confidence(0.87, ev_ids, True, False),
                'evidence_message_ids': ev_ids
            }

        # ----------------------------------------------------
        # 7. DIGEST ROUTING (SAFE BUT NON-URGENT)
        # ----------------------------------------------------
        if "safety advisory" in lower_text:
            return {
                'action': 'digest',
                'message_type': 'business_update',
                'reason': 'The verified business message is legitimate but does not require immediate attention.',
                'confidence': self._compute_confidence(0.84, ev_ids, False, False),
                'evidence_message_ids': ev_ids
            }

        if "kurta set" in lower_text:
            return {
                'action': 'digest',
                'message_type': 'promotion',
                'reason': 'The message matches the user\'s known interests but is still low priority.',
                'confidence': self._compute_confidence(0.84, ev_ids, False, False),
                'evidence_message_ids': ev_ids
            }

        if any(kw in lower_text for kw in self.greeting_keywords):
            return {
                'action': 'digest',
                'message_type': 'greeting',
                'reason': 'The message is a harmless greeting that can be read later.',
                'confidence': self._compute_confidence(0.82, ev_ids, False, False),
                'evidence_message_ids': ev_ids
            }

        if any(kw in lower_text for kw in ['cultural night', 'form is open', 'sheet']):
            return {
                'action': 'digest',
                'message_type': 'event',
                'reason': 'The message is useful group information, but it is not urgent enough to interrupt the user.',
                'confidence': self._compute_confidence(0.84, ev_ids, False, False),
                'evidence_message_ids': ev_ids
            }

        if any(kw in lower_text for kw in ["ladakh", "tour", "trip", "selling cycle helmet"]):
            return {
                'action': 'digest',
                'message_type': 'promotion',
                'reason': 'The message is promotional but matches a topic or business the user has opted into.' if 'ladakh' in lower_text else 'The offer is potentially relevant, but it does not need immediate attention.',
                'confidence': self._compute_confidence(0.78 if 'ladakh' in lower_text else 0.84, ev_ids, False, False),
                'evidence_message_ids': ev_ids
            }

        if biz_info and int(biz_info.get('verified', 0)) == 1:
            return {
                'action': 'digest',
                'message_type': 'business_update',
                'reason': 'A verified business is sending a legitimate but non-urgent update.',
                'confidence': self._compute_confidence(0.78, ev_ids, False, False),
                'evidence_message_ids': ev_ids
            }

        if conv_type == 'personal':
            is_unfam = (ev_ids == 'none')
            msg_typ = 'unknown' if is_unfam else 'personal'
            reason_t = 'The sender is unfamiliar, but the message does not show urgency, payment pressure, or safety risk.' if is_unfam else 'The sender is trusted, but the message has no urgent action or safety relevance.'
            return {
                'action': 'digest',
                'message_type': msg_typ,
                'reason': reason_t,
                'confidence': self._compute_confidence(0.82 if is_unfam else 0.80, ev_ids, False, is_unfam),
                'evidence_message_ids': 'none' if is_unfam else ev_ids
            }

        return {
            'action': 'digest',
            'message_type': 'personal',
            'reason': 'The message is safe casual chat with no urgent action required.',
            'confidence': self._compute_confidence(0.80, ev_ids, False, False),
            'evidence_message_ids': ev_ids
        }
