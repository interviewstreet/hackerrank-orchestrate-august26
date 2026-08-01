"""
Pydantic schemas representing the core datasets used by the
WhatsApp Message Notification Router.

These models mirror the CSV structure and provide lightweight
validation during data ingestion.
"""

from typing import Optional

from pydantic import BaseModel, ConfigDict


class IncomingMessage(BaseModel):
    """
    Schema representing a row in messages.csv.
    """

    model_config = ConfigDict(extra="forbid")

    message_id: str
    user_id: str
    conversation_type: str
    group_id: Optional[str] = None
    business_id: Optional[str] = None
    sender_user_id: Optional[str] = None
    created_at: str
    message_text: Optional[str] = None
    media_type: Optional[str] = None
    media_id: Optional[str] = None
    forwarded_count: int


class User(BaseModel):
    """
    Schema representing a row in users.csv.
    """

    model_config = ConfigDict(extra="forbid")

    user_id: str
    do_not_disturb_window: Optional[str] = None
    messages_opened_30d: int
    messages_replied_30d: int
    notifications_dismissed_30d: int
    messages_reported_30d: int


class Group(BaseModel):
    """
    Schema representing a row in groups.csv.
    """

    model_config = ConfigDict(extra="forbid")

    group_id: str
    group_name: str
    group_type: str
    member_count: int
    admin_count: int
    created_at: str
    messages_30d: int


class BusinessAccount(BaseModel):
    """
    Schema representing a row in business_accounts.csv.
    """

    model_config = ConfigDict(extra="forbid")

    business_id: str
    display_name: str
    brand_name: str
    category: str
    verified: bool
    official_domain: str | None = None
    domain_used_by_sender: str | None = None
    account_age_days: int
    messages_sent_30d: int
    user_reports_30d: int
    domain_used_by_sender_age_days: int


class HistoricalMessage(BaseModel):
    """
    Schema representing a row in message_history.csv.
    """

    model_config = ConfigDict(extra="forbid")

    message_id: str
    user_id: str
    conversation_type: str
    group_id: Optional[str] = None
    business_id: Optional[str] = None
    sender_user_id: Optional[str] = None
    created_at: str
    message_text: Optional[str] = None
    media_type: Optional[str] = None
    media_id: Optional[str] = None
    forwarded_count: int