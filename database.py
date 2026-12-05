

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import DateTime, Float, Integer, String, Text, UniqueConstraint, create_engine, delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

PROJECT_ROOT = Path(__file__).resolve().parent
configured_database_path = Path(
    os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "lasu_chat_history.sqlite3"))
).expanduser()
DATABASE_PATH = (
    configured_database_path
    if configured_database_path.is_absolute()
    else PROJECT_ROOT / configured_database_path
).resolve()
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
MAX_CONVERSATIONS = 500
try:
    LAGOS_TIMEZONE = ZoneInfo("Africa/Lagos")
except ZoneInfoNotFoundError:
    # Lagos currently uses UTC+1 year-round; this keeps Windows local runs usable
    # when the operating system has no IANA timezone database installed.
    LAGOS_TIMEZONE = timezone(timedelta(hours=1), name="Africa/Lagos")

engine = create_engine(
    f"sqlite:///{DATABASE_PATH.as_posix()}",
    connect_args={"check_same_thread": False},
)


class Base(DeclarativeBase):
    pass


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(128), index=True)
    role: Mapped[str] = mapped_column(String(10))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class UsageRecord(Base):
    __tablename__ = "usage_records"

    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        primary_key=True,
        default=lambda: datetime.now(timezone.utc),
    )
    visitor_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    response_time_seconds: Mapped[float] = mapped_column(Float)


class FeedbackRecord(Base):
    __tablename__ = "feedback_records"
    __table_args__ = (
        UniqueConstraint(
            "conversation_id",
            "message_id",
            name="uq_feedback_conversation_message",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    visitor_id: Mapped[str] = mapped_column(String(128), index=True)
    conversation_id: Mapped[str] = mapped_column(String(128), index=True)
    message_id: Mapped[str] = mapped_column(String(128))
    rating: Mapped[str] = mapped_column(String(4))
    reason: Mapped[str] = mapped_column(String(32), default="")
    question: Mapped[str | None] = mapped_column(Text, nullable=True)
    answer: Mapped[str | None] = mapped_column(Text, nullable=True)


def initialize_database() -> None:
    """Create the application tables if they do not already exist."""
    Base.metadata.create_all(engine)


def save_feedback(
    visitor_id: str,
    conversation_id: str,
    message_id: str,
    rating: str,
    reason: str = "",
    question: str | None = None,
    answer: str | None = None,
    max_votes_per_hour: int = 30,
) -> str:
    """Save one vote, enforce per-visitor rate limits, and ignore duplicates."""
    now = datetime.now(timezone.utc)
    cutoff = (now - timedelta(hours=1)).replace(tzinfo=None)
    identity_filter = (
        FeedbackRecord.conversation_id == conversation_id,
        FeedbackRecord.message_id == message_id,
    )

    with Session(engine) as session:
        duplicate = session.scalar(
            select(FeedbackRecord.id).where(*identity_filter)
        )
        if duplicate is not None:
            return "duplicate"

        votes_in_last_hour = session.scalar(
            select(func.count(FeedbackRecord.id)).where(
                FeedbackRecord.visitor_id == visitor_id,
                FeedbackRecord.timestamp >= cutoff,
            )
        ) or 0
        if votes_in_last_hour >= max_votes_per_hour:
            return "rate_limited"

        session.add(
            FeedbackRecord(
                visitor_id=visitor_id,
                conversation_id=conversation_id,
                message_id=message_id,
                rating=rating,
                reason=reason if rating == "down" else "",
                question=question if rating == "down" else None,
                answer=answer if rating == "down" else None,
                timestamp=now,
            )
        )
        try:
            session.commit()
        except IntegrityError:
            session.rollback()
            return "duplicate"

    return "saved"


def get_recent_negative_feedback(limit: int = 50) -> list[dict[str, str | None]]:
    """Return recent negative feedback without visitor or conversation IDs."""
    with Session(engine) as session:
        rows = session.scalars(
            select(FeedbackRecord)
            .where(FeedbackRecord.rating == "down")
            .order_by(FeedbackRecord.timestamp.desc(), FeedbackRecord.id.desc())
            .limit(limit)
        ).all()
    feedback_items = []
    for row in rows:
        timestamp = row.timestamp
        if timestamp and timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        feedback_items.append(
            {
                "timestamp": timestamp.isoformat() if timestamp else "",
                "reason": row.reason,
                "question": row.question,
                "answer": row.answer,
            }
        )
    return feedback_items


def load_recent_history(conversation_id: str, limit: int = 6) -> list[tuple[str, str]]:
    """Return the latest messages in chronological order as (role, content)."""
    with Session(engine) as session:
        rows = session.scalars(
            select(ChatMessage)
            .where(ChatMessage.conversation_id == conversation_id)
            .order_by(ChatMessage.id.desc())
            .limit(limit)
        ).all()
    return [(row.role, row.content) for row in reversed(rows)]


def save_successful_turn(conversation_id: str, question: str, answer: str) -> None:
    """Persist both messages for a completed turn and prune old conversations."""
    with Session(engine) as session, session.begin():
        session.add_all(
            [
                ChatMessage(conversation_id=conversation_id, role="human", content=question),
                ChatMessage(conversation_id=conversation_id, role="ai", content=answer),
            ]
        )
        session.flush()

        recent_ids = (
            select(
                ChatMessage.conversation_id,
                func.max(ChatMessage.id).label("latest_message_id"),
            )
            .group_by(ChatMessage.conversation_id)
            .order_by(func.max(ChatMessage.id).desc())
            .limit(MAX_CONVERSATIONS)
            .subquery()
        )
        session.execute(
            delete(ChatMessage).where(
                ChatMessage.conversation_id.not_in(
                    select(recent_ids.c.conversation_id)
                )
            )
        )


def record_usage(
    visitor_id: str,
    conversation_id: str,
    response_time_seconds: float,
) -> None:
    """Store metadata about a successful answer without storing its text."""
    with Session(engine) as session, session.begin():
        session.add(
            UsageRecord(
                visitor_id=visitor_id,
                conversation_id=conversation_id,
                response_time_seconds=response_time_seconds,
            )
        )


def get_usage_stats() -> dict[str, object]:
    """Return usage totals with day windows measured in Africa/Lagos time."""
    now_utc = datetime.now(timezone.utc)
    now_lagos = now_utc.astimezone(LAGOS_TIMEZONE)
    start_today_lagos = now_lagos.replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )
    start_last_seven_days_lagos = now_lagos - timedelta(days=7)

    # SQLite stores DateTime values without the timezone offset, so compare using
    # naive UTC boundaries against the UTC timestamps written by record_usage.
    now_utc_naive = now_utc.replace(tzinfo=None)
    start_today_utc = start_today_lagos.astimezone(timezone.utc).replace(tzinfo=None)
    start_last_seven_days_utc = (
        start_last_seven_days_lagos
        .astimezone(timezone.utc)
        .replace(tzinfo=None)
    )
    feedback_last_seven_days_utc = (
        (now_utc - timedelta(days=7)).replace(tzinfo=None)
    )

    with Session(engine) as session:
        questions_today = session.scalar(
            select(func.count(UsageRecord.timestamp)).where(
                UsageRecord.timestamp >= start_today_utc,
                UsageRecord.timestamp <= now_utc_naive,
            )
        ) or 0
        questions_last_7_days = session.scalar(
            select(func.count(UsageRecord.timestamp)).where(
                UsageRecord.timestamp >= start_last_seven_days_utc,
                UsageRecord.timestamp <= now_utc_naive,
            )
        ) or 0
        questions_total = session.scalar(
            select(func.count(UsageRecord.timestamp))
        ) or 0

        visitors_today = session.scalar(
            select(func.count(func.distinct(UsageRecord.visitor_id))).where(
                UsageRecord.timestamp >= start_today_utc,
                UsageRecord.timestamp <= now_utc_naive,
            )
        ) or 0
        visitors_last_7_days = session.scalar(
            select(func.count(func.distinct(UsageRecord.visitor_id))).where(
                UsageRecord.timestamp >= start_last_seven_days_utc,
                UsageRecord.timestamp <= now_utc_naive,
            )
        ) or 0
        visitors_total = session.scalar(
            select(func.count(func.distinct(UsageRecord.visitor_id)))
        ) or 0
        conversations_total = session.scalar(
            select(func.count(func.distinct(UsageRecord.conversation_id)))
        ) or 0
        average_response_time = session.scalar(
            select(func.avg(UsageRecord.response_time_seconds))
        ) or 0.0
        thumbs_up_total = session.scalar(
            select(func.count(FeedbackRecord.id)).where(FeedbackRecord.rating == "up")
        ) or 0
        thumbs_down_total = session.scalar(
            select(func.count(FeedbackRecord.id)).where(FeedbackRecord.rating == "down")
        ) or 0
        thumbs_up_last_7_days = session.scalar(
            select(func.count(FeedbackRecord.id)).where(
                FeedbackRecord.rating == "up",
                FeedbackRecord.timestamp >= feedback_last_seven_days_utc,
                FeedbackRecord.timestamp <= now_utc_naive,
            )
        ) or 0
        thumbs_down_last_7_days = session.scalar(
            select(func.count(FeedbackRecord.id)).where(
                FeedbackRecord.rating == "down",
                FeedbackRecord.timestamp >= feedback_last_seven_days_utc,
                FeedbackRecord.timestamp <= now_utc_naive,
            )
        ) or 0

    return {
        "questions": {
            "today": int(questions_today),
            "last_7_days": int(questions_last_7_days),
            "total": int(questions_total),
        },
        "unique_visitors": {
            "today": int(visitors_today),
            "last_7_days": int(visitors_last_7_days),
            "total": int(visitors_total),
        },
        "unique_conversations": int(conversations_total),
        "average_response_time_seconds": round(float(average_response_time), 3),
        "thumbs_up_total": int(thumbs_up_total),
        "thumbs_down_total": int(thumbs_down_total),
        "thumbs_up_last_7_days": int(thumbs_up_last_7_days),
        "thumbs_down_last_7_days": int(thumbs_down_last_7_days),
    }
