

import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import DateTime, Integer, String, Text, create_engine, delete, func, select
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


def initialize_database() -> None:
    """Create the history table if it does not already exist."""
    Base.metadata.create_all(engine)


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
