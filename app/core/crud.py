from typing import Optional
from uuid import UUID
from sqlalchemy import desc, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.conversations import Conversation
from app.models.messages import Message


async def create_conversation(
    db: AsyncSession,
    title: Optional[str] = None,
) -> Conversation:
    conversation = Conversation(
        title=title or "New Chat"
    )

    db.add(conversation)
    await db.commit()
    await db.refresh(conversation)

    return conversation


async def get_conversation(
    db: AsyncSession,
    conversation_id: UUID,
) -> Optional[Conversation]:
    stmt = select(Conversation).where(
        Conversation.id == conversation_id
    )

    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def list_conversations(
    db: AsyncSession,
):
    stmt = (
        select(Conversation)
        .order_by(desc(Conversation.updated_at))
    )

    result = await db.execute(stmt)
    return result.scalars().all()


async def add_message(
    db: AsyncSession,
    conversation_id: UUID,
    role: str,
    content: str,
    sources: Optional[list] = None,
) -> Message:
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        sources=sources,
    )

    db.add(message)

    await db.commit()
    await db.refresh(message)

    stmt = (
        update(Conversation)
        .where(Conversation.id == conversation_id)
        .values(updated_at=func.now())
    )

    await db.execute(stmt)
    await db.commit()

    return message


async def get_messages_by_conversation(
    db: AsyncSession,
    conversation_id: UUID,
):
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
    )

    result = await db.execute(stmt)
    return result.scalars().all()


async def update_conversation_title_if_default(
    db: AsyncSession,
    conversation_id: UUID,
    new_title: str,
):
    conversation = await get_conversation(
        db,
        conversation_id,
    )

    if conversation is None:
        return None

    if conversation.title in (None, "", "New Chat"):
        conversation.title = new_title.strip()[:255]

        await db.commit()
        await db.refresh(conversation)

    return conversation


async def delete_conversation(
    db: AsyncSession,
    conversation_id: UUID,
) -> bool:
    conversation = await get_conversation(
        db,
        conversation_id,
    )

    if conversation is None:
        return False

    await db.delete(conversation)
    await db.commit()

    return True