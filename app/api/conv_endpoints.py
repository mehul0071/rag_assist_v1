from alembic.util import status
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.crud import add_message, create_conversation, get_conversation, get_messages_by_conversation, list_conversations
from app.core.database import get_db
from uuid import UUID
from app.core.rag import user_query
from app.schemas.schemas import QueryRequest


router = APIRouter(prefix="/api", tags=["Conversations"])


@router.post("/new-conversation")
async def create_new_chat(db: AsyncSession = Depends(get_db)):
    return await create_conversation(db)


@router.post("/conversations/{conversation_id}/messages")
async def send_message(
    conversation_id: UUID,
    request: QueryRequest,
    db: AsyncSession = Depends(get_db)
):
    conversation = await get_conversation(db, conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    await add_message(db, conversation_id, role="user", content=request.question)
    history = await get_messages_by_conversation(db, conversation_id)
    # async def user_query(question: str, conversation_id: UUID = None, db = None) -> Dict[str, Any]:
    result = await user_query(db, request.question, conversation_id)

    await add_message(
        db, 
        conversation_id, 
        role="assistant", 
        content=result["answer"],
        sources=result.get("sources")
    )
    return result


@router.get("/conversations/{conversation_id}")
async def get_chat_history(conversation_id:UUID, db: AsyncSession = Depends(get_db)):
    conversation = await get_conversation(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="conversation not found"
        )

    messages = await get_messages_by_conversation(db, conversation_id) 
    return {
        "conversation": conversation,
        "messages" : messages
    }


@router.get("/all-conversations")
async def get_all_conversations(db: AsyncSession = Depends(get_db)):
    return await list_conversations(db)
