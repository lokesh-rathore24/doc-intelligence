"""Service for managing conversation sessions and chat messages."""

import logging
import uuid
from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy import select

from app.constants import MESSAGE_PREVIEW_LENGTH
from app.db.models import Conversation, Message
from app.db.session import session, transactional

logger = logging.getLogger(__name__)


class ConversationService:
    """Service for managing conversations and messages."""

    def __init__(self):
        """
        Initialize the conversation service.
        Uses session from context (set by middleware).
        """
        pass

    @transactional
    async def create_conversation(self, metadata: Dict = None) -> str:
        """
        Create a new conversation.

        Args:
            metadata: Optional conversation metadata

        Returns:
            Conversation ID
        """
        conversation_id = str(uuid.uuid4())

        conversation = Conversation(id=conversation_id, meta_data=metadata or {})

        session.add(conversation)
        logger.info(f"Created conversation {conversation_id}")
        return conversation_id

    async def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """
        Get a conversation by ID.

        Args:
            conversation_id: Conversation ID

        Returns:
            Conversation object or None if not found
        """
        result = await session.execute(
            select(Conversation).filter(Conversation.id == conversation_id)
        )
        return result.scalar_one_or_none()

    async def get_all_conversations(self) -> List[Conversation]:
        """
        Retrieve all conversations, ordered by most recently updated.

        Returns:
            List of Conversation objects
        """
        result = await session.execute(
            select(Conversation).order_by(Conversation.updated_at.desc())
        )
        return list(result.scalars().all())

    @transactional
    async def add_message(
        self, conversation_id: str, role: str, content: str, metadata: Dict = None
    ) -> str:
        """
        Add a message to a conversation.

        Args:
            conversation_id: Conversation ID
            role: Message role ('user', 'assistant', or 'system')
            content: Message content
            metadata: Optional message metadata

        Returns:
            Message ID
        """
        message_id = str(uuid.uuid4())

        message = Message(
            id=message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            meta_data=metadata or {},
        )

        session.add(message)

        # Update conversation's updated_at timestamp
        conversation = await self.get_conversation(conversation_id)
        if conversation:
            conversation.updated_at = datetime.utcnow()

        return message_id

    async def get_conversation_messages(
        self, conversation_id: str, limit: Optional[int] = None
    ) -> List[Message]:
        """
        Retrieve messages for a conversation.

        Args:
            conversation_id: Conversation ID
            limit: Optional limit on number of messages (returns most recent)

        Returns:
            List of Message objects ordered by created_at
        """
        query = (
            select(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.created_at)
        )

        if limit:
            query = query.limit(limit)

        result = await session.execute(query)
        return list(result.scalars().all())

    async def get_conversations_list(self) -> Dict:
        """
        Get all conversations formatted for API response.

        Returns:
            Dictionary with total count and list of formatted conversations
        """
        conversations = await self.get_all_conversations()

        # Get message count and preview for each conversation
        conversation_list = []
        for conv in conversations:
            messages = await self.get_conversation_messages(conv.id)
            message_count = len(messages)
            first_message = messages[0] if messages else None

            preview = "No messages"
            if first_message:
                preview = (
                    first_message.content[:MESSAGE_PREVIEW_LENGTH] + "..."
                    if len(first_message.content) > MESSAGE_PREVIEW_LENGTH
                    else first_message.content
                )

            conversation_list.append(
                {
                    "conversation_id": conv.id,
                    "created_at": conv.created_at,
                    "updated_at": conv.updated_at,
                    "message_count": message_count,
                    "preview": preview,
                }
            )

        return {
            "total": len(conversation_list),
            "conversations": conversation_list,
        }

    async def get_conversation_details(self, conversation_id: str) -> Dict:
        """
        Get conversation details formatted for API response.

        Args:
            conversation_id: Conversation ID

        Returns:
            Dictionary with conversation metadata and messages

        Raises:
            ValueError: If conversation not found
        """
        conversation = await self.get_conversation(conversation_id)
        if not conversation:
            raise ValueError(f"Conversation {conversation_id} not found")

        messages = await self.get_conversation_messages(conversation_id)

        return {
            "conversation_id": conversation_id,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "messages": [
                {
                    "id": msg.id,
                    "role": msg.role,
                    "content": msg.content,
                    "created_at": msg.created_at,
                }
                for msg in messages
            ],
        }
