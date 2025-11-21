"""
RAG Pipeline Chat - Streamlit App

To run this app, use:
    streamlit run streamlit_app.py

Do not run with: python streamlit_app.py
"""

import json
import logging
from datetime import datetime
from typing import Optional

import requests
import streamlit as st

logger = logging.getLogger(__name__)
# Page configuration
st.set_page_config(page_title="RAG Pipeline Chat", page_icon="💬", layout="wide")

# API Configuration
API_BASE_URL = st.sidebar.text_input(
    "API Base URL",
    value="http://localhost:8000",
    help="Base URL of the RAG Pipeline API",
)

# Initialize session state
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []


def send_chat_request(
    query: str, conversation_id: Optional[str] = None, temperature: float = 0.7
):
    """Send a chat request to the API with proper conversation history."""
    url = f"{API_BASE_URL}/api/v1/chat"

    # Build messages list with full conversation history
    messages = []

    # Add all conversation history from session state
    if st.session_state.conversation_history:
        for msg in st.session_state.conversation_history:
            messages.append(
                {"role": msg.get("role", "user"), "content": msg.get("content", "")}
            )

    # Add current query as the last message
    messages.append({"role": "user", "content": query})

    payload = {
        "messages": messages,
        "conversation_id": conversation_id,
        "temperature": temperature,
        "use_knowledge_base": True,
    }

    try:
        http_response = requests.post(url, json=payload, timeout=60)
        http_response.raise_for_status()
        try:
            response_data = http_response.json()
            logger.debug(
                f"API Response received: {json.dumps(response_data, indent=2)}"
            )
            return response_data
        except json.JSONDecodeError as json_error:
            logger.error(f"Error decoding JSON response: {json_error}")
            st.error(f"Error decoding API response: {str(json_error)}")
            st.error(
                f"Response text: {http_response.text[:500]}"
            )  # Show first 500 chars
            return None
    except requests.exceptions.RequestException as e:
        logger.error(f"Error calling API: {str(e)}")
        st.error(f"Error calling API: {str(e)}")
        if hasattr(e, "response") and e.response is not None:
            try:
                error_detail = e.response.json()
                logger.error(f"Error details: {json.dumps(error_detail, indent=2)}")
                st.error(f"Error details: {json.dumps(error_detail, indent=2)}")
            except Exception as parse_error:
                logger.error(f"Error parsing error response: {parse_error}")
                st.error(f"Response text: {e.response.text}")
        return None


def get_conversation_history(conversation_id: str):
    """Get conversation history from API."""
    url = f"{API_BASE_URL}/api/v1/conversations/{conversation_id}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching conversation history: {str(e)}")
        return None


def list_conversations():
    """List all conversations from API."""
    url = f"{API_BASE_URL}/api/v1/conversations"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching conversations: {str(e)}")
        return None


def list_documents():
    """List all documents in the knowledge base."""
    url = f"{API_BASE_URL}/api/v1/documents"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching documents: {str(e)}")
        return None


# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
        help="Controls randomness in responses. Lower = more focused, Higher = more creative",
    )

    st.divider()

    st.header("📚 Knowledge Base")

    if st.button("📋 List Documents"):
        with st.spinner("Loading documents..."):
            docs = list_documents()
            if docs:
                st.success(f"Found {docs.get('total', 0)} documents")
                for doc in docs.get("documents", []):
                    with st.expander(doc.get("filename", "Unknown")):
                        st.write(f"**ID:** {doc.get('id', 'N/A')}")
                        st.write(f"**Uploaded:** {doc.get('uploaded_at', 'N/A')}")
                        if doc.get("metadata"):
                            st.json(doc["metadata"])

    st.divider()

    st.header("💬 Conversations")

    # Load conversations - refresh if needed or if button clicked
    should_refresh = (
        "all_conversations" not in st.session_state
        or st.button("🔄 Refresh Conversations")
        or st.session_state.get("_refresh_conversations", False)
    )

    if should_refresh:
        with st.spinner("Loading conversations..."):
            conversations_data = list_conversations()
            if conversations_data:
                st.session_state.all_conversations = conversations_data.get(
                    "conversations", []
                )
            else:
                st.session_state.all_conversations = []
        # Reset the refresh flag
        st.session_state._refresh_conversations = False
        # Reset refresh count when we successfully refresh
        if should_refresh:
            st.session_state._refresh_count = 0

    conversations = st.session_state.get("all_conversations", [])

    if conversations:
        st.success(f"Found {len(conversations)} conversation(s)")

        # Format conversation options with better display
        def format_conversation_option(idx):
            if idx == 0:
                return "🆕 New Conversation"
            conv = conversations[idx - 1]
            preview = conv.get("preview", "No messages")[:40]
            updated = conv.get("updated_at", "")
            if updated:
                try:
                    if isinstance(updated, str):
                        updated_dt = datetime.fromisoformat(
                            updated.replace("Z", "+00:00")
                        )
                    else:
                        updated_dt = updated
                    updated_str = updated_dt.strftime("%m/%d %H:%M")
                except Exception as e:
                    logger.error(f"Error formatting conversation date: {e}")
                    updated_str = str(updated)[:10]
            else:
                updated_str = "N/A"
            return f"💬 {conv['conversation_id'][:8]}... | {updated_str} | {preview}"

        # Find current conversation index
        current_idx = 0
        current_conv_in_list = False
        if st.session_state.conversation_id:
            for idx, conv in enumerate(conversations):
                if conv["conversation_id"] == st.session_state.conversation_id:
                    current_idx = idx + 1
                    current_conv_in_list = True
                    break

        # If we have a conversation_id but it's not in the list, refresh the list once
        # Use a counter to prevent infinite refresh loops
        refresh_count = st.session_state.get("_refresh_count", 0)
        if (
            st.session_state.conversation_id
            and not current_conv_in_list
            and refresh_count < 2
        ):
            st.session_state._refresh_conversations = True
            st.session_state._refresh_count = refresh_count + 1
            st.rerun()
        elif current_conv_in_list:
            # Reset refresh count when conversation is found
            st.session_state._refresh_count = 0

        # Conversation selector
        selected_conv = st.selectbox(
            "Select Conversation",
            options=range(len(conversations) + 1),
            format_func=format_conversation_option,
            index=current_idx,
            key="conversation_selector",
        )

        # Handle conversation selection - only reset if user explicitly selects "New Conversation"
        # Don't auto-reset if we have an active conversation_id that's not in the list yet
        if selected_conv == 0:  # New Conversation
            # Only clear if we had an active conversation that WAS in the list
            # This means the user explicitly selected "New Conversation"
            # If current_conv_in_list is False, it means the conversation was just created
            # and isn't in the list yet, so don't reset
            if st.session_state.conversation_id and current_conv_in_list:
                # User explicitly selected "New Conversation" - clear state
                st.session_state.conversation_id = None
                st.session_state.messages = []
                st.session_state.conversation_history = []
                st.session_state._refresh_count = 0
                st.rerun()
        else:
            selected_conversation = conversations[selected_conv - 1]
            selected_conv_id = selected_conversation["conversation_id"]

            # If different conversation selected, load it
            if st.session_state.conversation_id != selected_conv_id:
                st.session_state.conversation_id = selected_conv_id
                with st.spinner("Loading conversation history..."):
                    history = get_conversation_history(selected_conv_id)
                    if history:
                        # Update conversation history
                        st.session_state.conversation_history = [
                            {"role": msg["role"], "content": msg["content"]}
                            for msg in history.get("messages", [])
                        ]
                        # Update messages for display
                        st.session_state.messages = [
                            {"role": msg["role"], "content": msg["content"]}
                            for msg in history.get("messages", [])
                        ]
                        st.rerun()

        # Show active conversation info
        if st.session_state.conversation_id:
            current_conv = next(
                (
                    c
                    for c in conversations
                    if c["conversation_id"] == st.session_state.conversation_id
                ),
                None,
            )
            if current_conv:
                with st.expander("📋 Active Conversation Details", expanded=False):
                    st.write(f"**ID:** `{current_conv['conversation_id']}`")
                    st.write(f"**Created:** {current_conv.get('created_at', 'N/A')}")
                    st.write(f"**Updated:** {current_conv.get('updated_at', 'N/A')}")
                    st.write(f"**Messages:** {current_conv.get('message_count', 0)}")
    else:
        st.info("No conversations yet. Start chatting to create one!")

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# Main content
st.title("💬 RAG Pipeline Chat")
st.markdown(
    "Ask questions about your documents and get AI-powered answers with source citations."
)

# Display chat messages
chat_container = st.container()
with chat_container:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Show sources if available
            if (
                message["role"] == "assistant"
                and "sources" in message
                and message["sources"]
            ):
                with st.expander("📎 Sources", expanded=False):
                    for idx, source in enumerate(message["sources"], 1):
                        st.markdown(
                            f"**Source {idx}:** {source.get('document_filename', 'Unknown')}"
                        )
                        st.markdown(
                            f"- **Similarity Score:** {source.get('similarity_score', 0):.3f}"
                        )
                        st.markdown(
                            f"- **Chunk Index:** {source.get('chunk_index', 'N/A')}"
                        )
                        st.markdown(
                            f"- **Preview:** {source.get('text_preview', 'N/A')}"
                        )
                        st.divider()

            # Show usage if available
            if message["role"] == "assistant" and "usage" in message:
                with st.expander("📊 Token Usage", expanded=False):
                    usage = message["usage"]
                    st.metric("Prompt Tokens", usage.get("prompt_tokens", 0))
                    st.metric("Completion Tokens", usage.get("completion_tokens", 0))
                    st.metric("Total Tokens", usage.get("total_tokens", 0))

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Send request to API
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = send_chat_request(
                query=prompt,
                conversation_id=st.session_state.conversation_id,
                temperature=temperature,
            )

            if response:
                # Update conversation ID and refresh conversation list if new conversation created
                new_conversation_id = response.get("conversation_id")
                if not st.session_state.conversation_id:
                    st.session_state.conversation_id = new_conversation_id
                    # Mark that we need to refresh the conversation list
                    st.session_state._refresh_conversations = True
                elif st.session_state.conversation_id != new_conversation_id:
                    # Conversation ID changed (shouldn't happen, but handle it)
                    st.session_state.conversation_id = new_conversation_id
                    st.session_state._refresh_conversations = True

                # Get assistant message - handle nested structure from ChatResponse
                assistant_message = None
                if "message" in response:
                    # Standard structure: response.message.content
                    message_obj = response.get("message", {})
                    if isinstance(message_obj, dict):
                        assistant_message = message_obj.get("content")
                    else:
                        # If message is not a dict (shouldn't happen with FastAPI), try attribute access
                        assistant_message = getattr(message_obj, "content", None)

                # Fallback: try alternative response structures
                if not assistant_message:
                    if "content" in response:
                        assistant_message = response.get("content")
                    elif "response" in response:
                        assistant_message = response.get("response")

                # Final fallback with helpful error message
                if not assistant_message:
                    logger.error(
                        f"Unable to parse response. Keys: {list(response.keys())}"
                    )
                    st.error(
                        "Unable to parse response from API. Please check the API response format."
                    )
                    assistant_message = (
                        "Error: No response content found in API response."
                    )
                else:
                    st.markdown(assistant_message)

                # Add assistant message to chat
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_message,
                        "sources": response.get("sources", []),
                        "usage": response.get("usage", {}),
                    }
                )

                # Update conversation history
                st.session_state.conversation_history.append(
                    {"role": "user", "content": prompt}
                )
                st.session_state.conversation_history.append(
                    {"role": "assistant", "content": assistant_message}
                )

                # Show sources
                sources = response.get("sources", [])
                if sources:
                    with st.expander("📎 Sources", expanded=True):
                        for idx, source in enumerate(sources, 1):
                            st.markdown(
                                f"**Source {idx}:** {source.get('document_filename', 'Unknown')}"
                            )
                            st.markdown(
                                f"- **Similarity Score:** {source.get('similarity_score', 0):.3f}"
                            )
                            st.markdown(
                                f"- **Chunk Index:** {source.get('chunk_index', 'N/A')}"
                            )
                            st.markdown(
                                f"- **Preview:** {source.get('text_preview', 'N/A')}"
                            )
                            st.divider()

                # Show usage
                usage = response.get("usage", {})
                if usage:
                    with st.expander("📊 Token Usage", expanded=False):
                        st.metric("Prompt Tokens", usage.get("prompt_tokens", 0))
                        st.metric(
                            "Completion Tokens", usage.get("completion_tokens", 0)
                        )
                        st.metric("Total Tokens", usage.get("total_tokens", 0))
            else:
                st.error(
                    "Failed to get response from API. Please check the API connection and try again."
                )

    st.rerun()

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <small>RAG Pipeline API Chat Interface | Built with Streamlit</small>
    </div>
    """,
    unsafe_allow_html=True,
)
