"""
RAG Pipeline Chat - Streamlit App

To run this app, use:
    streamlit run streamlit_app.py

Do not run with: python streamlit_app.py
"""

import streamlit as st
import requests
import json
from typing import Optional

# Page configuration
st.set_page_config(
    page_title="RAG Pipeline Chat",
    page_icon="💬",
    layout="wide"
)

# API Configuration
API_BASE_URL = st.sidebar.text_input(
    "API Base URL",
    value="http://localhost:8000",
    help="Base URL of the RAG Pipeline API"
)

# Initialize session state
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []


def send_chat_request(query: str, conversation_id: Optional[str] = None, temperature: float = 0.7):
    """Send a chat request to the API with proper conversation history."""
    url = f"{API_BASE_URL}/api/v1/chat"
    
    # Build messages list with full conversation history
    messages = []
    
    # Add all conversation history from session state
    if st.session_state.conversation_history:
        for msg in st.session_state.conversation_history:
            messages.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", "")
            })
    
    # Add current query as the last message
    messages.append({
        "role": "user",
        "content": query
    })
    
    payload = {
        "messages": messages,
        "conversation_id": conversation_id,
        "temperature": temperature,
        "use_knowledge_base": True
    }
    
    try:
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error calling API: {str(e)}")
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_detail = e.response.json()
                st.error(f"Error details: {json.dumps(error_detail, indent=2)}")
            except:
                st.error(f"Response: {e.response.text}")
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
        help="Controls randomness in responses. Lower = more focused, Higher = more creative"
    )
    
    st.divider()
    
    st.header("📚 Knowledge Base")
    
    if st.button("📋 List Documents"):
        with st.spinner("Loading documents..."):
            docs = list_documents()
            if docs:
                st.success(f"Found {docs.get('total', 0)} documents")
                for doc in docs.get('documents', []):
                    with st.expander(doc.get('filename', 'Unknown')):
                        st.write(f"**ID:** {doc.get('id', 'N/A')}")
                        st.write(f"**Uploaded:** {doc.get('uploaded_at', 'N/A')}")
                        if doc.get('metadata'):
                            st.json(doc['metadata'])
    
    st.divider()
    
    st.header("💬 Conversation")
    
    if st.session_state.conversation_id:
        st.success(f"Active Conversation\n`{st.session_state.conversation_id[:8]}...`")
        
        if st.button("🔄 Refresh History"):
            with st.spinner("Loading conversation history..."):
                history = get_conversation_history(st.session_state.conversation_id)
                if history:
                    st.session_state.conversation_history = [
                        {
                            "role": msg["role"],
                            "content": msg["content"]
                        }
                        for msg in history.get("messages", [])
                    ]
                    st.rerun()
        
        if st.button("🆕 New Conversation"):
            st.session_state.conversation_id = None
            st.session_state.messages = []
            st.session_state.conversation_history = []
            st.rerun()
    else:
        st.info("No active conversation. Start chatting to create one!")
    
    st.divider()
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# Main content
st.title("💬 RAG Pipeline Chat")
st.markdown("Ask questions about your documents and get AI-powered answers with source citations.")

# Display chat messages
chat_container = st.container()
with chat_container:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources if available
            if message["role"] == "assistant" and "sources" in message and message["sources"]:
                with st.expander("📎 Sources", expanded=False):
                    for idx, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {idx}:** {source.get('document_filename', 'Unknown')}")
                        st.markdown(f"- **Similarity Score:** {source.get('similarity_score', 0):.3f}")
                        st.markdown(f"- **Chunk Index:** {source.get('chunk_index', 'N/A')}")
                        st.markdown(f"- **Preview:** {source.get('text_preview', 'N/A')}")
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
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Send request to API
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = send_chat_request(
                query=prompt,
                conversation_id=st.session_state.conversation_id,
                temperature=temperature
            )
            
            if response:
                # Update conversation ID
                if not st.session_state.conversation_id:
                    st.session_state.conversation_id = response.get("conversation_id")
                
                # Get assistant message
                assistant_message = response.get("message", {}).get("content", "No response received")
                st.markdown(assistant_message)
                
                # Add assistant message to chat
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": assistant_message,
                    "sources": response.get("sources", []),
                    "usage": response.get("usage", {})
                })
                
                # Update conversation history
                st.session_state.conversation_history.append({
                    "role": "user",
                    "content": prompt
                })
                st.session_state.conversation_history.append({
                    "role": "assistant",
                    "content": assistant_message
                })
                
                # Show sources
                sources = response.get("sources", [])
                if sources:
                    with st.expander("📎 Sources", expanded=True):
                        for idx, source in enumerate(sources, 1):
                            st.markdown(f"**Source {idx}:** {source.get('document_filename', 'Unknown')}")
                            st.markdown(f"- **Similarity Score:** {source.get('similarity_score', 0):.3f}")
                            st.markdown(f"- **Chunk Index:** {source.get('chunk_index', 'N/A')}")
                            st.markdown(f"- **Preview:** {source.get('text_preview', 'N/A')}")
                            st.divider()
                
                # Show usage
                usage = response.get("usage", {})
                if usage:
                    with st.expander("📊 Token Usage", expanded=False):
                        st.metric("Prompt Tokens", usage.get("prompt_tokens", 0))
                        st.metric("Completion Tokens", usage.get("completion_tokens", 0))
                        st.metric("Total Tokens", usage.get("total_tokens", 0))
            else:
                st.error("Failed to get response from API. Please check the API connection and try again.")
    
    st.rerun()

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <small>RAG Pipeline API Chat Interface | Built with Streamlit</small>
    </div>
    """,
    unsafe_allow_html=True
)

