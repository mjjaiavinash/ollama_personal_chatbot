
import streamlit as st
from rag import ask_personal_chatbot

# Page configuration
st.set_page_config(
    page_title="Personal AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
    .main {
        max-width: 900px;
        margin: auto;
    }

    .stChatMessage {
        border-radius: 12px;
    }

    h1 {
        text-align: center;
    }

    .subtitle {
        text-align: center;
        color: gray;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("🤖 Personal AI Chatbot")
st.markdown(
    '<p class="subtitle">Your personal AI assistant powered by RAG</p>',
    unsafe_allow_html=True
)

st.divider()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")

    st.write("Model: Llama 3.2 (3B)")
    st.write("Embeddings: Nomic")
    st.write("Database: ChromaDB")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask me anything about my profile..."):

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                response = ask_personal_chatbot(prompt)

                st.markdown(response)

            except Exception as e:
                response = f"Error: {str(e)}"
                st.error(response)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
