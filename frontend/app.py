import streamlit as st
import requests
import json
import os

# Page Config
st.set_page_config(
    page_title="Jarvis Enterprise AI",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for "Premium" feel
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #fff;
    }
    .stChatMessage {
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #262730;
    }
    .assistant-message {
        background-color: #1c1c24;
        border: 1px solid #333;
    }
    h1 {
        background: -webkit-linear-gradient(45deg, #FF4B2B, #FF416C);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
</style>
""", unsafe_allow_html=True)

st.title("Jarvis Enterprise AI")
st.caption("Powered by LLaMA 3, Pinecone & FastAPI")

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.header("Settings")
    backend_url = st.text_input("Backend URL", "http://localhost:8000")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.experimental_rerun()
    
    st.markdown("---")
    st.markdown("### Architecture")
    st.markdown("- **LLM**: Meta LLaMA 3 (via Ollama)")
    st.markdown("- **Vector DB**: Pinecone")
    st.markdown("- **Backend**: FastAPI")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Ask Jarvis something..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call Backend
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            with st.spinner("Thinking..."):
                response = requests.post(
                    f"{backend_url}/chat",
                    json={"message": prompt, "history": []} # History optional/future simplified
                )
                
                if response.status_code == 200:
                    data = response.json()
                    full_response = data["response"]
                    
                    # Display Sources if available
                    sources = data.get("sources", [])
                    if sources:
                        full_response += "\n\n**Sources:**\n" + "\n".join([f"- {s}" for s in sources])
                        
                    message_placeholder.markdown(full_response)
                else:
                    message_placeholder.error(f"Error: {response.status_code} - {response.text}")
                    full_response = "Error connecting to backend."
        except Exception as e:
            message_placeholder.error(f"Connection Error: {e}")
            full_response = "Failed to connect to backend."
            
        # Add assistant response to history
        st.session_state.messages.append({"role": "assistant", "content": full_response})
