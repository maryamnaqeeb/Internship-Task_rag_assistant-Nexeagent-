import os
import streamlit as st
from groq import Groq
from dotenv import load_dotenv
import PyPDF2

# Page Configuration (Professional look ke liye)
st.set_page_config(
    page_title="Nexe-Agent RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

load_dotenv()

# --- CSS for Custom Styling ---
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stChatFloatingInputContainer { bottom: 20px; }
    .sidebar .sidebar-content { background-image: linear-gradient(#2e7bcf,#2e7bcf); color: white; }
    </style>
    """, unsafe_allow_html=True)

# Client Setup
# Note: Recommendation hai ke API Key ko st.secrets ya .env mein rakhein
# Direct setup for testing
client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# Session State Initialization
if "knowledge_base" not in st.session_state:
    st.session_state.knowledge_base = []
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Logic Functions ---

def add_document(text, filename):
    chunks = [text[i:i+500] for i in range(0, len(text), 500)]
    for i, chunk in enumerate(chunks):
        st.session_state.knowledge_base.append({
            "id": len(st.session_state.knowledge_base) + 1,
            "filename": filename,
            "chunk": i + 1,
            "content": chunk
        })
    return len(chunks)

def search_knowledge_base(query, top_k=3):
    query_words = query.lower().split()
    scored = []
    for doc in st.session_state.knowledge_base:
        score = sum(1 for word in query_words if word in doc["content"].lower())
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]

def get_answer(query, context_docs):
    if not context_docs:
        return "I couldn't find any relevant details in the documents. Try rephrasing or uploading more context."
    
    context = "\n\n".join([f"[{doc['filename']}]: {doc['content']}" for doc in context_docs])
    
    prompt = f"""You are an expert Research Assistant. 
    Context: {context}
    Question: {query}
    Provide a professional and detailed response based ONLY on the context above."""
    
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=800
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error connecting to Groq: {str(e)}"

# --- SIDEBAR: Document Management ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712035.png", width=80)
    st.title("Knowledge Hub")
    st.markdown("---")
    
    st.subheader("📤 Upload Source")
    uploaded_files = st.file_uploader(
        "PDF ya TXT files select karein",
        type=["txt", "pdf"],
        accept_multiple_files=True,
        help="Upload multiple documents for better context."
    )
    
    if uploaded_files:
        with st.spinner("Processing documents..."):
            for file in uploaded_files:
                # Check if file already added (simple name check)
                if any(doc['filename'] == file.name for doc in st.session_state.knowledge_base):
                    continue
                    
                if file.name.endswith(".txt"):
                    text = file.read().decode("utf-8")
                else:
                    reader = PyPDF2.PdfReader(file)
                    text = "".join([page.extract_text() for page in reader.pages])
                
                num_chunks = add_document(text, file.name)
                st.toast(f"Added {file.name}", icon="✅")

    st.markdown("---")
    st.metric(label="Total Chunks Processed", value=len(st.session_state.knowledge_base))
    
    if st.button("Clear Knowledge Base"):
        st.session_state.knowledge_base = []
        st.session_state.messages = []
        st.rerun()

# --- MAIN INTERFACE ---
st.title("📚 RAG AI Assistant")
st.write("Professional Knowledge Retrieval System | **Nexe-Agent Internship**")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("How can I help you today?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        if not st.session_state.knowledge_base:
            response = "⚠️ **Attention:** Please upload your documents in the sidebar first to start the analysis."
            st.warning(response)
        else:
            with st.spinner("Analyzing documents for answers..."):
                relevant_docs = search_knowledge_base(prompt)
                response = get_answer(prompt, relevant_docs)
                st.markdown(response)
                
                if relevant_docs:
                    with st.expander("🔍 View Sources"):
                        for doc in relevant_docs:
                            st.caption(f"**Source:** {doc['filename']} (Chunk {doc['chunk']})")
                            st.write(doc['content'][:200] + "...")
        
    st.session_state.messages.append({"role": "assistant", "content": response})