import streamlit as st
from dotenv import load_dotenv
from backend.assistant import GeminiAssistant
from backend.rag import PDFKnowledgeBase

load_dotenv()
st.set_page_config(page_title="AI Personal Assistant", page_icon="🤖", layout="wide")
st.title("🤖 AI Personal Assistant")
st.caption("Chat with Gemini, upload PDFs, ask questions about your documents, and summarize them.")

@st.cache_resource
def get_assistant():
    return GeminiAssistant()

@st.cache_resource
def get_knowledge_base():
    return PDFKnowledgeBase()

try:
    assistant = get_assistant()
    knowledge_base = get_knowledge_base()
except Exception as exc:
    st.error(str(exc))
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("📄 PDF Knowledge Base")
    uploads = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Process uploaded PDFs", use_container_width=True):
        if not uploads:
            st.warning("Please select at least one PDF.")
        else:
            with st.spinner("Reading and indexing PDFs..."):
                count = 0
                for uploaded in uploads:
                    safe_name = uploaded.name.replace("/", "_").replace("\\", "_")
                    save_path = knowledge_base.upload_dir / safe_name
                    save_path.write_bytes(uploaded.getvalue())
                    count += knowledge_base.add_pdf(save_path)
            st.success(f"Processed {len(uploads)} PDF(s), creating {count} text chunks.")

    st.divider()
    st.subheader("Document summary")
    summary_file = st.file_uploader("Choose a PDF to summarize", type=["pdf"], key="summary_pdf")
    if st.button("Summarize PDF", use_container_width=True):
        if summary_file is None:
            st.warning("Choose a PDF first.")
        else:
            with st.spinner("Summarizing..."):
                text = knowledge_base.extract_pdf_bytes(summary_file.getvalue())
                st.session_state.summary = assistant.summarize(text)

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "summary" in st.session_state:
    st.subheader("PDF Summary")
    st.write(st.session_state.summary)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask me anything, or ask a question about your uploaded PDFs...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            context = knowledge_base.search(question, top_k=4)
            answer = assistant.answer(question, st.session_state.messages[:-1], context)
            st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
