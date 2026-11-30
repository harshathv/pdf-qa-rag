import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2-preview")
DEFAULT_CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.8-flash")
HISTORY_TURNS = 6  

st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 PDF Q&A Chatbot")
st.caption("Ask questions about your PDF. Answers are grounded in the document using RAG (Gemini + LangChain).")


if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

with st.sidebar:
    st.header("Setup")
    api_key_ok = bool(os.getenv("GOOGLE_API_KEY"))
    if api_key_ok:
        st.success("GOOGLE_API_KEY found")
    else:
        st.error("GOOGLE_API_KEY not found. Add it to your .env file and restart.")

    embedding_model = st.text_input("Embedding model", DEFAULT_EMBEDDING_MODEL)
    chat_model = st.text_input("Chat model", DEFAULT_CHAT_MODEL)
    top_k = st.slider("Chunks retrieved (k)", 1, 6, 3)

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    process = st.button("Process PDF", disabled=not (uploaded and api_key_ok))

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


def build_vector_db(file, emb_model):
    """Load the PDF, split it into chunks, embed them and store them in memory."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file.getbuffer())
        path = tmp.name
    try:
        pages = PyPDFLoader(path).load()
    finally:
        os.remove(path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    embeddings = GoogleGenerativeAIEmbeddings(model=emb_model)
    db = InMemoryVectorStore.from_documents(documents=chunks, embedding=embeddings)
    return db, len(pages), len(chunks)


if process and uploaded:
    with st.spinner("Reading and indexing the PDF..."):
        try:
            db, n_pages, n_chunks = build_vector_db(uploaded, embedding_model)
            st.session_state.vector_db = db
            st.session_state.pdf_name = uploaded.name
            st.session_state.messages = []
            st.sidebar.success(f"Indexed {n_pages} pages into {n_chunks} chunks")
        except Exception as e:
            st.sidebar.error(f"Could not process the PDF: {e}")


def build_prompt(question, context, history):
    return f"""You are a helpful assistant. Answer the question using ONLY the context provided.
If the answer is not in the context, say "I could not find that in the document."

Previous conversation:
{history}

Context:
{context}

Question: {question}
Answer:"""

if st.session_state.pdf_name:
    st.info(f"Current document: {st.session_state.pdf_name}")
else:
    st.info("Upload a PDF in the sidebar and click 'Process PDF' to start.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**Page {s['page']}**: {s['text']}...")

question = st.chat_input("Ask a question about the PDF", disabled=st.session_state.vector_db is None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                docs = st.session_state.vector_db.similarity_search(query=question, k=top_k)
                context = "\n\n".join(d.page_content for d in docs)
                recent = st.session_state.messages[:-1][-HISTORY_TURNS:]
                history = "\n".join(f"{m['role']}: {m['content']}" for m in recent) or "None"
                llm = ChatGoogleGenerativeAI(model=chat_model)
                answer = llm.invoke(build_prompt(question, context, history)).content
                sources = [
                    {"page": d.metadata.get("page", 0) + 1, "text": d.page_content[:200].replace("\n", " ")}
                    for d in docs
                ]
            except Exception as e:
                answer, sources = f"Something went wrong: {e}", []
        st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**Page {s['page']}**: {s['text']}...")

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
