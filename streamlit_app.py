import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
DEFAULT_CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
CHROMA_DIR = "./chroma_db"  
COLLECTION = "pdf_docs"
HISTORY_TURNS = 6

st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 PDF Q&A Chatbot")
st.caption("Ask questions about your PDFs. Answers are grounded in the documents using RAG (Gemini + LangChain + ChromaDB).")

if "messages" not in st.session_state:
    st.session_state.messages = []


@st.cache_resource
def get_vector_store(emb_model):
    """Open (or create) the persistent ChromaDB collection."""
    embeddings = GoogleGenerativeAIEmbeddings(model=emb_model)
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def list_indexed_pdfs(store):
    """Names of all PDFs already stored in ChromaDB."""
    data = store.get(include=["metadatas"])
    return sorted({m["source"] for m in data["metadatas"] if m and "source" in m})


def index_pdf(store, file):
    """Load the PDF, split it into chunks, embed and store them in ChromaDB."""
    name = file.name
    if store.get(where={"source": name}, limit=1)["ids"]:
        return 0, 0, True  # already indexed, skip re-embedding

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file.getbuffer())
        path = tmp.name
    try:
        pages = PyPDFLoader(path).load()
    finally:
        os.remove(path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)

    
    for c in chunks:
        c.metadata = {"source": name, "page": c.metadata.get("page", 0)}

    ids = [f"{name}-{i}" for i in range(len(chunks))]
    store.add_documents(documents=chunks, ids=ids)
    return len(pages), len(chunks), False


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

store = get_vector_store(embedding_model) if api_key_ok else None

if process and uploaded and store:
    with st.spinner("Reading and indexing the PDF..."):
        try:
            n_pages, n_chunks, skipped = index_pdf(store, uploaded)
            if skipped:
                st.sidebar.info(f"{uploaded.name} is already indexed.")
            else:
                st.sidebar.success(f"Indexed {n_pages} pages into {n_chunks} chunks")
        except Exception as e:
            st.sidebar.error(f"Could not process the PDF: {e}")

indexed = list_indexed_pdfs(store) if store else []

with st.sidebar:
    selected = st.multiselect(
        "Search in these documents",
        options=indexed,
        default=indexed,
        help="Documents stay saved in ChromaDB, so you do not need to re-upload them.",
    )


def build_prompt(question, context, history):
    return f"""You are a helpful assistant. Answer the question using ONLY the context provided.
If the answer is not in the context, say "I could not find that in the document."

Previous conversation:
{history}

Context:
{context}

Question: {question}
Answer:"""


def show_sources(sources):
    with st.expander("Sources"):
        for s in sources:
            st.markdown(f"**{s['source']}, page {s['page']}**: {s['text']}...")


if indexed:
    st.info(f"Documents in the database: {', '.join(indexed)}")
else:
    st.info("Upload a PDF in the sidebar and click 'Process PDF' to start.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

question = st.chat_input("Ask a question about your PDFs", disabled=not selected)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                docs = store.similarity_search(
                    query=question,
                    k=top_k,
                    filter={"source": {"$in": selected}},
                )
                context = "\n\n".join(d.page_content for d in docs)
                recent = st.session_state.messages[:-1][-HISTORY_TURNS:]
                history = "\n".join(f"{m['role']}: {m['content']}" for m in recent) or "None"
                llm = ChatGoogleGenerativeAI(model=chat_model)
                answer = llm.invoke(build_prompt(question, context, history)).content
                sources = [
                    {
                        "source": d.metadata.get("source", "unknown"),
                        "page": d.metadata.get("page", 0) + 1,
                        "text": d.page_content[:200].replace("\n", " "),
                    }
                    for d in docs
                ]
            except Exception as e:
                answer, sources = f"Something went wrong: {e}", []
        st.markdown(answer)
        if sources:
            show_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
