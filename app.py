from dotenv import load_dotenv

load_dotenv()

import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = "./food.pdf"
CHROMA_DIR = "./chroma_db"  
COLLECTION = "pdf_docs"

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vector_db = Chroma(
    collection_name=COLLECTION,
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)

pdf_name = os.path.basename(PDF_PATH)


already_indexed = vector_db.get(where={"source": pdf_name}, limit=1)["ids"]
if already_indexed:
    print(f"{pdf_name} is already indexed, skipping embedding.")
else:
    pages = PyPDFLoader(PDF_PATH).load()
    print("pages:", len(pages))

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    print("chunks:", len(chunks))

    
    for c in chunks:
        c.metadata = {"source": pdf_name, "page": c.metadata.get("page", 0)}

    ids = [f"{pdf_name}-{i}" for i in range(len(chunks))]
    vector_db.add_documents(documents=chunks, ids=ids)
    print("Indexed into ChromaDB.")

query = "What is the conclusion of the research paper like what it predicts?"
documents = vector_db.similarity_search(query=query, k=2, filter={"source": pdf_name})

context = ""
for doc in documents:
    context = context + doc.page_content + "\n\n"

prompt = f"""
You are a helpful assistant and provide answer based on context provided. context:{context},question:{query}
"""
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=5)
answer = llm.invoke(prompt)
print(answer.content)

print("\nSources:")
for doc in documents:
    print(f"- {doc.metadata['source']}, page {doc.metadata['page'] + 1}")
