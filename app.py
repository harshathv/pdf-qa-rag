from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI
from langchain_community.vectorstores import InMemoryVectorStore
loader=PyPDFLoader("./food.pdf")
docs=loader.load()
print(len(docs))
splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
docs=splitter.split_documents(docs)
print(len(docs))
embeddings=GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
vector_db=InMemoryVectorStore.from_documents(
    documents=docs,
    embedding=embeddings
)
query="What is the conclusion of the research paper like what it predicts?"
documents=vector_db.similarity_search(query=query,k=2)

context=""
for doc in documents:
    context=context+doc.page_content+"\n\n"
prompt=f"""
You are a helpful assistant and provide answer based on context provided. context:{context},question:{query}
"""
llm=ChatGoogleGenerativeAI(model="gemini-3.8-flash")
answer=llm.invoke(prompt)
print(answer.content)