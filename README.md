# PDF Q&A Chatbot (RAG Pipeline)

A PDF question-answering app using Retrieval-Augmented Generation (RAG) with the Gemini API and LangChain. It includes a Streamlit chat interface with multi-turn conversation and a simple command-line script.

## How it works
1. Loads a PDF with `PyPDFLoader`
2. Splits it into chunks (1000 characters, 200 overlap) with `RecursiveCharacterTextSplitter`
3. Creates embeddings with Gemini embeddings and stores them in an in-memory vector store
4. Finds the 2 most similar chunks to the question (similarity search)
5. Sends those chunks plus the question to a Gemini model, which answers from the provided context

## Tech stack
Python, Streamlit, LangChain, Gemini API (embeddings + chat model), InMemoryVectorStore, PyPDF

## Setup
```bash
git clone https://github.com/<your-username>/pdf-qa-rag.git
cd pdf-qa-rag
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

1. Get a free API key from Google AI Studio.
2. Copy `.env.example` to `.env` and put your key in it:
   ```
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```
3. For the command-line script only, put a PDF in the folder named `food.pdf`. The Streamlit app lets you upload any PDF from the browser.

## Run the Streamlit app
```bash
streamlit run streamlit_app.py
```
Upload a PDF in the sidebar, click **Process PDF**, then ask questions in the chat. Follow-up questions use the recent conversation, and each answer shows the source pages and text it used. Answers are limited to the document; if the answer is not in the PDF, the bot says so.

## Run the simple script
```bash
python app.py
```
This reads `food.pdf` and answers the single `query` set in the file.

## Files
- `streamlit_app.py`: Streamlit chat app (upload PDF, multi-turn chat, sources)
- `app.py`: minimal command-line version
- `requirements.txt`, `.env.example`, `.gitignore`

## Notes
- If you get a "model not found" error, check the current model names in the Gemini API docs and update the embedding and chat model names in `app.py`.
- `.env` and PDF files are excluded by `.gitignore`, so your API key is never uploaded.
