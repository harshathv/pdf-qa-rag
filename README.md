# PDF Q&A Chatbot (RAG)

A chatbot that answers questions about your PDF documents. It uses Retrieval-Augmented Generation (RAG): the PDF is split into chunks, embedded and stored in ChromaDB, and the most relevant chunks are sent to a Gemini model to produce an answer grounded in the document.

## Features

- Upload PDFs and ask questions in a chat interface (Streamlit)
- Persistent vector storage with ChromaDB, so a PDF is embedded only once and reused after restarts
- Multi-document search, with the option to choose which PDFs to search
- Source citations: every answer shows the file name and page number it came from
- Chat history is passed to the model for follow-up questions
- Command-line version for quick testing

## Tech Stack

Python, LangChain, Google Gemini API (embeddings and chat), ChromaDB, Streamlit, PyPDF

## How It Works

1. **Load:** the PDF is read page by page with PyPDF.
2. **Chunk:** the text is split into chunks of 1000 characters with 200 overlap.
3. **Embed and store:** each chunk is embedded with `gemini-embedding-001` and saved in ChromaDB with its file name and page number.
4. **Retrieve:** the question is embedded and the most similar chunks are found by similarity search.
5. **Generate:** the retrieved chunks and the question are sent to a Gemini chat model, which answers using only that context.

## Project Structure

```
.
├── app.py             # Command-line version
├── streamlit_app.py         # Streamlit web app
├── requirements.txt
├── .env.example       # Example environment file
├── .gitignore
└── food.pdf           # Sample PDF (optional)
```

## Setup

1. Clone the repository and open the folder:
   ```
   git clone https://github.com/harshathv/pdf-qa-rag.git
   cd pdf-qa-rag
   ```

2. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Get a free API key from [Google AI Studio](https://aistudio.google.com) and create a `.env` file in the project folder:
   ```
   GOOGLE_API_KEY=your_key_here
   ```

## Usage

**Web app:**
```
streamlit run streamlit_app.py
```
Open the address shown in the terminal (usually http://localhost:8501), upload a PDF, click "Process PDF" and start asking questions.

**Command line:**
```
python app.py
```
Edit `PDF_PATH` and `query` in `app.py` to use your own PDF and question.

## Configuration

You can change the models in the Streamlit sidebar, or set these values in `.env`:

```
EMBEDDING_MODEL=gemini-embedding-001
CHAT_MODEL=gemini-2.5-flash
```

If you change the embedding model or the chunk size, delete the `chroma_db` folder and index your PDFs again.

## Notes

- The `chroma_db` folder is created automatically on the first run. It is not included in the repository.
- Never commit your `.env` file, because it contains your API key.
- Free-tier Gemini API requests may be used by Google to improve its products, so avoid uploading confidential documents.

## Possible Improvements

- Evaluation set to measure retrieval and answer quality
- Support for more file types (DOCX, TXT)
- Deployment on Streamlit Community Cloud
