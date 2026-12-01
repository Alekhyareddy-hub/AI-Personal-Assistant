# AI Personal Assistant (Gemini + RAG)

## Features
- General AI chat using Gemini
- Upload PDFs and index them for retrieval-augmented generation (RAG)
- Ask questions using relevant PDF passages
- Summarize PDFs
- Local ChromaDB vector database
- Streamlit interface

## Setup (Windows PowerShell)

Open this folder in VS Code, then run:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Add your Gemini API key to `.env`:

```env
GEMINI_API_KEY=your_actual_key
GEMINI_MODEL=gemini-2.5-flash
```

Save `.env`, then run:

```powershell
streamlit run app.py
```

## Notes
- Never share your `.env` file or API key.
- The first run downloads the Sentence Transformers embedding model.
- Scanned/image-only PDFs may need OCR; this starter project extracts selectable PDF text.
- If the Gemini model name is unavailable for your API key, change `GEMINI_MODEL` in `.env` to a currently supported model in Google AI Studio.
