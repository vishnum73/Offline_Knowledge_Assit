# DocMind AI: Private Offline Knowledge Assistant

Ask questions about your PDFs, Word files, notes and source code. Every answer comes only from
your own files and cites the page or line it came from. Everything runs on your computer:
no API keys, no cloud services, and no internet connection needed after setup.

## Features

| Feature | What it does |
|---|---|
| Multi-format support | PDF, DOCX (paragraphs and tables), TXT, Markdown, Python, Java, JavaScript, TypeScript, C/C++, Go, Rust and more |
| Source citations | Each answer shows the file and the page (PDF) or line numbers (text and code) it came from, with expandable source passages |
| Hallucination control | Weak matches are dropped. Answers must cite passages. Otherwise the app shows "Information not found in uploaded documents." |
| Document comparison | Compares two documents and lists similarities, differences and points found in only one |
| Quiz generator | Builds 3 to 10 multiple-choice questions from a document, validates them, and scores your answers |
| Code understanding | Ask how a function or module works; answers cite the line numbers |
| Document preview | Browse the extracted pages of a document in the dashboard |
| Safe re-indexing | Uploading a changed file replaces the old version only after the new one is fully stored |
| Duplicate detection | Uploading the same file again is detected by its content hash and skipped |
| Document deletion | Remove a document and its chunks from the **My documents** page |
| Status checks | The dashboard shows whether Ollama is running and whether the model is downloaded |

## Architecture

```
            ┌──────────────────────────── DocMind AI (Streamlit, runs locally) ────────────────────────────┐
  Upload ─▶ │ src/document_loader.py   read PDF / DOCX / text, detect scanned or protected files          │
            │          │                                                                                   │
            │          ▼                                                                                   │
            │ src/text_splitter.py     split into overlapping chunks, keep exact offsets                    │
            │          │                                                                                   │
            │          ▼                                                                                   │
            │ src/vector_store.py  ──▶ ChromaDB (data/chroma_db)   embeddings: all-MiniLM-L6-v2 (local)    │
            │          │ top-k passages, distance threshold                                                │
            │          ▼                                                                                   │
            │ src/rag_pipeline.py  ──▶ src/ollama_client.py ──HTTP──▶ Ollama (localhost:11434)             │
            │          │                                              model: qwen2.5:3b                    │
            │          ▼                                                                                   │
            │ utils/citations.py, utils/quiz_generator.py   validate citations and quiz JSON               │
            │          │                                                                                   │
            │          ▼                                                                                   │
            │ app.py  Dashboard · My documents · Compare · Quiz · Settings                                 │
            └──────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Requirements

- Windows 11 (also works on macOS and Linux)
- Python 3.12
- 16 GB RAM recommended
- About 3 GB of free disk space for the models
- [Ollama](https://ollama.com) for running the language model

> **Deployment:** This app is designed to run locally. It needs an Ollama server accessible from
> the app and stores uploaded documents and its vector database on the app's local disk. Do not
> deploy it publicly as-is; a hosted deployment needs a deliberate model-hosting and private
> persistent-storage setup.

## Installation on Windows (PowerShell)

Open PowerShell in the folder you unzipped (the folder that contains `app.py`).

**1. Install Ollama**

Download and run the installer from https://ollama.com/download. After installation, open a new
PowerShell window and check it:

```powershell
ollama --version
```

**2. Download the language model (once, needs internet)**

```powershell
ollama pull qwen2.5:3b
```

Check that it is installed:

```powershell
ollama list
```

**3. Create a virtual environment**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**4. Install PyTorch (CPU build) and the project packages**

Install PyTorch first, so the embedding model does not pull in a large GPU build:

```powershell
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The first time you index a document, the embedding model `all-MiniLM-L6-v2` (about 90 MB) is downloaded
once. After that the app works without internet.
The pinned ChromaDB version includes a Windows wheel for Python 3.12, so Microsoft C++ Build Tools
are not required.

## Running the application

Make sure Ollama is running. On Windows, the Ollama app starts it automatically. If needed, start it with:

```powershell
ollama serve
```

Then start DocMind AI from the project folder (with the virtual environment active):

```powershell
streamlit run app.py
```

Your browser opens at http://localhost:8501. If it does not, open that address yourself.

**Typical workflow**

1. Open **My documents**, choose files, and click **Index selected files**.
2. Open **Dashboard**, pick a document, and ask a question in the **Document Intelligence** panel.
3. Open the **Source passages** expander under an answer to see the exact text used.
4. Use **Compare** to compare two documents, or **Quiz** to generate questions.

## Configuration

Settings are in `config.py`. You can change the models without editing code, using PowerShell:

```powershell
$env:DOCMIND_LLM_MODEL = "qwen2.5:3b"
$env:DOCMIND_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
$env:OLLAMA_HOST = "http://localhost:11434"
```

Useful values in `config.py`:

- `CHUNK_SIZE` and `CHUNK_OVERLAP`: size of each text chunk
- `TOP_K`: passages retrieved for each question
- `MAX_DISTANCE`: lower values are stricter. Raise it if correct answers are rejected as "not found"

## Running the tests

The tests use only the Python standard library and mock the language model, so Ollama is not needed:

```powershell
python -m unittest discover -s tests -t . -v
```

Tests for PDF, Word and vector storage run only when the matching packages are installed. Other tests are skipped with a clear message.

## Project structure

```
DocMind-AI/
├── app.py                    Streamlit dashboard (frontend)
├── config.py                 Settings and limits
├── requirements.txt          Pinned package versions
├── README.md
├── .gitignore
├── .streamlit/config.toml    Dark theme
├── src/
│   ├── document_loader.py    Read files, detect scanned/protected/corrupted files, build chunks
│   ├── text_splitter.py      Overlapping chunks with exact offsets and line numbers
│   ├── vector_store.py       ChromaDB storage, duplicate detection, safe replacement
│   ├── ollama_client.py      Local Ollama API client with clear error types
│   └── rag_pipeline.py       Retrieval, answers, comparison, quiz generation
├── utils/
│   ├── citations.py          Citation markers and source labels
│   └── quiz_generator.py     Quiz prompt and strict JSON validation
├── tests/                    Automated tests (unittest)
├── data/                     Uploaded files and the local database (git-ignored)
└── assets/screenshots/       Put screenshots for this README here
```

## Troubleshooting

| Problem | Solution |
|---|---|
| "Ollama is offline" in the dashboard | Start Ollama (open the Ollama app, or run `ollama serve`). Then click **Refresh status**. |
| "Model not downloaded" | Run `ollama pull qwen2.5:3b` and check with `ollama list`. |
| "Cannot reach Ollama at http://localhost:11434" | Check that nothing else uses port 11434, or set `OLLAMA_HOST` to the correct address. |
| First indexing is slow or fails with an embedding error | The embedding model needs internet once. Check your connection, then try again. |
| "is password-protected" | Remove the password in the PDF or Word app, save it, and upload again. |
| "has almost no selectable text. It is probably a scanned PDF" | The PDF is an image. Run OCR first (for example with OCRmyPDF), then upload the result. |
| "could not be opened" or "corrupted" | Re-save or re-download the file. Check that it opens in its own application. |
| Correct answers say "not found" | Raise `MAX_DISTANCE` in `config.py` a little, or ask a more specific question. |
| `Activate.ps1` cannot be loaded | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. |
| Install of `torch` or `chromadb` fails | Use the tested Python 3.12 setup and install the CPU version of PyTorch before the other packages. |
| Answers are slow | The first question loads the model into memory and is always slower. Later questions are faster. |

## Known limitations

- Scanned PDFs are not OCR-processed by the app. They are rejected with a clear message.
- Word files have no fixed page numbers, so their citations show "section N" (the order of the text).
- Answers depend on the model's quality. Qwen 2.5 3B is small and can still summarise imperfectly. Citations let you check each answer.
- Images, charts and diagrams inside documents are not read.
- Comparison and quiz quality depend on the amount of relevant text retrieved.
- Only one user at a time is supported. The app is designed for a personal computer, not for public hosting.

## Privacy

Documents are stored in `data/` on your computer. The language model and embeddings run locally.
Do not commit `data/`, `.venv/` or model files to GitHub. The `.gitignore` file already excludes them.

## License

Add your chosen license here before publishing.
