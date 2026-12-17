# Personal Profile Chatbot

A FastAPI chatbot that answers questions about Prince Choudhary's profile using documents supplied in a local knowledge base. It uses Google Sign-In, ChromaDB for document search, Redis for conversation history, and Groq for language model responses.

## Files and Data

The `knowledge_base/` folder is intentionally excluded from Git. A fresh clone will not contain profile data to index. Create this folder and add your own Markdown files before running ingestion.

Example structure:

```text
knowledge_base/
├── 01_profile.md
├── 02_education.md
└── 04_professional_experience.md
```

**Important:** Name each knowledge-base file using the format `number_category.md`, such as `01_profile.md` or `04_professional_experience.md`.

The ingestion script extracts the category from the filename suffix after the first underscore and stores it as metadata. Keep these category names consistent with the categories used by the query router.

The `prompt_template/template.py` file is required by the RAG pipeline. It defines the prompt used to generate answers. The query classifier prompt is defined separately in `query_router.py`.

The generated `chroma_db/` database is ignored by Git and should be created locally using `python ingest.py`.

Local `.env` files and other `.env.*` files are ignored. The `.env.example` file is explicitly allowed in Git. Never commit actual credentials or private profile data.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/) for Python dependency management
- Redis running locally at `localhost:6379`
- A Groq API key
- Google OAuth client credentials for Google Sign-In
- Internet access for downloading the embedding model and communicating with Groq and Google OAuth

## Setup

Run the following commands from the project root.

### 1. Install uv

If uv is not already installed, follow the official installation instructions:

https://docs.astral.sh/uv/getting-started/installation/

### 2. Install project dependencies

Run:

```bash
uv sync
``
