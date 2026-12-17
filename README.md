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
```

This reads `pyproject.toml` and `uv.lock`, creates the virtual environment if necessary, and installs the project dependencies.

Activate the virtual environment if you want to run commands directly:

**Linux/macOS:**

```bash
source .venv/bin/activate
```

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Add knowledge-base files

Create the `knowledge_base/` directory and add at least one Markdown file before creating the vector database.

Use the required `number_category.md` naming convention.

Keep `prompt_template/template.py` in place. It is part of the application code and provides the prompt used to generate answers.

### 4. Configure environment variables

Copy the example environment file:

**Linux/macOS:**

```bash
cp .env.example .env
```

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

Set the following values in `.env`:

| Variable | Description |
|---|---|
| `GOOGLE_CLIENT_ID` | OAuth client ID from Google Cloud |
| `GOOGLE_CLIENT_SECRET` | OAuth client secret from Google Cloud |
| `SESSION_SECRET` | A long, random secret used to sign login sessions |
| `GROQ_API_KEY` | API key from Groq |

Generate a random session secret using:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Use the generated value for `SESSION_SECRET`.

For local development, configure the following authorized redirect URI in your Google OAuth client:

```text
http://localhost:8000/auth/google/callback
```

Keep `.env` private. Never commit it to Git.

### 5. Start Redis

The application stores conversation history in Redis at `localhost:6379`. Start a local Redis server before using the chatbot.

If Redis is installed:

```bash
redis-server
```

Alternatively, using Docker:

```bash
docker run --name personal-chatbot-redis -p 6379:6379 -d redis:7-alpine
```

Keep Redis running while using the application.

### 6. Create the ChromaDB vector database

After adding the knowledge-base Markdown files, run:

```bash
python ingest.py
```

This process:

1. Loads Markdown files from `knowledge_base/`.
2. Splits documents into smaller chunks.
3. Assigns categories based on filenames.
4. Generates embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
5. Stores the resulting vectors in `chroma_db/`.

The embedding model may be downloaded automatically the first time ingestion runs.

The generated `chroma_db/` directory is local data and does not need to be committed.

### 7. Run the application

Start the FastAPI application:

```bash
uvicorn app:app --reload
```

Open the following address in your browser:

http://localhost:8000

Sign in using Google to access the chatbot.

## How It Works

1. The `/` route serves the chat interface from `static/index.html`.
2. Google OAuth authenticates visitors and maintains their login sessions.
3. The query router handles greetings, identifies allowed questions, rewrites follow-up questions, and determines relevant knowledge-base categories.
4. ChromaDB searches the local knowledge base for relevant information.
5. Redis stores conversation history for signed-in users.
6. The RAG pipeline sends the question, retrieved context, and conversation history to Groq to generate a response.

## Troubleshooting

- **Missing knowledge base:** Ensure `knowledge_base/` exists and contains at least one `.md` file before running ingestion.
- **Incorrect knowledge-base filename:** Ensure filenames follow the `number_category.md` convention.
- **Missing prompt module:** Ensure `prompt_template/template.py` exists and defines `chat_prompt`.
- **No ChromaDB data or search results:** Run `python ingest.py` after adding knowledge-base files.
- **Redis connection error:** Confirm Redis is running at `localhost:6379`.
- **Google Sign-In error:** Verify the Google client ID and secret in `.env` and check that the authorized redirect URI matches your application.
- **Groq authentication error:** Verify that `GROQ_API_KEY` is correctly configured in `.env`.

## Project Structure

```text
personal_chatbot/
├── prompt_template/
│   └── template.py
├── static/
│   └── index.html
├── app.py
├── auth.py
├── chat_history.py
├── chat_llm.py
├── ingest.py
├── query_router.py
├── rag_pipeline.py
├── retriever.py
├── pyproject.toml
├── uv.lock
└── .env.example
```

The `knowledge_base/`, `chroma_db/`, `.env`, and `.venv/` directories/files are generated or supplied locally and are not included in the repository.
