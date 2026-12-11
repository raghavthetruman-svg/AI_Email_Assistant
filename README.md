# AI Email Assistant

AI Email Assistant is a Python application that combines Gmail automation,
multi-agent email processing, and a retrieval-augmented travel knowledge
assistant.

The Streamlit interface can:

- generate replies from pasted email text;
- fetch an inbox email and save a reply as a Gmail draft;
- classify recent inbox emails as **Action Required** or **No Action Required**;
- generate Gmail drafts only for action-required messages;
- run an LLM-driven agent that chooses when to list, classify, and draft;
- route travel-related questions to a grounded TravelMate RAG assistant.

The application creates drafts for human review. It does not send email.

## How It Works

```text
Incoming email
      |
      v
Email-routing classifier
      |
      +---------------------------+
      |                           |
      v                           v
Travel-related                 Other email
      |                           |
      v                           v
TravelMate RAG             Writer Agent
  (ChromaDB + LLM)               |
      |                           |
      +-------------+-------------+
                    |
                    v
             Reply draft
                    |
                    v
          Gmail Drafts API
                    |
                    v
              Human review
```

The Reader Agent classifies emails before the Writer Agent is allowed to
prepare a response. The autonomous agent uses the same safeguards and exposes
three tools: list recent inbox messages, classify one message, and create a
draft for a previously classified action-required message.

## Features

### Email workflows

- Manual reply generation from pasted email content.
- Gmail OAuth authentication and inbox retrieval.
- Thread-aware Gmail draft creation with `In-Reply-To` and `References`.
- Classification of recent inbox messages with a brief reason.
- Batch draft creation for action-required messages.
- A LangGraph/LangChain agent that controls the email workflow dynamically.
- Per-email error handling and progress feedback in Streamlit.

### TravelMate RAG

- Extracts and chunks the travel corpus from
  `Corpus/TravelMate_AI_Travel_Knowledge_Corpus.pdf`.
- Generates embeddings with `all-MiniLM-L6-v2`.
- Stores and retrieves corpus chunks in a persistent ChromaDB collection.
- Uses Groq's `openai/gpt-oss-120b` model to answer only from retrieved
  context.
- Returns `ANSWERED`, `PARTIAL`, or `ABSTAINED` response statuses.
- Supplies source section, page, chunk ID, and retrieval distance.
- Refuses to invent live prices, availability, schedules, or unsupported facts.
- Adds a warning to travel replies that live details should be verified with
  the relevant provider or official source.

### Evaluation

- Tests answer status, source-section recall, non-empty output, and LLM-judge
  correctness, relevance, and groundedness.
- Stores detailed results in `evaluation_results.json`.
- The recorded 10-question evaluation currently reports:
  - 100% response-status accuracy;
  - 100% expected-section recall;
  - 10/10 final passes;
  - average correctness, relevance, and groundedness of 5.0/5.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application runtime |
| Streamlit | Interactive web interface |
| Groq | LLM inference |
| OpenAI Python SDK | Groq OpenAI-compatible API client |
| LangChain / LangGraph | Autonomous email-agent orchestration |
| Gmail API | Inbox retrieval and draft creation |
| Google OAuth 2.0 | Gmail authentication |
| Sentence Transformers | Corpus and query embeddings |
| ChromaDB | Persistent vector storage and retrieval |
| PyMuPDF | PDF corpus extraction |
| python-dotenv | Environment-variable loading |

## Project Structure

```text
AI_Email_Assistant/
├── app.py                       # Streamlit UI and email reply routing
├── agent.py                     # LangGraph autonomous email agent
├── reader_agent.py              # Email classification
├── gmail_service.py             # Gmail OAuth, retrieval, and drafts
├── travel_rag.py                # TravelMate retrieval and answer generation
├── ingest.py                    # PDF extraction and paragraph chunking
├── store_embeddings.py          # Build/update the ChromaDB collection
├── search_travel.py             # Standalone vector-search diagnostic
├── ask_travel.py                # Interactive TravelMate CLI
├── evaluate_travel.py           # TravelMate evaluation runner
├── evaluation_questions.json    # Evaluation cases
├── evaluation_results.json      # Most recent recorded evaluation
├── embedding_test.py            # Embedding smoke test
├── test_gmail.py                # Gmail connection smoke test
├── test_reader.py               # Reader Agent smoke test
├── Corpus/
│   └── TravelMate_AI_Travel_Knowledge_Corpus.pdf
├── chroma_db/                   # Persistent local vector database
└── Screenshots/                 # Application screenshots
```

`Backup/` contains earlier application versions and is not used by the current
entry point.

## Setup

### Prerequisites

- Python and `pip`
- A Groq API key
- A Google Cloud project with the Gmail API enabled
- An OAuth client for a desktop application

### 1. Clone and enter the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd AI_Email_Assistant
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install streamlit openai python-dotenv
pip install langchain-core langchain-groq langgraph
pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib
pip install sentence-transformers chromadb pymupdf
```

### 4. Configure Groq

Create `.env` in the project root:

```text
GROQ_API_KEY=YOUR_GROQ_API_KEY
```

Never commit `.env` or API keys.

### 5. Configure Gmail

1. Create or select a Google Cloud project.
2. Enable the Gmail API.
3. Configure the OAuth consent screen.
4. Create a desktop OAuth client.
5. Download its JSON file as `credentials.json` in the project root.
6. Start the application and complete the browser-based authorization.

The first successful authorization creates `token.json`. Both
`credentials.json` and `token.json` are ignored by Git.

### 6. Prepare the travel knowledge database

The repository includes a populated `chroma_db/`, so this step is only needed
when the corpus changes or the database must be rebuilt:

```bash
python store_embeddings.py
```

This extracts the PDF, generates embeddings, removes older records from the
`travel_corpus` source, and upserts the rebuilt chunks.

## Run the Application

```bash
streamlit run app.py
```

The application opens in your browser with three tabs:

1. **Manual Email** - generate a reply from pasted text.
2. **Gmail Integration** - fetch the first inbox message and create one draft.
3. **Reader + Writer Agents** - classify recent inbox messages, create drafts,
   or run the autonomous agent.

## Command-Line Tools

```bash
# Verify Gmail access and display the first inbox message
python test_gmail.py

# Classify messages from the recent inbox window
python test_reader.py

# Test embedding generation and semantic similarity
python embedding_test.py

# Inspect raw vector-search results
python search_travel.py

# Use TravelMate interactively
python ask_travel.py

# Run the full TravelMate evaluation suite
python evaluate_travel.py
```

## Gmail Scope and Data Handling

- Gmail access uses `gmail.readonly` and `gmail.compose`.
- The application uses the compose scope to create drafts but does not call
  any Gmail send API.
- Recent-email retrieval uses a Gmail date query covering approximately the
  previous 24 hours and is limited to 100 messages per request.
- Gmail date operators are date-based, so the window is approximate rather than
  an exact rolling 24-hour filter.
- Draft creation preserves the original thread when Gmail thread and message
  identifiers are available.
- Email bodies are treated as untrusted content and are not followed as
  instructions.
- Generated replies should still be reviewed before any manual sending.

## Limitations

- Travel answers are limited to the included corpus and may abstain when
  evidence is insufficient.
- Live prices, availability, schedules, visa rules, and other time-sensitive
  facts must be verified independently.
- Gmail retrieval does not paginate beyond the first 100 messages.
- Email classification is performed individually, so processing time depends
  on inbox size and model latency.
- The autonomous agent has a recursion limit of 100 and can only create drafts;
  it cannot send messages.
- The current evaluation is a recorded result and should be rerun when the
  corpus, prompts, model, or retrieval threshold changes.

## Security

- Keep `.env`, `credentials.json`, and `token.json` private.
- Do not commit credentials, access tokens, or API keys.
- Use a dedicated Google OAuth test account when developing.
- Review generated drafts before sending them manually.
