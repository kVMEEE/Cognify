# Cognify AI

A local learning workspace that turns uploaded materials into a canonical knowledge base, answers questions with source evidence, and creates assessments through planning, parallel generation, evaluation and bounded correction.


## Start locally

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 22 or later. No API keys are required for the default offline mode.

From the **Cognify folder**, start both services with:

```powershell
npm run dev
```

The launcher waits for the backend before starting the frontend, reuses already running Cognify services, and stops services it started when you press Ctrl+C. Keep its terminal open. Starting only the frontend leaves API requests without a backend and previously appeared as `Request failed (500)`.

For a fresh checkout, install dependencies first:

```powershell
cd backend
uv sync --python 3.12 --extra dev
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
cd ../frontend
npm ci
cd ..
npm run dev
```

Open **http://localhost:5173**. The API reference is at **http://127.0.0.1:8000/docs**. Create a knowledge base and upload [datasets/computer_networks.md](datasets/computer_networks.md) to try the workflows. The default key is `local-development-key`; after changing `API_KEY` in the backend environment, enter it in Connection settings in the interface.

This is a single-user local application: one configured API key defines one principal. Do not expose the default key or development server on a public network. Knowledge-base access is checked before retrieval; collections are namespaced by principal and knowledge base.

## Use model-backed intelligence

```powershell
cd backend
uv sync --extra dev --extra intelligence
```

Edit `backend/.env`:

```dotenv
OFFLINE_MODE=false
USE_DOCLING=true
USE_NEURAL_RETRIEVAL=true
MODEL_CLASSIFIER=ollama/qwen2.5:3b
MODEL_EFFICIENT=gemini/gemini-2.5-flash
MODEL_ADVANCED=openai/gpt-4.1
GEMINI_API_KEY=your-key
OPENAI_API_KEY=your-key
```

Run a local Ollama instance with the classifier model, or replace `MODEL_CLASSIFIER` with a LiteLLM-supported model you can access. Model names are configurable examples, not a guarantee of provider access. Restart the backend after changing configuration. Sentence Transformers and Docling download their own model assets on first use. Re-upload documents when switching embedding modes; separate collection names prevent mixing vector representations.

**Offline mode is deliberately different:** it performs structural normalization, BM25 plus deterministic hash-vector retrieval, question-focused source excerpts, and source-comprehension exercises. Answers select up to three relevant sentences, with a 150-word budget, instead of returning complete source blocks. It does not call an LLM, use semantic embeddings, or claim to evaluate factual quality or difficulty. Offline papers always require review. Online mode adds structured semantic extraction, LLM classification and planning, question generation, source-grounded evaluation, answer synthesis and a separate entailment check.

## Supported ingestion

| Format | Default parser | Optional path |
|---|---|---|
| PDF | PyMuPDF, OCR for low-text pages | Docling |
| DOCX | python-docx, paragraphs and tables | Docling |
| PPTX | python-pptx, slide text and tables | Docling |
| PNG / JPEG / WebP | Tesseract OCR | PaddleOCR or configured vision model |
| XLSX | OpenPyXL | — |
| CSV | Python CSV | — |
| HTML | BeautifulSoup, scripts/styles removed | — |
| Markdown | markdown-it-py | — |
| TXT | UTF-8 text | — |

Install the Tesseract executable separately and put it on PATH for image and scanned-page extraction. The Docker backend includes it. For PaddleOCR, install `uv sync --extra ocr` and set `OCR_ENGINE=paddle`. For handwritten notes or diagrams, set `OFFLINE_MODE=false`, set `VISION_MODEL` to a LiteLLM vision-capable model and configure that provider's credentials. Visual transcriptions retain an original-file reference and require review; accurate transcription of handwriting and formulas is not guaranteed. DOCX does not contain reliable rendered page locations, so its page value is a documented structural placeholder. PPTX pages represent slides; spreadsheet pages represent worksheets.

Uploads validate size, signatures and expanded Office archive size. Extracted text is scanned before indexing. Source text is kept separately from generated concepts. Chunks target 500 words with 75-word overlap (an approximate token budget), preserving all source references. Original files are served only through authenticated downloads. HTML is extracted as text and never executed.

## Architecture

```mermaid
flowchart LR
  A[Upload] --> B[Validate and parse]
  B --> C[Scan untrusted content]
  C --> D[Canonical schema and semantic extraction]
  D --> E[Metadata and original sources]
  D --> F[Chunk and vector index]
  Q[User request] --> G[Guardrails and intent]
  G --> H[Hybrid retrieval and relevance]
  H --> I[Grounded answer and verification]
  G --> J[Assessment blueprint]
  J --> K[Parallel question workers]
  F --> H
  F --> K
  K --> L[Rules and semantic evaluator]
  L -->|Failed questions, at most two corrections| K
  L --> M[Stored assessment and source cards]
```

- **Backend:** FastAPI, Pydantic, SQLAlchemy, LangGraph and LiteLLM. SQLite and embedded Qdrant work locally; Compose selects PostgreSQL and network Qdrant.
- **Retrieval:** authorized collection selection, BGE embeddings when enabled, BM25, reciprocal-rank fusion, optional BGE cross-encoder and conservative term-evidence gate. Source IDs survive all stages.
- **Assessments:** explicit count/mark/type/difficulty blueprint validation, parallel workers, citation/MCQ/duplicate rules, embedding similarity checks when neural retrieval is enabled, semantic evaluator online, and correction of failed questions only. Numerical questions can include an arithmetic expression and expected result, checked with a restricted AST interpreter without executing generated code. This verifies arithmetic consistency, while the semantic evaluator checks the problem and answer. A revision saves a new assessment and preserves the previous version. Offline revisions are deterministic; linguistic instructions require online models.
- **Prompts:** versioned YAML with strict Jinja rendering, isolated from source data. Pydantic JSON correction allows two retries per call. Workflow correction allows two additional generation rounds.
- **Security:** authenticated endpoints, file limits, signature checks, input/document/retrieval/output scanning and citation allowlists. No generated code execution or unrestricted model tools. Enable `USE_LLM_GUARD=true` with the intelligence extra for an additional prompt-injection scanner. These controls reduce risk; they are not a complete prompt-injection defense.
- **Observability:** persisted request traces, actual token counts and available LiteLLM cost estimates, model/prompt versions and retries. Configure `LANGFUSE_ENABLED=true`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` to export metadata to your Langfuse instance. No document contents are sent to trace metadata. The cost simulator uses explicitly illustrative assumptions.
- **Frontend:** React, TypeScript, Vite and Tailwind, responsive library, source cards, Q&A, question/answer views, selected-question revision, JSON export, printing and trace/cost views.

## Docker Compose

```powershell
docker compose up --build
```

Visit **http://localhost:5173**. Metadata, vector indexes and originals persist in named volumes. Compose defaults to offline mode; environment variables in the **root** `.env` control Compose substitutions, whereas `backend/.env` controls direct backend runs. Copy the relevant model credentials to a root `.env` for online Compose. Set `INTELLIGENCE=true` before rebuilding to include neural retrieval, Docling and Langfuse. If the classifier runs in host Ollama, configure the appropriate LiteLLM Ollama base URL for the container.

Alembic runs before the container server starts. For local development, FastAPI creates the initial tables automatically. On an existing automatically created database, use `uv run alembic stamp head` before applying later migrations. For a new database, use `uv run alembic upgrade head`.

## Verify and evaluate

```powershell
cd backend
uv run pytest -q
uv run python -m app.evaluation --output ../reports/offline-evaluation.json
cd ../frontend
npm run build
```

The regression runner creates a temporary isolated knowledge base, ingests the sample corpus, evaluates labeled intent/security/answerability cases, and reports measured classification accuracy and macro F1, retrieval hit rate and MRR, citation ID validity, latency, tokens and costs. This small synthetic dataset is a smoke benchmark, not a general quality claim. Citation integrity is not factual entailment; lexical retrieval labels are not full relevance annotations.

Use `uv run python -m app.evaluation --online --output ../reports/online-evaluation.json` to exercise configured models; this makes billable provider calls. Model-backed integration, GPU/model downloads and external telemetry need separate verification in your environment. Run `uv run python -m app.benchmark` for a measured comparison of fixed-advanced and routed configurations on the same cases and retrieval pipeline.

Optional model-based faithfulness studies:

```powershell
uv sync --extra dev --extra evaluation
uv run python -m app.quality ../datasets/quality_examples.json --framework ragas
uv run python -m app.quality ../datasets/quality_examples.json --framework deepeval
```

These judge adapters use an OpenAI judge model by default and require `OPENAI_API_KEY`. Replace the illustrative cases with real application outputs and their retrieved contexts. Judge scores need human review; framework costs are separate from application telemetry. The adapters follow the [Ragas collections API](https://docs.ragas.io/en/stable/howtos/migrations/migrate_from_v03_to_v04/) and [DeepEval faithfulness API](https://deepeval.com/docs/metrics-faithfulness). Benchmark improvements must be established from measured comparable runs.

Tests cover format ingestion, canonical reference integrity, authentication and knowledge isolation, poisoned documents, signatures, grounded excerpts and abstention, exact marks/count, valid answers, failed-question-only retries, bounded failure, revision provenance, deletion and mocked online citation rejection. CI runs the backend suite, regression evaluation and TypeScript production build.

## Project layout

```text
backend/app/       API, schemas, ingestion, retrieval, workflows, security, models, evaluation
backend/app/prompts/  Versioned YAML prompts
backend/migrations/  Alembic metadata migrations
backend/tests/     Deterministic and mocked-provider regression suite
frontend/src/      React interface and API client
datasets/          Sample material and labeled regression cases
docker-compose.yml PostgreSQL, Qdrant, backend and frontend
```

The project prioritizes local intelligence workflows. Long ingestion runs currently execute in a request, workflow state is not resumable after a process crash, and the UI does not implement collaborative users or adaptive assessment scoring. These are explicit extensions rather than claimed production features.
