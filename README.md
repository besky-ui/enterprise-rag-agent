# Enterprise RAG Agent

**A local-first AI engineering portfolio project** combining retrieval-augmented generation, native LLM tool calling, LangGraph workflows, human-approved task management and a browser-based operations dashboard.

The application runs inference through Ollama on the host and keeps application and knowledge data in local Qdrant and SQLite stores. The web workspace includes chat, source attribution, tasks, approval review and monitoring. The project uses synthetic company policies and is a single-user demonstration, not a certified production system.

[![Enterprise Agent CI](https://github.com/besky-ui/enterprise-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/besky-ui/enterprise-rag-agent/actions/workflows/ci.yml)

## Features

- **Knowledge retrieval:** Qwen3 embeddings, Qdrant cosine/HNSW search, dense and BM25 hybrid retrieval with reciprocal rank fusion, metadata filters, bounded context, structured answers and source validation.
- **Agent orchestration:** native Ollama tool calling, strict argument validation, scoped specialist registries, LangGraph conditional routing and deterministic vacation calculations. The configured generation and routing models may differ.
- **State and approval:** SQLite task CRUD, exact-title resolution, durable LangGraph approval checkpoints, explicit human decisions, stale-version rejection and replay protection.
- **API and operations:** FastAPI, OpenAPI, API-key authentication, request limits, one-worker serialization, structured JSON logs, request IDs and process-local metrics.
- **Frontend:** React, TypeScript and Vite; static production build served by an unprivileged NGINX container. API requests are proxied to FastAPI with the same origin. Structured sources are displayed once; task titles are preserved verbatim.
- **Quality:** bilingual answer instructions, narrow deterministic bilingual workflows, regression suites, model benchmarks and cross-platform CI.

## Architecture

```mermaid
flowchart TD
    Browser[React workspace] --> Proxy[NGINX frontend container]
    Proxy -->|REST JSON| API[FastAPI API container]
    API --> Supervisor[LangGraph supervisor]
    Supervisor --> Knowledge[RAG specialist]
    Supervisor --> Calculator[Calculator]
    Supervisor --> Tasks[Task reads]
    Supervisor --> Approval[Durable approval workflow]
    Knowledge --> Qdrant[(Qdrant container)]
    Knowledge --> RAGModel[Ollama RAG model]
    Supervisor --> AgentModel[Ollama routing and tools model]
    Knowledge --> Embed[Ollama embedding model]
    Tasks --> SQLite[(SQLite task volume)]
    Approval --> SQLite
    Approval --> Checkpoint[(SQLite approval checkpoints)]
    API --> Metrics[Request logs and metrics]
```

Docker Compose runs the frontend, API and Qdrant. Ollama remains a native host service so existing models and GPU acceleration can be reused. All published ports bind to host loopback. The frontend forwards `/health` and `/v1/` to the API on the Compose network; it does not embed an API key in its build.

## Quick start (Windows / PowerShell)

Prerequisites: Docker Desktop with Compose v2, Ollama running on the host, Python 3.14 for host-side initialization and testing. Node.js 22.12+ is needed for frontend development, but not for running the built Docker frontend. The commands assume the project root and the existing Compose project/volumes.

Install dependencies and download the models:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull qwen3:4b-instruct
ollama pull qwen3-embedding:0.6b
```

For a **new** knowledge database only, initialize the synthetic documents. Do not reindex an existing collection without understanding the data being replaced.

```powershell
docker compose up -d qdrant
python qdrant_demo.py --reindex
```

Exit the interactive search demo after indexing. Configure the API key and model roles in the same shell:

```powershell
if (-not $env:ENTERPRISE_API_KEY) {
    $env:ENTERPRISE_API_KEY = (python -c "import secrets; print(secrets.token_hex(32))")
}
$env:ENTERPRISE_MODEL = "qwen2.5:7b"
$env:ENTERPRISE_RAG_MODEL = "qwen3:4b-instruct"
$env:ENTERPRISE_CONTEXT = "4096"
```

Start or rebuild the complete local stack:

```powershell
docker compose -f docker-compose.yml -f docker-compose.api.yml up -d --build
```

Open [the workspace](http://127.0.0.1:5173) and enter the API key from the current shell. Never commit or share the key. For local Swagger testing, open [API documentation](http://127.0.0.1:8000/docs).

```powershell
docker compose -f docker-compose.yml -f docker-compose.api.yml ps
Invoke-RestMethod http://127.0.0.1:5173/health
```

Troubleshooting: if the API cannot reach host Ollama or the existing Qdrant collection, run the preflight check after the API image has been built:

```powershell
docker compose -f docker-compose.yml -f docker-compose.api.yml run --rm --no-deps api python -m agent_api.preflight
```

Do not expose Ollama or the API to untrusted networks. Use `stop` to stop the stack without deleting data; **do not use `down -v`** unless intentionally deleting the named volumes.

## Model configuration and measured benchmark

The routing/tool model and the RAG generation model are independently configurable through `ENTERPRISE_MODEL` and `ENTERPRISE_RAG_MODEL`. Both may be set to the same model to avoid model switching. The embedding model is Qwen3 Embedding 0.6B; changing embeddings requires a compatible reindex.

Historical local benchmark on an RTX 3070 (8,192 MiB VRAM, 4,096-token generation context, seven synthetic reference documents):

| Model | Dense RAG | Hybrid RAG | Native tools | Supervisor | Total | Warm tok/s | GPU used after hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen 2.5 7B | 9/14 | 9/14 | 7/10 | 9/9 | 34/47 | 81.40 | 7,480 MiB |
| Qwen3 4B Instruct | 14/14 | 14/14 | 5/10 | 8/9 | 41/47 | 119.16 | 5,967 MiB |
| Llama 3.1 8B | 10/14 | 10/14 | 4/10 | 6/9 | 30/47 | 78.17 | 7,684 MiB |

These are observed results from an earlier benchmark, not claims about the current release or general model quality. The test cases use rule-based checks on a small synthetic corpus. Memory is a snapshot, not peak usage. Qwen3 had stronger RAG quality and throughput in that run; Qwen 2.5 had stronger tool and routing scores. The dual-model profile can incur loading delays on an 8 GB GPU and is not guaranteed to outperform a single model end-to-end.

Reproduce the benchmark (Ollama, Qdrant and the required models must be available):

```powershell
python model_benchmark.py
python rag_evaluation.py --retrieval both --model qwen3:4b-instruct
python tool_evaluation.py
python supervisor_evaluation.py
```

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Process liveness (not full upstream readiness) |
| POST | `/v1/query` | Route an independent agent request |
| GET | `/v1/tasks` | Read a paginated task list |
| GET | `/v1/approvals/{thread}` | Inspect a known approval thread |
| POST | `/v1/approvals/{thread}/decision` | Approve or reject the exact pending operation |
| GET | `/v1/metrics` | Process-local performance metrics |

Protected requests require `X-API-Key`. Agent-generated text cannot authorize writes: a proposal is staged and the client must send an explicit boolean decision bound to its operation ID. The browser displays the proposal before enabling the decision. The browser retains its API key in memory, not persistent local storage.

Example queries:

- `How many paid vacation days do employees receive per year?`
- `Dürfen Mitarbeitende im Homeoffice arbeiten?`
- `How many vacation days do I have left if I have already used 8 days?`
- `Create a high priority task called Prepare monthly report.`
- `Zeige mir alle meine offenen Aufgaben.`

## Development and validation

```powershell
python ci_tests.py
cd frontend
npm ci
npm test
npm run build
npm run dev
```

The development frontend uses port 5173 and proxies to the API on port 8000. Stop the Docker frontend before using Vite on that port. The production frontend does not require Vite at runtime.

CI runs strict Python tests on Windows and Linux, frontend tests and a TypeScript/Vite build, image builds and an HTTP proxy smoke test using a disposable FastAPI fixture. The fixture does not require models, real credentials or private data. Live model quality, VRAM and the full deployment still require separate checks on the target machine.

## Repository map

```text
agent_api/       REST contracts, service, config, security and observability
agent_graph/     LangGraph routing, memory, interrupts, supervisor and rendering
agent_tools/     Validated tools, registry, SQLite storage and approval gates
embeddings/      Ollama embedding client
retrieval/       Vector store and hybrid search
rag/             Context construction, generation and validation
ingestion/       Document ingestion
llm/             Local inference and native tool client
frontend/        React workspace, tests and NGINX image
tests/          Python regression tests
*.py             CLI demos, evaluations and benchmarks
```

## Security scope and limitations

- Local single-user demonstration, one API worker. No multi-tenant authorization, TLS gateway, external identity provider, distributed rate limiter or comprehensive threat model.
- Native Ollama runs outside Docker. Loopback publication is intentional. No service should be exposed publicly without additional hardening.
- RAG citations identify the retrieved supporting documents; they are not proof of semantic entailment. Models can still produce incomplete or incorrect responses. The narrow policy-fact extractor is tied to the known synthetic vacation-policy wording, not a general HR rules engine.
- Prompt injection is mitigated with tool scoping, validation and external approvals, not eliminated. There is no shell execution tool.
- The web chat is a local transcript of independent HTTP requests. Persistent conversation memory exists as a separate CLI demo. The web approval list covers encountered or manually entered threads, not a global queue.
- SQLite task data and approval checkpoints persist in the API volume. The CLI uses separate local database files. Logs and metrics are process-local; retention and backup policies remain deployment concerns.
- Images use maintained base-image tags and locked application dependencies; a hardened release would also pin image digests, audit dependencies and establish an update policy.

## License

See [LICENSE](LICENSE).
