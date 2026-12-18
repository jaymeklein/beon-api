# Beon

Minimal FastAPI service that calls Claude, plus two RAG endpoints that answer questions about BEON.tech.

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
fastapi dev app/main.py
```

Interactive docs: http://127.0.0.1:8000/docs

## LLM (Claude) integration

`app/services/llm.py` exposes a reusable helper:

```python
from app.services.llm import ask_llm

result = ask_llm("Summarize: ...", system="One sentence.", model="claude-sonnet-5-5")
print(result.text, result.input_tokens, result.output_tokens)
```

The same helper is exposed as `POST /llm/ask` with body `{"prompt": "...", "system": "optional", "model": "optional"}`.
Models: `claude-fable-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5` (list in `app/models/llm.py`).
Errors are raised as `LLMError` subclasses, each carrying the HTTP status an endpoint should return.

### How it calls Claude

Set the `LLM_PROVIDER` environment variable:

- `cli` (default): runs the Claude Code CLI (`claude -p`), so calls use your claude.ai subscription.
  Install it with `npm install -g @anthropic-ai/claude-code` and run `claude` once to log in.
  The CLI runs with no tools, no MCP servers and no settings, in a temp folder, so a prompt cannot touch files or run commands.
- `api`: calls the Anthropic API through the official SDK, billed to an Anthropic Console organization.
  Set the `ANTHROPIC_API_KEY` environment variable (create a key at https://platform.claude.com/keys/api-keys) or sign in with `ant auth login`.

If `claude` is not on PATH, set `CLAUDE_CLI_PATH` to its full path. Restart the server after changing these variables.

## RAG: questions about BEON.tech

Two endpoints answer questions about BEON.tech using **only** the documents in
`app/rag/knowledge_base.py`. They differ only in how they find the relevant documents:

| Endpoint | Retrieval | Notes |
|---|---|---|
| `POST /rag/list/ask` | Example 1: keyword overlap over a plain Python list | No extra dependencies; matches words, not meaning |
| `POST /rag/vector/ask` | Example 2: semantic search in an in-memory Chroma vector DB | Downloads a local embedding model (all-MiniLM-L6-v2, ~80 MB) on first call |

Body: `{"question": "What does BEON.tech offer?", "model": "optional", "top_k": 2}`.
The response has the `answer`, the `sources` it was based on (with relevance scores) and token usage.

How answers stay on the knowledge base:

- The system prompt (`app/rag/service.py`) tells Claude to answer only from the retrieved documents
  and otherwise reply exactly `I don't have that information about BEON.tech.`
- If retrieval finds nothing relevant, that reply is returned without calling Claude (`model` is `null`).
- No temperature is set: current Claude models and API version `2026-10-21` reject a `temperature`
  value, and the CLI has no such option. Temperature only reduces randomness anyway; the prompt is
  what keeps the model from using its own knowledge.

Chroma's embedding runtime (onnxruntime) has no build for Python 3.14+ yet, so `/rag/vector/ask`
needs a Python 3.13 venv (on 3.14+ it answers 503 and `/rag/list/ask` still works):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
