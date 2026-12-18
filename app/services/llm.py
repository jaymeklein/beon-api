"""Reusable helper for calling Claude.

Two providers, picked with the LLM_PROVIDER environment variable:

- "cli" (default): runs the Claude Code CLI (`claude -p`), so calls use the
  claude.ai subscription the CLI is logged in with. Needs `claude` on PATH
  (or CLAUDE_CLI_PATH) and a one-time `claude` login.
- "api": calls the Anthropic API through the official SDK, billed to an
  Anthropic Console organization (ANTHROPIC_API_KEY or `ant auth login`).

Usage anywhere in the codebase:

    from app.services.llm import ask_llm

    result = ask_llm("Summarize this text: ...", system="Answer in one sentence.")
    print(result.text)
"""

import json
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from typing import Any, Literal

import anthropic

from app.models.llm import DEFAULT_MODEL, LLMResponse

DEFAULT_MAX_TOKENS = 16000
CLI_TIMEOUT_SECONDS = 300

# Claude Code's own system prompt makes it act as a coding agent; replace it with a plain one.
DEFAULT_CLI_SYSTEM_PROMPT = "You are a helpful assistant. Answer the user's request directly."

Effort = Literal["low", "medium", "high", "xhigh", "max"]
Provider = Literal["cli", "api"]

# Models that support server-side refusal fallbacks (API provider only). If one of them
# declines a request on safety grounds, the API retries it on a suitable model in the same call.
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(Exception):
    """Base error for LLM calls. `status_code` is the HTTP status an API should answer with."""

    status_code = 502


class LLMNotConfiguredError(LLMError):
    status_code = 503


class LLMRateLimitedError(LLMError):
    status_code = 429


class LLMRefusalError(LLMError):
    status_code = 422


def get_provider() -> Provider:
    provider = os.getenv("LLM_PROVIDER", "cli").strip().lower()
    if provider not in ("cli", "api"):
        raise LLMNotConfiguredError(f"Unknown LLM_PROVIDER {provider!r}; use 'cli' or 'api'.")
    return provider  # type: ignore[return-value]


def ask_llm(
    prompt: str,
    *,
    system: str | None = None,
    model: str = DEFAULT_MODEL,
    effort: Effort | None = "low",
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> LLMResponse:
    """Send one prompt to Claude and return its text answer plus usage info.

    `max_tokens` applies to the API provider only; the CLI manages its own limit.
    Raises an LLMError subclass on failure, so callers handle one exception family.
    """
    if get_provider() == "cli":
        return _ask_via_cli(prompt, system=system, model=model, effort=effort)
    return _ask_via_api(prompt, system=system, model=model, effort=effort, max_tokens=max_tokens)


# --- Claude Code CLI provider (uses the claude.ai subscription) ---------------------------


def _find_cli() -> str:
    cli = shutil.which(os.getenv("CLAUDE_CLI_PATH", "claude"))
    if not cli:
        raise LLMNotConfiguredError(
            "Claude Code CLI not found. Install it (npm install -g @anthropic-ai/claude-code) "
            "or set CLAUDE_CLI_PATH."
        )
    return cli


def _cli_env() -> dict[str, str]:
    # An API key in the environment would make the CLI bill the API instead of the subscription.
    env = dict(os.environ)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        env.pop(name, None)
    return env


def _ask_via_cli(prompt: str, *, system: str | None, model: str, effort: Effort | None) -> LLMResponse:
    # The system prompt goes through a file, not an argument: on Windows the CLI may be
    # launched through a batch shim, which rejects arguments containing newlines or quotes.
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as f:
        f.write(system or DEFAULT_CLI_SYSTEM_PROMPT)
        system_prompt_file = f.name

    args = [
        _find_cli(),
        "-p",
        "--output-format", "json",
        "--model", model,
        "--system-prompt-file", system_prompt_file,
        # Plain question-and-answer only: no file, shell or web tools, no MCP servers,
        # no project/user settings, and nothing saved to the session history.
        "--tools", "",
        "--strict-mcp-config",
        "--setting-sources", "",
        "--no-session-persistence",
    ]
    if effort:
        args += ["--effort", effort]

    try:
        proc = subprocess.run(
            args,
            input=prompt,  # via stdin: no command-line length or quoting limits
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=CLI_TIMEOUT_SECONDS,
            cwd=tempfile.gettempdir(),  # keep it away from this project's files
            env=_cli_env(),
        )
    except subprocess.TimeoutExpired as e:
        raise LLMError(f"Claude CLI did not answer within {CLI_TIMEOUT_SECONDS} seconds.") from e
    except OSError as e:
        raise LLMNotConfiguredError(f"Could not start the Claude CLI: {e}") from e
    finally:
        os.unlink(system_prompt_file)

    try:
        data: dict[str, Any] = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        detail = (proc.stderr or proc.stdout).strip()[:500]
        raise LLMError(f"Claude CLI failed (exit {proc.returncode}): {detail}") from e

    if data.get("is_error") or proc.returncode != 0:
        message = str(data.get("result") or proc.stderr or "unknown error").strip()
        lowered = message.lower()
        if "login" in lowered or "logged in" in lowered or "authenticat" in lowered:
            raise LLMNotConfiguredError(f"Claude CLI is not logged in. Run `claude` once and log in. ({message})")
        if data.get("api_error_status") == 429 or "rate limit" in lowered or "usage limit" in lowered:
            raise LLMRateLimitedError(f"Claude usage limit reached: {message}")
        raise LLMError(f"Claude CLI error: {message}")

    if data.get("stop_reason") == "refusal":
        raise LLMRefusalError("Claude declined to answer this request.")

    usage = data.get("usage") or {}
    used_models = list((data.get("modelUsage") or {}).keys())
    return LLMResponse(
        text=data.get("result") or "",
        model=used_models[0] if used_models else model,
        stop_reason=data.get("stop_reason"),
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
    )


# --- Anthropic API provider (billed to a Console organization) ---------------------------


@lru_cache
def get_client() -> anthropic.Anthropic:
    """One shared client per process; it is thread-safe and reuses connections."""
    return anthropic.Anthropic()


def _ask_via_api(
    prompt: str, *, system: str | None, model: str, effort: Effort | None, max_tokens: int
) -> LLMResponse:
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        params["system"] = system
    if effort:
        params["output_config"] = {"effort": effort}
    if model in _FALLBACK_MODELS:
        params["betas"] = [_FALLBACK_BETA]
        params["fallbacks"] = "default"

    try:
        response = get_client().beta.messages.create(**params)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.CredentialsError) as e:
        raise LLMNotConfiguredError(f"Claude credentials are missing or invalid: {e}") from e
    except anthropic.RateLimitError as e:
        raise LLMRateLimitedError("Claude rate limit reached, try again later.") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"Claude API error ({e.status_code}): {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError(f"Could not reach the Claude API: {e}") from e
    except TypeError as e:
        # The SDK raises a plain TypeError when it finds no credentials at all.
        if "Could not resolve authentication method" in str(e):
            raise LLMNotConfiguredError(
                "No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY."
            ) from e
        raise

    if response.stop_reason == "refusal":
        raise LLMRefusalError("Claude declined to answer this request.")

    text = "".join(block.text for block in response.content if block.type == "text")
    return LLMResponse(
        text=text,
        model=response.model,
        stop_reason=response.stop_reason,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )
