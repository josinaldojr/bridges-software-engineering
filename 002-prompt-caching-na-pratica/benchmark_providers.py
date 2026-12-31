"""Benchmark opcional AO VIVO de Prompt Caching (Anthropic, OpenAI e Google Gemini).

Episódio 002 — Bridges um Software Engineering (@BridgesumSoftwareEngineering)

Uso opcional (chamadas reais são cobradas na sua conta):
    pip install anthropic openai google-genai
    export ANTHROPIC_API_KEY="..."   # PowerShell: $env:ANTHROPIC_API_KEY="..."
    export OPENAI_API_KEY="..."
    export GEMINI_API_KEY="..."
    python benchmark_providers.py

Modelos configuráveis por variável de ambiente:
    ANTHROPIC_MODEL (padrão: claude-sonnet-4-6)
    OPENAI_MODEL    (padrão: gpt-6.2-sol)
    GEMINI_MODEL    (padrão: gemini-3.8-flash)

As respostas são lidas por streaming: TTFT é o tempo até o 1º trecho de TEXTO chegar
(em modelos com raciocínio, inclui o tempo pensando). Provedores sem chave são pulados.
"""

from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Tuple


STATIC_CONTEXT = (
    "Você é um engenheiro de confiabilidade (SRE) especialista em sistemas distribuídos.\n"
    "Diretriz técnica de referência:\n"
    + (
        "- Sempre verifique latência p95, taxa de erro 5xx, saturação de conexões no banco "
        "e backlog de filas antes de sugerir rollback de deploy em produção.\n"
        * 180  # acima dos 4.096 tokens mínimos do Gemini 3+
    )
)

MAX_OUTPUT_TOKENS = 2048  # folga para modelos que gastam tokens raciocinando
CALLS = 2


def question(step: int) -> str:
    return f"Chamada {step}: resuma em 1 frase a primeira checagem SRE."


@dataclass
class CallResult:
    ttft_ms: Optional[float]
    total_ms: float
    usage: str


def _timed(stream: Iterator[str], start: float) -> Optional[float]:
    """Consome o stream e devolve o instante (ms) do 1º trecho de texto."""
    ttft_ms: Optional[float] = None
    for text in stream:
        if text and ttft_ms is None:
            ttft_ms = (time.perf_counter() - start) * 1000
    return ttft_ms


def anthropic_calls(api_key: str, model: str) -> Iterator[CallResult]:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    for step in range(1, CALLS + 1):
        start = time.perf_counter()
        with client.messages.stream(
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=[{"type": "text", "text": STATIC_CONTEXT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": question(step)}],
        ) as stream:
            ttft_ms = _timed(stream.text_stream, start)
            usage = stream.get_final_message().usage
        yield CallResult(
            ttft_ms,
            (time.perf_counter() - start) * 1000,
            f"cache_write={usage.cache_creation_input_tokens or 0} | "
            f"cache_read={usage.cache_read_input_tokens or 0} | input_sem_cache={usage.input_tokens}",
        )


def openai_calls(api_key: str, model: str) -> Iterator[CallResult]:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    for step in range(1, CALLS + 1):
        usage_seen = []

        def texts(chunks) -> Iterator[str]:
            for chunk in chunks:
                if chunk.usage:
                    usage_seen.append(chunk.usage)
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        start = time.perf_counter()
        chunks = client.chat.completions.create(
            model=model,
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            prompt_cache_key="bridges-ep002-demo",
            stream=True,
            stream_options={"include_usage": True},
            messages=[
                {"role": "system", "content": STATIC_CONTEXT},
                {"role": "user", "content": question(step)},
            ],
        )
        ttft_ms = _timed(texts(chunks), start)
        total_ms = (time.perf_counter() - start) * 1000
        if usage_seen:
            usage = usage_seen[-1]
            details = usage.prompt_tokens_details
            report = (
                f"prompt_tokens={usage.prompt_tokens} | "
                f"cached_tokens={getattr(details, 'cached_tokens', 0) or 0} | "
                f"cache_write_tokens={getattr(details, 'cache_write_tokens', 0) or 0}"
            )
        else:
            report = "usage não retornado"
        yield CallResult(ttft_ms, total_ms, report)


def gemini_calls(api_key: str, model: str) -> Iterator[CallResult]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(system_instruction=STATIC_CONTEXT, max_output_tokens=MAX_OUTPUT_TOKENS)
    for step in range(1, CALLS + 1):
        usage_seen = []

        def texts(chunks) -> Iterator[str]:
            for chunk in chunks:
                if chunk.usage_metadata:
                    usage_seen.append(chunk.usage_metadata)
                if chunk.text:
                    yield chunk.text

        start = time.perf_counter()
        chunks = client.models.generate_content_stream(model=model, contents=question(step), config=config)
        ttft_ms = _timed(texts(chunks), start)
        total_ms = (time.perf_counter() - start) * 1000
        if usage_seen:
            usage = usage_seen[-1]
            report = (
                f"prompt_token_count={usage.prompt_token_count} | "
                f"cached_content_token_count={usage.cached_content_token_count or 0}"
            )
        else:
            report = "usage não retornado"
        yield CallResult(ttft_ms, total_ms, report)


@dataclass(frozen=True)
class Provider:
    name: str
    key_envs: Tuple[str, ...]
    model_env: str
    default_model: str
    package: str
    calls: Callable[[str, str], Iterator[CallResult]]

    def api_key(self) -> Optional[str]:
        return next((os.environ[env] for env in self.key_envs if os.getenv(env)), None)

    def model(self) -> str:
        return os.getenv(self.model_env) or self.default_model


PROVIDERS = (
    Provider("Anthropic", ("ANTHROPIC_API_KEY",), "ANTHROPIC_MODEL", "claude-sonnet-4-6", "anthropic", anthropic_calls),
    Provider("OpenAI", ("OPENAI_API_KEY",), "OPENAI_MODEL", "gpt-6.2-sol", "openai", openai_calls),
    Provider("Gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "GEMINI_MODEL", "gemini-3.8-flash", "google-genai", gemini_calls),
)


def describe_error(exc: Exception, model_env: str, api_key: str = "") -> str:
    """Traduz a exceção do SDK sem nunca imprimir a chave."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    kind = type(exc).__name__
    detail = str(exc)
    if api_key:
        detail = detail.replace(api_key, "***")
    detail = re.sub(r"(?:sk-|AIza)[\w*-]+", "***", detail)[:160]

    if status in (401, 403) or "api key not valid" in detail.lower():
        return f"chave inválida ou sem permissão ({kind}, HTTP {status})"
    if status == 404:
        return f"modelo indisponível: confira {model_env} ({kind}, HTTP 404)"
    if status == 429:
        return f"rate limit ou cota esgotada ({kind}, HTTP 429)"
    if any(word in kind for word in ("Connect", "Timeout", "Network")):
        return f"erro de rede ({kind})"
    if isinstance(status, int) and status >= 500:
        return f"erro no servidor do provedor ({kind}, HTTP {status})"
    return f"falha na chamada ({kind}): {detail}"


def run_provider(provider: Provider) -> bool:
    """Roda um provedor. Devolve False só quando havia chave e a chamada falhou."""
    api_key = provider.api_key()
    if not api_key:
        print(f"[{provider.name}] {provider.key_envs[0]} não definida — pulando teste ao vivo.")
        return True

    model = provider.model()
    print(f"\n[{provider.name}] modelo={model} — {CALLS} chamadas com o mesmo prefixo (streaming)")
    try:
        for step, result in enumerate(provider.calls(api_key, model), start=1):
            ttft = "sem texto" if result.ttft_ms is None else f"{result.ttft_ms:.0f}ms"
            print(f"  Chamada {step}: TTFT={ttft} | total={result.total_ms:.0f}ms | {result.usage}")
    except ImportError:
        print(f"  SDK não instalado. Rode: pip install {provider.package}")
        return False
    except Exception as exc:  # um provedor com problema não derruba os outros
        print(f"  ERRO: {describe_error(exc, provider.model_env, api_key)}")
        return False
    return True


def main() -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure:
        reconfigure(errors="backslashreplace")

    print("=" * 74)
    print("  BENCHMARK AO VIVO (OPCIONAL) — PROMPT CACHING ANTHROPIC, OPENAI & GEMINI")
    print("=" * 74)
    if not any(provider.api_key() for provider in PROVIDERS):
        print("\nNenhuma API key encontrada no ambiente.")
        print("Para testar 100% offline e de graça, rode: python kv_prefix_simulator.py")
        print("Para testar ao vivo, configure ANTHROPIC_API_KEY, OPENAI_API_KEY e/ou GEMINI_API_KEY.")
        return 0

    results = [run_provider(provider) for provider in PROVIDERS]
    print("\ncache_read=0 na 2ª chamada é possível: o cache é best-effort e tem mínimo de tokens.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
