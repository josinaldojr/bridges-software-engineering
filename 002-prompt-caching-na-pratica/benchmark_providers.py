"""Benchmark opcional AO VIVO de Prompt Caching (Anthropic Claude e OpenAI).

Episódio 002 — Bridges um Software Engineering (@BridgesumSoftwareEngineering)

Uso opcional:
    pip install anthropic openai
    export ANTHROPIC_API_KEY="sk-ant-..."   # ou $env:ANTHROPIC_API_KEY="..." no PowerShell
    export OPENAI_API_KEY="sk-..."          # ou $env:OPENAI_API_KEY="..." no PowerShell
    python benchmark_providers.py

Sem variáveis de ambiente configuradas, o script orienta de forma limpa sem falhar.
"""

from __future__ import annotations

import os
import time


STATIC_CONTEXT = (
    "Você é um engenheiro de confiabilidade (SRE) especialista em sistemas distribuídos.\n"
    "Diretriz técnica de referência:\n"
    + (
        "- Sempre verifique latência p95, taxa de erro 5xx, saturação de conexões no banco "
        "e backlog de filas antes de sugerir rollback de deploy em produção.\n"
        * 90
    )
)


def run_anthropic_live() -> None:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("[Anthropic] ANTHROPIC_API_KEY não definida — pulando teste ao vivo.")
        return

    try:
        import anthropic
    except ImportError:
        print("[Anthropic] SDK não instalado. Rode: pip install anthropic")
        return

    client = anthropic.Anthropic(api_key=api_key)
    print("\n[Anthropic] Testando 2 chamadas consecutivas com cache_control='ephemeral'...")

    for step in (1, 2):
        t0 = time.perf_counter()
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=80,
            system=[
                {
                    "type": "text",
                    "text": STATIC_CONTEXT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": f"Chamada {step}: resuma em 1 frase a primeira checagem SRE."}],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        usage = resp.usage
        print(
            f"  Chamada {step}: tempo={elapsed_ms:.0f}ms | "
            f"cache_write={getattr(usage, 'cache_creation_input_tokens', 0)} | "
            f"cache_read={getattr(usage, 'cache_read_input_tokens', 0)} | "
            f"input={getattr(usage, 'input_tokens', 0)}"
        )


def run_openai_live() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[OpenAI] OPENAI_API_KEY não definida — pulando teste ao vivo.")
        return

    try:
        from openai import OpenAI
    except ImportError:
        print("[OpenAI] SDK não instalado. Rode: pip install openai")
        return

    client = OpenAI(api_key=api_key)
    print("\n[OpenAI] Testando 2 chamadas consecutivas com Prompt Caching automático...")

    for step in (1, 2):
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model="gpt-5",
            max_completion_tokens=80,
            prompt_cache_key="bridges-ep002-demo",
            messages=[
                {"role": "system", "content": STATIC_CONTEXT},
                {"role": "user", "content": f"Chamada {step}: resuma em 1 frase a primeira checagem SRE."},
            ],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        details = getattr(resp.usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) if details else 0
        print(
            f"  Chamada {step}: tempo={elapsed_ms:.0f}ms | "
            f"prompt_tokens={resp.usage.prompt_tokens} | cached_tokens={cached}"
        )


def main() -> None:
    print("=" * 74)
    print("  BENCHMARK AO VIVO (OPCIONAL) — PROMPT CACHING ANTHROPIC & OPENAI")
    print("=" * 74)
    if not os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        print("\nNenhuma API key encontrada no ambiente.")
        print("Para testar 100% offline e de graça, rode: python kv_prefix_simulator.py")
        print("Para testar ao vivo, configure ANTHROPIC_API_KEY e/ou OPENAI_API_KEY.\n")
        return
    run_anthropic_live()
    run_openai_live()


if __name__ == "__main__":
    main()
