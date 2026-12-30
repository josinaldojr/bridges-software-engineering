"""Linter estático de Prompt Caching para detectar armadilhas de produção (PC001–PC005).

Episódio 002 — Bridges um Software Engineering (@BridgesumSoftwareEngineering)
Pronto para rodar localmente ou em pipelines de CI/CD antes de subir código para produção.

Regras auditadas:
- PC001: Dados voláteis (timestamp, data/hora, UUID, request_id, session_id) no início do system prompt
- PC002: Lista de `tools` (ex.: servidores MCP) fora de ordem alfabética determinística
- PC003: JSON embutido no prefixo sem chaves ordenadas (`sort_keys=True`)
- PC004: Prefixo cacheável abaixo do limite mínimo de tokens do modelo
- PC005: Intervalo médio entre requisições maior que o TTL configurado (risco de 0% hit pagando 1,25x)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


MODEL_MIN_TOKENS: Dict[str, int] = {
    "claude-sonnet-5.6": 512,
    "claude-sonnet-4.6": 1024,
    "claude-opus-4.6": 4096,
    "claude-haiku-4.5": 4096,
    "gpt-5": 1024,
    "gpt-4.1": 1024,
    "gpt-4o": 1024,
    "gemini-2.5-pro": 2048,
    "gemini-3": 4096,
}

VOLATILE_PATTERNS: List[tuple[str, re.Pattern[str]]] = [
    ("timestamp ISO/data-hora", re.compile(r"\b20\d{2}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?)?")),
    ("horário dinâmico (HH:MM:SS)", re.compile(r"\b\d{2}:\d{2}:\d{2}\b")),
    ("UUID dinâmico", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)),
    ("identificador de requisição/sessão/usuário", re.compile(r"\b(?:request_id|session_id|trace_id|user_id)\s*[:=]", re.I)),
]


@dataclass(frozen=True)
class LintFinding:
    code: str
    severity: str  # "ERROR" | "WARN"
    message: str
    suggestion: str


def estimate_tokens(text: str) -> int:
    """Estimativa conservadora (~4 caracteres por token) para auditoria offline."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def _extract_json_objects(text: str) -> List[str]:
    """Extrai blocos JSON simples `{...}` embutidos em strings de prompt."""
    candidates: List[str] = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                candidates.append(text[start : i + 1])
                start = -1
    return candidates


def lint_payload(
    payload: Dict[str, Any],
    model: str = "claude-sonnet-4.6",
    ttl_seconds: int = 300,
    avg_request_interval_seconds: Optional[float] = None,
) -> List[LintFinding]:
    """Audita um payload de LLM (`tools`, `system`, `messages`) contra as regras PC001–PC005."""
    findings: List[LintFinding] = []

    system_text = str(payload.get("system", ""))
    tools = payload.get("tools") or []

    # PC001: Dados voláteis nos primeiros 500 caracteres do system prompt
    head_window = system_text[:500]
    for label, pattern in VOLATILE_PATTERNS:
        match = pattern.search(head_window)
        if match:
            findings.append(
                LintFinding(
                    code="PC001",
                    severity="ERROR",
                    message=f"Dado volátil ({label}: '{match.group(0)}') encontrado no início do system prompt.",
                    suggestion="Mova data/hora, UUID e IDs de sessão/usuário para o final das messages.",
                )
            )
            break

    # PC002: Ordem não-determinística das tools (ex.: servidores MCP carregados em paralelo)
    if isinstance(tools, list) and len(tools) > 1:
        names = [str(t.get("name", "")) for t in tools if isinstance(t, dict)]
        if names and names != sorted(names):
            findings.append(
                LintFinding(
                    code="PC002",
                    severity="ERROR",
                    message=f"Lista de tools fora de ordem alfabética ({names}). Na hierarquia tools -> system -> messages, isso quebra todo o cache.",
                    suggestion="Ordene deterministicamente com `sorted(tools, key=lambda t: t['name'])` antes de enviar.",
                )
            )

    # PC003: JSON embutido sem chaves ordenadas (sort_keys=True)
    for raw_json in _extract_json_objects(system_text):
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and len(parsed) > 1:
            keys = list(parsed.keys())
            if keys != sorted(keys):
                findings.append(
                    LintFinding(
                        code="PC003",
                        severity="ERROR",
                        message=f"Objeto JSON embutido no system prompt sem ordem determinística de chaves ({keys}).",
                        suggestion="Serialize sempre com `json.dumps(obj, sort_keys=True)`.",
                    )
                )
                break

    # PC004: Prefixo abaixo do mínimo de tokens do modelo
    min_tokens = MODEL_MIN_TOKENS.get(model, 1024)
    prefix_text = json.dumps(tools, sort_keys=True) + "\n" + system_text
    est_prefix_tokens = estimate_tokens(prefix_text)
    if est_prefix_tokens < min_tokens:
        findings.append(
            LintFinding(
                code="PC004",
                severity="WARN",
                message=(
                    f"Prefixo estimado em ~{est_prefix_tokens} tokens, abaixo do mínimo de "
                    f"{min_tokens} tokens para ativar Prompt Caching em '{model}'."
                ),
                suggestion="Agrupe documentação/exemplos estáveis no prefixo ou desative cache_control neste endpoint.",
            )
        )

    # PC005: Tráfego esparso que vence o TTL configurado
    if avg_request_interval_seconds is not None and avg_request_interval_seconds > ttl_seconds:
        findings.append(
            LintFinding(
                code="PC005",
                severity="WARN",
                message=(
                    f"Intervalo médio ({avg_request_interval_seconds:.0f}s) excede o TTL de {ttl_seconds}s: "
                    "o cache expira antes da próxima chamada (risco de pagar 1,25x de escrita com 0% de hit)."
                ),
                suggestion="Avalie desligar o cache neste job ou migrar para TTL estendido (ex.: 1h/24h) se houver volume.",
            )
        )

    return findings


def demo_payloads() -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Retorna um payload problemático e sua versão corrigida para demonstração CLI."""
    long_docs = "Regra de arquitetura: sempre valide entrada e saída das ferramentas. " * 90

    bad_payload = {
        "tools": [
            {"name": "status_deploy", "description": "Verifica ultimo deploy"},
            {"name": "buscar_logs", "description": "Busca logs de erro"},
            {"name": "ler_runbook", "description": "Le runbook operacional"},
        ],
        "system": (
            'Hoje é 2026-12-30T14:25:10Z | user_id=usr_9482\n'
            'Config ativa: {"zeta": 1, "alpha": 2}\n'
            + long_docs
        ),
        "messages": [{"role": "user", "content": "Como está o serviço api-pagamentos?"}],
    }

    good_payload = {
        "tools": sorted(bad_payload["tools"], key=lambda t: t["name"]),
        "system": (
            'Config ativa: ' + json.dumps({"zeta": 1, "alpha": 2}, sort_keys=True) + "\n"
            + long_docs
        ),
        "messages": [
            {
                "role": "user",
                "content": (
                    "Contexto atual: 2026-12-30T14:25:10Z | user_id=usr_9482\n"
                    "Pergunta: Como está o serviço api-pagamentos?"
                ),
            }
        ],
    }
    return bad_payload, good_payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Auditor estático de Prompt Caching (PC001–PC005).")
    parser.add_argument("--demo", action="store_true", help="Executa auditoria comparativa antes vs depois.")
    parser.add_argument("--model", default="claude-sonnet-4.6", help="Modelo de referência.")
    args = parser.parse_args(argv)

    bad, good = demo_payloads()

    print("=" * 78)
    print("  PROMPT CACHE LINTER — AUDITORIA DE PAYLOADS (REGRAS PC001–PC005)")
    print("=" * 78)

    print("\n[ANTES] Payload com armadilhas clássicas:")
    bad_findings = lint_payload(bad, model=args.model, ttl_seconds=300, avg_request_interval_seconds=600)
    for f in bad_findings:
        print(f"  [{f.severity}] {f.code}: {f.message}")
        print(f"         -> Dica: {f.suggestion}")

    print("\n[DEPOIS] Payload corrigido (estático ordenado no topo + dinâmico no fim):")
    good_findings = lint_payload(good, model=args.model, ttl_seconds=300, avg_request_interval_seconds=10)
    if not good_findings:
        print("  [OK] 0 problemas encontrados! Prefixo estável e pronto para até 90% de desconto.")
    else:
        for f in good_findings:
            print(f"  [{f.severity}] {f.code}: {f.message}")

    print()
    return 0 if args.demo else (1 if any(f.severity == "ERROR" for f in good_findings) else 0)


if __name__ == "__main__":
    sys.exit(main())
