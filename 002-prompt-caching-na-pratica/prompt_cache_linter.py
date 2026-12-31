"""Linter estático de Prompt Caching para detectar armadilhas de produção (PC001–PC006).

Episódio 002 — Bridges um Software Engineering (@BridgesumSoftwareEngineering)
Roda offline, localmente ou em CI/CD, antes de subir código para produção.

São HEURÍSTICAS ESTÁTICAS: o linter lê o payload, não chama nenhuma API e não prova
que houve (ou não) cache hit. A confirmação é sempre o campo de `usage` do provedor.

Formatos aceitos: Anthropic (`tools`, `system`, `messages`) e OpenAI (`messages` com
role="system"/"developer", `instructions`, `input`, tools `{"type": "function", ...}`).

Regras:
- PC001: dado volátil (data ISO ou DD/MM/AAAA, hora, epoch, UUID, *_id) no system ou nas tools
- PC002: lista de `tools` fora de ordem alfabética
- PC003: JSON embutido no system sem chaves ordenadas (`sort_keys=True`)
- PC004: prefixo estimado abaixo do mínimo de tokens do modelo
- PC005: intervalo entre requisições maior que o TTL (use --interval)
- PC006: prefixo diferente entre dois payloads consecutivos (use --compare)

Exit code: 0 = nenhum ERROR | 1 = pelo menos um ERROR | 2 = uso ou JSON inválido.
`--demo` é apenas ilustrativo e sempre termina com 0.

Mínimos e multiplicadores conferidos na documentação oficial em 31/12/2026.
"""

from __future__ import annotations

import argparse
import codecs
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_MIN_TOKENS = 1024


def _minimums(tokens: int, *models: str) -> Dict[str, int]:
    return {model: tokens for model in models}


MODEL_MIN_TOKENS: Dict[str, int] = {
    # Anthropic (IDs oficiais, com hífen)
    **_minimums(
        512,
        "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5",
        "claude-mythos-5-2", "claude-mythos-5-1", "claude-mythos-5",
        "claude-opus-5-6", "claude-opus-5-5", "claude-opus-5",
        "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-haiku-5-5",
    ),
    **_minimums(1024, "claude-opus-4-8", "claude-opus-4-1", "claude-sonnet-5", "claude-sonnet-4-6"),
    **_minimums(2048, "claude-mythos-preview", "claude-opus-4-7"),
    **_minimums(4096, "claude-opus-4-6", "claude-opus-4-5", "claude-haiku-4-5"),
    # OpenAI: 1.024 na família GPT-5.6+; em modelos anteriores o mínimo pode variar
    **_minimums(
        1024,
        "gpt-4o", "gpt-4.1", "gpt-5", "gpt-5.1", "gpt-5.5",
        "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gpt-6-luna",
        "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6.2-astra", "gpt-6.2-sol",
    ),
    # Google Gemini (2.5 não consta mais da tabela atual de mínimos)
    **_minimums(2048, "gemini-2.5-pro"),
    **_minimums(
        4096,
        "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.8-flash",
        "gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen", "gemini-helium",
    ),
}

_ISO_DATE = re.compile(
    r"\b20\d{2}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
)

VOLATILE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("data ISO", _ISO_DATE),
    ("data DD/MM/AAAA", re.compile(r"\b(?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|1[0-2])/20\d{2}\b")),
    ("horário HH:MM:SS", re.compile(r"\b\d{2}:\d{2}:\d{2}\b")),
    ("timestamp epoch", re.compile(r"\b1[5-9]\d{8}(?:\d{3})?\b")),
    ("UUID", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)),
    (
        "ID de requisição/sessão/usuário",
        re.compile(r"\b(?:request_id|session_id|trace_id|user_id)[\"']?\s*[:=]\s*[\"']?[\w-]*\d[\w-]*", re.I),
    ),
]


class PayloadError(ValueError):
    """Entrada que não é um payload de LLM reconhecível."""


@dataclass(frozen=True)
class LintFinding:
    code: str
    severity: str  # "ERROR" | "WARN"
    message: str
    suggestion: str


def estimate_tokens(text: str) -> int:
    """Estimativa grosseira (~4 caracteres por token) para auditoria offline."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def normalize_model(model: str) -> str:
    """Aceita `claude-opus-4.6` e IDs com data (`-20251001`) como o ID oficial."""
    name = model.strip().lower()
    if name.startswith("claude-"):
        name = re.sub(r"-20\d{6}$", "", name)
        name = re.sub(r"(\d)\.(\d)", r"\1-\2", name)
    return name


def _text_of(content: Any) -> str:
    """Extrai texto de uma string ou de uma lista de blocos `{"type": ..., "text": ...}`."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, list):
        return "\n".join(filter(None, (_text_of(block) for block in content)))
    return str(content)


def validate_payload(payload: Any) -> None:
    if not isinstance(payload, dict) or not any(
        key in payload for key in ("tools", "system", "messages", "instructions", "input")
    ):
        raise PayloadError(
            "payload não reconhecido: esperado objeto com tools, system, messages, instructions ou input"
        )
    if payload.get("tools") is not None and not isinstance(payload["tools"], list):
        raise PayloadError("'tools' precisa ser uma lista")


def system_text_of(payload: Dict[str, Any]) -> str:
    """Junta o system (Anthropic), `instructions` e mensagens system/developer (OpenAI)."""
    parts = [_text_of(payload.get("system")), _text_of(payload.get("instructions"))]
    for key in ("messages", "input"):
        items = payload.get(key)
        if isinstance(items, list):
            parts.extend(
                _text_of(item.get("content"))
                for item in items
                if isinstance(item, dict) and item.get("role") in ("system", "developer")
            )
    return "\n".join(filter(None, parts))


def tool_name(tool: Any) -> str:
    """Nome da tool nos formatos Anthropic, OpenAI e tools hospedadas (`type`)."""
    if not isinstance(tool, dict):
        return ""
    function = tool.get("function")
    if isinstance(function, dict) and function.get("name"):
        return str(function["name"])
    return str(tool.get("name") or tool.get("type") or "")


def _find_volatile(text: str) -> List[str]:
    hits: List[str] = []
    for label, pattern in VOLATILE_PATTERNS:
        # O horário de uma data ISO já foi contado pela regra de data
        haystack = _ISO_DATE.sub(" ", text) if label == "horário HH:MM:SS" else text
        match = pattern.search(haystack)
        if match:
            hits.append(match.group(0)[:40])
    return hits


def _unsorted_json_keys(text: str) -> Optional[List[str]]:
    """Procura objetos JSON embutidos no texto e devolve as chaves do 1º fora de ordem."""
    decoder = json.JSONDecoder()

    def walk(node: Any) -> Optional[List[str]]:
        if isinstance(node, dict):
            keys = list(node.keys())
            if keys != sorted(keys):
                return keys
            children: List[Any] = list(node.values())
        elif isinstance(node, list):
            children = node
        else:
            return None
        for child in children:
            found = walk(child)
            if found:
                return found
        return None

    start = text.find("{")
    while start != -1:
        try:
            parsed, end = decoder.raw_decode(text, start)
        except (json.JSONDecodeError, RecursionError):
            start = text.find("{", start + 1)
            continue
        found = walk(parsed)
        if found:
            return found
        start = text.find("{", end)
    return None


def _short_list(items: List[str], limit: int = 4) -> str:
    return ", ".join(items[:limit]) + (", ..." if len(items) > limit else "")


def _gpt_version(model: str) -> Optional[Tuple[int, int]]:
    match = re.match(r"gpt-(\d+)(?:\.(\d+))?", model)
    return (int(match.group(1)), int(match.group(2) or 0)) if match else None


def _ttl_in_payload(node: Any) -> Optional[int]:
    """Lê `cache_control.ttl` ("5m"/"1h") ou `prompt_cache_retention` ("24h")."""
    units = {"m": 60, "h": 3600}
    found: List[int] = []

    def walk(item: Any) -> None:
        if isinstance(item, dict):
            control = item.get("cache_control")
            raw = control.get("ttl") if isinstance(control, dict) else None
            for value in (raw, item.get("prompt_cache_retention")):
                match = re.fullmatch(r"(\d+)([mh])", value) if isinstance(value, str) else None
                if match:
                    found.append(int(match.group(1)) * units[match.group(2)])
            for child in item.values():
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)

    walk(node)
    return max(found) if found else None


def _expired_cache_cost(model: str, ttl_seconds: int) -> str:
    if model.startswith("claude-"):
        multiplier = "2,0×" if ttl_seconds >= 3600 else "1,25×"
        return f"paga escrita {multiplier} sem cache hit"
    version = _gpt_version(model)
    if version and version >= (5, 6):
        multiplier = "2,5×" if ttl_seconds >= 43200 else "1,25×"
        return f"paga escrita {multiplier} sem cache hit"
    if version:
        return "sem taxa de escrita, mas sem desconto"
    return "o cache expira antes da próxima chamada"


def lint_payload(
    payload: Dict[str, Any],
    model: Optional[str] = None,
    ttl_seconds: Optional[int] = None,
    avg_request_interval_seconds: Optional[float] = None,
) -> List[LintFinding]:
    """Audita um payload de LLM contra as regras PC001–PC005."""
    validate_payload(payload)
    findings: List[LintFinding] = []

    model = normalize_model(str(model or payload.get("model") or DEFAULT_MODEL))
    system_text = system_text_of(payload)
    tools = payload.get("tools") or []
    # Sem sort_keys: o que importa é a ordem em que os bytes são enviados
    tools_text = json.dumps(tools, ensure_ascii=False) if tools else ""

    # PC001: dados voláteis em qualquer ponto do system ou das tools
    for location, text in (("system", system_text), ("tools", tools_text)):
        hits = _find_volatile(text)
        if hits:
            shown = ", ".join(f"'{hit}'" for hit in hits[:2])
            findings.append(
                LintFinding(
                    "PC001",
                    "ERROR",
                    f"volátil em {location}: {shown}",
                    "mova para o fim das messages, depois do prefixo estável",
                )
            )

    # PC002: ordem não determinística das tools
    names = [name for name in (tool_name(tool) for tool in tools) if name]
    if names != sorted(names):
        findings.append(
            LintFinding(
                "PC002",
                "ERROR",
                f"tools fora de ordem: {_short_list(names)}",
                "envie sempre ordenado: sorted(tools, key=nome)",
            )
        )

    # PC003: JSON embutido sem chaves ordenadas
    keys = _unsorted_json_keys(system_text)
    if keys:
        findings.append(
            LintFinding(
                "PC003",
                "ERROR",
                f"JSON no system com chaves fora de ordem: {_short_list(keys)}",
                "serialize com json.dumps(obj, sort_keys=True)",
            )
        )

    # PC000 / PC004: mínimo de tokens do modelo
    min_tokens = MODEL_MIN_TOKENS.get(model)
    if min_tokens is None:
        min_tokens = DEFAULT_MIN_TOKENS
        findings.append(
            LintFinding(
                "PC000",
                "WARN",
                f"modelo '{model}' fora da tabela: assumindo mínimo de {DEFAULT_MIN_TOKENS} tokens",
                "confira o mínimo na documentação do provedor",
            )
        )
    prefix_tokens = estimate_tokens(tools_text + system_text)
    if prefix_tokens < min_tokens:
        findings.append(
            LintFinding(
                "PC004",
                "WARN",
                f"prefixo ~{prefix_tokens} tokens < mínimo {min_tokens} ({model}): não cacheia",
                "junte conteúdo estável no prefixo ou desligue o cache aqui",
            )
        )

    # PC005: tráfego esparso vence o TTL
    if ttl_seconds is None:
        version = _gpt_version(model)
        ttl_seconds = _ttl_in_payload(payload) or (1800 if version and version >= (5, 6) else 300)
    if avg_request_interval_seconds is not None and avg_request_interval_seconds > ttl_seconds:
        findings.append(
            LintFinding(
                "PC005",
                "WARN",
                f"intervalo {avg_request_interval_seconds:.0f}s > TTL {ttl_seconds}s: "
                + _expired_cache_cost(model, ttl_seconds),
                "use um TTL maior (se houver volume) ou desligue o cache",
            )
        )

    return findings


def compare_payloads(first: Dict[str, Any], second: Dict[str, Any]) -> List[LintFinding]:
    """PC006: o prefixo (modelo, tools na ordem enviada e system) mudou entre duas chamadas?"""
    validate_payload(first)
    validate_payload(second)
    findings: List[LintFinding] = []
    parts = (
        ("model", lambda p: str(p.get("model", ""))),
        ("tools", lambda p: json.dumps(p.get("tools") or [], ensure_ascii=False)),
        ("system", system_text_of),
    )
    for location, extract in parts:
        before, after = extract(first), extract(second)
        if before == after:
            continue
        index = next(
            (i for i, (a, b) in enumerate(zip(before, after)) if a != b),
            min(len(before), len(after)),
        )
        start = max(0, index - 8)
        findings.append(
            LintFinding(
                "PC006",
                "ERROR",
                f"prefixo mudou em {location} (caractere {index}): "
                f"{before[start:index + 16]!r} -> {after[start:index + 16]!r}",
                "o prefixo precisa ser idêntico byte a byte entre chamadas",
            )
        )
    return findings


def demo_payloads() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Retorna um payload problemático e sua versão corrigida."""
    long_docs = "Regra de arquitetura: sempre valide entrada e saída das ferramentas. " * 90

    bad_payload = {
        "model": DEFAULT_MODEL,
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
        "model": DEFAULT_MODEL,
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


def _decode(raw: bytes) -> str:
    # O PowerShell 5.1 grava arquivos redirecionados em UTF-16
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def _parse(raw: bytes, origin: str) -> List[Dict[str, Any]]:
    """Lê um payload ou uma lista de payloads consecutivos."""
    try:
        data = json.loads(_decode(raw))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PayloadError(f"JSON inválido em {origin}: {exc}") from exc
    payloads = data if isinstance(data, list) else [data]
    if not payloads:
        raise PayloadError(f"nenhum payload em {origin}")
    for payload in payloads:
        validate_payload(payload)
    return payloads


def _read_file(path: str) -> List[Dict[str, Any]]:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise PayloadError(f"não foi possível ler {path}: {exc.strerror}") from exc
    return _parse(raw, Path(path).name)


def _read_stdin() -> bytes:
    buffer = getattr(sys.stdin, "buffer", None)
    return buffer.read() if buffer is not None else sys.stdin.read().encode("utf-8")


def _print_findings(findings: List[LintFinding], indent: str = "") -> None:
    if not findings:
        print(f"{indent}[OK] nenhum problema detectado pelas heurísticas")
        return
    for finding in findings:
        print(f"{indent}{f'[{finding.severity}]':<7} {finding.code}: {finding.message}")
        print(f"{indent}        -> {finding.suggestion}")


def _count(findings: List[LintFinding]) -> str:
    errors = sum(f.severity == "ERROR" for f in findings)
    return f"{errors} ERROR, {len(findings) - errors} WARN"


def _run_demo(args: argparse.Namespace) -> int:
    bad, good = demo_payloads()
    interval = 600.0 if args.interval is None else args.interval

    print("PROMPT CACHE LINTER — demonstração (heurísticas estáticas)")
    print(f"\n[ANTES] payload com armadilhas (1 chamada a cada {interval:.0f}s):")
    bad_findings = lint_payload(bad, args.model, args.ttl, interval)
    _print_findings(bad_findings, indent="  ")
    print(f"  Resultado: {_count(bad_findings)}")

    print("\n[DEPOIS] payload corrigido (estável no topo, dinâmico no fim):")
    good_findings = lint_payload(good, args.model, args.ttl, 10)
    _print_findings(good_findings, indent="  ")
    print(f"  Resultado: {_count(good_findings)}")

    print("\n(--demo sempre sai com 0; em arquivo ou stdin, qualquer ERROR sai com 1)")
    return 0


def _audit(named: List[Tuple[str, Dict[str, Any]]], args: argparse.Namespace) -> int:
    everything: List[LintFinding] = []
    print("PROMPT CACHE LINTER — heurísticas estáticas")
    for name, payload in named:
        model = normalize_model(str(args.model or payload.get("model") or DEFAULT_MODEL))
        print(f"Alvo: {name} | modelo: {model}")
        findings = lint_payload(payload, model, args.ttl, args.interval)
        _print_findings(findings)
        everything.extend(findings)

    for (name_a, first), (name_b, second) in zip(named, named[1:]):
        print(f"Comparando prefixo: {name_a} -> {name_b}")
        findings = compare_payloads(first, second)
        _print_findings(findings)
        everything.extend(findings)

    exit_code = 1 if any(f.severity == "ERROR" for f in everything) else 0
    print(f"Resultado: {_count(everything)} -> exit code {exit_code}")
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt_cache_linter.py",
        description="Auditor estático de Prompt Caching (PC001–PC006).",
        epilog="Exit code: 0 sem ERROR | 1 com ERROR | 2 uso ou JSON inválido. --demo sempre sai com 0.",
    )
    parser.add_argument("path", nargs="?", help="Arquivo JSON com um payload (ou lista de payloads). Use - para stdin.")
    parser.add_argument("--file", help="Mesmo que o argumento posicional.")
    parser.add_argument("--stdin", action="store_true", help="Lê o payload da entrada padrão (pipe).")
    parser.add_argument("--compare", nargs=2, metavar=("PAYLOAD1", "PAYLOAD2"),
                        help="Audita duas chamadas consecutivas e compara o prefixo (PC006).")
    parser.add_argument("--demo", action="store_true", help="Demonstração antes/depois.")
    parser.add_argument("--dump-demo", choices=("ruim", "bom"), help="Imprime o payload de demonstração em JSON.")
    parser.add_argument("--model", help=f"Modelo (padrão: campo 'model' do payload ou {DEFAULT_MODEL}).")
    parser.add_argument("--ttl", type=int, help="TTL do cache em segundos (padrão: inferido).")
    parser.add_argument("--interval", type=float, help="Intervalo médio entre requisições, em segundos (PC005).")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure:
        reconfigure(errors="backslashreplace")

    parser = build_parser()
    args = parser.parse_args(argv)

    path = args.file or args.path
    use_stdin = args.stdin or path == "-"
    if path == "-":
        path = None
    sources = [bool(path), use_stdin, bool(args.compare), args.demo, bool(args.dump_demo)]
    if sum(sources) > 1 or (args.file and args.path):
        parser.error("escolha só uma entrada: arquivo, --stdin, --compare, --demo ou --dump-demo")

    if args.dump_demo:
        bad, good = demo_payloads()
        print(json.dumps(bad if args.dump_demo == "ruim" else good, indent=2))
        return 0
    if args.demo:
        return _run_demo(args)

    try:
        if args.compare:
            named: List[Tuple[str, Dict[str, Any]]] = []
            for item in args.compare:
                payloads = _read_file(item)
                if len(payloads) != 1:
                    raise PayloadError("--compare espera um payload por arquivo")
                named.append((Path(item).name, payloads[0]))
        else:
            if path:
                payloads, label = _read_file(path), Path(path).name
            else:
                piped = use_stdin or not (sys.stdin is None or sys.stdin.isatty())
                raw = _read_stdin() if piped else b""
                if not raw.strip():
                    if use_stdin:
                        raise PayloadError("stdin vazio")
                    parser.print_help()
                    return 2
                payloads, label = _parse(raw, "stdin"), "stdin"
            named = [
                (label if len(payloads) == 1 else f"{label}[{i}]", payload)
                for i, payload in enumerate(payloads)
            ]
        return _audit(named, args)
    except PayloadError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
