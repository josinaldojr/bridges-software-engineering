"""Simulador offline de Prompt Caching & KV Cache por Hash Encadeado (Chained Block Hashing).

Episódio 002 — Bridges um Software Engineering (@BridgesumSoftwareEngineering)
"O erro de 1 linha que faz sua API de IA custar 10x mais (Prompt Caching explicado)"

Roda 100% offline usando apenas a biblioteca padrão do Python (sem API key e sem custo).
Implementa prefix matching exato por blocos encadeados (inspirado no vLLM):
    Hash(bloco_k) = sha256(Hash(bloco_{k-1}) || tokens_do_bloco_k)

É um MODELO DIDÁTICO: o custo é aritmética sobre os preços por token e o TTFT é uma
estimativa ilustrativa do simulador, não uma medição de API real.

Preços e regras conferidos na documentação oficial em 31/12/2026.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class ModelPricing:
    """Preço de entrada por 1 milhão de tokens (MTok) e regras de cache do modelo."""

    name: str
    base_per_mtok: float
    cache_write_multiplier: float  # Ex.: 1.25x na Anthropic (TTL 5m), 1.0x no GPT-5
    cache_read_multiplier: float   # Ex.: 0.10x (90% off) no Claude Sonnet 4.6 e GPT-5
    min_cache_tokens: int = 1024
    block_size: int = 128
    ttl_seconds: int = 300         # 5 minutos padrão
    cached_round_to: int = 1       # OpenAI até o GPT-5.5: cached_tokens em múltiplos de 128
    # Constantes ILUSTRATIVAS de latência (não são medições de nenhum provedor)
    prefill_ms_per_10k: float = 1800.0
    cached_prefill_ms_per_10k: float = 270.0


CLAUDE_SONNET_4_6 = ModelPricing(
    name="Claude Sonnet 4.6 (Anthropic)",
    base_per_mtok=3.00,
    cache_write_multiplier=1.25,   # $3,75/MTok na escrita (TTL 5 min)
    cache_read_multiplier=0.10,    # $0,30/MTok na leitura (90% desconto)
    min_cache_tokens=1024,
    block_size=128,
    ttl_seconds=300,
)

# Exemplo histórico: o GPT-5 foi desligado em 11/12/2026 (substituto: gpt-6.2-sol)
GPT_5 = ModelPricing(
    name="GPT-5 (OpenAI)",
    base_per_mtok=1.25,
    cache_write_multiplier=1.00,   # Até o GPT-5.5: escrita sem taxa extra
    cache_read_multiplier=0.10,    # $0,125/MTok na leitura (90% desconto)
    min_cache_tokens=1024,
    block_size=128,
    ttl_seconds=300,
    cached_round_to=128,
)


def chained_block_hashes(tokens: Sequence[str], block_size: int = 128) -> List[str]:
    """Calcula hashes encadeados bloco a bloco (estilo vLLM Automatic Prefix Caching).

    Qualquer 1 token alterado no bloco 0 muda Hash_0 e invalida em cascata todos os blocos seguintes.
    """
    hashes: List[str] = []
    prev_hash = "GENESIS"
    total_full_blocks = len(tokens) // block_size
    for idx in range(total_full_blocks):
        chunk = tokens[idx * block_size : (idx + 1) * block_size]
        payload = f"{prev_hash}|{' '.join(chunk)}".encode("utf-8")
        curr_hash = hashlib.sha256(payload).hexdigest()[:16]
        hashes.append(curr_hash)
        prev_hash = curr_hash
    return hashes


@dataclass
class RequestStats:
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    uncached_tokens: int = 0
    ttft_ms: float = 0.0
    cost_usd: float = 0.0


@dataclass
class ScenarioSummary:
    label: str
    model: str
    requests: int
    total_input_tokens: int
    total_cache_read_tokens: int
    total_cache_write_tokens: int
    total_uncached_tokens: int
    total_cost_usd: float
    avg_ttft_ms: float

    @property
    def hit_rate_pct(self) -> float:
        """Percentual dos TOKENS de entrada lidos do cache (não é % de requisições)."""
        if self.total_input_tokens == 0:
            return 0.0
        return (self.total_cache_read_tokens / self.total_input_tokens) * 100.0


@dataclass
class KVPrefixCacheEngine:
    """Simula o armazenamento em memória dos blocos KV com expiração por TTL."""

    pricing: ModelPricing
    cache_enabled: bool = True
    _store: Dict[str, float] = field(default_factory=dict)  # block_hash -> expires_at

    def process_request(
        self,
        tokens: Sequence[str],
        now_seconds: float,
        cacheable_prefix_len: int | None = None,
    ) -> RequestStats:
        """Processa 1 requisição medindo hit/miss exato de prefixo, custo e TTFT estimado."""
        total_tokens = len(tokens)
        # Limite de prefixo marcado com breakpoint (ou o prompt inteiro se automático)
        prefix_limit = total_tokens if cacheable_prefix_len is None else min(cacheable_prefix_len, total_tokens)

        # O mínimo do modelo vale para o PREFIXO cacheável, não para o prompt total
        if not self.cache_enabled or prefix_limit < self.pricing.min_cache_tokens:
            cost = (total_tokens / 1_000_000) * self.pricing.base_per_mtok
            ttft = (total_tokens / 10_000) * self.pricing.prefill_ms_per_10k
            return RequestStats(
                uncached_tokens=total_tokens,
                ttft_ms=ttft,
                cost_usd=cost,
            )

        prefix_tokens = tokens[:prefix_limit]
        tail_tokens = total_tokens - prefix_limit

        # Verifica blocos encadeados exatos do prefixo
        block_size = self.pricing.block_size
        # Inclui o resto do último bloco (10.000 tokens = 78 blocos de 128 + 16)
        full_hashes = chained_block_hashes(prefix_tokens, block_size=block_size)
        remainder_start = len(full_hashes) * block_size
        if remainder_start < len(prefix_tokens):
            prev_h = full_hashes[-1] if full_hashes else "GENESIS"
            rem_payload = f"{prev_h}|{' '.join(prefix_tokens[remainder_start:])}".encode("utf-8")
            full_hashes.append(hashlib.sha256(rem_payload).hexdigest()[:16])

        matched_tokens = 0
        for idx, blk_hash in enumerate(full_hashes):
            blk_len = block_size if (idx + 1) * block_size <= len(prefix_tokens) else (len(prefix_tokens) - idx * block_size)
            exp = self._store.get(blk_hash)
            if exp is not None and exp >= now_seconds:
                # Cache HIT: renova TTL do bloco ativo
                self._store[blk_hash] = now_seconds + self.pricing.ttl_seconds
                matched_tokens += blk_len
            else:
                # Primeiro MISS quebra o prefixo daqui em diante!
                break

        # Só contabiliza hit se atingir o mínimo de tokens do modelo
        if matched_tokens < self.pricing.min_cache_tokens:
            matched_tokens = 0

        write_tokens = len(prefix_tokens) - matched_tokens
        uncached_tokens = tail_tokens

        # Arredonda a leitura para baixo; a sobra é cobrada como entrada normal
        rounded = matched_tokens - matched_tokens % self.pricing.cached_round_to
        uncached_tokens += matched_tokens - rounded
        matched_tokens = rounded

        # Grava todos os blocos do prefixo no cache com novo TTL
        for blk_hash in full_hashes:
            self._store[blk_hash] = now_seconds + self.pricing.ttl_seconds

        base = self.pricing.base_per_mtok
        cost = (
            (matched_tokens / 1_000_000) * (base * self.pricing.cache_read_multiplier)
            + (write_tokens / 1_000_000) * (base * self.pricing.cache_write_multiplier)
            + (uncached_tokens / 1_000_000) * base
        )

        # TTFT estimado (ilustrativo): tokens em cache pulam o prefill pesado
        recomputed = write_tokens + uncached_tokens
        ttft = (
            (matched_tokens / 10_000) * self.pricing.cached_prefill_ms_per_10k
            + (recomputed / 10_000) * self.pricing.prefill_ms_per_10k
        )
        return RequestStats(
            cache_read_tokens=matched_tokens,
            cache_write_tokens=write_tokens,
            uncached_tokens=uncached_tokens,
            ttft_ms=ttft,
            cost_usd=cost,
        )


def build_static_prefix_tokens(size: int = 10_000) -> List[str]:
    """Cria um prefixo determinístico simulando tools MCP + system prompt + docs."""
    return [f"doc_tok_{i:05d}" for i in range(size)]


def build_dynamic_question_tokens(req_idx: int, size: int = 200) -> List[str]:
    """Cria os tokens variáveis da pergunta do usuário na requisição req_idx."""
    return [f"user_{req_idx:04d}_q_{i:03d}" for i in range(size)]


def run_scenario(
    label: str,
    pricing: ModelPricing,
    requests: int = 1000,
    mode: str = "optimized",
    interval_seconds: float = 10.0,
) -> ScenarioSummary:
    """Executa N requisições simulando cada cenário real de produção.

    Modos disponíveis:
    - "bug_timestamp_top": `datetime.now()` na linha 1 (quebra bloco 0 a cada requisição)
    - "no_cache": Prompt Caching desligado
    - "bug_mcp_order": lista de tools MCP mudando de ordem entre requisições
    - "optimized": prefixo estático travado no topo (10.000 tokens) + dinâmico no final (200)
    - "ttl_expired": tráfego esparso (intervalo > TTL de 5 min), perdendo o cache toda vez
    """
    if requests <= 0:
        raise ValueError(f"requests precisa ser um inteiro positivo (recebido: {requests})")

    cache_enabled = mode != "no_cache"
    engine = KVPrefixCacheEngine(pricing=pricing, cache_enabled=cache_enabled)

    static_prefix = build_static_prefix_tokens(10_000)
    mcp_tools = [
        {"name": "status_deploy", "desc": "Consulta ultimo deploy"},
        {"name": "ler_runbook", "desc": "Le runbook de incidentes"},
        {"name": "buscar_logs", "desc": "Busca logs de erro"},
        {"name": "listar_prs", "desc": "Lista pull requests abertos"},
        {"name": "consultar_metricas", "desc": "Le latencia p95"},
        {"name": "inspecionar_fila", "desc": "Verifica backlog de workers"},
        {"name": "checar_alertas", "desc": "Lista alertas ativos"},
        {"name": "buscar_commits", "desc": "Consulta historico Git"},
    ]
    rng = random.Random(42)

    total_in = total_read = total_write = total_uncached = 0
    total_cost = total_ttft = 0.0
    now = 0.0

    for i in range(requests):
        question = build_dynamic_question_tokens(i, 200)

        if mode == "bug_timestamp_top":
            # Erro clássico de 1 linha: timestamp dinâmico no Bloco 0!
            prefix = [f"2026-12-30T14:00:{i:04d}Z"] + static_prefix[1:]
            tokens = prefix + question
        elif mode == "bug_mcp_order":
            # 8 ferramentas MCP carregadas em paralelo em ordem não-determinística (8! = 40.320 ordens)
            shuffled = list(mcp_tools)
            rng.shuffle(shuffled)
            tool_header = json.dumps(shuffled).split()
            tokens = tool_header + static_prefix[len(tool_header) :] + question
        else:  # "optimized", "no_cache" ou "ttl_expired"
            tokens = static_prefix + question

        stats = engine.process_request(tokens, now_seconds=now, cacheable_prefix_len=10_000)

        total_in += len(tokens)
        total_read += stats.cache_read_tokens
        total_write += stats.cache_write_tokens
        total_uncached += stats.uncached_tokens
        total_cost += stats.cost_usd
        total_ttft += stats.ttft_ms
        now += interval_seconds

    return ScenarioSummary(
        label=label,
        model=pricing.name,
        requests=requests,
        total_input_tokens=total_in,
        total_cache_read_tokens=total_read,
        total_cache_write_tokens=total_write,
        total_uncached_tokens=total_uncached,
        total_cost_usd=total_cost,
        avg_ttft_ms=total_ttft / requests,
    )


def demonstrate_hash_avalanche() -> Tuple[List[str], List[str], List[str]]:
    """Demonstra o efeito dominó do hash encadeado em 4 blocos de 128 tokens."""
    base = [f"tok_{i:04d}" for i in range(512)]
    bug_top = ["2026-12-30T14:00:01Z"] + base[1:]
    fixed_end = base[:-1] + ["2026-12-30T14:00:01Z"]
    return (
        chained_block_hashes(base, 128),
        chained_block_hashes(bug_top, 128),
        chained_block_hashes(fixed_end, 128),
    )


def _print_table(scenarios: Sequence[ScenarioSummary]) -> None:
    for s in scenarios:
        print(f"{s.label:<42} {s.hit_rate_pct:>6.1f}% {s.avg_ttft_ms:>9.0f} ms {f'${s.total_cost_usd:.2f}':>16}")


def print_report() -> None:
    print("=" * 84)
    print("  SIMULADOR DE PROMPT CACHING & KV CACHE (100% OFFLINE — 1.000 REQUISIÇÕES)")
    print("  Prefixo: 10.000 tokens fixos + 200 tokens dinâmicos por chamada")
    print("=" * 84)

    # 1) Demonstração do efeito dominó no hash encadeado
    h_base, h_top, h_end = demonstrate_hash_avalanche()
    print("\n[1] Efeito Dominó no Chained Block Hashing (4 blocos de 128 tokens):")
    print(f"    Base original         : {h_base}")
    print(f"    Bug na posição 0      : {h_top}  --> 0/4 blocos preservados (CACHE MISS total!)")
    print(f"    Dinâmico no último    : {h_end}  --> 3/4 blocos preservados (CACHE HIT!)")

    header = f"{'Cenário':<42} {'Cache %':>7} {'TTFT est.*':>12} {'Custo 1k reqs':>16}"

    # 2) Cenário A — Claude Sonnet 4.6
    print(f"\n[2] Comparativo — {CLAUDE_SONNET_4_6.name}")
    print("    ($3,00/MTok base | $3,75/MTok escrita 5m | $0,30/MTok leitura -90%)")
    print("-" * 84)
    print(header)
    print("-" * 84)

    sonnet_scenarios = [
        run_scenario("1. Cache ON + BUG datetime.now() linha 1", CLAUDE_SONNET_4_6, mode="bug_timestamp_top"),
        run_scenario("2. Sem Prompt Caching (base integral)", CLAUDE_SONNET_4_6, mode="no_cache"),
        run_scenario("3. Cache ON + BUG tools MCP sem ordem", CLAUDE_SONNET_4_6, mode="bug_mcp_order"),
        run_scenario("4. Cache ON + TTL expirado (a cada 15m)", CLAUDE_SONNET_4_6, mode="ttl_expired", interval_seconds=900),
        run_scenario("5. OTIMIZADO (fixo no topo + dyn no fim)", CLAUDE_SONNET_4_6, mode="optimized"),
    ]
    _print_table(sonnet_scenarios)

    ratio = sonnet_scenarios[0].total_cost_usd / sonnet_scenarios[-1].total_cost_usd
    print("-" * 84)
    print(f"    >> Diferença Bug linha 1 vs Otimizado: {ratio:.1f}x mais caro (${sonnet_scenarios[0].total_cost_usd:.2f} vs ${sonnet_scenarios[-1].total_cost_usd:.2f})")

    # 3) Cenário B — GPT-5 (histórico)
    print(f"\n[3] Exemplo histórico — {GPT_5.name}, desligado em 11/12/2026")
    print("    ($1,25/MTok base | $0,125/MTok cached -90% | blocos de 128, regra pré-GPT-5.6)")
    print("-" * 84)
    print(header)
    print("-" * 84)
    gpt_bug = run_scenario("1. BUG datetime.now() na linha 1", GPT_5, mode="bug_timestamp_top")
    gpt_opt = run_scenario("2. OTIMIZADO (fixo no topo + dyn no fim)", GPT_5, mode="optimized")
    _print_table((gpt_bug, gpt_opt))
    print("-" * 84)
    print(f"    >> Economia no GPT-5 (histórico): -{(1 - gpt_opt.total_cost_usd / gpt_bug.total_cost_usd) * 100:.1f}% (${gpt_bug.total_cost_usd:.2f} -> ${gpt_opt.total_cost_usd:.2f})")
    print("    GPT-5.6+: escrita 1,25×, leitura -90% a -95% (não simulado aqui)")

    print("\n* TTFT: estimativa ilustrativa do simulador, não é medição de API real.")
    print("  Cache %: percentual dos tokens de entrada lidos do cache.")


def main() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure:
        reconfigure(errors="backslashreplace")
    print_report()


if __name__ == "__main__":
    main()
