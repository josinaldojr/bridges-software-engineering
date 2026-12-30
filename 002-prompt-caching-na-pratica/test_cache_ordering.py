"""Suíte de testes automatizados para o projeto do Episódio 002 (Prompt Caching & KV Cache).

Compatível com `pytest` e também com `python -m unittest test_cache_ordering.py`.
"""

from __future__ import annotations

import unittest

from kv_prefix_simulator import (
    CLAUDE_SONNET_4_6,
    GPT_5,
    chained_block_hashes,
    demonstrate_hash_avalanche,
    run_scenario,
)
from prompt_cache_linter import demo_payloads, lint_payload


class TestKVPrefixSimulator(unittest.TestCase):
    def test_hash_avalanche_on_block_zero(self) -> None:
        h_base, h_top, h_end = demonstrate_hash_avalanche()
        # Alterar token 0 invalida 100% dos blocos seguintes
        self.assertEqual(len(h_base), 4)
        self.assertTrue(all(a != b for a, b in zip(h_base, h_top)))
        # Alterar apenas o último token preserva os 3 primeiros blocos intactos
        self.assertEqual(h_base[:3], h_end[:3])
        self.assertNotEqual(h_base[3], h_end[3])

    def test_deterministic_block_hashes(self) -> None:
        tokens = [f"t{i}" for i in range(256)]
        self.assertEqual(chained_block_hashes(tokens, 128), chained_block_hashes(tokens, 128))

    def test_claude_sonnet_4_6_exact_cost_math(self) -> None:
        bug = run_scenario("bug", CLAUDE_SONNET_4_6, requests=1000, mode="bug_timestamp_top")
        no_cache = run_scenario("no_cache", CLAUDE_SONNET_4_6, requests=1000, mode="no_cache")
        opt = run_scenario("opt", CLAUDE_SONNET_4_6, requests=1000, mode="optimized")

        # Números auditados no dossiê e no roteiro: $38,10 vs $30,60 vs $3,6345 ($3,63)
        self.assertAlmostEqual(bug.total_cost_usd, 38.10, places=2)
        self.assertAlmostEqual(no_cache.total_cost_usd, 30.60, places=2)
        self.assertAlmostEqual(opt.total_cost_usd, 3.6345, places=4)
        self.assertEqual(bug.total_cache_read_tokens, 0)
        self.assertGreater(opt.hit_rate_pct, 97.0)
        # Bug com cache ligado sai >10x mais caro do que corrigido
        self.assertGreater(bug.total_cost_usd / opt.total_cost_usd, 10.4)

    def test_gpt5_exact_cost_math(self) -> None:
        bug = run_scenario("bug", GPT_5, requests=1000, mode="bug_timestamp_top")
        opt = run_scenario("opt", GPT_5, requests=1000, mode="optimized")

        self.assertAlmostEqual(bug.total_cost_usd, 12.75, places=2)
        self.assertAlmostEqual(opt.total_cost_usd, 1.51125, places=5)

    def test_mcp_tool_reordering_breaks_cache(self) -> None:
        mcp_bug = run_scenario("mcp_bug", CLAUDE_SONNET_4_6, requests=100, mode="bug_mcp_order")
        self.assertLess(mcp_bug.hit_rate_pct, 5.0)
        self.assertGreater(mcp_bug.total_cost_usd, 3.50)

    def test_ttl_expiration_causes_zero_hits(self) -> None:
        ttl_miss = run_scenario(
            "ttl_miss",
            CLAUDE_SONNET_4_6,
            requests=100,
            mode="ttl_expired",
            interval_seconds=900,  # 15 min > TTL 5 min
        )
        self.assertEqual(ttl_miss.total_cache_read_tokens, 0)
        self.assertAlmostEqual(ttl_miss.total_cost_usd, 3.81, places=2)


class TestPromptCacheLinter(unittest.TestCase):
    def test_linter_catches_pc001_pc002_pc003_pc005(self) -> None:
        bad, _ = demo_payloads()
        findings = lint_payload(bad, model="claude-sonnet-4.6", ttl_seconds=300, avg_request_interval_seconds=600)
        codes = {f.code for f in findings}
        self.assertIn("PC001", codes)
        self.assertIn("PC002", codes)
        self.assertIn("PC003", codes)
        self.assertIn("PC005", codes)

    def test_linter_catches_pc004_short_prefix(self) -> None:
        short_payload = {"tools": [], "system": "Você é um assistente curto.", "messages": []}
        findings = lint_payload(short_payload, model="claude-sonnet-4.6")
        codes = {f.code for f in findings}
        self.assertIn("PC004", codes)

    def test_linter_passes_on_optimized_payload(self) -> None:
        _, good = demo_payloads()
        findings = lint_payload(good, model="claude-sonnet-4.6", ttl_seconds=300, avg_request_interval_seconds=10)
        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
