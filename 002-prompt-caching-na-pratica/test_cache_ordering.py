"""Suíte de testes automatizados para o projeto do Episódio 002 (Prompt Caching & KV Cache).

Compatível com `pytest` e também com `python -m unittest test_cache_ordering.py`.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmark_providers
from kv_prefix_simulator import (
    CLAUDE_SONNET_4_6,
    GPT_5,
    KVPrefixCacheEngine,
    chained_block_hashes,
    demonstrate_hash_avalanche,
    run_scenario,
)
from prompt_cache_linter import (
    MODEL_MIN_TOKENS,
    compare_payloads,
    demo_payloads,
    lint_payload,
    main as linter_main,
    normalize_model,
)


def codes(findings) -> set:
    return {f.code for f in findings}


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
        self.assertEqual(round(opt.hit_rate_pct, 1), 97.9)
        # Bug com cache ligado sai >10x mais caro do que corrigido
        self.assertGreater(bug.total_cost_usd / opt.total_cost_usd, 10.4)
        # Estimativa ilustrativa de TTFT mostrada no vídeo (1,84s -> 0,31s)
        self.assertEqual(round(bug.avg_ttft_ms), 1836)
        self.assertEqual(round(opt.avg_ttft_ms), 308)

    def test_gpt5_historical_cost_with_128_token_rounding(self) -> None:
        bug = run_scenario("bug", GPT_5, requests=1000, mode="bug_timestamp_top")
        opt = run_scenario("opt", GPT_5, requests=1000, mode="optimized")

        self.assertAlmostEqual(bug.total_cost_usd, 12.75, places=2)
        self.assertAlmostEqual(opt.total_cost_usd, 1.529232, places=6)
        # 10.000 tokens de prefixo -> 78 blocos inteiros de 128 = 9.984 lidos do cache
        self.assertEqual(opt.total_cache_read_tokens, 999 * 9984)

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

    def test_zero_or_negative_requests_raise_clear_error(self) -> None:
        for requests in (0, -1):
            with self.assertRaisesRegex(ValueError, "requests precisa ser um inteiro positivo"):
                run_scenario("x", CLAUDE_SONNET_4_6, requests=requests)

    def test_minimum_applies_to_cacheable_prefix_not_total_prompt(self) -> None:
        engine = KVPrefixCacheEngine(pricing=CLAUDE_SONNET_4_6)
        tokens = [f"t{i}" for i in range(5000)]  # prompt grande, prefixo pequeno
        for now in (0.0, 10.0):
            stats = engine.process_request(tokens, now_seconds=now, cacheable_prefix_len=500)
            self.assertEqual(stats.cache_write_tokens, 0)
            self.assertEqual(stats.cache_read_tokens, 0)
            self.assertEqual(stats.uncached_tokens, 5000)


class TestPromptCacheLinter(unittest.TestCase):
    def test_linter_catches_pc001_pc002_pc003_pc005(self) -> None:
        bad, _ = demo_payloads()
        findings = lint_payload(bad, model="claude-sonnet-4-6", ttl_seconds=300, avg_request_interval_seconds=600)
        self.assertEqual(codes(findings), {"PC001", "PC002", "PC003", "PC005"})

    def test_linter_catches_pc004_short_prefix(self) -> None:
        short_payload = {"tools": [], "system": "Você é um assistente curto.", "messages": []}
        findings = lint_payload(short_payload, model="claude-sonnet-4-6")
        self.assertEqual(codes(findings), {"PC004"})

    def test_linter_passes_on_optimized_payload(self) -> None:
        _, good = demo_payloads()
        findings = lint_payload(good, model="claude-sonnet-4-6", ttl_seconds=300, avg_request_interval_seconds=10)
        self.assertEqual(findings, [])

    def test_official_model_ids_use_their_own_minimum(self) -> None:
        payload = {"system": "x" * 8000, "messages": []}  # ~2.000 tokens
        self.assertIn("PC004", codes(lint_payload(payload, model="claude-opus-4-6")))
        self.assertNotIn("PC004", codes(lint_payload(payload, model="claude-sonnet-4-6")))
        self.assertEqual(MODEL_MIN_TOKENS["claude-opus-5"], 512)
        self.assertEqual(MODEL_MIN_TOKENS["claude-sonnet-5"], 1024)
        self.assertEqual(MODEL_MIN_TOKENS["claude-sonnet-5-5"], 512)
        self.assertEqual(MODEL_MIN_TOKENS["claude-haiku-5-5"], 512)

    def test_dotted_alias_and_unknown_model(self) -> None:
        self.assertEqual(normalize_model("claude-opus-4.6"), "claude-opus-4-6")
        self.assertEqual(normalize_model("claude-haiku-4-5-20251001"), "claude-haiku-4-5")
        payload = {"system": "x" * 8000, "messages": []}
        findings = lint_payload(payload, model="modelo-novo")
        self.assertEqual([(f.code, f.severity) for f in findings], [("PC000", "WARN")])

    def test_openai_format_catches_pc001_and_pc002(self) -> None:
        payload = {
            "model": "gpt-6.2-sol",
            "messages": [
                {"role": "system", "content": "Data de hoje: 2026-12-31. " + "regra estável. " * 400},
                {"role": "user", "content": "oi"},
            ],
            "tools": [
                {"type": "function", "function": {"name": "zeta"}},
                {"type": "function", "function": {"name": "alpha"}},
            ],
        }
        self.assertEqual(codes(lint_payload(payload)), {"PC001", "PC002"})

    def test_brazilian_date_and_epoch_anywhere_in_prefix(self) -> None:
        filler = "regra estável. " * 400  # joga o dado volátil bem depois dos 500 caracteres
        for volatile in ("31/12/2026", "1798675200", "1798675200123"):
            findings = lint_payload({"system": filler + volatile, "messages": []})
            self.assertIn("PC001", codes(findings), volatile)

    def test_volatile_value_inside_tools_but_not_parameter_names(self) -> None:
        filler = "regra estável. " * 400
        schema = {"name": "a", "input_schema": {"properties": {"user_id": {"type": "string"}}}}
        self.assertEqual(lint_payload({"tools": [schema], "system": filler}), [])
        stamped = {"name": "a", "description": "gerado em 2026-12-31T10:00:00Z"}
        self.assertIn("PC001", codes(lint_payload({"tools": [stamped], "system": filler})))

    def test_pc005_reports_write_multiplier_by_ttl(self) -> None:
        payload = {"system": "x" * 8000, "messages": []}
        five_min = lint_payload(payload, ttl_seconds=300, avg_request_interval_seconds=600)
        one_hour = lint_payload(payload, ttl_seconds=3600, avg_request_interval_seconds=7200)
        self.assertIn("1,25×", five_min[0].message)
        self.assertIn("2,0×", one_hour[0].message)

    def test_ttl_is_inferred_from_cache_control(self) -> None:
        payload = {"system": [{"type": "text", "text": "x" * 8000, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}
        self.assertEqual(lint_payload(payload, avg_request_interval_seconds=600), [])

    def test_compare_detects_unstable_prefix(self) -> None:
        _, good = demo_payloads()
        changed = dict(good, system=good["system"] + " sessão nova")
        self.assertEqual(compare_payloads(good, good), [])
        self.assertEqual(codes(compare_payloads(good, changed)), {"PC006"})


class TestLinterCLI(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        bad, good = demo_payloads()
        self.bad = self._write("payload_ruim.json", bad)
        self.good = self._write("payload_bom.json", good)

    def _write(self, name: str, data, encoding: str = "utf-8") -> str:
        path = self.dir / name
        path.write_text(json.dumps(data, ensure_ascii=False), encoding=encoding)
        return str(path)

    def _run(self, argv, stdin: bytes | None = None):
        out, err = io.StringIO(), io.StringIO()
        fake_stdin = io.TextIOWrapper(io.BytesIO(stdin or b""), encoding="utf-8")
        with mock.patch("sys.stdin", fake_stdin), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = linter_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_file_with_error_exits_1(self) -> None:
        for argv in ([self.bad], ["--file", self.bad]):
            code, out, _ = self._run(argv)
            self.assertEqual(code, 1)
            self.assertIn("PC002", out)
            self.assertIn("exit code 1", out)

    def test_cli_clean_file_exits_0(self) -> None:
        code, out, _ = self._run([self.good])
        self.assertEqual(code, 0)
        self.assertIn("[OK]", out)

    def test_cli_stdin_exit_codes(self) -> None:
        for argv in (["--stdin"], ["-"], []):
            self.assertEqual(self._run(argv, Path(self.bad).read_bytes())[0], 1, argv)
            self.assertEqual(self._run(argv, Path(self.good).read_bytes())[0], 0, argv)

    def test_cli_reads_utf8_bom_and_utf16(self) -> None:
        _, good = demo_payloads()
        for encoding in ("utf-8-sig", "utf-16"):
            path = self._write(f"{encoding}.json", good, encoding)
            self.assertEqual(self._run([path])[0], 0, encoding)

    def test_cli_compare_and_list_of_payloads(self) -> None:
        bad, good = demo_payloads()
        changed = dict(good, system=good["system"] + " v2")
        other = self._write("outro.json", changed)
        code, out, _ = self._run(["--compare", self.good, other])
        self.assertEqual(code, 1)
        self.assertIn("PC006", out)
        listed = self._write("lista.json", [good, good])
        self.assertEqual(self._run([listed])[0], 0)

    def test_cli_without_input_shows_help_and_exits_2(self) -> None:
        code, out, _ = self._run([])
        self.assertEqual(code, 2)
        self.assertIn("usage:", out)

    def test_cli_invalid_input_exits_2(self) -> None:
        for raw in (b"{", b'{"foo": 1}', b"[]"):
            code, _, err = self._run(["--stdin"], raw)
            self.assertEqual(code, 2, raw)
            self.assertIn("Erro:", err)
        self.assertEqual(self._run([str(self.dir / "nao_existe.json")])[0], 2)

    def test_cli_demo_always_exits_0(self) -> None:
        code, out, _ = self._run(["--demo"])
        self.assertEqual(code, 0)
        self.assertIn("PC001", out)


class TestBenchmarkProviders(unittest.TestCase):
    def test_without_keys_exits_cleanly(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(benchmark_providers.main(), 0)
        self.assertIn("Nenhuma API key", out.getvalue())

    def test_models_are_configurable_and_errors_never_echo_the_key(self) -> None:
        openai = benchmark_providers.PROVIDERS[1]
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(openai.model(), "gpt-6.2-sol")
        with mock.patch.dict(os.environ, {"OPENAI_MODEL": "outro-modelo"}):
            self.assertEqual(openai.model(), "outro-modelo")
        error = RuntimeError("falhou com a chave chave-secreta-123")
        message = benchmark_providers.describe_error(error, "OPENAI_MODEL", "chave-secreta-123")
        self.assertNotIn("chave-secreta-123", message)


if __name__ == "__main__":
    unittest.main()
