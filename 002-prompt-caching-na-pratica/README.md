# Episódio 002 — Prompt Caching & KV Cache na Prática

Código prático oficial do Episódio 002 do canal **Bridges um Software Engineering** ([@BridgesumSoftwareEngineering](https://www.youtube.com/@BridgesumSoftwareEngineering)): **"O erro de 1 linha que faz sua API de IA custar 10× mais (Prompt Caching explicado)"**.

O simulador, o linter e os testes rodam **100% offline, de graça e sem API key**, só com a biblioteca padrão do Python:

1. **Chained Block Hashing (`kv_prefix_simulator.py`):** como o *KV Cache* indexa blocos encadeados de prefixo e por que 1 única linha dinâmica no topo (`datetime.now()`) derruba 100% do cache em cascata.
2. **Auditoria estática para CI/CD (`prompt_cache_linter.py`):** lê o JSON do seu payload, aponta o que quebra o cache (`PC001`–`PC006`) e sai com exit code `1` quando há erro.
3. **Testes automatizados (`test_cache_ordering.py`):** validam o efeito dominó do hash, a matemática das faturas, as regras e a linha de comando do linter.
4. **Benchmark opcional ao vivo (`benchmark_providers.py`):** chama Anthropic, OpenAI e Google Gemini por streaming, para quem tiver API key.

> **Preços e regras consultados em 31/12/2026** na documentação oficial da Anthropic, OpenAI e Google. Preços, modelos e mínimos mudam: confira antes de decidir com base neles.

## Matemática comparativa reproduzida pelo simulador (1.000 requisições)

Cenário: **10.000 tokens de prefixo fixo** (*tools MCP + system prompt + documentação*) + **200 tokens dinâmicos** da pergunta por chamada. Só tokens de entrada.

| Cenário | Claude Sonnet 4.6 (`$3,00 / $3,75 / $0,30 MTok`) | GPT-5, **histórico** (`$1,25 / $0,125 MTok`) |
| :--- | :---: | :---: |
| **Cache ON + BUG `datetime.now()` na linha 1** | **`$38,10`** *(10,5× mais caro que o otimizado)* | **`$12,75`** *(8,3× mais caro)* |
| **Sem Prompt Caching** | `$30,60` | `$12,75` |
| **Otimizado (estático ordenado no topo → dinâmico no fim)** | **`$3,63`** *(-90,5% vs bug)* | **`$1,53`** *(-88,0%)* |

- No cenário Sonnet 4.6 otimizado, **97,9% dos tokens de entrada** vêm do cache.
- **GPT-5 é um exemplo histórico: o modelo foi desligado em 11/12/2026.** A conta usa a regra anterior ao GPT-5.6 (sem cobrança de escrita; `cached_tokens` arredondado para blocos de 128), por isso são `97,8%` dos tokens em cache.
- **GPT-5.6+** cobra a escrita no cache (1,25× com TTL de 30 min) e dá desconto de 90% a 95% na leitura. Esse modelo de preço não é simulado aqui.
- Os valores de **TTFT** impressos pelo simulador são uma **estimativa ilustrativa** (1,84s → 0,31s no cenário acima), não uma medição de API real.

## Como rodar localmente (sem API key)

Requisitos: Python 3.10+.

```bash
# 1. Simulador offline de KV Cache: hashes, tabela de custos e TTFT estimado
python kv_prefix_simulator.py

# 2. Linter no modo demonstração (antes vs depois)
python prompt_cache_linter.py --demo

# 3. Testes automatizados
python -m unittest -v test_cache_ordering.py
# ou, com pytest instalado:
python -m pytest -v
```

## Linter no CI/CD

Ele aceita um arquivo JSON ou pipe, nos formatos Anthropic (`tools` + `system` + `messages`) e OpenAI (`messages` com `role: "system"` e tools `{"type": "function", "function": {...}}`).

```bash
python prompt_cache_linter.py payload.json                 # ou --file payload.json
cat payload.json | python prompt_cache_linter.py --stdin
python prompt_cache_linter.py --compare chamada1.json chamada2.json
python prompt_cache_linter.py payload.json --model claude-opus-5-6 --interval 600
```

| Exit code | Significado |
| :---: | :--- |
| `0` | nenhum `ERROR` (pode haver `WARN`) |
| `1` | pelo menos um `ERROR` |
| `2` | uso incorreto, sem entrada ou JSON inválido |

`--demo` é só demonstração e **sempre sai com `0`**: não use no CI.

| Regra | Severidade | O que detecta |
| :---: | :---: | :--- |
| `PC000` | WARN | modelo fora da tabela de mínimos |
| `PC001` | ERROR | dado volátil em `tools` ou `system`: data ISO ou DD/MM/AAAA, hora, epoch, UUID, `request_id`/`user_id` |
| `PC002` | ERROR | `tools` fora de ordem |
| `PC003` | ERROR | JSON dentro do `system` com chaves fora de ordem |
| `PC004` | WARN | prefixo estimado abaixo do mínimo do modelo |
| `PC005` | WARN | intervalo entre chamadas maior que o TTL (escrita paga sem leitura) |
| `PC006` | ERROR | `model`, `tools` ou `system` mudaram entre duas chamadas |

São **heurísticas estáticas**: a contagem de tokens é aproximada (~4 caracteres por token) e um `OK` não garante cache hit. Confirme no campo `usage` da resposta da API.

### Experimente os dois exit codes

```bash
python prompt_cache_linter.py --dump-demo ruim > payload_ruim.json
python prompt_cache_linter.py payload_ruim.json --interval 600   # exit 1
python prompt_cache_linter.py --dump-demo bom > payload_bom.json
python prompt_cache_linter.py payload_bom.json                   # exit 0
```

### GitHub Actions

Troque `payloads/chamada.json` pelo payload que a sua aplicação gera. O job falha sozinho quando o linter sai com `1`.

```yaml
name: prompt-cache-lint
on: [pull_request]

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.12"
      - name: Auditar o payload do prompt
        run: python prompt_cache_linter.py payloads/chamada.json
```

### Hook de shell

```bash
python prompt_cache_linter.py payloads/chamada.json || {
  echo "Prompt cache quebrado: corrija antes de fazer deploy." >&2
  exit 1
}
```

## Benchmark opcional ao vivo (Anthropic / OpenAI / Gemini)

**Chamadas reais são cobradas na sua conta.** São 2 chamadas por provedor com chave configurada.

```bash
pip install anthropic openai google-genai
# Configure no ambiente: ANTHROPIC_API_KEY, OPENAI_API_KEY e/ou GEMINI_API_KEY
python benchmark_providers.py
```

| Provedor | Variável do modelo | Padrão |
| :--- | :--- | :--- |
| Anthropic | `ANTHROPIC_MODEL` | `claude-sonnet-4-6` |
| OpenAI | `OPENAI_MODEL` | `gpt-6.2-sol` |
| Google | `GEMINI_MODEL` | `gemini-3.8-flash` |

- **TTFT** é medido por streaming: tempo até o primeiro trecho de texto chegar (em modelos com raciocínio, inclui o tempo pensando). `total` é o tempo da requisição inteira.
- Provedor sem chave é pulado. Chave inválida, erro de rede, rate limit ou modelo indisponível são informados por provedor, sem derrubar os outros; nesse caso o script sai com `1`.
- O cache é *best-effort*: `cache_read=0` na 2ª chamada pode acontecer.

## Estrutura do projeto

- `kv_prefix_simulator.py`: motor offline de *Chained Block Hashing* + simulação de 1.000 requisições.
- `prompt_cache_linter.py`: auditor estático de payloads (`PC000`–`PC006`).
- `test_cache_ordering.py`: testes de hashes, custos, regras e linha de comando.
- `benchmark_providers.py`: teste opcional ao vivo nas APIs da Anthropic, OpenAI e Gemini.
- `requirements.txt`: `pytest` (opcional) e os SDKs do benchmark.
