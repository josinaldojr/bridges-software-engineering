# Episódio 002 — Prompt Caching & KV Cache na Prática

Código prático oficial do Episódio 002 do canal **Bridges um Software Engineering** ([@BridgesumSoftwareEngineering](https://www.youtube.com/@BridgesumSoftwareEngineering)): **"O erro de 1 linha que faz sua API de IA custar 10× mais (Prompt Caching explicado)"**.

Este projeto roda **100% offline, de graça e sem API key** usando Python puro para demonstrar na prática:
1. **Chained Block Hashing (`kv_prefix_simulator.py`):** como o *KV Cache* indexa blocos encadeados de prefixo (estilo vLLM / OpenAI) e por que 1 única linha dinâmica no topo (`datetime.now()`) derruba 100% do cache em cascata.
2. **Auditoria estática para CI/CD (`prompt_cache_linter.py`):** linter com 5 regras reais (`PC001`–`PC005`) que flagra timestamps/UUIDs no início, ferramentas MCP fora de ordem, JSON sem `sort_keys=True`, prefixos curtos demais e TTL expirado.
3. **Testes automatizados (`test_cache_ordering.py`):** valida o efeito dominó do hash, a matemática oficial das faturas e todas as regras do linter.
4. **Benchmark opcional ao vivo (`benchmark_providers.py`):** testa na prática com os SDKs oficiais da Anthropic (`cache_control={"type": "ephemeral"}`) e OpenAI (`prompt_cache_key`) para quem tiver API key.

## Matemática comparativa reproduzida pelo simulador (1.000 requisições)

Cenário: **10.000 tokens de prefixo fixo** (*tools MCP + system prompt + documentação*) + **200 tokens dinâmicos** da pergunta por chamada.

| Cenário | Claude Sonnet 4.6 (`$3,00 / $3,75 / $0,30 MTok`) | GPT-5 (`$1,25 / $0,125 MTok`) |
| :--- | :---: | :---: |
| **Cache ON + BUG `datetime.now()` na linha 1** | **`$38,10`** *(10,5× mais caro!)* | **`$12,75`** *(8,4× mais caro)* |
| **Sem Prompt Caching** | `$30,60` | `$12,75` |
| **Otimizado (estático ordenado no topo → dinâmico no fim)** | **`$3,63`** *(-90,5% vs bug)* | **`$1,51`** *(-88,1%)* |

## Como rodar localmente (sem API key)

Requisitos: Python 3.10+.

```bash
# 1. Rodar o simulador offline de KV Cache e ver a tabela de custos e TTFT
python kv_prefix_simulator.py

# 2. Rodar o linter estático no modo demonstração (antes vs depois)
python prompt_cache_linter.py --demo

# 3. Rodar a suíte de testes automatizados
python -m unittest -v test_cache_ordering.py
# ou, se tiver pytest instalado:
# pytest -v
```

### Benchmark opcional ao vivo (Anthropic / OpenAI)

```bash
pip install anthropic openai
# Configure ANTHROPIC_API_KEY e/ou OPENAI_API_KEY no seu ambiente
python benchmark_providers.py
```

## Estrutura do projeto

- `kv_prefix_simulator.py`: motor offline de *Chained Block Hashing* + simulação de 1.000 requisições.
- `prompt_cache_linter.py`: auditor estático de payloads com regras `PC001`–`PC005`.
- `test_cache_ordering.py`: testes unitários validando hashes, custos e regras do linter.
- `benchmark_providers.py`: teste opcional ao vivo nas APIs oficiais da Anthropic e OpenAI.
- `requirements.txt`: dependências opcionais (`pytest`, `anthropic`, `openai`).
