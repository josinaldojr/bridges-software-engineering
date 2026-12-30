"""Servidor MCP de exemplo do Episódio 001 — Bridges um Software Engineering (@BridgesumSoftwareEngineering).

Demonstra na prática os 3 primitivos do Model Context Protocol (MCP):
  - Tool:     status_deploy(servico)
  - Resource: docs://runbook/{servico}
  - Prompt:   investigar_incidente(servico)
"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("monitor-dev")

DEPLOYS = {
    "api-pagamentos": "Deploy v2.14.0 em producao: saudavel (latencia media 42ms).",
    "auth-service": "Deploy v1.9.2 em producao: saudavel (latencia media 18ms).",
    "worker-emails": "Deploy v3.1.0 em producao: degradado (fila com 420 itens pendentes).",
}

RUNBOOKS = {
    "api-pagamentos": (
        "# Runbook — api-pagamentos\n"
        "1. Verificar latencia p95 e taxa de erro 5xx no painel de metricas.\n"
        "2. Conferir fila de webhooks do gateway e conexoes no PostgreSQL.\n"
        "3. Se taxa de erro > 2% por 5 min, executar rollback para v2.13.9."
    ),
    "auth-service": (
        "# Runbook — auth-service\n"
        "1. Checar expiracao das chaves JWKS e latencia do Redis.\n"
        "2. Validar limite de taxa (rate limit) no endpoint /oauth/token."
    ),
    "worker-emails": (
        "# Runbook — worker-emails\n"
        "1. Inspecionar fila morta (DLQ) e cotas do provedor SMTP.\n"
        "2. Escalar replicas do worker se backlog > 300 mensagens."
    ),
}


@mcp.tool()
def status_deploy(servico: str) -> str:
    """Consulta o status do ultimo deploy de um servico."""
    chave = servico.strip().lower()
    if chave not in DEPLOYS:
        disponiveis = ", ".join(sorted(DEPLOYS))
        raise ValueError(
            f"Servico '{servico}' nao encontrado. Servicos monitorados: {disponiveis}."
        )
    return f"Servico {chave}: {DEPLOYS[chave]}"


@mcp.resource("docs://runbook/{servico}")
def ler_runbook(servico: str) -> str:
    """Retorna o guia rapido de incidentes do servico."""
    chave = servico.strip().lower()
    if chave not in RUNBOOKS:
        disponiveis = ", ".join(sorted(RUNBOOKS))
        return f"Runbook nao encontrado para '{servico}'. Disponiveis: {disponiveis}."
    return RUNBOOKS[chave]


@mcp.prompt()
def investigar_incidente(servico: str) -> str:
    """Cria um roteiro estruturado para investigar alertas em um servico."""
    return (
        f"Voce esta de plantao analisando o servico '{servico}'. "
        f"Primeiro consulte a tool status_deploy para '{servico}', "
        f"depois leia o resource docs://runbook/{servico} e proponha os 3 primeiros passos praticos."
    )


if __name__ == "__main__":
    mcp.run()  # transporte stdio local
