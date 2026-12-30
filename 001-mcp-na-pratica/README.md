# Episódio 001 — MCP na Prática (`monitor-dev`)

Código prático oficial do Episódio 001 do canal **Bridges um Software Engineering** ([@BridgesumSoftwareEngineering](https://www.youtube.com/@BridgesumSoftwareEngineering)): **"MCP Explicado de Verdade: O 'USB-C' que Conecta IAs ao Código"**.

Este projeto implementa um servidor **Model Context Protocol (MCP)** real em Python com o SDK oficial (`FastMCP`), expondo os **3 primitivos** do protocolo:

- **Tool (`status_deploy`)**: consulta o status do último deploy de um serviço (com tratamento de erro `isError: true`).
- **Resource (`docs://runbook/{servico}`)**: fornece o runbook de incidentes somente leitura.
- **Prompt (`investigar_incidente`)**: entrega um roteiro reutilizável de investigação para a IA.

## Arquitetura demonstrada

```mermaid
flowchart LR
    Host["Host (VS Code / Cursor / Claude)"] --> Client["MCP Client (1:1)"]
    Client -- "JSON-RPC 2.0 via stdio" --> Server["server.py (monitor-dev)"]
    Server --> Tool["Tool: status_deploy"]
    Server --> Res["Resource: docs://runbook/{servico}"]
    Server --> Prompt["Prompt: investigar_incidente"]
```

## Como rodar localmente

Requisitos: Python 3.10+.

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Nota sobre versões do SDK `mcp`:** o `requirements.txt` fixa `mcp>=1.2.0,<2` para manter exatamente a sintaxe `from mcp.server.fastmcp import FastMCP` mostrada no vídeo (no `mcp` 2.x, a classe foi renomeada para `from mcp.server.mcpserver import MCPServer`).

### 1. Testar o protocolo JSON-RPC 2.0 via `stdio`

O script `test_client.py` sobe o `server.py` localmente e executa o ciclo real mostrado no vídeo (`initialize`, `tools/list`, `tools/call` com sucesso e com `isError: true`, `resources/read` e `prompts/get`):

```bash
python test_client.py
```

### 2. Conectar no VS Code ou Cursor

- **VS Code:** o arquivo `.vscode/mcp.json` já está pronto na raiz do projeto (ajuste o caminho do `python` para `.venv/Scripts/python.exe` ou `.venv/bin/python` se estiver usando ambiente virtual).
- **Cursor:** use a configuração pronta em `.cursor/mcp.json`.

## Estrutura do projeto

- `server.py`: servidor MCP `monitor-dev` em Python com `FastMCP`.
- `test_client.py`: cliente de validação end-to-end em JSON-RPC 2.0 via `stdio`.
- `.vscode/mcp.json` e `.cursor/mcp.json`: configurações prontas para editores com suporte a MCP.
- `requirements.txt`: dependência oficial do SDK Python do MCP.
