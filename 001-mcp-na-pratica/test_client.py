"""Cliente de teste local via stdio (JSON-RPC 2.0) para o servidor MCP monitor-dev.

Sobe `server.py` como subprocesso e executa o ciclo real mostrado no Episódio 001:
  1. initialize + notifications/initialized
  2. tools/list
  3. tools/call (status_deploy -> api-pagamentos, sucesso)
  4. tools/call (status_deploy -> servico-inexistente, isError=true)
  5. resources/read (docs://runbook/api-pagamentos)
  6. prompts/get (investigar_incidente)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SERVER_PATH = Path(__file__).resolve().parent / "server.py"


def send_rpc(proc: subprocess.Popen[str], payload: dict) -> dict | None:
    assert proc.stdin is not None and proc.stdout is not None
    raw = json.dumps(payload, ensure_ascii=False)
    proc.stdin.write(raw + "\n")
    proc.stdin.flush()
    if "id" not in payload:
        return None
    line = proc.stdout.readline()
    if not line:
        stderr_out = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"Servidor encerrou sem responder. stderr:\n{stderr_out}")
    return json.loads(line)


def main() -> None:
    proc = subprocess.Popen(
        [sys.executable, str(SERVER_PATH)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )

    try:
        # 1. Handshake MCP (initialize)
        init_resp = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "bridges-demo-client", "version": "1.0.0"},
                },
            },
        )
        assert init_resp and "result" in init_resp, f"Falha no initialize: {init_resp}"
        send_rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        print("1) initialize OK ->", init_resp["result"]["serverInfo"])

        # 2. tools/list
        list_resp = send_rpc(
            proc,
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert list_resp and "result" in list_resp
        tools = [t["name"] for t in list_resp["result"]["tools"]]
        assert "status_deploy" in tools
        print("2) tools/list OK ->", tools)

        # 3. tools/call (sucesso)
        call_ok = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "status_deploy",
                    "arguments": {"servico": "api-pagamentos"},
                },
            },
        )
        assert call_ok and not call_ok["result"].get("isError", False)
        text_ok = call_ok["result"]["content"][0]["text"]
        assert "v2.14.0" in text_ok and "42ms" in text_ok
        print("3) tools/call (sucesso) OK ->", json.dumps(call_ok, ensure_ascii=False))

        # 4. tools/call (erro controlado com isError=true)
        call_err = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "status_deploy",
                    "arguments": {"servico": "servico-inexistente"},
                },
            },
        )
        assert call_err and call_err["result"].get("isError") is True
        print("4) tools/call (isError=true) OK ->", call_err["result"]["content"][0]["text"])

        # 5. resources/read
        res_resp = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "resources/read",
                "params": {"uri": "docs://runbook/api-pagamentos"},
            },
        )
        assert res_resp and "Runbook" in res_resp["result"]["contents"][0]["text"]
        print("5) resources/read OK ->", res_resp["result"]["contents"][0]["text"].splitlines()[0])

        # 6. prompts/get
        prompt_resp = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "prompts/get",
                "params": {
                    "name": "investigar_incidente",
                    "arguments": {"servico": "api-pagamentos"},
                },
            },
        )
        assert prompt_resp and prompt_resp["result"]["messages"]
        print("6) prompts/get OK ->", prompt_resp["result"]["messages"][0]["content"]["text"])

        print("\nTODOS OS 6 TESTES MCP PASSARAM COM SUCESSO!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
