# Custom MCP Server Project — `WorkspaceOpsServer`

This project implements a complete, security-hardened **Model Context Protocol (MCP)** server (`server.py`), an async `stdio_client` (`client.py`), and a zero-dependency **JSON-RPC 2.0 wire simulator & test suite** (`jsonrpc_inspector.py`).

## Files

| File | Role | Dependencies |
| :--- | :--- | :--- |
| [server.py](server.py) | `FastMCP` server exposing 4 Tools, 3 `workspace://` Resources, and 2 Prompts | `mcp>=1.3.0` |
| [client.py](client.py) | Async `stdio_client` + `ClientSession` script exercising tools, resources, and prompts | `mcp>=1.3.0` |
| [jsonrpc_inspector.py](jsonrpc_inspector.py) | Pure-stdlib JSON-RPC 2.0 wire walkthrough, SHA-256 rug-pull detector & `unittest` suite | Python 3.10+ stdlib only |

---

## 1. Quick Start (Zero Dependencies First)

Inspect exact JSON-RPC 2.0 wire frames and run all protocol/security self-tests immediately:

```bash
python3 jsonrpc_inspector.py
```

---

## 2. Running the Real `FastMCP` Server & Client

Install the official MCP Python SDK:

```bash
pip install "mcp>=1.3.0"
```

Run the async `stdio_client` (which spawns `server.py` automatically as a subprocess):

```bash
python3 client.py --file server.py
```

### Interactive Testing with the Official MCP Inspector UI

If you have Node.js installed, launch the visual MCP Inspector against `server.py`:

```bash
MCP_WORKSPACE_ROOT="$(pwd)" npx @modelcontextprotocol/inspector python3 server.py
```

---

## 3. Host Configuration (Claude Desktop / Cursor / Antigravity)

> [!IMPORTANT]
> Always use **absolute paths** for both the Python executable (e.g., your virtualenv's `python3`) and `server.py`, and scope `MCP_WORKSPACE_ROOT` to the specific repository directory you want the server to inspect.

### Claude Desktop (`claude_desktop_config.json`)
- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "workspace-ops": {
      "command": "/usr/local/bin/python3",
      "args": [
        "/Users/mac/Python & AI/agentic_ai_learning_material/modules/13_model_context_protocol_mcp/project_custom_mcp_server/server.py"
      ],
      "env": {
        "MCP_WORKSPACE_ROOT": "/Users/mac/Python & AI/agentic_ai_learning_material/modules/13_model_context_protocol_mcp/project_custom_mcp_server"
      }
    }
  }
}
```

### Cursor (`.cursor/mcp.json` in project root or `~/.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "workspace-ops": {
      "command": "python3",
      "args": [
        "/Users/mac/Python & AI/agentic_ai_learning_material/modules/13_model_context_protocol_mcp/project_custom_mcp_server/server.py"
      ],
      "env": {
        "MCP_WORKSPACE_ROOT": "${workspaceFolder}"
      }
    }
  }
}
```

### Antigravity (`mcp_config.json`)

```json
{
  "mcpServers": {
    "workspace-ops": {
      "command": "/usr/local/bin/python3",
      "args": [
        "/Users/mac/Python & AI/agentic_ai_learning_material/modules/13_model_context_protocol_mcp/project_custom_mcp_server/server.py"
      ],
      "env": {
        "MCP_WORKSPACE_ROOT": "/Users/mac/Python & AI/agentic_ai_learning_material/modules/13_model_context_protocol_mcp/project_custom_mcp_server"
      }
    }
  }
}
```

---

## 4. Security Notes Built Into `server.py`

1. **`stderr`-Only Logging:** `logging.basicConfig(..., stream=sys.stderr)` prevents accidental `stdout` corruption of `stdio` JSON-RPC frames.
2. **Path Traversal Confinement:** `_resolve_safe_path()` blocks absolute paths, `..` escapes (`Path.resolve().is_relative_to(WORKSPACE_ROOT)`), `.env*` secrets, and `.git` internals.
3. **Bounded Payloads:** Reads are capped at `64 KB` (`MAX_READ_BYTES`) and `500` lines so a single file cannot blow up the Host LLM's context window.
