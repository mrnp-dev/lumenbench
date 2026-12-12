# Connect your AI agent (MCP)

Lumen Bench includes an [MCP](https://modelcontextprotocol.io) server, so your AI agent (Claude Code, Codex,
Antigravity, or any MCP client) can set up models for you: *"add Wan 2.2 image-to-video to Lumen Bench"*,
*"find a good 4-bit GGUF of <model> and add it"*, *"add this LoRA to my image editor"*.

The server talks to the **running** Lumen Bench gateway, so it uses the same validation and GPU rules as the
web app. Start Lumen Bench (`lumenbench start`) before using it.

## Set up

Run `lumenbench mcp-config` to print the commands below with your real paths filled in.

**Claude Code**

```bash
claude mcp add lumenbench -- uv --directory /path/to/lumenbench/backend run python -m app.mcp_server
```

**Codex** (`~/.codex/config.toml`)

```toml
[mcp_servers.lumenbench]
command = "uv"
args = ["--directory", "/path/to/lumenbench/backend", "run", "python", "-m", "app.mcp_server"]
```

**Antigravity** and other clients configured with JSON (Antigravity: its MCP servers settings → raw config,
`mcp_config.json`)

```json
{
  "mcpServers": {
    "lumenbench": {
      "command": "uv",
      "args": ["--directory", "/path/to/lumenbench/backend", "run", "python", "-m", "app.mcp_server"]
    }
  }
}
```

Environment variables for the server: `LUMENBENCH_URL` if the gateway isn't at `http://127.0.0.1:8100`; on
NTFS/fuse mounts also `UV_LINK_MODE=copy`.

## What your agent can do

| Tool | Purpose | Costs compute units? |
| --- | --- | --- |
| `list_adapters`, `get_adapter_schema` | Which model types exist and every field each accepts | No |
| `list_categories` | Hugging Face categories and which ones can run; models carry a `task` and `tags` | No |
| `list_models`, `get_model` | What's configured now | No |
| `list_templates` | Built-in and your own templates | No |
| `inspect_hf_repo` | Read a Hugging Face repo's file list (no download) and suggest a config | No |
| `validate_model` | Check a config: schema, GPU policy, repos/files/globs, download size | No |
| `add_model`, `update_model` | Save a config. **Dry run by default**; pass `dry_run=false` to save | No |
| `add_from_template` | Add from a template, with optional overrides (e.g. extra LoRAs) | No |
| `set_model_defaults` | Default steps, guidance, temperature, … | No |
| `delete_model` | Remove a model (needs `confirm=true`; downloaded files stay in Drive) | No |
| `get_runtime_status` | Is a GPU running, which model, compute-unit balance | No |
| `start_gpu`, `stop_gpu` | Boot a Colab GPU with a model / stop all GPUs | **Yes: opt-in only** |

## Safety

- **Starting and stopping GPUs is off by default.** Booting a GPU spends compute units. Turn on
  *Settings → "Allow AI agents (MCP) to start and stop GPUs"* to let your agent use `start_gpu` / `stop_gpu`.
  The setting is checked on every call, so switching it off takes effect immediately.
- **A100 and H100 are always refused** by the registry policy, whatever the agent asks.
- **Saving is explicit.** `add_model` / `update_model` / `add_from_template` only validate unless the agent
  passes `dry_run=false`, so an agent can show you the final config first. `delete_model` needs `confirm=true`.
- **Nothing is downloaded when adding a model.** Weights are fetched on the Colab VM the first time the model
  loads. Agents can't read your chats, media or Hugging Face token through this server.

## Agents without MCP

Any agent that can run shell commands can use the same API directly (gateway default `http://127.0.0.1:8100`):

```bash
curl -s localhost:8100/api/adapters                       # model types and their fields
curl -s -X POST localhost:8100/api/hf/inspect -H 'content-type: application/json' \
     -d '{"repo_id": "org/Model-GGUF"}'                    # suggested config
curl -s -X POST localhost:8100/api/models/validate -H 'content-type: application/json' \
     -d '{"config": {...}}'                                # validate
curl -s -X POST localhost:8100/api/models -H 'content-type: application/json' -d '{...}'   # save
```

or edit `data/registry.yaml` and restart Lumen Bench (see `docs/ADDING_MODELS.md`).
