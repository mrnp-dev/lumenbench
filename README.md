# Lumen Bench

[![CI](https://github.com/mrnp-dev/lumenbench/actions/workflows/ci.yml/badge.svg)](https://github.com/mrnp-dev/lumenbench/actions/workflows/ci.yml)

**Run your own image, video, and chat models on Google Colab GPUs, from a private local web app.**

Lumen Bench is a local web UI and gateway that boots a Google Colab GPU only when you need it,
loads the model you pick, and shuts the GPU down when you go idle. You bring the models (any
supported model from Hugging Face); Lumen Bench handles provisioning, caching, tunnels, and the UI.

> Lumen Bench is an independent project. It is not affiliated with or endorsed by Google.

## Highlights

- **Bring your own models.** Ships empty. Add models in the app (from a Hugging Face repo or a
  template), with your AI agent (MCP), or in `data/registry.yaml`. Supported families: Qwen-Image-Edit-style diffusers pipelines (image
  edit), Wan 2.2 image-to-video, GGUF chat models via `llama.cpp` (including image/video input), and a
  generic Hugging Face runner for 24 categories (speech recognition and synthesis, classification,
  detection, segmentation, depth, captioning, summarization, translation, embeddings, document and visual
  question answering, safetensors text models).
- **Categories and tags.** Every model has a Hugging Face category (all 52 are listed) and your own tags;
  search and filter the model menu by them. 29 categories can run today; repos in the others are
  recognised and explained instead of failing mysteriously.
- **Guided first run.** An interactive tour dims and blurs the page and highlights the real controls: the
  model menu, adding a first model (optional), booting and stopping the GPU, compute units, the message box,
  parameters, Artifacts and the tools. It opens on your first visit; reopen it from the help button in the sidebar.
- **Pay only while it runs.** Opening the app costs nothing. A GPU boots on your first message (or
  **Boot GPU**) and an idle watchdog stops it after 15 minutes (configurable).
- **One model in VRAM at a time.** Switching models on the same GPU hot-swaps inside the running VM.
- **Private by design.** No public URLs, ngrok or Cloudflare tunnels: the local gateway
  (`127.0.0.1:8100`) talks to the Colab worker over `colab ssh` port forwarding only.
- **Survives interruptions.** Reloading or closing the tab never cancels work, and restarting the
  app re-attaches to the running VM and finishes in-flight generations.
- **Cost guardrails.** A100/H100 are blocked by default; L4, G4 and T4 are allowed, with automatic
  L4 → T4 fallback when capacity is short.
- **Fast reloads.** Model files are fetched from Hugging Face (with a Google Drive copy as fallback)
  and kept on the VM's local disk while it runs.

## Requirements

- A Google Colab account with compute units (e.g. Colab Pro / Pay As You Go).
- The Colab CLI ([`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)), installed
  with `uv tool install google-colab-cli` and logged in (`colab sessions` should work).
- OpenSSH client, Python 3.11+ with [`uv`](https://docs.astral.sh/uv/), Node.js 20+ with `npm`.
- Optional: a Hugging Face token in `.env` (`HF_TOKEN=...`) for gated models.

## Quickstart

```bash
git clone https://github.com/mrnp-dev/lumenbench.git && cd lumenbench
cp .env.example .env                       # optional: HF_TOKEN for gated repos

cd backend && uv sync --extra dev && cd ..   # on NTFS/fuse mounts prefix with UV_LINK_MODE=copy
cd frontend && npm install && cd ..

bash scripts/install-cli.sh                # installs `lumenbench` into ~/.local/bin
lumenbench --open                          # gateway on :8100, web UI on http://127.0.0.1:5174
```

Then follow the in-app tour (it opens on your first visit) and add your first model from the start screen.

### Commands

| Command | What it does |
| --- | --- |
| `lumenbench` / `lumenbench start` | Start the gateway and web UI (stable: restart it yourself to pick up code changes) |
| `lumenbench dev` | Same, but the gateway auto-restarts on backend code changes (interrupts in-flight work) |
| `lumenbench status` | Show runtime state, Colab sessions and compute-unit balance |
| `lumenbench stop` | Stop the runtime and all Lumen Bench Colab VMs |
| `lumenbench mcp-config` | Print MCP setup for Claude Code, Codex and Antigravity |
| `lumenbench test` | Offline lint, tests and type check (uses no compute units) |

## Adding models

- **In the app:** *Add a model* on the start screen or in the model menu.
- **With your AI agent:** connect the Lumen Bench MCP server (Claude Code, Codex, Antigravity, or any
  MCP client) and ask it to add a model. Run `lumenbench mcp-config` for ready-to-paste setup; see
  `docs/MCP.md`.
- **By hand:** edit `data/registry.yaml`; see `docs/ADDING_MODELS.md`.

Your models, chats, generated media and settings live in `data/` (gitignored), so updating Lumen
Bench never touches them.

## Documentation

- [Adding models](docs/ADDING_MODELS.md): the app, templates, and the registry file
- [Connect your AI agent (MCP)](docs/MCP.md): tools, setup for Claude Code / Codex / Antigravity, safety
- [Architecture](docs/ARCHITECTURE.md): how the gateway, tunnel, worker and caches fit together
- [HTTP API](docs/API.md): gateway endpoints, SSE events, OpenAI-compatible `/v1`
- [Categories and tags](docs/CATEGORIES.md): Hugging Face categories, which ones can run, adding a runner
- [Model types and adding one](docs/ADAPTERS.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Costs and responsibility

Colab compute units cost money. Lumen Bench stops idle GPUs and blocks the most expensive GPU types
by default, but you are responsible for your Colab usage and for following
[Colab's terms](https://research.google.com/colaboratory/faq.html). Models you download carry their
own licenses; check each model and LoRA before use.

## License

[MIT](LICENSE)
