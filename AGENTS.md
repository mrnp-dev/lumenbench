# Lumen Bench: Rules for AI Coding Agents

## Cost safety (zero compute units while developing)
- Never configure or provision `A100` or `H100`. The registry policy blocks them
  (`blocked_gpus`); keep it that way unless the user explicitly asks.
- Never run billable `colab new` / `colab exec` or destructive `colab stop` from tests, builds or
  scripts. Respect Colab VMs the user may already be running; `colab sessions` is read-only and fine.
- Verify changes offline:
  - `lumenbench test` (ruff `--select E,F,W --ignore E501`, `pytest`, `npx tsc --noEmit`). It runs
    against the checkout the `lumenbench` script lives in; inside another worktree run
    `cd backend && uv run pytest ../backend/tests ../worker/tests` instead.
  - `cd frontend && npm run build`

## Don't disturb a running app
- `lumenbench dev` restarts the gateway on any write under `backend/app` (branch switch, stash,
  edit), interrupting in-flight work. While the user runs the app, do git and file work in a
  separate `git worktree`, never in their running checkout, and push to a feature branch until asked
  to merge.

## Environment notes
- On NTFS/fuse mounts prefix `uv` commands with `UV_LINK_MODE=copy` (hardlinks fail) and ignore
  `EXE002` (no POSIX execute bits).

## Runtime invariants
- Each conversation (multi-VM mode) owns an isolated `ManagedSession` in
  `backend/app/runtime_orchestrator.py`: Colab session `lumenbench-<conv8>-<gpu>`, a local tunnel port
  in `8288`–`8337`, its own `IdleWatchdog` and transition lock. Shared mode uses one `default`
  session.
- When recycling a VM for another GPU tier (`gpu_tier_switch`), call
  `_teardown_session(..., remove_from_pool=False)` so the session stays tracked.
- In mocked multi-VM tests always pass a `tunnel_factory`, so no test spawns real `ssh`/`colab`.
- Spawn subprocesses that talk to Colab with `start_new_session=True` and stop them with
  `app.proc_utils.terminate_process_group`, so proxy children never leak.

See `.agents/skills/lumenbench-ops/SKILL.md` for the operations runbook.

## Helping a user set up models
- Prefer the Lumen Bench MCP server (`docs/MCP.md`; `lumenbench mcp-config` prints the setup). Without
  it, use the gateway API (`/api/adapters`, `/api/hf/inspect`, `/api/models/validate`, `/api/models`) or
  edit `data/registry.yaml` (`docs/ADDING_MODELS.md`).
- Validate first and show the user the final config before saving. Only boot or stop GPUs if the user
  asked for it; it spends compute units.
