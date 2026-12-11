# Contributing

Thanks for helping. Lumen Bench spends real money when it runs, so contributions follow a few rules.

- **No compute units in tests.** Tests and CI must never start real Colab VMs, GPUs or downloads. Use the mock
  adapter, fake Colab manager and fake Hugging Face client already used in `backend/tests` and `worker/tests`.
- **Checks:** `lumenbench test` (ruff `--select E,F,W --ignore E501`, pytest, `tsc --noEmit`) and
  `cd frontend && npm run build`. CI runs the same.
- **Adding a model type:** see `docs/ADAPTERS.md`. Adding a *model* needs no code: use the app, MCP or the registry
  (`docs/ADDING_MODELS.md`).
- **Don't disturb a running app:** `lumenbench dev` restarts the gateway on any change under `backend/app`. If you
  are working while an app is running, use a separate `git worktree`.
- **Keep GPU guardrails:** `A100`/`H100` stay blocked by default.
- Please don't add models (names, repos, LoRAs) to the shipped templates unless they are broadly useful and
  clearly licensed for this use.
