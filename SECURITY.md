# Security

## Design

- The gateway binds to `127.0.0.1:8100` and the web UI to `127.0.0.1:5174`; neither is meant to be
  exposed to a network. Do not put them behind a public proxy without adding authentication.
- The Colab worker binds to `127.0.0.1` on the VM and is reached only through `colab ssh` port
  forwarding. No public URLs or third-party tunnels are used.
- A Hugging Face token (`HF_TOKEN` in `.env`) is passed to the VM in memory for downloads and is not
  written to logs. `.env` and `data/` are gitignored.
- Model downloads run code paths from third-party libraries (diffusers, transformers, llama.cpp);
  only add models from sources you trust.

## Reporting a vulnerability

Please report security issues privately via GitHub's **Security → Report a vulnerability** on this
repository rather than in a public issue. Include steps to reproduce and the affected version or
commit. You should get a response within a few days.
