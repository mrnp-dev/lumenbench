"""Application settings and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and repo `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(_default_repo_root() / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    repo_root: Path = Field(default_factory=_default_repo_root)

    # CLI & auth
    colab_bin: str = "colab"
    ssh_bin: str = "ssh"
    colab_auth_mode: Literal["oauth2", "adc"] = "oauth2"
    hf_token: str | None = None

    # Networking
    gateway_host: str = "127.0.0.1"
    gateway_port: int = 8100
    worker_local_port: int = 8288
    worker_remote_port: int = 8188

    # Background intervals
    session_reconcile_interval_sec: float = 30.0
    usage_poll_interval_sec: float = 60.0
    idle_check_interval_sec: float = 5.0
    tunnel_health_interval_sec: float = 10.0

    # Optional path overrides (mainly for tests)
    registry_path_override: Path | None = None
    data_dir_override: Path | None = None
    worker_dir_override: Path | None = None

    @property
    def registry_path(self) -> Path:
        # Your models live under data/ (gitignored), seeded from models/registry.example.yaml.
        return self.registry_path_override or (self.data_dir / "registry.yaml")

    @property
    def registry_template_path(self) -> Path:
        return self.repo_root / "models" / "registry.example.yaml"

    @property
    def legacy_registry_path(self) -> Path:
        """Pre-data/ location; migrated automatically so upgrades keep existing models."""
        return self.repo_root / "models" / "registry.yaml"

    @property
    def worker_dir(self) -> Path:
        return self.worker_dir_override or (self.repo_root / "worker")

    @property
    def data_dir(self) -> Path:
        return self.data_dir_override or (self.repo_root / "data")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def worker_base_url(self) -> str:
        return f"http://127.0.0.1:{self.worker_local_port}"
