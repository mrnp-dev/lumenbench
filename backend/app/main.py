"""FastAPI Local Gateway application entrypoint."""

from __future__ import annotations

from typing import Any

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.colab_manager import ColabManager
from app.config import Settings
from app.db import Database
from app.hf_inspect import HttpHFClient
from app.templates_store import TemplateStore
from app.generation import cancel_background, resume_pending_generations, spawn
from app.media_store import MediaStore
from app.model_registry import ModelRegistry, ensure_registry_file
from app.routes import cache, conversations, media, model_tools, models, openai_compat, runtime, settings as settings_route
from app.runtime_orchestrator import RuntimeOrchestrator
from app.tunnel_manager import TunnelManager


def create_app(
    *,
    settings: Settings | None = None,
    colab_manager: ColabManager | None = None,
    tunnel_manager: TunnelManager | None = None,
    tunnel_factory: Callable[[int], TunnelManager] | None = None,
    worker_client_factory: Callable[..., httpx.AsyncClient] | None = None,
    start_background: bool = True,
    hf_client: Any = None,
) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        cfg.media_dir.mkdir(parents=True, exist_ok=True)
        cfg.log_dir.mkdir(parents=True, exist_ok=True)

        db = Database(cfg.db_path)
        await db.connect()

        if cfg.registry_path_override is None:
            ensure_registry_file(cfg.registry_path, cfg.registry_template_path, cfg.legacy_registry_path)
        registry = ModelRegistry(cfg.registry_path)
        media_store = MediaStore(cfg.media_dir, db)
        orchestrator = RuntimeOrchestrator(
            settings=cfg,
            registry=registry,
            db=db,
            colab_manager=colab_manager,
            tunnel_manager=tunnel_manager,
            tunnel_factory=tunnel_factory,
            worker_client_factory=worker_client_factory,
        )

        app.state.settings = cfg
        app.state.db = db
        app.state.registry = registry
        app.state.media_store = media_store
        app.state.orchestrator = orchestrator
        app.state.hf_client = hf_client or HttpHFClient(token=cfg.hf_token)
        app.state.template_store = TemplateStore(
            cfg.repo_root / "models" / "templates", cfg.data_dir / "templates"
        )

        if start_background:
            await orchestrator.start_background_tasks()
            # Finish generations that were in flight when the previous gateway process stopped.
            spawn(resume_pending_generations(app.state))

        try:
            yield
        finally:
            # Cancel in-flight generations first: their pending rows survive for the next start.
            await cancel_background()
            await orchestrator.shutdown()
            await db.close()

    app = FastAPI(
        title="Lumen Bench — Local Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5174",
            "http://localhost:5174",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(models.router)
    app.include_router(model_tools.router)
    app.include_router(runtime.router)
    app.include_router(conversations.router)
    app.include_router(media.router)
    app.include_router(cache.router)
    app.include_router(settings_route.router)
    app.include_router(openai_compat.router)

    @app.get("/health")
    async def gateway_health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
