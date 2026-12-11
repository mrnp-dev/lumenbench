"""Model templates: built-in ones ship in models/templates/, yours live in data/templates/.

A template is a ready-to-use model config plus a name and description. Using one pre-fills the
Add Model form; saving any model as a template writes a YAML file you can share or re-import.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


class TemplateError(ValueError):
    pass


class TemplateStore:
    def __init__(self, builtin_dir: Path, user_dir: Path) -> None:
        self.builtin_dir = builtin_dir
        self.user_dir = user_dir

    @staticmethod
    def _load(path: Path, builtin: bool) -> dict[str, Any] | None:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            return None
        meta = data.get("template") or {}
        model = data.get("model")
        if not isinstance(model, dict):
            return None
        return {
            "id": str(meta.get("id") or path.stem),
            "name": str(meta.get("name") or model.get("name") or path.stem),
            "description": str(meta.get("description") or ""),
            "builtin": builtin,
            "model": model,
        }

    def list(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for directory, builtin in ((self.builtin_dir, True), (self.user_dir, False)):
            if directory.is_dir():
                for path in sorted(directory.glob("*.yaml")):
                    item = self._load(path, builtin)
                    if item is not None:
                        out.append(item)
        return out

    def get(self, template_id: str) -> dict[str, Any] | None:
        return next((t for t in self.list() if t["id"] == template_id), None)

    def save(self, template_id: str, name: str, description: str, model: dict[str, Any]) -> dict[str, Any]:
        if not _ID_RE.match(template_id):
            raise TemplateError("Template id must be lowercase letters, digits and dashes.")
        if (self.builtin_dir / f"{template_id}.yaml").exists():
            raise TemplateError(f"'{template_id}' is a built-in template; pick another id.")
        self.user_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "template": {"id": template_id, "name": name, "description": description},
            "model": model,
        }
        path = self.user_dir / f"{template_id}.yaml"
        path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return {"id": template_id, "name": name, "description": description, "builtin": False, "model": model}

    def delete(self, template_id: str) -> bool:
        if not _ID_RE.match(template_id):
            return False
        if (self.builtin_dir / f"{template_id}.yaml").exists():
            raise TemplateError("Built-in templates can't be deleted.")
        path = self.user_dir / f"{template_id}.yaml"
        if not path.exists():
            return False
        path.unlink()
        return True
