import { useEffect, useState } from "react";
import { api } from "../api";
import type { CategoryCatalog, CategoryTask, ModelConfig } from "../types";

let cached: Promise<CategoryCatalog> | null = null;

/** Loaded once per page; the catalog only changes when Lumen Bench itself is updated. */
export function loadCategories(): Promise<CategoryCatalog> {
  if (!cached) {
    cached = api.getCategories().catch((err) => {
      cached = null; // let a later call retry
      throw err;
    });
  }
  return cached;
}

export function useCategories(): CategoryCatalog | null {
  const [catalog, setCatalog] = useState<CategoryCatalog | null>(null);
  useEffect(() => {
    let alive = true;
    loadCategories().then((c) => alive && setCatalog(c)).catch(() => undefined);
    return () => {
      alive = false;
    };
  }, []);
  return catalog;
}

const FALLBACK_TASK: Record<ModelConfig["modality"], string> = {
  text_chat: "text-generation",
  multimodal_chat: "image-text-to-text",
  image_edit: "image-to-image",
  image_to_video: "image-to-video",
  task_pipeline: "text-generation", // a task model always has its own task; this is only a display fallback
};

export function defaultTaskForModality(modality: ModelConfig["modality"]): string {
  return FALLBACK_TASK[modality];
}

/** The task a model belongs to: its own, or the one implied by its modality. */
export function taskIdOf(model: Pick<ModelConfig, "task" | "modality">): string {
  return model.task || FALLBACK_TASK[model.modality];
}

export function prettyTask(id: string, catalog: CategoryCatalog | null): string {
  const hit = catalog?.tasks.find((t) => t.id === id);
  if (hit) return hit.label;
  return id.replace(/-/g, " ").replace(/^./, (c) => c.toUpperCase());
}

export function domainOfTask(id: string, catalog: CategoryCatalog | null): string | undefined {
  return catalog?.tasks.find((t) => t.id === id)?.domain;
}

export function tasksByDomain(catalog: CategoryCatalog): { id: string; label: string; tasks: CategoryTask[] }[] {
  return catalog.domains
    .map((d) => ({ ...d, tasks: catalog.tasks.filter((t) => t.domain === d.id) }))
    .filter((d) => d.tasks.length > 0);
}
