import type {
  AdapterCatalog,
  CategoryCatalog,
  AppSettings,
  InspectResult,
  ModelTemplate,
  ValidationResult,
  Artifact,
  Conversation,
  DriveCacheStatus,
  LogEntry,
  MediaAsset,
  ModelConfig,
  ModelsListResponse,
  RuntimeStatus,
  StreamCallbacks,
  UsageInfo,
} from "./types";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ?? JSON.stringify(body);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  getModels: () => reqJson<ModelsListResponse>("/api/models"),

  createModel: (payload: Record<string, unknown>) =>
    reqJson<ModelConfig>("/api/models", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  setModelDefaults: (modelId: string, params: Record<string, unknown>) =>
    reqJson<ModelConfig>(`/api/models/${encodeURIComponent(modelId)}/defaults`, {
      method: "PUT",
      body: JSON.stringify({ params }),
    }),

  resetModelDefaults: (modelId: string) =>
    reqJson<ModelConfig>(`/api/models/${encodeURIComponent(modelId)}/defaults`, {
      method: "DELETE",
    }),

  getAdapters: () => reqJson<AdapterCatalog>("/api/adapters"),

  getCategories: () => reqJson<CategoryCatalog>("/api/categories"),

  inspectRepo: (repoId: string) =>
    reqJson<InspectResult>("/api/hf/inspect", { method: "POST", body: JSON.stringify({ repo_id: repoId }) }),

  validateModel: (config: Record<string, unknown>, editingId?: string | null, checkRemote = true) =>
    reqJson<ValidationResult>("/api/models/validate", {
      method: "POST",
      body: JSON.stringify({ config, editing_id: editingId ?? null, check_remote: checkRemote }),
    }),

  replaceModel: (modelId: string, config: Record<string, unknown>) =>
    reqJson<ModelConfig>(`/api/models/${encodeURIComponent(modelId)}`, {
      method: "PUT",
      body: JSON.stringify(config),
    }),

  exportModel: async (modelId: string): Promise<string> => {
    const res = await fetch(`/api/models/${encodeURIComponent(modelId)}/export`);
    if (!res.ok) throw new Error(`Export failed (HTTP ${res.status}).`);
    return res.text();
  },

  importModel: (yamlText: string, id?: string) =>
    reqJson<ModelConfig>("/api/models/import", { method: "POST", body: JSON.stringify({ yaml: yamlText, id }) }),

  listTemplates: () => reqJson<ModelTemplate[]>("/api/templates"),

  saveTemplate: (payload: { id: string; name: string; description: string; model: Record<string, unknown> }) =>
    reqJson<ModelTemplate>("/api/templates", { method: "POST", body: JSON.stringify(payload) }),

  deleteTemplate: (templateId: string) =>
    reqJson<{ deleted: boolean }>(`/api/templates/${encodeURIComponent(templateId)}`, { method: "DELETE" }),

  deleteModel: (modelId: string) =>
    reqJson<{ deleted: boolean }>(`/api/models/${encodeURIComponent(modelId)}`, {
      method: "DELETE",
    }),

  getRuntimeStatus: (conversationId?: string) =>
    reqJson<RuntimeStatus>(
      conversationId
        ? `/api/runtime/status?conversation_id=${encodeURIComponent(conversationId)}`
        : "/api/runtime/status",
    ),

  startRuntime: (modelId: string, conversationId = "default", useDriveCache = true) =>
    reqJson<{ state: string; conversation_id: string; session_name: string; model_id: string }>(
      "/api/runtime/start",
      {
        method: "POST",
        body: JSON.stringify({
          model_id: modelId,
          conversation_id: conversationId,
          use_drive_cache: useDriveCache,
        }),
      },
    ),

  switchRuntime: (modelId: string, conversationId = "default", useDriveCache = true) =>
    reqJson<{ mode: string; conversation_id: string; from_model: string | null; to_model: string }>(
      "/api/runtime/switch",
      {
        method: "POST",
        body: JSON.stringify({
          model_id: modelId,
          conversation_id: conversationId,
          use_drive_cache: useDriveCache,
        }),
      },
    ),

  stopRuntime: (conversationId?: string | null, all = false) =>
    reqJson<RuntimeStatus>("/api/runtime/stop", {
      method: "POST",
      body: JSON.stringify({
        conversation_id: conversationId ?? null,
        all: all || !conversationId,
      }),
    }),

  completeDriveAuth: (conversationId?: string | null, skipDrive = false) =>
    reqJson<{ accepted: boolean; conversation_id: string | null; skip_drive: boolean }>(
      "/api/runtime/drive-auth/complete",
      {
        method: "POST",
        body: JSON.stringify({
          conversation_id: conversationId ?? null,
          skip_drive: skipDrive,
        }),
      },
    ),

  refreshUsage: () => reqJson<UsageInfo>("/api/runtime/usage"),

  getLogs: () => reqJson<{ logs: LogEntry[] }>("/api/runtime/logs"),

  listConversations: () => reqJson<Conversation[]>("/api/conversations"),

  createConversation: (modelId: string, title = "New Conversation") =>
    reqJson<Conversation>("/api/conversations", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, title }),
    }),

  getConversation: (id: string) =>
    reqJson<Conversation>(`/api/conversations/${encodeURIComponent(id)}`),

  updateConversation: (id: string, patch: { title?: string; model_id?: string }) =>
    reqJson<Conversation>(`/api/conversations/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  deleteConversation: (id: string) =>
    reqJson<{ deleted: boolean }>(`/api/conversations/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),

  cancelGeneration: (convId: string) =>
    reqJson<{ cancelled: boolean }>(`/api/conversations/${encodeURIComponent(convId)}/cancel`, {
      method: "POST",
    }),

  uploadMedia: async (
    file: File,
    size?: { width: number; height: number },
    opts?: { sourceVideoId?: string },
  ): Promise<MediaAsset> => {
    const form = new FormData();
    form.append("file", file);
    if (size) {
      form.append("width", String(size.width));
      form.append("height", String(size.height));
    }
    if (opts?.sourceVideoId) form.append("source_video_id", opts.sourceVideoId);
    const res = await fetch("/api/media/upload", { method: "POST", body: form });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const body = await res.json();
        detail = body.detail ?? detail;
      } catch {
        // ignore
      }
      throw new Error(detail);
    }
    return (await res.json()) as MediaAsset;
  },

  listArtifacts: () => reqJson<Artifact[]>("/api/media"),

  deleteArtifact: (mediaId: string) =>
    reqJson<{ deleted: boolean }>(`/api/media/${encodeURIComponent(mediaId)}`, {
      method: "DELETE",
    }),

  getDriveCache: () => reqJson<DriveCacheStatus>("/api/cache/drive"),

  deleteDriveCacheModel: (modelId: string) =>
    reqJson<{ deleted: boolean }>(`/api/cache/drive/${encodeURIComponent(modelId)}`, {
      method: "DELETE",
    }),

  getSettings: () => reqJson<AppSettings>("/api/settings"),

  patchSettings: (patch: Partial<AppSettings>) =>
    reqJson<AppSettings>("/api/settings", {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
};

export async function sendMessageStream(
  conversationId: string,
  payload: {
    model_id: string;
    content: string;
    input_media_ids: string[];
    params: Record<string, unknown>;
    use_drive_cache: boolean;
    edit_message_id?: string | null;
  },
  callbacks: StreamCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(
    `/api/conversations/${encodeURIComponent(conversationId)}/messages`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    },
  );
  if (!res.ok || !res.body) {
    let detail = res.statusText;
    try {
      const err = await res.json();
      detail = err.detail ?? detail;
    } catch {
      // ignore
    }
    throw new Error(detail || "Stream request failed");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatchEvent = (rawBlock: string) => {
    const lines = rawBlock.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;
    const dataStr = dataLines.join("\n");
    let parsed: unknown = dataStr;
    try {
      parsed = JSON.parse(dataStr);
    } catch {
      // keep raw
    }

    switch (eventName) {
      case "status":
        callbacks.onStatus?.(parsed as never);
        break;
      case "progress":
        callbacks.onProgress?.(parsed as never);
        break;
      case "token":
        callbacks.onToken?.(parsed as never);
        break;
      case "image":
        callbacks.onImage?.(parsed as never);
        break;
      case "done":
        callbacks.onDone?.(parsed as never);
        break;
      case "error":
        callbacks.onError?.(parsed as never);
        break;
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let sepIdx = buffer.indexOf("\n\n");
    while (sepIdx !== -1) {
      const block = buffer.slice(0, sepIdx).trim();
      buffer = buffer.slice(sepIdx + 2);
      if (block) dispatchEvent(block);
      sepIdx = buffer.indexOf("\n\n");
    }
  }
  if (buffer.trim()) {
    dispatchEvent(buffer.trim());
  }
}
