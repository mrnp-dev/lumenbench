export type RuntimeState =
  | "STOPPED"
  | "PROVISIONING"
  | "AWAITING_DRIVE_AUTH"
  | "BOOTSTRAPPING"
  | "IDLE_NO_MODEL"
  | "STAGING_MODEL"
  | "LOADING_MODEL"
  | "READY"
  | "GENERATING"
  | "UNLOADING"
  | "STOPPING"
  | "ERROR";

export interface RegistryPolicy {
  allowed_gpus: string[];
  blocked_gpus: string[];
  default_idle_timeout_minutes: number;
  drive_cache_root: string;
  nvme_cache_root: string;
  prefer_nvme_staging: boolean;
}

export interface LoraConfig {
  id: string;
  repo_id: string;
  weight_name?: string | null;
  scale: number;
  label?: string | null;
  scale_param?: string | null;
  toggle_param?: string | null;
  preset?: Record<string, unknown>;
  preset_off?: Record<string, unknown>;
  target?: string | null;
}

export const isVideoMime = (mime: string | null | undefined): boolean => Boolean(mime && mime.startsWith("video/"));

export const isAudioMime = (mime: string | null | undefined): boolean => Boolean(mime && mime.startsWith("audio/"));

export const mediaExt = (mime: string | null | undefined): string => {
  if (mime === "video/mp4") return "mp4";
  if (mime === "audio/wav") return "wav";
  if (mime === "audio/mpeg") return "mp3";
  if (mime === "audio/flac") return "flac";
  if (mime === "audio/ogg") return "ogg";
  if (mime === "audio/mp4") return "m4a";
  if (mime === "audio/webm") return "webm";
  if (mime === "image/jpeg") return "jpg";
  if (mime === "image/webp") return "webp";
  return "png";
};

export interface ComponentConfig {
  id: string;
  repo_id: string;
  revision?: string;
  allow_patterns?: string[] | null;
}

export interface ModelSource {
  repo_id: string;
  revision?: string;
  allow_patterns?: string[] | null;
  entry_model_glob?: string | null;
  mmproj_glob?: string | null;
  loras?: LoraConfig[];
  components?: ComponentConfig[];
}

export interface ModelCapabilities {
  supports_streaming: boolean;
  supports_progress_steps: boolean;
  supports_images_in: boolean;
  max_images_in: number;
  /** The model watches uploaded videos itself; otherwise videos are attached as their last frame. */
  supports_video_in?: boolean;
  supports_images_out: boolean;
  supports_audio_in?: boolean;
  supports_audio_out?: boolean;
  supports_system_prompt: boolean;
}

export interface ModelConfig {
  id: string;
  name: string;
  description: string;
  adapter: string;
  modality: "image_edit" | "image_to_video" | "multimodal_chat" | "text_chat" | "task_pipeline";
  /** Hugging Face category (pipeline tag), e.g. "text-generation". */
  task?: string | null;
  tags?: string[];
  gpu: string;
  fallback_gpus?: string[];
  high_mem: boolean;
  quantization?: string | null;
  estimated_vram_gb?: number | null;
  estimated_disk_gb?: number | null;
  source: ModelSource;
  runtime_args: Record<string, unknown>;
  defaults: Record<string, unknown>;
  /** Registry defaults before the user's saved defaults were applied. */
  factory_defaults?: Record<string, unknown>;
  has_user_defaults?: boolean;
  capabilities: ModelCapabilities;
  drive_cached: boolean;
}

export interface ModelsListResponse {
  active_model_id: string | null;
  active_model_ids: string[];
  policy: RegistryPolicy;
  models: ModelConfig[];
}

export interface UsageInfo {
  balance_cu: number | null;
  burn_rate_cu_per_hour: number | null;
  active_assignments: number | null;
  last_checked_at: string | null;
  alert_triggered: boolean;
}

export type VMMode = "shared_vm" | "multi_vm";

export interface RuntimeSessionStatus {
  conversation_id: string;
  state: RuntimeState;
  session_name: string | null;
  gpu: string | null;
  active_model_id: string | null;
  local_port: number | null;
  drive_mounted: boolean;
  drive_auth_url: string | null;
  tunnel_connected: boolean;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  ram_used_mb: number | null;
  ram_total_mb: number | null;
  idle_timeout_minutes: number;
  idle_seconds_remaining: number | null;
  stage_message: string | null;
  stage_progress: number | null;
  last_error: string | null;
}

export interface RuntimeStatus {
  state: RuntimeState;
  conversation_id: string | null;
  session_name: string | null;
  gpu: string | null;
  active_model_id: string | null;
  drive_mounted: boolean;
  drive_auth_url: string | null;
  tunnel_connected: boolean;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  ram_used_mb: number | null;
  ram_total_mb: number | null;
  idle_timeout_minutes: number;
  idle_seconds_remaining: number | null;
  stage_message: string | null;
  stage_progress: number | null;
  usage: UsageInfo;
  last_error: string | null;
  sessions: Record<string, RuntimeSessionStatus>;
  active_vm_count: number;
  max_concurrent_vms: number;
  vm_mode: VMMode;
}

export interface MediaAsset {
  id: string;
  role: "input" | "output";
  mime_type: string;
  url: string;
  width: number | null;
  height: number | null;
  size_bytes: number;
  created_at: string;
  /** Set when this image is a frame grabbed from a video (the model gets the frame, not the video). */
  source_video_id?: string | null;
}

export type ArtifactCategory = "uploaded" | "generated";

export interface Artifact extends MediaAsset {
  category: ArtifactCategory;
  conversation_id: string | null;
  conversation_title: string | null;
  conversation_exists: boolean;
  model_id: string | null;
  prompt: string | null;
  seed: number | null;
  params: Record<string, unknown>;
  linked_message_count: number;
}

export interface Message {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | "system";
  model_id: string;
  content: string;
  params: Record<string, unknown>;
  metrics: Record<string, unknown>;
  media: MediaAsset[];
  created_at: string;
}

export interface Conversation {
  id: string;
  title: string;
  model_id: string;
  system_prompt: string | null;
  created_at: string;
  updated_at: string;
  messages?: Message[];
}

export interface LogEntry {
  timestamp: string;
  level: string;
  message: string;
}

export interface CachedModelEntry {
  model_id: string;
  drive_bytes: number;
  nvme_bytes: number;
  drive_cached: boolean;
  nvme_staged: boolean;
}

export interface DriveCacheStatus {
  available: boolean;
  drive_mounted: boolean;
  drive_free_gb: number | null;
  drive_total_gb: number | null;
  nvme_free_gb: number | null;
  models: CachedModelEntry[];
  wheelhouses: string[];
  binaries: string[];
  note: string | null;
}

export interface AppSettings {
  idle_timeout_minutes: number;
  cu_alert_threshold: number | null;
  prefer_drive_cache: boolean;
  default_model_id: string | null;
  max_concurrent_vms: number;
  vm_mode: VMMode;
  allow_gpu_fallback: boolean;
  agent_gpu_control: boolean;
  hf_token_configured: boolean;
}

export interface StreamCallbacks {
  onStatus?: (data: {
    state: RuntimeState;
    message: string;
    progress?: number | null;
    drive_auth_url?: string | null;
  }) => void;
  onProgress?: (data: { step: number; total_steps: number; percent: number }) => void;
  onToken?: (data: { text: string }) => void;
  onImage?: (data: {
    media_id: string;
    url: string;
    width: number;
    height: number;
    seed?: number | null;
  }) => void;
  onDone?: (data: {
    message_id: string;
    elapsed_ms: number;
    vram_used_mb?: number | null;
  }) => void;
  onError?: (data: { code?: string; message: string; recoverable?: boolean }) => void;
}

/** A generation in flight on the gateway, shared with every open tab via /api/runtime/events. */
export interface GenerationState {
  conversation_id: string;
  model_id: string;
  kind: string;
  started_at: string;
  status: string | null;
  progress: { step: number; total_steps: number; percent: number } | null;
  text: string;
}

// ── Model setup (Add/Edit Model) ────────────────────────────────────────────

export type FieldType = "string" | "int" | "float" | "bool" | "select" | "string_list" | "json" | "gpu" | "tags" | "task";

export interface FieldSpec {
  key: string;
  label: string;
  type: FieldType;
  default?: unknown;
  help?: string;
  options?: string[];
  required?: boolean;
}

export interface AdapterSpec {
  id: string;
  label: string;
  description: string;
  modalities: ModelConfig["modality"][];
  default_gpu: string;
  source_fields: FieldSpec[];
  runtime_fields: FieldSpec[];
  supports_loras: boolean;
  supports_components: boolean;
  default_params: Record<string, unknown>;
}

export interface AdapterCatalog {
  adapters: Record<string, AdapterSpec>;
  common_fields: FieldSpec[];
  lora_fields: FieldSpec[];
  component_fields: FieldSpec[];
}

export interface ModelTemplate {
  id: string;
  name: string;
  description: string;
  builtin: boolean;
  model: Record<string, unknown>;
}

export interface InspectResult {
  repo_id: string;
  exists: boolean;
  gated: boolean;
  kind: "model" | "lora" | "missing" | "unsupported";
  notes: string[];
  total_gb?: number;
  pipeline?: string;
  /** What Hugging Face says the repo is (its pipeline tag) and whether Lumen Bench has a runner for it. */
  hf_task?: string;
  hf_task_label?: string;
  hf_domain?: string;
  hf_domain_label?: string;
  runnable?: boolean;
  library?: string | null;
  quantizations?: string[];
  lora_files?: string[];
  suggestion?: Record<string, unknown>;
}

export interface ValidationResult {
  ok: boolean;
  errors: string[];
  warnings: string[];
  files: { what: string; repo_id: string; files: number; gb: number }[];
  download_gb?: number | null;
}

export interface CategoryTask {
  id: string;
  label: string;
  domain: string;
  /** Present when Lumen Bench can run this category today. */
  runner: { adapter: string; modality: ModelConfig["modality"] } | null;
  /** Every runner that can run it, best first (e.g. GGUF via llama.cpp, or safetensors via transformers). */
  runners: { adapter: string; modality: ModelConfig["modality"] }[];
  /** What a transformers-pipeline model of this category takes and returns (null for other runners). */
  io: { inputs: ("image" | "audio")[]; needs_prompt: boolean; outputs: string[]; hint: string } | null;
}

export interface CategoryCatalog {
  domains: { id: string; label: string }[];
  tasks: CategoryTask[];
  runnable: string[];
}
