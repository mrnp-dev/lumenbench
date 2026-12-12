import type { CategoryCatalog, ModelConfig } from "../types";
import { taskIdOf } from "./categories";

export type AttachmentKind = "image" | "audio";

const IMAGE_ACCEPT = "image/png,image/jpeg,image/webp";
const VIDEO_ACCEPT = "video/mp4,video/webm,video/quicktime";
const AUDIO_ACCEPT = "audio/wav,audio/mpeg,audio/flac,audio/ogg,audio/mp4,audio/x-m4a,audio/webm,.wav,.mp3,.flac,.ogg,.m4a";

export const mediaKind = (mime: string): string => mime.split("/")[0];

export function acceptsImages(model: ModelConfig | undefined): boolean {
  return Boolean(model?.capabilities.supports_images_in);
}

export function acceptsAudio(model: ModelConfig | undefined): boolean {
  return Boolean(model?.capabilities.supports_audio_in);
}

/** How many files one message can carry (task models take exactly one image or audio file). */
export function attachmentLimit(model: ModelConfig | undefined): number {
  if (!model) return 0;
  if (model.capabilities.supports_images_in) return model.capabilities.max_images_in;
  return model.capabilities.supports_audio_in ? 1 : 0;
}

/** The file picker filter. Image models also take videos (sent as their last frame or as video). */
export function acceptAttribute(model: ModelConfig | undefined): string {
  const parts: string[] = [];
  if (acceptsImages(model)) parts.push(IMAGE_ACCEPT, ...(model?.modality === "task_pipeline" ? [] : [VIDEO_ACCEPT]));
  if (acceptsAudio(model)) parts.push(AUDIO_ACCEPT);
  return parts.join(",");
}

export interface InputNeeds {
  /** Attachment kinds the model refuses to run without. */
  required: AttachmentKind[];
  needsPrompt: boolean;
  hint: string | null;
}

/** What a message must contain for this model. Task models say so per category; others are free-form. */
export function inputNeeds(model: ModelConfig | undefined, catalog: CategoryCatalog | null): InputNeeds {
  if (!model) return { required: [], needsPrompt: false, hint: null };
  if (model.modality === "image_edit" || model.modality === "image_to_video") {
    return { required: ["image"], needsPrompt: false, hint: null };
  }
  if (model.modality === "task_pipeline") {
    const io = catalog?.tasks.find((t) => t.id === taskIdOf(model))?.io;
    if (io) return { required: io.inputs, needsPrompt: io.needs_prompt, hint: io.hint };
  }
  return { required: [], needsPrompt: false, hint: null };
}

/** The first required attachment kind that is not attached yet, if any. */
export function missingAttachment(needs: InputNeeds, attached: { mime_type: string }[]): AttachmentKind | null {
  const kinds = new Set(attached.map((a) => mediaKind(a.mime_type)));
  return needs.required.find((k) => !kinds.has(k)) ?? null;
}
