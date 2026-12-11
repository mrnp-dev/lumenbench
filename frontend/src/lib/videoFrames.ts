/** Grab a still frame from a (same-origin) video URL in the browser, as a PNG blob. */

function waitFor(el: HTMLVideoElement, event: string, timeoutMs: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      cleanup();
      reject(new Error(`Timed out waiting for video ${event}.`));
    }, timeoutMs);
    const onOk = () => {
      cleanup();
      resolve();
    };
    const onErr = () => {
      cleanup();
      reject(new Error("The video could not be decoded in this browser."));
    };
    const cleanup = () => {
      window.clearTimeout(timer);
      el.removeEventListener(event, onOk);
      el.removeEventListener("error", onErr);
    };
    el.addEventListener(event, onOk, { once: true });
    el.addEventListener("error", onErr, { once: true });
  });
}

/**
 * Returns the last frame of the video. Seeks slightly before the end, since seeking exactly to
 * `duration` can yield a blank frame in some browsers.
 */
export interface VideoFrame {
  blob: Blob;
  width: number;
  height: number;
}

export async function extractLastFrame(url: string, timeoutMs = 20000): Promise<VideoFrame> {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;
  try {
    await waitFor(video, "loadeddata", timeoutMs);
    const duration = Number.isFinite(video.duration) ? video.duration : 0;
    const target = Math.max(0, duration - 0.04);
    if (target > 0) {
      const seeked = waitFor(video, "seeked", timeoutMs);
      video.currentTime = target;
      await seeked;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx || !canvas.width || !canvas.height) {
      throw new Error("Could not read the video frame.");
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!blob) throw new Error("Could not encode the last frame.");
    return { blob, width: canvas.width, height: canvas.height };
  } finally {
    video.removeAttribute("src");
    video.load();
  }
}
