export const stepMs = 200;

export type Replay = {
  read: (timeMs: number) => Promise<string>;
  durationMs: number;
};

function wait(media: HTMLMediaElement, event: string, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const timeout = setTimeout(fail, 15000);
    function done() {
      cleanup();
      resolve();
    }
    function fail() {
      cleanup();
      reject(new Error("decode"));
    }
    function cleanup() {
      clearTimeout(timeout);
      signal.removeEventListener("abort", fail);
      media.removeEventListener(event, done);
      media.removeEventListener("error", fail);
    }
    signal.addEventListener("abort", fail);
    media.addEventListener(event, done);
    media.addEventListener("error", fail);
  });
}

function encode(
  media: HTMLImageElement | HTMLVideoElement,
  width: number,
  height: number,
) {
  const scale = Math.min(1, 960 / Math.max(width, height));
  if (Math.min(width, height) * scale < 64) throw new Error("resolution");
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const context = canvas.getContext("2d");
  if (!context) throw new Error("canvas");
  context.drawImage(media, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.91).split(",")[1];
}

// Blob URLs stay in this document. Only the sampled RGB frames cross the API.
export async function openReplay(
  file: File,
  signal: AbortSignal,
): Promise<Replay> {
  const isImage = ["image/jpeg", "image/png"].includes(file.type);
  if (!isImage && !["video/mp4", "video/webm"].includes(file.type))
    throw new Error("type");
  const url = URL.createObjectURL(file);
  signal.addEventListener("abort", () => URL.revokeObjectURL(url), {
    once: true,
  });
  if (isImage) {
    const image = new Image();
    image.src = url;
    await image.decode();
    signal.throwIfAborted();
    const rgb = encode(image, image.naturalWidth, image.naturalHeight);
    return { durationMs: 0, read: async () => rgb };
  }
  const video = document.createElement("video");
  video.muted = true;
  video.preload = "auto";
  signal.addEventListener(
    "abort",
    () => {
      video.removeAttribute("src");
      video.load();
    },
    { once: true },
  );
  const ready = wait(video, "loadeddata", signal);
  video.src = url;
  await ready;
  if (!Number.isFinite(video.duration) || video.duration <= 0)
    throw new Error("duration");
  return {
    durationMs: video.duration * 1000,
    async read(timeMs) {
      signal.throwIfAborted();
      if (timeMs > 0) {
        const ready = wait(video, "seeked", signal);
        video.currentTime = timeMs / 1000;
        await ready;
      }
      return encode(video, video.videoWidth, video.videoHeight);
    },
  };
}
