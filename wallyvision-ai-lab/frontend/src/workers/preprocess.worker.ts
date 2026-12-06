/// <reference lib="webworker" />
/** Non-blocking local image decode / thumbnail / colour fingerprint worker. */
export interface PreprocessRequest {
  id: string;
  buffer: ArrayBuffer;
  type: string;
  maxWidth: number;
}

export interface PreprocessResponse {
  id: string;
  ok: boolean;
  width?: number;
  height?: number;
  dataUrl?: string;
  fingerprint?: number[];
  error?: string;
}

self.onmessage = async (event: MessageEvent<PreprocessRequest>) => {
  const { id, buffer, type, maxWidth } = event.data;
  try {
    const blob = new Blob([buffer], { type });
    const bitmap = await createImageBitmap(blob);
    const scale = Math.min(1, maxWidth / bitmap.width);
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("OffscreenCanvas 2D no disponible");
    ctx.drawImage(bitmap, 0, 0, width, height);
    const data = ctx.getImageData(0, 0, width, height).data;
    const bins = new Array(12).fill(0);
    let r = 0;
    let g = 0;
    let b = 0;
    const stride = Math.max(1, Math.floor((width * height) / 8000));
    let n = 0;
    for (let pixel = 0; pixel < width * height; pixel += stride) {
      const i = pixel * 4;
      const rr = data[i];
      const gg = data[i + 1];
      const bb = data[i + 2];
      r += rr;
      g += gg;
      b += bb;
      const max = Math.max(rr, gg, bb);
      const min = Math.min(rr, gg, bb);
      const value = max / 255;
      bins[Math.min(3, Math.floor(value * 4)) + Math.min(8, Math.floor((rr + gg + bb) / 96))]++;
      n++;
    }
    const blobOut = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.84 });
    const dataUrl = await new Promise<string>((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.readAsDataURL(blobOut);
    });
    const response: PreprocessResponse = {
      id,
      ok: true,
      width: bitmap.width,
      height: bitmap.height,
      dataUrl,
      fingerprint: [r / n / 255, g / n / 255, b / n / 255, ...bins.slice(0, 9).map((v) => v / Math.max(1, n))],
    };
    bitmap.close();
    self.postMessage(response);
  } catch (error) {
    const response: PreprocessResponse = {
      id,
      ok: false,
      error: error instanceof Error ? error.message : "Error de preprocesado",
    };
    self.postMessage(response);
  }
};

export {};
