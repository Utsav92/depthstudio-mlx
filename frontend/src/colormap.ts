// Visualisation only. Raw float depth stays untouched in the Float32Array.
const clamp = (x: number) => Math.min(1, Math.max(0, x));
export function turbo(t: number): [number, number, number] { // Google Turbo polynomial approximation
  t = clamp(t); const r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.54893924 + t * 59.28637943))));
  const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973)))); return [clamp(r) * 255, clamp(g) * 255, clamp(b) * 255]; }
export function inferno(t: number): [number, number, number] { t = clamp(t); return [clamp(-0.03 + 2.6 * t - 0.9 * t * t) * 255, clamp(-0.3 + 1.6 * t * t * t + 0.1 * t) * 255, clamp(0.12 + 2.3 * t - 5.2 * t * t + 3.1 * t * t * t) * 255]; }
export type CM = "turbo" | "thermal" | "gray" | "inverse";
export function render(canvas: HTMLCanvasElement, data: Float32Array, w: number, h: number, lo: number, hi: number, cm: CM) {
  canvas.width = w; canvas.height = h; const ctx = canvas.getContext("2d")!; const im = ctx.createImageData(w, h);
  for (let i = 0; i < data.length; i++) { const d = data[i]; const o = i * 4; if (!(d > 0) || d > 3e38 || d < lo || d > hi) { im.data[o + 3] = 255; continue; }
    let t = (d - lo) / (hi - lo); if (cm === "inverse") { const il = 1 / d, a = 1 / hi, b = 1 / lo; t = 1 - (il - a) / (b - a); } // inverse depth: near = high value
    let c: [number, number, number]; if (cm === "gray") { const g = (1 - t) * 255; c = [g, g, g]; } else c = cm === "thermal" ? inferno(1 - t) : turbo(cm === "inverse" ? 1 - t : t);
    im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 255; }
  ctx.putImageData(im, 0, 0);
}
