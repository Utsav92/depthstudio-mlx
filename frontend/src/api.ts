export type Job<T = any> = { id: string; kind: string; status: string; progress: number; logs: string[]; result: T | null; error: string | null; elapsed_s: number };
export async function post(path: string, fd: FormData): Promise<Job> {
  const r = await fetch(path, { method: "POST", body: fd }); if (!r.ok) throw new Error(`${r.status} ${await r.text()}`); return r.json();
}
export async function get<T = any>(path: string): Promise<T> { const r = await fetch(path); if (!r.ok) throw new Error(`${r.status} ${await r.text()}`); return r.json(); }
export function form(o: Record<string, string | number | boolean | Blob | null | undefined>) {
  const fd = new FormData(); for (const [k, v] of Object.entries(o)) if (v !== null && v !== undefined && v !== "") fd.append(k, v as any); return fd;
}
export async function poll(id: string, onUpdate: (j: Job) => void): Promise<Job> {
  for (;;) { const j = await get<Job>(`/api/jobs/${id}`); onUpdate(j); if (["done", "failed", "cancelled"].includes(j.status)) return j; await new Promise(r => setTimeout(r, 400)); }
}
export async function fetchDepth(id: string): Promise<{ w: number; h: number; data: Float32Array }> {
  const r = await fetch(`/api/depth_raw/${id}`); const w = +r.headers.get("X-Width")!, h = +r.headers.get("X-Height")!;
  return { w, h, data: new Float32Array(await r.arrayBuffer()) };
}
export const BIG = 3.0e38;
