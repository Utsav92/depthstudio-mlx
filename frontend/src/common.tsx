import React, { useRef, useState, useEffect, useCallback } from "react";
import { Job, form, post, poll } from "./api";

export function useJob() {
  const [job, setJob] = useState<Job | null>(null); const [busy, setBusy] = useState(false); const [err, setErr] = useState("");
  const run = useCallback(async (path: string, fields: Record<string, any>) => {
    setBusy(true); setErr(""); setJob(null);
    try { const j = await post(path, form(fields)); const f = await poll(j.id, setJob); if (f.status === "failed") setErr(f.error || "failed"); return f; }
    catch (e: any) { setErr(String(e.message || e)); return null; } finally { setBusy(false); }
  }, []);
  return { job, busy, err, run };
}
export function Drop({ accept, onFile, label }: { accept: string; onFile: (f: File) => void; label: string }) {
  const [hot, setHot] = useState(false); const ref = useRef<HTMLInputElement>(null);
  return <div className={"drop" + (hot ? " hot" : "")} onClick={() => ref.current?.click()}
    onDragOver={e => { e.preventDefault(); setHot(true); }} onDragLeave={() => setHot(false)}
    onDrop={e => { e.preventDefault(); setHot(false); const f = e.dataTransfer.files[0]; if (f) onFile(f); }}>
    {label}<input ref={ref} type="file" accept={accept} hidden onChange={e => e.target.files?.[0] && onFile(e.target.files[0])} /></div>;
}
export const Stat = ({ k, v }: { k: string; v: React.ReactNode }) => <div className="stat"><span className="mute">{k}</span><b>{v}</b></div>;
export const Logs = ({ lines }: { lines?: string[] }) => { const r = useRef<HTMLPreElement>(null); useEffect(() => { r.current && (r.current.scrollTop = 1e9); }, [lines]); return <pre className="log" ref={r}>{(lines || []).join("\n") || "—"}</pre>; };
export const fmt = (x: number | null | undefined, d = 2) => (x === null || x === undefined || !isFinite(x) ? "—" : x.toFixed(d));
export const Disclaimer = () => <div className="warn">AI estimate from monocular depth — not a certified physical measurement. Metric scale depends on the focal length (EXIF, user-supplied, or estimated).</div>;

/** Image viewer with wheel-zoom/drag-pan. `view` is shared so several viewers stay synchronised. */
export type View = { s: number; x: number; y: number };
export function Zoomable({ w, h, view, setView, children, onMove, onClick, height = 460 }: { w: number; h: number; view: View; setView: (v: View) => void; children: React.ReactNode;
  onMove?: (px: number, py: number, cx: number, cy: number) => void; onClick?: (px: number, py: number) => void; height?: number }) {
  const box = useRef<HTMLDivElement>(null); const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const fit = () => { const r = box.current!.getBoundingClientRect(); return Math.min(r.width / w, height / h); };
  const toPix = (e: React.PointerEvent | React.MouseEvent) => { const r = box.current!.getBoundingClientRect(); const k = fit() * view.s; return [(e.clientX - r.left - view.x) / k, (e.clientY - r.top - view.y) / k, e.clientX - r.left, e.clientY - r.top]; };
  const [, setTick] = useState(0); useEffect(() => { const ro = new ResizeObserver(() => setTick(t => t + 1)); box.current && ro.observe(box.current); return () => ro.disconnect(); }, []);
  const base = box.current ? fit() : 1;
  return <div className="viewer" ref={box} style={{ height }}
    onWheel={e => { const r = box.current!.getBoundingClientRect(); const mx = e.clientX - r.left, my = e.clientY - r.top; const f = e.deltaY < 0 ? 1.15 : 1 / 1.15; const ns = Math.min(30, Math.max(1, view.s * f)); const k = ns / view.s; setView({ s: ns, x: mx - (mx - view.x) * k, y: my - (my - view.y) * k }); }}
    onPointerDown={e => { drag.current = { x: e.clientX, y: e.clientY, moved: false }; (e.target as Element).setPointerCapture?.(e.pointerId); }}
    onPointerMove={e => { const [px, py, cx, cy] = toPix(e); onMove?.(px, py, cx, cy); if (drag.current && e.buttons) { const dx = e.clientX - drag.current.x, dy = e.clientY - drag.current.y; if (Math.abs(dx) + Math.abs(dy) > 2) drag.current.moved = true; drag.current.x = e.clientX; drag.current.y = e.clientY; setView({ ...view, x: view.x + dx, y: view.y + dy }); } }}
    onPointerUp={e => { if (drag.current && !drag.current.moved) { const [px, py] = toPix(e); onClick?.(px, py); } drag.current = null; }}>
    <div style={{ position: "absolute", left: 0, top: 0, width: w, height: h, transformOrigin: "0 0", transform: `translate(${view.x}px,${view.y}px) scale(${base * view.s})` }}>{children}</div></div>;
}
