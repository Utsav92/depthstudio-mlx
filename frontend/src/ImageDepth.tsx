import React, { useEffect, useRef, useState } from "react";
import { fetchDepth, BIG } from "./api"; import { Drop, useJob, Stat, Logs, fmt, Zoomable, View } from "./common"; import { render, CM } from "./colormap"; import { useSession } from "./Session";

export default function ImageDepth() {
  const { s, set } = useSession(); const { job, busy, err, run } = useJob();
  const [file, setFile] = useState<File | null>(null); const [model, setModel] = useState("depthpro2-b"); const [profile, setProfile] = useState(""); const [fpx, setFpx] = useState("");
  const [maxD, setMaxD] = useState(80); const [lo, setLo] = useState(0.1); const [hi, setHi] = useState(80); const [cm, setCm] = useState<CM | "normals" | "edges" | "rgb">("turbo");
  const [view, setView] = useState<View>({ s: 1, x: 0, y: 0 }); const [split, setSplit] = useState(50); const [tip, setTip] = useState<{ x: number; y: number; t: string } | null>(null);
  const cv = useRef<HTMLCanvasElement>(null); const r = s?.result;

  async function go() {
    if (!file) return; const f = await run("/api/depth/image", { file, model, profile, f_px: fpx, max_depth: maxD });
    if (f?.status === "done") { const d = await fetchDepth(f.id); set({ jobId: f.id, w: d.w, h: d.h, result: f.result, depth: d }); setLo(0.1); setHi(Math.min(maxD, Math.ceil((f.result.stats.max ?? 80) * 0.9))); setView({ s: 1, x: 0, y: 0 }); }
  }
  useEffect(() => { if (s?.depth && cv.current && ["turbo", "thermal", "gray", "inverse"].includes(cm)) render(cv.current, s.depth.data, s.w, s.h, lo, hi, cm as CM); }, [s, lo, hi, cm]);
  const url = (n: string) => r?.files?.[n];
  const depthAt = (px: number, py: number) => { if (!s?.depth) return null; const x = Math.floor(px), y = Math.floor(py); if (x < 0 || y < 0 || x >= s.w || y >= s.h) return null; return s.depth.data[y * s.w + x]; };
  const overlay = cm === "normals" ? url("normals.png") : cm === "edges" ? url("discontinuities.png") : null;

  return <div className="grid g2"><div className="grid">
    <div className="card"><h3>Input</h3><div className="row">
      <div style={{ flex: 1, minWidth: 220 }}><Drop accept="image/*,.heic,.heif" label={file ? file.name : "Drop JPEG / PNG / HEIC or click"} onFile={setFile} /></div>
      <label>Model<select value={model} onChange={e => setModel(e.target.value)} disabled={!!profile}><option value="depthpro2-s">Depth Pro 2 S</option><option value="depthpro2-b">Depth Pro 2 B</option><option value="depthpro2-l">Depth Pro 2 L</option></select></label>
      <label>Profile<select value={profile} onChange={e => setProfile(e.target.value)}><option value="">custom</option><option value="realtime">Real-time (S, ≤640px)</option><option value="balanced">Balanced (B, ≤1280px)</option><option value="research">Research (L, fp32, full-res)</option></select></label>
      <label>Focal (px, optional)<input value={fpx} onChange={e => setFpx(e.target.value)} placeholder="EXIF / estimated" style={{ width: 130 }} /></label>
      <label>Max depth (m)<input type="number" value={maxD} onChange={e => setMaxD(+e.target.value)} style={{ width: 80 }} /></label>
      <button className="pri" disabled={!file || busy} onClick={go}>{busy ? "Running…" : "Estimate depth"}</button></div>
      {err && <div className="warn" style={{ marginTop: 8 }}>{err}</div>}</div>
    {s && <div className="card"><h3>View</h3><div className="row" style={{ marginBottom: 8 }}>
      <label>Visualisation<select value={cm} onChange={e => setCm(e.target.value as any)}><option value="turbo">Metric depth (turbo)</option><option value="thermal">Thermal</option><option value="gray">Grayscale</option><option value="inverse">Inverse depth</option><option value="normals">Surface normals</option><option value="edges">Depth discontinuities</option><option value="rgb">Original RGB</option></select></label>
      <label>Clip near {fmt(lo, 1)} m<input type="range" min={0.1} max={hi} step={0.1} value={lo} onChange={e => setLo(+e.target.value)} /></label>
      <label>Clip far {fmt(hi, 1)} m<input type="range" min={lo} max={maxD} step={0.5} value={hi} onChange={e => setHi(+e.target.value)} /></label>
      <label>Compare split {split}%<input type="range" min={0} max={100} value={split} onChange={e => setSplit(+e.target.value)} /></label></div>
      <div style={{ position: "relative" }}><Zoomable w={s.w} h={s.h} view={view} setView={setView}
        onMove={(px, py, cx, cy) => { const d = depthAt(px, py); setTip(d === null ? null : { x: cx + 12, y: cy + 12, t: d > BIG ? "∞ / sky (invalid)" : `${d.toFixed(3)} m  @ (${Math.floor(px)}, ${Math.floor(py)})` }); }}>
        <img src={url("rgb.png")} width={s.w} height={s.h} alt="rgb" />
        <div style={{ position: "absolute", inset: 0, clipPath: `inset(0 0 0 ${split}%)`, display: cm === "rgb" ? "none" : "block" }}>
          {overlay ? <img src={overlay} width={s.w} height={s.h} alt="" /> : <canvas ref={cv} style={{ width: s.w, height: s.h }} />}</div>
        <div style={{ position: "absolute", top: 0, bottom: 0, left: `${split}%`, width: 2, background: "#fff", mixBlendMode: "difference" }} />
      </Zoomable>{tip && <div className="tip" style={{ left: tip.x, top: tip.y }}>{tip.t}</div>}</div>
      <div className="mute" style={{ marginTop: 6 }}>Wheel = zoom, drag = pan, hover = metric depth from the raw float32 array (not the colour image). Left of the divider: RGB · right: {cm}.</div></div>}
  </div>
  <div className="grid">
    <div className="card"><h3>Result</h3>{r ? <>
      <Stat k="Model" v={`${r.model} · ${r.precision} · ${r.device}`} /><Stat k="Focal length" v={`${fmt(r.intrinsics.fx, 1)} px (${r.focal_source})`} />
      <Stat k="Valid depth" v={`${fmt(r.stats.valid_fraction * 100, 1)} %`} /><Stat k="Min / median / max" v={`${fmt(r.stats.min)} / ${fmt(r.stats.median)} / ${fmt(r.stats.max)} m`} />
      <Stat k="Inference latency" v={`${fmt(r.latency_s * 1000, 0)} ms`} /><Stat k="Torch MPS memory" v={`${fmt(r.memory.mps_driver_gb, 2)} GB`} /><Stat k="Process RSS" v={`${fmt(r.memory.rss_gb, 2)} GB`} />
      <Stat k="Image" v={`${r.width}×${r.height}`} /><div style={{ marginTop: 8 }} className="row"><a href={`/api/export/${s!.jobId}`}><button className="sec">Download all exports (.zip)</button></a></div>
      <div className="mute" style={{ marginTop: 6 }}>Exports: NPY & EXR (float32 m), 16-bit PNG (scale in intrinsics.json), colour/normals PNG, PLY, OBJ/GLB.</div></> : <span className="mute">Run an image to see results.</span>}</div>
    {r && <div className="card"><h3>Depth histogram (valid pixels)</h3><Histogram h={r.histogram} /></div>}
    {r && Object.keys(r.exif || {}).length > 0 && <div className="card"><h3>EXIF</h3>{Object.entries(r.exif).slice(0, 8).map(([k, v]) => <Stat key={k} k={k} v={String(v)} />)}</div>}
    <div className="card"><h3>Processing log</h3><Logs lines={job?.logs} /></div></div></div>;
}
export function Histogram({ h }: { h: { counts: number[]; edges: number[] } }) {
  const m = Math.max(...h.counts, 1), W = 360, H = 110; return <svg viewBox={`0 0 ${W} ${H + 18}`} width="100%">
    {h.counts.map((c, i) => <rect key={i} x={(i / h.counts.length) * W} y={H - (c / m) * H} width={W / h.counts.length - 1} height={(c / m) * H} fill="var(--acc)" />)}
    <text x="0" y={H + 14} fontSize="10" fill="var(--mute)">0 m</text><text x={W} y={H + 14} fontSize="10" textAnchor="end" fill="var(--mute)">{fmt(h.edges[h.edges.length - 1], 0)} m</text></svg>;
}
