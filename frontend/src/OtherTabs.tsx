import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three"; import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js"; import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js"; import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { Drop, useJob, Stat, Logs, fmt, Zoomable, View, Disclaimer } from "./common"; import { useSession } from "./Session"; import { get, post, form, poll } from "./api";

/* ---------- Video ---------- */
export function VideoDepth() {
  const { job, busy, err, run } = useJob(); const [file, setFile] = useState<File | null>(null); const [model, setModel] = useState("depthpro2-s"); const [maxSide, setMaxSide] = useState(512); const [frames, setFrames] = useState(32); const [mode, setMode] = useState("buffered");
  const r = job?.status === "done" ? job.result : null; const ev = r?.evaluation;
  return <div className="grid g2"><div className="grid">
    <div className="card"><h3>Video input</h3><div className="row"><div style={{ flex: 1, minWidth: 220 }}><Drop accept="video/mp4,video/quicktime,.mp4,.mov" label={file ? file.name : "Drop MP4 / MOV"} onFile={setFile} /></div>
      <label>Model<select value={model} onChange={e => setModel(e.target.value)}><option value="depthpro2-s">S</option><option value="depthpro2-b">B</option></select></label>
      <label>Max side px<input type="number" value={maxSide} onChange={e => setMaxSide(+e.target.value)} style={{ width: 80 }} /></label>
      <label>Frames<input type="number" value={frames} onChange={e => setFrames(+e.target.value)} style={{ width: 70 }} /></label>
      <label>Temporal mode<select value={mode} onChange={e => setMode(e.target.value)}><option value="buffered">buffered (offline)</option><option value="unbuffered">unbuffered (live)</option></select></label>
      <button className="pri" disabled={!file || busy} onClick={() => run("/api/depth/video", { file, model, max_side: maxSide, max_frames: frames, mode })}>{busy ? "Processing…" : "Run"}</button></div>{err && <div className="warn">{err}</div>}</div>
    {r && <div className="grid g3" style={{ gridTemplateColumns: "1fr 1fr" }}>{["depth_independent.mp4", "depth_temporal.mp4"].map(n => <div className="card" key={n}><h3>{n.includes("indep") ? "Independent frames" : "Temporal inference"} · RGB | depth</h3><video src={r.files[n]} controls loop muted style={{ width: "100%", borderRadius: 8 }} /></div>)}</div>}
    {ev && <div className="card"><h3>Temporal consistency (lower = steadier)</h3><table><thead><tr><th>Method</th><th>Flow-warped |Δlog depth|</th><th>Raw |Δlog depth|</th></tr></thead><tbody>
      {Object.entries(ev).map(([k, v]: any) => <tr key={k}><td>{k.replace(/_/g, " ")}</td><td>{fmt(v.flow_warped_log_change, 4)}</td><td>{fmt(v.raw_log_change, 4)}</td></tr>)}</tbody></table>
      <div className="mute" style={{ marginTop: 6 }}>{r.note}. Wall time: independent {fmt(r.seconds.independent, 1)} s, temporal {fmt(r.seconds.temporal, 1)} s for {r.n_frames} frames. Output PTS equal the source timestamps.</div></div>}</div>
    <div className="card"><h3>Processing log</h3><Logs lines={job?.logs} /></div></div>;
}

/* ---------- Live camera ---------- */
export function LiveCamera() {
  const vid = useRef<HTMLVideoElement>(null); const out = useRef<HTMLCanvasElement>(null); const ws = useRef<WebSocket | null>(null); const [on, setOn] = useState(false);
  const [cfg, setCfg] = useState({ model: "depthpro2-s", max_side: 384, min_depth: 0.2, max_depth: 8, adaptive: true }); const [stats, setStats] = useState<any>({}); const [fps, setFps] = useState(0);
  const cfgRef = useRef(cfg); cfgRef.current = cfg; const times = useRef<number[]>([]); const inflight = useRef(false); const sent = useRef(0); const skipped = useRef(0);
  async function start() {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } }); vid.current!.srcObject = stream; await vid.current!.play();
    const w = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live`); ws.current = w; w.binaryType = "blob";
    w.onopen = () => { w.send(JSON.stringify({ model: cfg.model, max_side: cfg.max_side, min_depth: cfg.min_depth, max_depth: cfg.max_depth })); setOn(true); pump(); };
    let hdr: any = null;
    w.onmessage = async ev => { if (typeof ev.data === "string") { hdr = JSON.parse(ev.data); return; }
      const bmp = await createImageBitmap(ev.data); const c = out.current!; c.width = bmp.width; c.height = bmp.height; c.getContext("2d")!.drawImage(bmp, 0, 0); inflight.current = false;
      const t = performance.now(); times.current.push(t); times.current = times.current.filter(x => t - x < 2000); setFps(times.current.length / 2); setStats(hdr);
      if (cfgRef.current.adaptive && hdr) { // adapt input resolution to keep end-to-end latency <~ 150 ms
        const c2 = cfgRef.current; let ms = c2.max_side; if (hdr.total_ms > 180 && ms > 224) ms = Math.round(ms * 0.8 / 32) * 32; else if (hdr.total_ms < 90 && ms < 768) ms = Math.round(ms * 1.15 / 32) * 32; if (ms !== c2.max_side) setCfg({ ...c2, max_side: ms }); } };
    w.onclose = () => setOn(false);
  }
  function pump() { // low-latency mode: never queue frames; if a request is in flight the new camera frame is dropped
    const tick = () => { const w = ws.current; if (!w || w.readyState !== 1) return; if (!inflight.current && vid.current!.videoWidth) { inflight.current = true; const c = document.createElement("canvas"); const s = Math.min(1, 960 / vid.current!.videoWidth); c.width = vid.current!.videoWidth * s; c.height = vid.current!.videoHeight * s; c.getContext("2d")!.drawImage(vid.current!, 0, 0, c.width, c.height);
      c.toBlob(b => b && w.readyState === 1 && w.send(b), "image/jpeg", 0.8); sent.current++; } else skipped.current++; requestAnimationFrame(tick); }; tick(); }
  useEffect(() => { if (ws.current?.readyState === 1) ws.current.send(JSON.stringify({ model: cfg.model, max_side: cfg.max_side, min_depth: cfg.min_depth, max_depth: cfg.max_depth })); }, [cfg]);
  function stop() { ws.current?.close(); (vid.current?.srcObject as MediaStream | null)?.getTracks().forEach(t => t.stop()); setOn(false); }
  return <div className="grid g2"><div className="grid"><div className="card"><h3>Live RGB + depth</h3><div className="grid" style={{ gridTemplateColumns: "1fr 1fr" }}>
    <video ref={vid} muted playsInline style={{ width: "100%", borderRadius: 10, background: "#000" }} />
    <div style={{ position: "relative" }}><canvas ref={out} style={{ width: "100%", borderRadius: 10, background: "#000" }} />{stats.center_depth_m != null && <div className="tip" style={{ left: "50%", top: "50%", transform: "translate(-50%,-50%)" }}>⊕ {fmt(stats.center_depth_m, 2)} m</div>}</div></div>
    <div className="row" style={{ marginTop: 10 }}>{!on ? <button className="pri" onClick={start}>Start camera</button> : <button className="sec" onClick={stop}>Stop</button>}
      <label>Model<select value={cfg.model} onChange={e => setCfg({ ...cfg, model: e.target.value })}><option value="depthpro2-s">S</option><option value="depthpro2-b">B</option></select></label>
      <label>Input long side {cfg.max_side}px<input type="range" min={224} max={768} step={32} value={cfg.max_side} onChange={e => setCfg({ ...cfg, max_side: +e.target.value, adaptive: false })} /></label>
      <label>Range far {cfg.max_depth} m<input type="range" min={1} max={40} value={cfg.max_depth} onChange={e => setCfg({ ...cfg, max_depth: +e.target.value })} /></label>
      <label><span>Adaptive resolution</span><input type="checkbox" checked={cfg.adaptive} onChange={e => setCfg({ ...cfg, adaptive: e.target.checked })} /></label></div></div>
    <div className="warn">Real-time claims only apply to what is measured below on this machine, with this model and input size.</div></div>
    <div className="card"><h3>Performance (measured)</h3><Stat k="Displayed FPS" v={fmt(fps, 1)} /><Stat k="Inference latency" v={`${fmt(stats.inference_ms, 0)} ms`} /><Stat k="Round-trip (server)" v={`${fmt(stats.total_ms, 0)} ms`} />
      <Stat k="Input size" v={stats.size ? `${stats.size[0]}×${stats.size[1]}` : "—"} /><Stat k="Frames dropped (server)" v={stats.dropped ?? 0} /><Stat k="Camera frames skipped (busy)" v={skipped.current} /><Stat k="Model" v={stats.model || "—"} /></div></div>;
}

/* ---------- 3D reconstruction ---------- */
export function Reconstruction() {
  const { s } = useSession(); const mount = useRef<HTMLDivElement>(null); const [p, setP] = useState({ stride: 2, voxel: 0, outliers: true, mesh: false, f_scale: 1, size: 2.5 }); const [info, setInfo] = useState<any>(null); const [busy, setBusy] = useState(false); const [err, setErr] = useState("");
  const three = useRef<{ scene: THREE.Scene; cam: THREE.PerspectiveCamera; r: THREE.WebGLRenderer; ctl: OrbitControls; obj?: THREE.Object3D } | null>(null);
  useEffect(() => { const el = mount.current!; const r = new THREE.WebGLRenderer({ antialias: true }); r.setSize(el.clientWidth, 560); el.appendChild(r.domElement); const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0a0a0c);
    const cam = new THREE.PerspectiveCamera(50, el.clientWidth / 560, 0.05, 2000); cam.position.set(0, 0, -2); cam.up.set(0, -1, 0); const ctl = new OrbitControls(cam, r.domElement); ctl.target.set(0, 0, 20); three.current = { scene, cam, r, ctl };
    let raf = 0; const loop = () => { const w = el.clientWidth; if (!w) { raf = requestAnimationFrame(loop); return; } /* hidden tab: don't render */ if (w && Math.abs(r.domElement.clientWidth - w) > 1) { r.setSize(w, 560); cam.aspect = w / 560; cam.updateProjectionMatrix(); } ctl.update(); r.render(scene, cam); raf = requestAnimationFrame(loop); }; loop(); return () => { cancelAnimationFrame(raf); r.dispose(); el.innerHTML = ""; }; }, []);
  async function go() {
    if (!s) return; setBusy(true); setErr(""); try { const res = await fetch("/api/reconstruct", { method: "POST", body: form({ job_id: s.jobId, stride: p.stride, voxel: p.voxel, remove_outliers: p.outliers, mesh: p.mesh, f_scale: p.f_scale }) }); if (!res.ok) throw new Error(await res.text()); const d = await res.json(); setInfo(d);
      const t = three.current!; if (t.obj) t.scene.remove(t.obj); let obj: THREE.Object3D;
      if (p.mesh && d.glb) { const g = await new GLTFLoader().loadAsync(d.glb); obj = g.scene; obj.rotation.x = Math.PI; obj.traverse((o: any) => { if (o.isMesh) o.material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }); }); }
      else { const geo = await new PLYLoader().loadAsync(d.ply); obj = new THREE.Points(geo, new THREE.PointsMaterial({ size: p.size * 0.02, vertexColors: true, sizeAttenuation: true })); }
      t.scene.add(obj); t.obj = obj; const box = new THREE.Box3().setFromObject(obj); const c = box.getCenter(new THREE.Vector3()); t.ctl.target.copy(c); t.cam.position.set(0, 0, Math.min(-1, box.min.z - 2)); } catch (e: any) { setErr(String(e.message || e)); } setBusy(false); }
  return <div className="grid g2"><div className="card"><h3>Interactive 3D viewport (camera coordinates, metres)</h3><div ref={mount} style={{ borderRadius: 10, overflow: "hidden" }} /></div>
    <div className="grid"><div className="card"><h3>Reconstruction settings</h3>{!s && <div className="warn">Run an image in the Image Depth tab first.</div>}
      <div className="grid"><label>Point density (pixel stride {p.stride})<input type="range" min={1} max={8} value={p.stride} onChange={e => setP({ ...p, stride: +e.target.value })} /></label>
        <label>Voxel downsample {p.voxel ? p.voxel + " m" : "off"}<input type="range" min={0} max={0.5} step={0.01} value={p.voxel} onChange={e => setP({ ...p, voxel: +e.target.value })} /></label>
        <label>Point size<input type="range" min={0.5} max={8} step={0.5} value={p.size} onChange={e => setP({ ...p, size: +e.target.value })} /></label>
        <label>Focal scale ×{p.f_scale} (what-if intrinsics)<input type="range" min={0.7} max={1.3} step={0.01} value={p.f_scale} onChange={e => setP({ ...p, f_scale: +e.target.value })} /></label>
        <label><span>Statistical outlier removal</span><input type="checkbox" checked={p.outliers} onChange={e => setP({ ...p, outliers: e.target.checked })} /></label>
        <label><span>Experimental visible-surface mesh</span><input type="checkbox" checked={p.mesh} onChange={e => setP({ ...p, mesh: e.target.checked })} /></label>
        <button className="pri" disabled={!s || busy} onClick={go}>{busy ? "Building…" : "Reconstruct"}</button></div>{err && <div className="warn">{err}</div>}</div>
      {info && <div className="card"><h3>Output</h3><Stat k="Points" v={`${info.points_before} → ${info.points_after}`} />{info.faces && <Stat k="Mesh faces" v={info.faces} />}
        <div className="row" style={{ marginTop: 8 }}><a href={info.ply}><button className="sec">PLY</button></a>{info.obj && <a href={info.obj}><button className="sec">OBJ</button></a>}{info.glb && <a href={info.glb}><button className="sec">GLB</button></a>}</div>
        <div className="warn" style={{ marginTop: 8 }}>{info.note}</div></div>}</div></div>;
}

/* ---------- Spatial measurement ---------- */
export function Measurement() {
  const { s } = useSession(); const [pts, setPts] = useState<[number, number][]>([]); const [ref, setRef] = useState<[number, number][]>([]); const [mode, setMode] = useState<"measure" | "reference">("measure"); const [refD, setRefD] = useState(""); const [fpx, setFpx] = useState("");
  const [res, setRes] = useState<any>(null); const [err, setErr] = useState(""); const [view, setView] = useState<View>({ s: 1, x: 0, y: 0 });
  async function go(a: [number, number][], rf: [number, number][]) { if (!s || a.length < 2) return; setErr("");
    const f: any = { job_id: s.jobId, u1: a[0][0], v1: a[0][1], u2: a[1][0], v2: a[1][1], f_px: fpx }; if (rf.length === 2 && refD) Object.assign(f, { ref_u1: rf[0][0], ref_v1: rf[0][1], ref_u2: rf[1][0], ref_v2: rf[1][1], ref_distance_m: refD });
    const r = await fetch("/api/measure", { method: "POST", body: form(f) }); if (!r.ok) { setErr((await r.json()).detail || "failed"); setRes(null); } else setRes(await r.json()); }
  const U = (u: any) => u && <>{u.m.toFixed(3)} m · {u.cm.toFixed(1)} cm · {u.mm.toFixed(0)} mm</>;
  if (!s) return <div className="warn">Run an image in the Image Depth tab first.</div>;
  const dot = (p: [number, number], c: string, k: string) => <div key={k} style={{ position: "absolute", left: p[0] - 7, top: p[1] - 7, width: 14, height: 14, borderRadius: 7, background: c, border: "2px solid #fff" }} />;
  return <div className="grid g2"><div className="card"><h3>Click two points ({mode === "measure" ? "measurement" : "calibration reference"})</h3><Zoomable w={s.w} h={s.h} view={view} setView={setView} height={560}
    onClick={(px, py) => { const q: [number, number] = [Math.round(px), Math.round(py)]; if (px < 0 || py < 0 || px >= s.w || py >= s.h) return; if (mode === "measure") { const n = pts.length >= 2 ? [q] : [...pts, q]; setPts(n); if (n.length === 2) go(n, ref); } else { const n = ref.length >= 2 ? [q] : [...ref, q]; setRef(n); } }}>
    <img src={`/api/files/${s.jobId}/rgb.png`} width={s.w} height={s.h} alt="" />{pts.map((p, i) => dot(p, "#0a84ff", "m" + i))}{ref.map((p, i) => dot(p, "#ff9f0a", "r" + i))}
    {pts.length === 2 && <svg width={s.w} height={s.h} style={{ position: "absolute", left: 0, top: 0 }}><line x1={pts[0][0]} y1={pts[0][1]} x2={pts[1][0]} y2={pts[1][1]} stroke="#0a84ff" strokeWidth={Math.max(2, s.w / 400)} /></svg>}</Zoomable></div>
    <div className="grid"><div className="card"><h3>Calibration (optional)</h3><div className="row"><label>Focal override (px)<input value={fpx} onChange={e => setFpx(e.target.value)} style={{ width: 110 }} /></label>
      <label>Known reference distance (m)<input value={refD} onChange={e => setRefD(e.target.value)} style={{ width: 110 }} /></label></div>
      <div className="row" style={{ marginTop: 8 }}><button className={mode === "measure" ? "pri" : "sec"} onClick={() => setMode("measure")}>Pick measurement points</button><button className={mode === "reference" ? "pri" : "sec"} onClick={() => { setMode("reference"); setRef([]); }}>Pick reference points</button><button className="sec" onClick={() => go(pts, ref)}>Recompute</button></div>
      <div className="mute" style={{ marginTop: 6 }}>Reference: pick two points whose true separation you know, enter it, then recompute — all distances are rescaled by the ratio.</div></div>
      <div className="card"><h3>Measurement</h3>{err && <div className="warn">{err}</div>}{res ? <>
        <Stat k="Depth, point 1 (camera axis)" v={U(res.point1.depth)} /><Stat k="Depth, point 2" v={U(res.point2.depth)} /><Stat k="Camera → point 1 (Euclidean)" v={U(res.camera_to_point1)} /><Stat k="Camera → point 2" v={U(res.camera_to_point2)} />
        <Stat k="Point-to-point 3D" v={U(res.point_to_point)} /><Stat k="Horizontal displacement" v={U(res.horizontal)} /><Stat k="Vertical displacement" v={U(res.vertical)} /><Stat k="Depth difference" v={U(res.depth_difference)} />
        {res.scale_applied !== 1 && <Stat k="Calibration scale" v={res.scale_applied.toFixed(4)} />}<div style={{ marginTop: 8 }}><Disclaimer /></div></> : <span className="mute">Pick two points.</span>}</div></div></div>;
}

/* ---------- Object distance ---------- */
export function ObjectDistance() {
  const { s } = useSession(); const { job, busy, err, run } = useJob(); const [score, setScore] = useState(0.5); const objs = job?.status === "done" ? job.result.objects : null; const [view, setView] = useState<View>({ s: 1, x: 0, y: 0 });
  if (!s) return <div className="warn">Run an image in the Image Depth tab first.</div>;
  return <div className="grid g2"><div className="card"><h3>Detections with robust median distance</h3><Zoomable w={s.w} h={s.h} view={view} setView={setView} height={560}><img src={`/api/files/${s.jobId}/rgb.png`} width={s.w} height={s.h} alt="" />
    {objs?.map((o: any, i: number) => <div key={i} style={{ position: "absolute", left: o.box[0], top: o.box[1], width: o.box[2] - o.box[0], height: o.box[3] - o.box[1], border: `${Math.max(2, s.w / 500)}px solid #30d158` }}>
      <span style={{ position: "absolute", top: 0, left: 0, background: "#30d158", color: "#000", fontSize: Math.max(12, s.w / 60), padding: "0 4px", whiteSpace: "nowrap" }}>{o.cls} {o.depth_median_m != null ? fmt(o.depth_median_m, 1) + " m" : "n/a"}</span></div>)}</Zoomable></div>
    <div className="grid"><div className="card"><h3>Detector</h3><div className="row"><label>Min detection score {score}<input type="range" min={0.2} max={0.95} step={0.05} value={score} onChange={e => setScore(+e.target.value)} /></label><button className="pri" disabled={busy} onClick={() => run("/api/detect", { job_id: s.jobId, score })}>{busy ? "Detecting…" : "Detect + measure"}</button></div>{err && <div className="warn">{err}</div>}
      <div className="mute" style={{ marginTop: 6 }}>Mask R-CNN (COCO). “Door” is not a COCO class and is not detected. Confidence = detector score, <b>not</b> depth accuracy.</div></div>
      {objs && <div className="card"><h3>Objects ({objs.length})</h3><table><thead><tr><th>Class</th><th>Det. conf.</th><th>Median m</th><th>P10–P90 m</th></tr></thead><tbody>{objs.map((o: any, i: number) => <tr key={i}><td>{o.cls}</td><td>{fmt(o.detection_confidence, 2)}</td><td>{fmt(o.depth_median_m, 2)}</td><td>{fmt(o.depth_p10_m, 1)}–{fmt(o.depth_p90_m, 1)}</td></tr>)}</tbody></table></div>}</div></div>;
}

/* ---------- Benchmark ---------- */
export function Benchmark() {
  const [rows, setRows] = useState<any[]>([]); const { job, busy, run } = useJob(); const [ds, setDs] = useState("nyu"); const [be, setBe] = useState("dp2-b"); const [fm, setFm] = useState("est"); const [limit, setLimit] = useState(10);
  const load = () => get("/api/benchmark").then(d => setRows(d.results)); useEffect(() => { load(); }, []);
  const g = (d: string) => rows.filter(r => r.dataset === d).sort((a, b) => a.focal_mode.localeCompare(b.focal_mode) || a.model.localeCompare(b.model));
  const Tbl = ({ d, title }: { d: string; title: string }) => g(d).length ? <div className="card"><h3>{title}</h3><table><thead><tr><th>Model</th><th>Focal</th><th>n</th><th>AbsRel↓</th><th>RMSE m↓</th><th>SILog↓</th><th>δ1↑</th><th>δ2↑</th><th>δ3↑</th><th>f err</th><th>| scale-aligned AbsRel</th><th>δ1</th><th>Edge F1</th></tr></thead><tbody>
    {g(d).map((r, i) => <tr key={i}><td>{r.model}</td><td>{r.focal_mode === "est" ? "estimated" : "GT"}</td><td>{r.n_images}</td><td><b>{fmt(r.absrel, 3)}</b></td><td>{fmt(r.rmse, 3)}</td><td>{fmt(r.silog, 2)}</td><td>{fmt(r.d1, 3)}</td><td>{fmt(r.d2, 3)}</td><td>{fmt(r.d3, 3)}</td><td>{r.f_rel_err ? fmt(r.f_rel_err * 100, 1) + "%" : "—"}</td><td>{fmt(r.ms_absrel, 3)}</td><td>{fmt(r.ms_d1, 3)}</td><td>{r.boundary_f1 ? fmt(r.boundary_f1, 3) : "—"}</td></tr>)}</tbody></table></div> : null;
  return <div className="grid"><div className="warn">Primary numbers are <b>metric, unscaled</b>. Median-scaled numbers (right of the bar) come from the same predictions and are secondary. Subsets: see the report. Latency in these tables is not used for performance claims (see System Performance / report).</div>
    <Tbl d="nyu" title="NYU Depth V2 — Eigen test split subset (indoor, 0.001–10 m)" /><Tbl d="kitti" title="KITTI — Eigen test split subset (outdoor, 1e-3–80 m, Garg crop)" />
    <div className="card"><h3>Run a new benchmark (live inference)</h3><div className="row"><label>Dataset<select value={ds} onChange={e => setDs(e.target.value)}><option value="nyu">NYU</option><option value="kitti">KITTI</option></select></label>
      <label>Backend<select value={be} onChange={e => setBe(e.target.value)}><option value="dp2-s">DP2 S torch</option><option value="dp2-b">DP2 B torch</option><option value="dp2-b-mlx">DP2 B MLX</option></select></label>
      <label>Focal<select value={fm} onChange={e => setFm(e.target.value)}><option value="est">estimated</option><option value="gt">ground truth</option></select></label><label>Images<input type="number" value={limit} onChange={e => setLimit(+e.target.value)} style={{ width: 70 }} /></label>
      <button className="pri" disabled={busy} onClick={async () => { await run("/api/benchmark", { dataset: ds, backend: be, focal_mode: fm, limit }); load(); }}>{busy ? "Running…" : "Run"}</button></div><div style={{ marginTop: 8 }}><Logs lines={job?.logs} /></div></div></div>;
}

/* ---------- System ---------- */
export function SystemPerf() {
  const [hist, setHist] = useState<any[]>([]); const [last, setLast] = useState<any>(null);
  useEffect(() => { const w = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/status`); w.onmessage = e => { const d = JSON.parse(e.data); setLast(d); setHist(h => [...h.slice(-119), d]); }; return () => w.close(); }, []);
  const spark = (key: string, max: number, color: string) => <svg viewBox="0 0 300 60" width="100%">{hist.length > 1 && <polyline fill="none" stroke={color} strokeWidth="2" points={hist.map((h, i) => `${(i / 119) * 300},${60 - Math.min(1, (h[key] || 0) / max) * 58}`).join(" ")} />}</svg>;
  return <div className="grid g3"><div className="card"><h3>Unified memory used (GB)</h3><b>{fmt(last?.mem_used_gb, 1)}</b> / {fmt(last?.mem_total_gb, 0)}{spark("mem_used_gb", last?.mem_total_gb || 24, "var(--acc)")}</div>
    <div className="card"><h3>MPS driver memory (GB)</h3><b>{fmt(last?.mps_driver_gb, 2)}</b> · allocated {fmt(last?.mps_allocated_gb, 2)}{spark("mps_driver_gb", 12, "var(--ok)")}</div>
    <div className="card"><h3>CPU %</h3><b>{fmt(last?.cpu_percent, 0)}</b>{spark("cpu_percent", 100, "var(--bad)")}</div>
    <div className="card"><h3>MLX memory (GB)</h3><Stat k="Active" v={fmt(last?.mlx_active_gb, 2)} /><Stat k="Peak" v={fmt(last?.mlx_peak_gb, 2)} /></div>
    <div className="card"><h3>Process</h3><Stat k="RSS" v={`${fmt(last?.process_rss_gb, 2)} GB`} /><Stat k="Torch" v={last?.torch || "—"} /><Stat k="MPS available" v={String(last?.mps)} /></div>
    <div className="card"><h3>Recent jobs</h3>{(last?.jobs || []).map((j: any) => <Stat key={j.id} k={`${j.kind} ${j.id}`} v={j.status} />)}</div></div>;
}
