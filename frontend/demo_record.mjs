// Records the real dashboard: drives the compare-split slider through the requested sweeps and clip distances, saving frames for ffmpeg.
import { chromium } from "playwright-core"; import fs from "fs";
const OUT = "../outputs/demo_frames"; fs.rmSync(OUT, { recursive: true, force: true }); fs.mkdirSync(OUT, { recursive: true });
const b = await chromium.launch({ executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", headless: true });
const p = await b.newPage({ viewport: { width: 1500, height: 1000 }, deviceScaleFactor: 1 }); await p.goto("http://127.0.0.1:8000");
await p.setInputFiles("input[type=file] >> nth=0", "../data/demo/nyc_street.jpg"); await p.getByText("Estimate depth").click(); await p.getByText("Valid depth").waitFor({ timeout: 180000 }); await p.waitForTimeout(1500);
const card = p.locator(".card", { hasText: "Visualisation" }).first();
await card.evaluate(el => { el.style.position = "relative"; const d = document.createElement("div"); d.id = "cap"; d.style.cssText = "position:absolute;right:14px;top:12px;background:rgba(0,0,0,.8);color:#fff;font:600 16px -apple-system,sans-serif;padding:8px 14px;border-radius:10px;white-space:pre"; el.appendChild(d); });
const setRange = (label, v) => p.locator("label", { hasText: label }).locator("input").evaluate((el, v) => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(el, String(v)); el.dispatchEvent(new Event("input", { bubbles: true })); }, v);
const caption = t => p.evaluate(t => (document.getElementById("cap").textContent = t), t);
let n = 0; const shot = async () => { await card.screenshot({ path: `${OUT}/${String(n++).padStart(5, "0")}.jpg`, type: "jpeg", quality: 88 }); };
const FR = 16, ease = t => t * t * (3 - 2 * t);
async function sweep(from, to, cap) { for (let i = 0; i <= FR; i++) { const v = from + (to - from) * ease(i / FR); await setRange("Compare split", Math.round(v)); await caption(`${cap}  ·  split ${String(Math.round(v)).padStart(3)}%`); await shot(); } }
async function trips(k, cap) { for (let r = 0; r < k; r++) { await sweep(0, 100, cap + "  (0→100)"); await sweep(100, 0, cap + "  (100→0)"); } }
const sel = card.locator("select"); const CLIPS = [10, 15, 20, 30, 50];
const mode = async (val) => { await sel.selectOption(val); await p.waitForTimeout(250); };
await setRange("Clip near", 0.1); await setRange("Compare split", 0);
// depth effects: every clip distance. thermal & the second pass of each clip gets 2 round trips; gray/inverse 1 round trip per clip.
for (const [val, name, k] of [["thermal", "THERMAL", 2], ["gray", "GRAYSCALE", 1], ["inverse", "INVERSE DEPTH", 1]]) { await mode(val); for (const c of CLIPS) { await setRange("Clip far", c); await p.waitForTimeout(150); await trips(k, `${name} · clip far ${c} m`); } }
// effects not affected by the clip
for (const [val, name] of [["normals", "SURFACE NORMALS"], ["edges", "DEPTH DISCONTINUITIES"], ["rgb", "ORIGINAL RGB"]]) { await mode(val); await trips(2, `${name} (independent of clip)`); }
console.log("frames", n); await b.close();
