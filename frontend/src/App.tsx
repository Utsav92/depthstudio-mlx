import React, { useEffect, useState } from "react"; import { SessionProvider } from "./Session"; import ImageDepth from "./ImageDepth";
import { VideoDepth, LiveCamera, Reconstruction, Measurement, ObjectDistance, Benchmark, SystemPerf } from "./OtherTabs";
const TABS: [string, React.FC][] = [["Image Depth", ImageDepth], ["Video Depth", VideoDepth], ["Live Camera", LiveCamera], ["3D Reconstruction", Reconstruction], ["Spatial Measurement", Measurement], ["Object Distance", ObjectDistance], ["Model Benchmark", Benchmark], ["System Performance", SystemPerf]];
export default function App() {
  const [tab, setTab] = useState(0); const [theme, setTheme] = useState(matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); useEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);
  return <SessionProvider><header><h1>DepthStudio MLX</h1><nav>{TABS.map(([n], i) => <button key={n} className={i === tab ? "on" : ""} onClick={() => setTab(i)}>{n}</button>)}</nav><span className="sp" />
    <span className="badge">research use · local inference</span><button className="sec" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? "☀︎" : "☾"}</button></header>
    <main>{TABS.map(([n, C], i) => <div key={n} style={{ display: i === tab ? "block" : "none" }}><C /></div>)}</main></SessionProvider>;
}
