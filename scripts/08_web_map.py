"""Step 8: interactive web map (Leaflet) in docs/ for GitHub Pages.

Copies the coloured loss-year overlays from outputs/web/ and writes docs/index.html with a summary table
from outputs/area_per_year.csv and outputs/validation_summary.csv.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C

DOCS = C.ROOT / "docs"


def main():
    meta = json.loads((C.OUT / "web" / "bounds.json").read_text())
    (DOCS / "img").mkdir(parents=True, exist_ok=True)
    for r in meta["bounds"]:
        shutil.copy(C.OUT / "web" / f"{r}.png", DOCS / "img" / f"{r}.png")
    for f in ("fig_maps_all_regions.png", "fig_cumulative_loss.png", "fig_drivers_shap.png"):
        if (C.OUT / f).exists():
            shutil.copy(C.OUT / f, DOCS / "img" / f)

    area = pd.read_csv(C.OUT / "area_per_year.csv")
    g = area.groupby("region").agg(forest=("forest_km2", "first"), s2=("s2_loss_km2", "sum"), h=("hansen_loss_km2", "sum"))
    stats = {r: {"name": meta["names"][r], "forest": round(row.forest), "loss": round(row.s2, 1),
                 "pct": round(100 * row.s2 / row.forest, 1),
                 "by_year": area[area.region == r].set_index("year").s2_loss_km2.round(1).to_dict()}
             for r, row in g.iterrows()}
    colors = ["#%02x%02x%02x" % tuple(int(255 * v) for v in c[:3])
              for c in plt.cm.inferno_r(np.linspace(0.12, 0.92, len(C.LOSS_YEARS)))]
    val = pd.read_csv(C.OUT / "validation_summary.csv", index_col=0)

    html = TEMPLATE
    for k, v in {
        "__BOUNDS__": json.dumps(meta["bounds"]), "__STATS__": json.dumps(stats),
        "__COLORS__": json.dumps(colors), "__YEARS__": json.dumps(C.LOSS_YEARS),
        "__MODEL__": meta["model"],
        "__F1__": f"{val.loc[meta['model'], 'pop_f1']:.2f}",
        "__PM1__": f"{100 * val.loc[meta['model'], 'pop_year_pm1']:.0f}",
    }.items():
        html = html.replace(k, v)
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    print("wrote", DOCS / "index.html")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waldsterben 2.0: forest loss in six German low-mountain regions, 2018-2025</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
  :root { --bg:#0f1412; --panel:#171e1b; --ink:#e8efe9; --mute:#9fb0a6; --acc:#f59e0b; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; background:var(--bg); color:var(--ink); }
  header { padding:22px 28px 10px; }
  h1 { margin:0 0 4px; font-size:22px; }
  header p { margin:0; color:var(--mute); max-width:900px; }
  .wrap { display:grid; grid-template-columns: 1fr 340px; gap:16px; padding:12px 28px 28px; }
  #map { height:72vh; border-radius:10px; }
  aside { background:var(--panel); border-radius:10px; padding:16px; }
  aside h2 { font-size:15px; margin:0 0 10px; }
  .reg { cursor:pointer; padding:8px 10px; border-radius:8px; margin-bottom:4px; display:flex; justify-content:space-between; }
  .reg:hover, .reg.on { background:#22302a; }
  .reg b { color:var(--acc); }
  .legend { display:flex; flex-wrap:wrap; gap:6px; margin:14px 0 6px; font-size:12px; color:var(--mute); }
  .legend span { display:inline-flex; align-items:center; gap:4px; }
  .legend i { width:12px; height:12px; border-radius:2px; display:inline-block; }
  .bars { display:flex; align-items:flex-end; gap:4px; height:90px; margin-top:12px; }
  .bars div { flex:1; border-radius:3px 3px 0 0; position:relative; }
  .bars small { position:absolute; bottom:-18px; left:50%; transform:translateX(-50%); font-size:10px; color:var(--mute); }
  .note { font-size:12px; color:var(--mute); margin-top:30px; }
  label { font-size:13px; color:var(--mute); }
  a { color:var(--acc); }
  @media (max-width: 860px) { .wrap { grid-template-columns:1fr; } #map { height:60vh; } }
</style>
</head>
<body>
<header>
  <h1>Waldsterben 2.0 &mdash; forest loss in Germany's low mountains, 2018&ndash;2025</h1>
  <p>Year of forest loss at 20 m, mapped from Sentinel-2 summer composites with a __MODEL__ model
  (validated on regions the model never saw: loss F1 __F1__, loss year within &plusmn;1 year for __PM1__% of loss pixels).
  Click a region to zoom.</p>
</header>
<div class="wrap">
  <div id="map"></div>
  <aside>
    <h2>Regions &middot; forest lost 2018&ndash;2025</h2>
    <div id="regs"></div>
    <div class="legend" id="legend"></div>
    <label><input type="range" id="op" min="0" max="100" value="85"> overlay opacity</label>
    <h2 style="margin-top:16px" id="bt">Loss per year</h2>
    <div class="bars" id="bars"></div>
    <p class="note">Data: Copernicus Sentinel-2 L2A (ESA, via Microsoft Planetary Computer), Hansen Global Forest Change v1.13
    (training labels), ESA WorldCover 2020, Copernicus DEM, DWD Climate Data Center.
    Code: <a href="https://github.com/ayouboihi/forest-dieback-germany">github.com/ayouboihi/forest-dieback-germany</a></p>
  </aside>
</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const B = __BOUNDS__, S = __STATS__, COL = __COLORS__, YRS = __YEARS__;
const map = L.map('map', { zoomSnap: 0.25 });
const dark = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
  { attribution: 'Esri, HERE, Garmin, &copy; OpenStreetMap contributors', maxZoom: 16 }).addTo(map);
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  { attribution: 'Esri World Imagery', maxZoom: 18 });
const layers = {};
const all = L.latLngBounds([]);
for (const r in B) {
  layers[r] = L.imageOverlay('img/' + r + '.png', B[r], { opacity: .85, interactive: false }).addTo(map);
  L.rectangle(B[r], { color: '#f59e0b', weight: 1, fill: false }).addTo(map).bindTooltip(S[r].name);
  all.extend(B[r]);
}
L.control.layers({ 'Dark': dark, 'Satellite': sat }).addTo(map);
map.fitBounds(all, { padding: [20, 20] });
const regs = document.getElementById('regs');
Object.entries(S).sort((a, b) => b[1].pct - a[1].pct).forEach(([r, s]) => {
  const d = document.createElement('div');
  d.className = 'reg';
  d.innerHTML = `<span>${s.name}</span><span><b>${s.pct}%</b> &middot; ${s.loss} km&sup2;</span>`;
  d.onclick = () => { document.querySelectorAll('.reg').forEach(x => x.classList.remove('on'));
                      d.classList.add('on'); map.flyToBounds(B[r], { duration: .8 }); bars(r); };
  regs.appendChild(d);
});
document.getElementById('legend').innerHTML = YRS.map((y, i) => `<span><i style="background:${COL[i]}"></i>${y}</span>`).join('')
  + '<span><i style="background:rgba(46,125,50,.6)"></i>forest</span>';
document.getElementById('op').oninput = e => Object.values(layers).forEach(l => l.setOpacity(e.target.value / 100));
function bars(r) {
  const s = S[r], v = YRS.map(y => s.by_year[y] || 0), mx = Math.max(...v, 1);
  document.getElementById('bt').textContent = 'Loss per year (km²): ' + s.name;
  document.getElementById('bars').innerHTML = v.map((x, i) =>
    `<div title="${YRS[i]}: ${x} km²" style="height:${100 * x / mx}%;background:${COL[i]}"><small>${String(YRS[i]).slice(2)}</small></div>`).join('');
}
bars(Object.entries(S).sort((a, b) => b[1].pct - a[1].pct)[0][0]);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
