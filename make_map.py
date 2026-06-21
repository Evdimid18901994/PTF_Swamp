"""
Генерирует HTML-карту: спутник ESRI + граница + лес (апрель) + вымочка.
"""
import json
from pathlib import Path
import geopandas as gpd

DIR           = Path(__file__).parent
OUTPUT_DIR    = DIR / "output"
FILE_BOUNDARY = DIR / "С. Булак.geojson"
FILE_FOREST   = OUTPUT_DIR / "forest_april.geojson"
FILE_WL       = OUTPUT_DIR / "waterlogged_patches.geojson"

# ── Калибровка смещения (SAR vs Google Satellite) ─────────────────────────────
# Положительные значения: север / восток. Отрицательные: юг / запад.
# Подберите так, чтобы зелёные патчи совпали с колками на Google.
# 0.001° широты ≈ 111 м,  0.001° долготы ≈ 66 м на 53.8°N
OFFSET_LAT =  0.0   # сдвиг к северу (+ север, - юг)
OFFSET_LON =  0.0   # сдвиг к востоку (+ восток, - запад)


def shift_geojson(geojson_str: str) -> str:
    """Сдвигает все координаты GeoJSON на OFFSET_LAT / OFFSET_LON."""
    data = json.loads(geojson_str)

    def shift_coords(coords):
        if isinstance(coords[0], list):
            return [shift_coords(c) for c in coords]
        return [coords[0] + OFFSET_LON, coords[1] + OFFSET_LAT]

    for feat in data["features"]:
        geom = feat["geometry"]
        geom["coordinates"] = shift_coords(geom["coordinates"])
    return json.dumps(data)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    for p in [FILE_FOREST, FILE_WL]:
        if not p.exists():
            print(f"ОШИБКА: {p.name} не найден — запустите analyze.py")
            return

    boundary_json = load_json(FILE_BOUNDARY)
    forest_json   = shift_geojson(load_json(FILE_FOREST))
    wl_json       = shift_geojson(load_json(FILE_WL))

    gdf = gpd.read_file(FILE_BOUNDARY)
    b   = gdf.total_bounds
    center_lat = (b[1] + b[3]) / 2
    center_lon = (b[0] + b[2]) / 2

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Вымочка — С. Булак</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map {{ height: 100%; margin: 0; padding: 0; }}
  .info {{
    position: absolute; top: 10px; right: 10px; z-index: 1000;
    background: rgba(0,0,0,0.78); color: white;
    padding: 10px 14px; border-radius: 6px;
    font-family: sans-serif; font-size: 13px; max-width: 250px;
    line-height: 1.6;
  }}
  .sq {{ width:13px; height:13px; display:inline-block;
         margin-right:5px; vertical-align:middle; opacity:0.85; }}
</style>
</head>
<body>
<div id="map"></div>
<div class="info">
  <b>С. Булак — Анализ вымочки</b><br>
  Sentinel-1 SAR, апрель–сентябрь 2025<br><br>
  <span class="sq" style="background:#22cc44;border:1px solid #00aa22"></span> Лес (апрель)<br>
  <span class="sq" style="background:#ff3300;border:1px solid #cc1100"></span> Вымочка<br>
  <span class="sq" style="background:none;border:2px solid #00ffcc"></span> Граница области<br>
  <br><small>Нажмите на полигон — площадь в га</small>
</div>
<script>
var map = L.map('map').setView([{center_lat:.5f}, {center_lon:.5f}], 13);

var esri = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{attribution: 'Tiles © Esri', maxZoom: 19}});
var google = L.tileLayer(
  'https://mt1.google.com/vt/lyrs=s&x={{x}}&y={{y}}&z={{z}}',
  {{attribution: '© Google', maxZoom: 21}});
var osm = L.tileLayer(
  'https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
  {{attribution: '© OpenStreetMap', maxZoom: 19}});
google.addTo(map);

// ── Граница ───────────────────────────────────────────────────────────────────
var boundary = L.geoJSON({boundary_json}, {{
  style: {{color:'#00ffcc', weight:2.5, fillOpacity:0}}
}}).addTo(map);

// ── Лес апрель ────────────────────────────────────────────────────────────────
var forestLayer = L.geoJSON({forest_json}, {{
  style: {{color:'#00aa22', weight:0.8, fillColor:'#22cc44', fillOpacity:0.45}},
  onEachFeature: function(f,l) {{
    l.bindPopup('<b>Лес</b><br>' + f.properties.area_ha + ' га');
  }}
}}).addTo(map);

// ── Вымочка ───────────────────────────────────────────────────────────────────
var wlLayer = L.geoJSON({wl_json}, {{
  style: {{color:'#cc1100', weight:1, fillColor:'#ff3300', fillOpacity:0.55}},
  onEachFeature: function(f,l) {{
    l.bindPopup('<b>Вымочка</b><br>' + f.properties.area_ha + ' га');
  }}
}}).addTo(map);

// ── Переключение слоёв ────────────────────────────────────────────────────────
L.control.layers(
  {{"Google Satellite (актуальный)": google, "Спутник ESRI": esri, "OpenStreetMap": osm}},
  {{"Лес (апрель)": forestLayer, "Вымочка": wlLayer}},
  {{position: 'topleft', collapsed: false}}
).addTo(map);

L.control.scale({{imperial:false}}).addTo(map);
</script>
</body>
</html>
"""

    out = OUTPUT_DIR / "map_waterlogged.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Готово → {out}")


if __name__ == "__main__":
    main()
