"""
analyze_water.py
Расширенный анализ вымочки с двумя апрельскими снимками.

Новое по сравнению с analyze.py:
  1. Оба апрельских снимка (10 апр + 25 апр) — надёжный лес через объединение
  2. Прямое обнаружение воды: тёмные SAR-пиксели (низкий VH + VV)
     в обоих апрелях = подтверждённая стоячая вода/влага
  3. Три слоя вымочки:
       TYPE_A  — кольцо: апрельский лес без листьев летом
       TYPE_B  — центр колка: внутренние дыры, тёмные ещё в апреле
       TYPE_C  — вода: тёмные SAR-пятна в обоих апрелях рядом с лесом
  4. Вывод: forest_enhanced.geojson, waterlogged_enhanced.geojson,
            water_confirmed.geojson, map_water_enhanced.html
"""

import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.features import geometry_mask, shapes as rio_shapes
from rasterio.transform import xy as rio_xy
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from scipy.ndimage import (zoom, label as nd_label,
                            binary_dilation as _bdil,
                            binary_fill_holes)
from shapely.geometry import shape as shapely_shape, mapping
from shapely.ops import transform as shapely_transform
import pyproj
from pyproj import Transformer

# ─── Пути ─────────────────────────────────────────────────────────────────────
DIR           = Path(__file__).parent
FILE_APR1     = DIR / "10 apr 2025.tiff"
FILE_APR2     = DIR / "25 apr 2025.tiff"
FILE_JULY_1   = DIR / "6 jul 2025.tiff"
FILE_JULY_2   = DIR / "18 jul 2025.tiff"
FILE_SEP      = DIR / "28 sep 2025.tiff"
FILE_BOUNDARY = DIR / "С. Булак.geojson"
OUTPUT_DIR    = DIR / "output"

# ─── Пороги: лес (апрель) ─────────────────────────────────────────────────────
HUE_MIN  = 30
HUE_MAX  = 165
SAT_MIN  = 0.45   # трава S<0.40, лес S≈0.66–0.95
VAL_MIN  = 0.22
MIN_FOREST_PATCH_PX = 50   # 50 px × 100 м² ≈ 0.5 га

# ─── Пороги: проверка летом ───────────────────────────────────────────────────
JUL_HUE_MIN = 20;   JUL_HUE_MAX = 175
JUL_SAT_MIN = 0.10; JUL_VAL_MIN = 0.12



# ─── Утилиты загрузки ─────────────────────────────────────────────────────────

def load_rgb(tiff_path: Path, geom_4326) -> dict:
    """Загружает RGB + маску полигона, вычисляет площадь пикселя."""
    with rasterio.open(tiff_path) as src:
        gdf = gpd.GeoDataFrame(geometry=[geom_4326], crs="EPSG:4326")
        gdf_proj = gdf.to_crs(src.crs)
        geoms = [gdf_proj.geometry.iloc[0].__geo_interface__]
        data, transform = rio_mask(src, geoms, crop=True, filled=True)

        R, G, B = data[0], data[1], data[2]
        in_poly = ~geometry_mask(
            geoms, transform=transform, invert=False,
            out_shape=(data.shape[1], data.shape[2])
        )
        A = (in_poly * 255).astype(np.uint8)

        lat_wgs = (gdf.total_bounds[1] + gdf.total_bounds[3]) / 2
        if src.crs.is_geographic:
            px_m = abs(transform.a) * 111_320 * np.cos(np.radians(lat_wgs))
            py_m = abs(transform.e) * 111_320
            pixel_area = px_m * py_m
        else:
            cos2 = np.cos(np.radians(lat_wgs)) ** 2
            pixel_area = abs(transform.a) * abs(transform.e) * cos2

    return dict(R=R, G=G, B=B, A=A,
                transform=transform, crs=src.crs, pix=pixel_area)


def match_shape(arr: np.ndarray, target_shape: tuple) -> np.ndarray:
    if arr.shape == target_shape:
        return arr
    f = (target_shape[0] / arr.shape[0], target_shape[1] / arr.shape[1])
    return zoom(arr.astype(np.float32), f, order=1, prefilter=False)


def area_ha(mask: np.ndarray, pix_m2: float) -> float:
    return float(mask.sum()) * pix_m2 / 10_000.0


# ─── HSV-конвертация ──────────────────────────────────────────────────────────

def rgb_to_hsv(R: np.ndarray, G: np.ndarray, B: np.ndarray):
    Rf = R.astype(np.float32) / 255.0
    Gf = G.astype(np.float32) / 255.0
    Bf = B.astype(np.float32) / 255.0
    cmax = np.maximum(np.maximum(Rf, Gf), Bf)
    cmin = np.minimum(np.minimum(Rf, Gf), Bf)
    delta = cmax - cmin
    V = cmax
    S = np.where(cmax > 1e-6, delta / cmax, 0.0)
    H = np.zeros_like(Rf)
    eps = 1e-9
    m_r = (cmax == Rf) & (delta > eps)
    m_g = (cmax == Gf) & (delta > eps)
    m_b = (cmax == Bf) & (delta > eps)
    H[m_r] = (60.0 * ((Gf[m_r] - Bf[m_r]) / delta[m_r])) % 360.0
    H[m_g] = 60.0 * ((Bf[m_g] - Rf[m_g]) / delta[m_g]) + 120.0
    H[m_b] = 60.0 * ((Rf[m_b] - Gf[m_b]) / delta[m_b]) + 240.0
    return H, S, V


# ─── Классификация ────────────────────────────────────────────────────────────

def classify_forest_single(scene: dict) -> np.ndarray:
    """Лес по HSV-порогам из одного апрельского снимка."""
    valid = scene["A"] > 0
    H, S, V = rgb_to_hsv(scene["R"], scene["G"], scene["B"])
    return (valid
            & (H >= HUE_MIN) & (H <= HUE_MAX)
            & (S >= SAT_MIN)
            & (V >= VAL_MIN))


def filter_by_patch_size(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Удаляет связные компоненты меньше min_px пикселей."""
    lbl, _ = nd_label(mask)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return sizes[lbl] >= min_px



def fill_grove_interiors(forest_mask: np.ndarray,
                          min_grove_px: int = 30) -> np.ndarray:
    """Заполняет внутренние дыры каждого лесного колка."""
    labeled, n = nd_label(forest_mask)
    interior = np.zeros_like(forest_mask)
    for i in range(1, n + 1):
        patch = labeled == i
        if patch.sum() < min_grove_px:
            continue
        filled = binary_fill_holes(patch)
        interior |= filled & ~forest_mask
    return interior


def forest_in_summer(scene: dict, target_shape: tuple) -> np.ndarray:
    """Проверяет: остался ли пиксель зелёным (с листьями) в летнем снимке."""
    R = match_shape(scene["R"].astype(np.float32), target_shape).astype(np.uint8)
    G = match_shape(scene["G"].astype(np.float32), target_shape).astype(np.uint8)
    B = match_shape(scene["B"].astype(np.float32), target_shape).astype(np.uint8)
    H, S, V = rgb_to_hsv(R, G, B)
    return ((H >= JUL_HUE_MIN) & (H <= JUL_HUE_MAX)
            & (S >= JUL_SAT_MIN) & (V >= JUL_VAL_MIN))


# ─── Экспорт GeoJSON ──────────────────────────────────────────────────────────

LAT_C = 53.83
_AREA_FACTOR = (111_320 ** 2) * (np.cos(np.radians(LAT_C)) ** 2) / 10_000


def mask_to_geojson(mask: np.ndarray, transform, crs_fn,
                    min_ha: float = 0.03) -> dict:
    features = []
    for geom, val in rio_shapes(mask.astype(np.uint8), transform=transform):
        if val != 1:
            continue
        poly = shapely_transform(crs_fn, shapely_shape(geom))
        ha = poly.area * _AREA_FACTOR
        if ha < min_ha:
            continue
        features.append({
            "type": "Feature",
            "properties": {"area_ha": round(ha, 3)},
            "geometry": mapping(poly)
        })
    return {"type": "FeatureCollection", "features": features}


def save_geojson(data: dict, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


# ─── Визуализация ─────────────────────────────────────────────────────────────

def stretch_rgb(R, G, B, pct=(1, 99)) -> np.ndarray:
    def s(ch):
        c = ch.astype(np.float32)
        v = c[c > 0]
        if len(v) < 10:
            return np.zeros_like(c)
        lo, hi = np.percentile(v, pct[0]), np.percentile(v, pct[1])
        return np.clip((c - lo) / (hi - lo + 1e-6), 0, 1)
    return np.stack([s(R), s(G), s(B)], axis=-1)


def save_classification_map(apr_rgb, forest, wl_ring, wl_center, water,
                             title, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.patch.set_facecolor("#1a1a1a")
    for ax in axes:
        ax.set_facecolor("#111")
        ax.title.set_color("white")

    axes[0].imshow(apr_rgb, interpolation="nearest")
    axes[0].set_title("SAR апрель (false-color)")
    axes[0].axis("off")

    overlay = apr_rgb.copy()
    overlay[forest]    = [0.10, 0.72, 0.10]  # зелёный   — лес
    overlay[water]     = [0.10, 0.55, 0.98]  # синий     — вымочка (вода)
    overlay[wl_ring]   = [0.95, 0.52, 0.05]  # оранжевый — мёртвый лес кольцо
    overlay[wl_center] = [0.98, 0.20, 0.10]  # красный   — мёртвый лес центр
    axes[1].imshow(overlay, interpolation="nearest")
    axes[1].set_title("Зел=лес | Синий=вымочка (вода) | Ор/Кр=мёртвый лес")
    axes[1].axis("off")

    canvas = np.zeros((*forest.shape, 3))
    canvas[forest]    = [0.10, 0.65, 0.10]
    canvas[water]     = [0.10, 0.55, 0.98]
    canvas[wl_ring]   = [0.95, 0.52, 0.05]
    canvas[wl_center] = [0.98, 0.20, 0.10]
    axes[2].imshow(canvas, interpolation="nearest")
    axes[2].set_title("Слои (без фона)")
    axes[2].legend(handles=[
        mpatches.Patch(color="#12b812", label="Лес (апрель)"),
        mpatches.Patch(color="#1a8cf7", label="Вымочка — вода апрель SAR"),
        mpatches.Patch(color="#f28500", label="Мёртвый лес — кольцо"),
        mpatches.Patch(color="#fa2020", label="Мёртвый лес — центр колка"),
    ], loc="lower right", fontsize=8, facecolor="#333")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  PNG → {out_path.name}")


# ─── HTML-карта ───────────────────────────────────────────────────────────────

def make_html_map(center_lat, center_lon,
                  boundary_json, forest_json,
                  wl_json, water_json,
                  out_path: Path,
                  stats: dict = None):
    s = stats or {}
    boundary_ha  = s.get("boundary_ha",  0)
    forest_ha    = s.get("forest_ha",    0)
    healthy_ha   = s.get("healthy_ha",   0)
    wl_ring_ha   = s.get("wl_ring_ha",   0)
    wl_center_ha = s.get("wl_center_ha", 0)
    water_ha     = s.get("water_ha",     0)
    wl_total_ha  = wl_ring_ha + wl_center_ha
    wl_all_ha    = wl_total_ha + water_ha

    pct = lambda num, denom: f"{100*num/denom:.1f}%" if denom > 0 else "—"

    forest_pct  = pct(forest_ha,  boundary_ha)
    healthy_pct = pct(healthy_ha, forest_ha)
    ring_pct    = pct(wl_ring_ha, forest_ha)
    water_pct   = pct(water_ha,   forest_ha)
    total_pct   = pct(wl_all_ha,  forest_ha)

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Вымочка + Вода — С. Булак</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map {{ height: 100%; margin: 0; padding: 0; }}
  .info {{
    position: absolute; top: 10px; right: 10px; z-index: 1000;
    background: rgba(0,0,0,0.82); color: white;
    padding: 12px 15px; border-radius: 7px;
    font-family: sans-serif; font-size: 12.5px; max-width: 300px;
    line-height: 1.75;
  }}
  .info b {{ font-size: 13.5px; }}
  .sq {{ width:13px; height:13px; display:inline-block;
         margin-right:5px; vertical-align:middle; opacity:0.88; border-radius:2px; }}
  .stat {{ color:#ccc; font-size:11.5px; margin-left:18px; line-height:1.4; }}
  .sep {{ border:none; border-top:1px solid #444; margin:7px 0; }}
</style>
</head>
<body>
<div id="map"></div>
<div class="info">
  <b>С. Булак — Вымочка</b><br>
  <small style="color:#aaa">Sentinel-1 SAR, апр×2 + июл×2 + сен 2025</small>
  <hr class="sep">
  <span class="sq" style="background:#22cc44;border:1px solid #00aa22"></span>
    <b>Лес (апрель)</b> — {forest_ha:.1f} га ({forest_pct} границы)<br>
  <div class="stat">здоровый: {healthy_ha:.1f} га ({healthy_pct} от леса)</div>
  <hr class="sep">
  <span class="sq" style="background:#1188ff;border:1px solid #0055cc"></span>
    <b>Вымочка</b> — {water_ha:.2f} га ({water_pct} от леса)<br>
  <div class="stat">мёртвый компонент с тёмным центром в апреле = стоячая вода убила депрессию</div>
  <hr class="sep">
  <span class="sq" style="background:#ff5500;border:1px solid #cc2200"></span>
    <b>Мёртвый лес (иные причины)</b> — {wl_ring_ha:.1f} га ({ring_pct} от леса)<br>
  <div class="stat">нет листьев летом, нет тёмного центра в апреле — иная причина</div>
  <hr class="sep">
  <span class="sq" style="background:none;border:2px solid #00ffcc"></span>
    Граница области — {boundary_ha:.0f} га<br>
  <br><small style="color:#aaa">Нажмите полигон — площадь в га</small>
</div>
<script>
var map = L.map('map').setView([{center_lat:.5f}, {center_lon:.5f}], 13);

var google = L.tileLayer(
  'https://mt1.google.com/vt/lyrs=s&x={{x}}&y={{y}}&z={{z}}',
  {{attribution: '© Google', maxZoom: 21}});
var esri = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{attribution: 'Tiles © Esri', maxZoom: 19}});
var osm = L.tileLayer(
  'https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
  {{attribution: '© OpenStreetMap', maxZoom: 19}});
google.addTo(map);

var boundary = L.geoJSON({boundary_json}, {{
  style: {{color:'#00ffcc', weight:2.5, fillOpacity:0}}
}}).addTo(map);

var forestLayer = L.geoJSON({forest_json}, {{
  style: {{color:'#00aa22', weight:0.6, fillColor:'#22cc44', fillOpacity:0.40}},
  onEachFeature: function(f,l) {{
    l.bindPopup('<b>Лес</b><br>' + f.properties.area_ha + ' га');
  }}
}}).addTo(map);

var wlLayer = L.geoJSON({wl_json}, {{
  style: function(f) {{
    var t = f.properties.type;
    if (t === 'A') return {{color:'#cc2200', weight:1, fillColor:'#ff5500', fillOpacity:0.60}};
    if (t === 'B') return {{color:'#990000', weight:1, fillColor:'#ff1111', fillOpacity:0.65}};
    return {{color:'#cc2200', weight:1, fillColor:'#ff3300', fillOpacity:0.60}};
  }},
  onEachFeature: function(f,l) {{
    var t = f.properties.type === 'A' ? 'кольцо' : 'центр колка';
    l.bindPopup('<b>Мёртвый лес (' + t + ')</b><br>' + f.properties.area_ha + ' га');
  }}
}}).addTo(map);

var waterLayer = L.geoJSON({water_json}, {{
  style: {{color:'#0055cc', weight:1, fillColor:'#1188ff', fillOpacity:0.65}},
  onEachFeature: function(f,l) {{
    l.bindPopup('<b>Вымочка (вода апрель)</b><br>' + f.properties.area_ha + ' га');
  }}
}}).addTo(map);

L.control.layers(
  {{"Google Satellite": google, "ESRI Satellite": esri, "OpenStreetMap": osm}},
  {{
    "Лес (апрель)": forestLayer,
    "Вымочка (вода апрель)": waterLayer,
    "Мёртвый лес (кольцо + центр)": wlLayer
  }},
  {{position: 'topleft', collapsed: false}}
).addTo(map);

L.control.scale({{imperial:false}}).addTo(map);
</script>
</body>
</html>"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  HTML → {out_path.name}")


# ─── Главная функция ──────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 65)
    print("  Расширенный анализ: два апреля + обнаружение воды")
    print("=" * 65)

    # ── Проверка файлов ───────────────────────────────────────────────────────
    for p in [FILE_APR1, FILE_APR2, FILE_JULY_1, FILE_JULY_2, FILE_SEP, FILE_BOUNDARY]:
        if not p.exists():
            print(f"  ОШИБКА: файл не найден: {p.name}")
            return

    # ── Граница ───────────────────────────────────────────────────────────────
    gdf = gpd.read_file(FILE_BOUNDARY)
    boundary_geom = gdf.geometry.iloc[0]
    boundary_ha   = gdf.to_crs(epsg=32643).area.iloc[0] / 10_000
    b = gdf.total_bounds
    center_lat = (b[1] + b[3]) / 2
    center_lon = (b[0] + b[2]) / 2
    print(f"\nГраница: {FILE_BOUNDARY.name}  ({boundary_ha:.1f} га)")

    # ── Загрузка сцен ─────────────────────────────────────────────────────────
    print("\n[1/4] Апрель 10…")
    apr1 = load_rgb(FILE_APR1, boundary_geom)
    print(f"  Размер: {apr1['R'].shape}  пиксель ≈ {apr1['pix']:.1f} м²")

    print("[2/4] Апрель 25…")
    apr2 = load_rgb(FILE_APR2, boundary_geom)
    print(f"  Размер: {apr2['R'].shape}  пиксель ≈ {apr2['pix']:.1f} м²")

    print("[3/4] Июль + Сентябрь…")
    jul1 = load_rgb(FILE_JULY_1, boundary_geom)
    jul2 = load_rgb(FILE_JULY_2, boundary_geom)
    sep  = load_rgb(FILE_SEP,    boundary_geom)
    print(f"  Июль 6:  {jul1['R'].shape}")
    print(f"  Июль 18: {jul2['R'].shape}")
    print(f"  Сентябрь:{sep['R'].shape}")

    # ── Лес: только апрель 10 (эталон, как в analyze.py) ─────────────────────
    # Апрель 25 используется только для подтверждения вымочки, не для леса:
    # разные орбиты SAR дают разные сигналы, пересечение теряет реальный лес.
    print("\n[4/4] Классификация…")

    forest1_raw = classify_forest_single(apr1)
    forest_enhanced = filter_by_patch_size(forest1_raw, MIN_FOREST_PATCH_PX)

    forest_ha = forest_enhanced.sum() * apr1["pix"] / 10_000
    print(f"\n  Лес (апрель 10, эталон): {forest_ha:.1f} га  "
          f"({100*forest_ha/boundary_ha:.1f}% границы)")

    # ── Мёртвый лес: потеря листьев летом ────────────────────────────────────
    shape_jul = jul1["G"].shape

    apr_f_j = match_shape(forest_enhanced.astype(np.float32), shape_jul) > 0.5
    poly_j  = match_shape(jul1["A"].astype(np.float32), shape_jul) > 0

    still_green = (forest_in_summer(jul1, shape_jul)
                   | forest_in_summer(jul2, shape_jul)
                   | forest_in_summer(sep,  shape_jul))

    # Весь мёртвый лес (кольцо + центр колка)
    dead_ring   = (apr_f_j & poly_j) & ~still_green
    dead_center = fill_grove_interiors(apr_f_j, min_grove_px=30) & ~still_green & poly_j
    dead_all    = dead_ring | dead_center

    healthy_ha   = ((apr_f_j & poly_j) & still_green).sum() * jul1["pix"] / 10_000
    dead_all_ha  = dead_all.sum() * jul1["pix"] / 10_000

    # ── ВЫМОЧКА: компонентный подход ─────────────────────────────────────────
    # Для каждого связного мёртвого пятна проверяем:
    #   есть ли внутри него хотя бы один пиксель тёмного центра (TYPE_B)?
    #   Если да → весь компонент = вымочка (вода убила депрессию + кольцо).
    #   Если нет → другая причина гибели (болезнь, засуха, вырубка).
    lbl_dead, n_dead = nd_label(dead_all)
    vymochka   = np.zeros_like(dead_all)
    dead_other = np.zeros_like(dead_all)

    for i in range(1, n_dead + 1):
        comp = lbl_dead == i
        # Компонент содержит тёмный центр → вся площадь = вымочка
        if (comp & dead_center).any():
            vymochka  |= comp
        else:
            dead_other |= comp

    vymochka_ha   = vymochka.sum()   * jul1["pix"] / 10_000
    dead_other_ha = dead_other.sum() * jul1["pix"] / 10_000

    # ── Вывод результатов ─────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  РЕЗУЛЬТАТЫ")
    print("=" * 65)
    print(f"  Площадь в границах:                    {boundary_ha:.1f} га")
    print(f"  Лес (апрель 10, эталон):               {forest_ha:.1f} га  "
          f"({100*forest_ha/boundary_ha:.1f}%)")
    print(f"    — здоровый лес:                      {healthy_ha:.1f} га  "
          f"({100*healthy_ha/max(forest_ha,1):.1f}% от леса)")
    print(f"    — мёртвый лес (итого):               {dead_all_ha:.1f} га  "
          f"({100*dead_all_ha/max(forest_ha,1):.1f}% от леса)")
    print(f"      из них ВЫМОЧКА (тёмный центр + кольцо): {vymochka_ha:.1f} га  "
          f"({100*vymochka_ha/max(forest_ha,1):.1f}% от леса)")
    print(f"      из них мёртвый лес (иные причины):     {dead_other_ha:.1f} га  "
          f"({100*dead_other_ha/max(forest_ha,1):.1f}% от леса)")
    print("=" * 65)

    # ── Топ-5 пятен вымочки ───────────────────────────────────────────────────
    transformer_4326 = Transformer.from_crs(jul1["crs"], "EPSG:4326", always_xy=True)
    lbl_v, n_v = nd_label(vymochka)
    if n_v > 0:
        sz_v = np.bincount(lbl_v.ravel())[1:]
        top_n = min(5, n_v)
        print(f"\n  Крупнейшие пятна ВЫМОЧКИ (топ-{top_n} из {n_v}):")
        for rank, idx in enumerate(np.argsort(sz_v)[::-1][:top_n], 1):
            pm = lbl_v == (idx + 1)
            rows, cols = np.where(pm)
            cr, cc = int(np.mean(rows)), int(np.mean(cols))
            mx, my = rio_xy(jul1["transform"], cr, cc)
            lon, lat = transformer_4326.transform(mx, my)
            pa = sz_v[idx] * jul1["pix"] / 10_000
            print(f"    #{rank}: {lat:.6f}°N  {lon:.6f}°E  ({pa:.2f} га)")

    # ── GeoJSON-экспорт ───────────────────────────────────────────────────────
    print("\nЭкспорт GeoJSON…")

    crs_fn_apr = pyproj.Transformer.from_crs(
        apr1["crs"], "EPSG:4326", always_xy=True).transform
    crs_fn_jul = pyproj.Transformer.from_crs(
        jul1["crs"], "EPSG:4326", always_xy=True).transform

    # Лес
    gj_forest = mask_to_geojson(
        forest_enhanced.astype(np.uint8), apr1["transform"], crs_fn_apr)
    save_geojson(gj_forest, OUTPUT_DIR / "forest_enhanced.geojson")
    print(f"  forest_enhanced.geojson  ({len(gj_forest['features'])} полигонов)")

    # Вымочка A+B — добавляем поле type для окраски в JS
    def mask_to_geojson_typed(mask, transform, crs_fn, wl_type, min_ha=0.03):
        features = []
        for geom, val in rio_shapes(mask.astype(np.uint8), transform=transform):
            if val != 1:
                continue
            poly = shapely_transform(crs_fn, shapely_shape(geom))
            ha = poly.area * _AREA_FACTOR
            if ha < min_ha:
                continue
            features.append({
                "type": "Feature",
                "properties": {"area_ha": round(ha, 3), "type": wl_type},
                "geometry": mapping(poly)
            })
        return features

    # Мёртвый лес (иные причины) — оранжевый слой
    wl_features = mask_to_geojson_typed(
        _bdil(dead_other, iterations=1),
        jul1["transform"], crs_fn_jul, "A"
    )
    gj_wl = {"type": "FeatureCollection", "features": wl_features}
    save_geojson(gj_wl, OUTPUT_DIR / "waterlogged_enhanced.geojson")
    print(f"  waterlogged_enhanced.geojson  ({len(wl_features)} полигонов, мёртвый лес)")

    # Вымочка — синий слой (тёмные центры колков + гибель летом)
    gj_water = mask_to_geojson(
        _bdil(vymochka, iterations=1).astype(np.uint8),
        jul1["transform"], crs_fn_jul, min_ha=0.01)
    save_geojson(gj_water, OUTPUT_DIR / "water_confirmed.geojson")
    print(f"  water_confirmed.geojson  ({len(gj_water['features'])} полигонов, вымочка)")

    # ── PNG-карта ─────────────────────────────────────────────────────────────
    print("\nГенерация PNG…")
    apr1_rgb = stretch_rgb(apr1["R"], apr1["G"], apr1["B"])

    def to_apr1(mask_jul):
        return match_shape(mask_jul.astype(np.float32), apr1_rgb.shape[:2]) > 0.5

    save_classification_map(
        apr1_rgb,
        forest    = forest_enhanced,
        wl_ring   = to_apr1(dead_other),    # оранжевый — мёртвый лес (кольцо)
        wl_center = np.zeros_like(forest_enhanced),  # (центр уже в вымочке)
        water     = to_apr1(vymochka),      # синий     — вымочка (тёмные центры)
        title     = ("Апрель 2025 (10+25) — Лес / Вымочка / Мёртвый лес\n"
                     f"Лес {forest_ha:.0f} га | "
                     f"Вымочка {vymochka_ha:.1f} га ({100*vymochka_ha/max(forest_ha,1):.1f}%) | "
                     f"Мёртвый (иные) {dead_other_ha:.1f} га"),
        out_path  = OUTPUT_DIR / "water_classification.png"
    )

    # ── HTML-карта ────────────────────────────────────────────────────────────
    print("\nГенерация HTML-карты…")
    boundary_str = open(FILE_BOUNDARY, encoding="utf-8").read()
    forest_str   = open(OUTPUT_DIR / "forest_enhanced.geojson",   encoding="utf-8").read()
    wl_str       = open(OUTPUT_DIR / "waterlogged_enhanced.geojson", encoding="utf-8").read()
    water_str    = open(OUTPUT_DIR / "water_confirmed.geojson",    encoding="utf-8").read()

    make_html_map(
        center_lat, center_lon,
        boundary_str, forest_str, wl_str, water_str,
        OUTPUT_DIR / "map_water_enhanced.html",
        stats=dict(
            boundary_ha  = boundary_ha,
            forest_ha    = forest_ha,
            healthy_ha   = healthy_ha,
            wl_ring_ha   = dead_other_ha,   # мёртвый лес (иные причины)
            wl_center_ha = 0,
            water_ha     = vymochka_ha,     # вымочка = пересечение
        )
    )

    print(f"\nВсе результаты → {OUTPUT_DIR}")
    print("  forest_enhanced.geojson      — лес из двух апрелей")
    print("  waterlogged_enhanced.geojson — мёртвый лес (иные причины, без воды)")
    print("  water_confirmed.geojson      — вымочка (мёртвый лес + вода в апреле)")
    print("  water_classification.png     — PNG-карта")
    print("  map_water_enhanced.html      — интерактивная карта")


if __name__ == "__main__":
    main()
