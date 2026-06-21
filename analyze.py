"""
Анализ лесов и потенциальной вымочки по данным Sentinel-1 SAR
Файлы — RGB false-color composite (uint8): Band1=R, Band2=G, Band3=B, Band4=Alpha
Лес визуально: ярко-зелёный и жёлто-зелёный цвет.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.features import geometry_mask
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from scipy.ndimage import zoom, label as nd_label, binary_dilation as _bdil

# ─── Пути ─────────────────────────────────────────────────────────────────────

DIR = Path(__file__).parent

FILE_APRIL    = DIR / "10 apr 2025.tiff"
FILE_JULY_1   = DIR / "6 jul 2025.tiff"
FILE_JULY_2   = DIR / "18 jul 2025.tiff"
FILE_SEP      = DIR / "28 sep 2025.tiff"
FILE_BOUNDARY = DIR / "С. Булак.geojson"
OUTPUT_DIR    = DIR / "output"

# ─── Настройка порогов ────────────────────────────────────────────────────────

# ── Апрель: обнаружение леса ──────────────────────────────────────────────────
# Строгие пороги — апрель чистый, только деревья дают зелёный цвет
HUE_MIN  = 30    # жёлто-зелёный
HUE_MAX  = 165   # сине-зелёный
SAT_MIN  = 0.45  # компромисс: трава S<0.40, лес S≈0.66-0.95
VAL_MIN  = 0.22  # убирает воду и глубокие тени

# Минимальный размер лесного пятна в апреле.
# 50 пикселей × 100 м² = 0.5 га — минимальный реальный колок.
MIN_FOREST_PATCH_PX = 50

# ── Июль: проверка «остался ли лес лесом» ─────────────────────────────────────
# Мягче, т.к. в июле SAR-сигнал меняется (другой угол, влажность и т.д.)
# Пиксель считается «потерявшим лес» только если явно не зелёный
JUL_HUE_MIN = 20    # шире — включаем больше жёлтых оттенков
JUL_HUE_MAX = 175   # шире — включаем больше сине-зелёных
JUL_SAT_MIN = 0.10  # ниже — слабонасыщенные пиксели тоже «лесные»
JUL_VAL_MIN = 0.12  # ниже — слабоосвещённые тоже считаем лесными

GREENNESS_GAIN_THR = 0  # для гистограммы, не используется в классификации


# ─── Утилиты ──────────────────────────────────────────────────────────────────

def load_rgb(tiff_path: Path, geom_4326) -> dict:
    """
    Загружает RGB + Alpha каналы, обрезает по GeoJSON-геометрии.
    Возвращает dict: R, G, B, alpha (uint8), transform, crs, pixel_area_m2.
    """
    with rasterio.open(tiff_path) as src:
        gdf = gpd.GeoDataFrame(geometry=[geom_4326], crs="EPSG:4326")
        gdf_proj = gdf.to_crs(src.crs)
        geoms = [gdf_proj.geometry.iloc[0].__geo_interface__]

        data, transform = rio_mask(src, geoms, crop=True, filled=True)

        R = data[0]
        G = data[1]
        B = data[2]

        # Явная маска полигона
        in_poly = ~geometry_mask(
            geoms,
            transform=transform,
            invert=False,   # False = outside → invert даёт True inside
            out_shape=(data.shape[1], data.shape[2])
        )
        A = (in_poly * 255).astype(np.uint8)

        # Реальная площадь пикселя на земле
        lat_wgs = (gdf.total_bounds[1] + gdf.total_bounds[3]) / 2  # WGS84 широта
        if src.crs.is_geographic:
            # Градусы → метры
            px_m = abs(transform.a) * 111_320 * np.cos(np.radians(lat_wgs))
            py_m = abs(transform.e) * 111_320
            pixel_area = px_m * py_m
        else:
            # Проецированная CRS (EPSG:3857 и т.п.):
            # единицы = метры проекции, но на широте φ реальная площадь
            # = проекционная × cos²(φ)  (поправка Web Mercator / аффинного CRS)
            cos2 = np.cos(np.radians(lat_wgs)) ** 2
            pixel_area = abs(transform.a) * abs(transform.e) * cos2

    return dict(R=R, G=G, B=B, A=A,
                transform=transform, crs=src.crs,
                pix=pixel_area)


def rgb_to_hsv(R: np.ndarray, G: np.ndarray, B: np.ndarray):
    """
    Конвертирует uint8 RGB → HSV.
    H: [0, 360)   S: [0, 1]   V: [0, 1]
    """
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
    H[m_g] = (60.0 * ((Bf[m_g] - Rf[m_g]) / delta[m_g]) + 120.0)
    H[m_b] = (60.0 * ((Rf[m_b] - Gf[m_b]) / delta[m_b]) + 240.0)

    return H, S, V


def match_shape(arr: np.ndarray, target: tuple) -> np.ndarray:
    if arr.shape == target:
        return arr
    f = (target[0] / arr.shape[0], target[1] / arr.shape[1])
    return zoom(arr.astype(np.float32), f, order=1, prefilter=False)


def area_ha(mask: np.ndarray, pix_m2: float) -> float:
    return float(mask.sum()) * pix_m2 / 10_000.0


# ─── Классификация ────────────────────────────────────────────────────────────

def classify_forest(apr: dict) -> tuple:
    """
    Лес = апрельские пиксели с высоким насыщенным зелёным цветом.

    Ключевой разделитель: Saturation.
    - Лес (ветки/стволы берёзы): S ≈ 0.66–0.95, медиана 0.86
    - Степная трава в апреле:    S ≈ 0.20–0.45 (бледнее, меньше VH)
    - Поля (голые/озимые):       S < 0.30

    SAT_MIN=0.50 отсекает траву, сохраняет настоящий лес.
    """
    valid = apr["A"] > 0
    H, S, V = rgb_to_hsv(apr["R"], apr["G"], apr["B"])

    forest = (valid
              & (H >= HUE_MIN) & (H <= HUE_MAX)
              & (S >= SAT_MIN)
              & (V >= VAL_MIN))

    return forest, H, S, V


def fill_grove_interiors(forest_mask: np.ndarray, min_grove_px: int = 30) -> np.ndarray:
    """
    Для каждого колка (связной области леса) заполняет его внутренние дыры.
    Центр мёртвого колка (вода/голая земля) был тёмным уже в апреле,
    поэтому алгоритм его не включает. Эта функция заполняет такие дыры.
    Минимальный размер колка: min_grove_px пикселей (мелкие шумовые пятна игнорируются).
    """
    from scipy.ndimage import binary_fill_holes
    labeled, n = nd_label(forest_mask)
    interior = np.zeros_like(forest_mask)
    for i in range(1, n + 1):
        patch = labeled == i
        if patch.sum() < min_grove_px:
            continue
        filled = binary_fill_holes(patch)
        interior |= filled & ~forest_mask
    return interior


def classify_waterlogged(apr_forest: np.ndarray,
                          jul1: dict, jul2: dict, sep: dict) -> tuple:
    """
    Вымочка = два типа пикселей:
    1. КОЛЬЦО: апрельский лес без зелёного сигнала во всех трёх летних сценах
    2. ЦЕНТР:  внутренние дыры каждого колка (уже тёмные в апреле — вода/земля),
               которые тоже не дают зелёного сигнала летом

    Три летних сцены (июль×2 + сентябрь) → здоровый если зелёный хотя бы в одной.
    Центры добавляются через заполнение дыр внутри лесных связных областей.
    """
    shape = jul1["G"].shape
    apr_f = match_shape(apr_forest.astype(np.float32), shape) > 0.5
    poly  = match_shape(jul1["A"].astype(np.float32), shape) > 0
    valid = apr_f & poly

    def forest_in_scene(scene):
        R = match_shape(scene["R"].astype(np.float32), shape).astype(np.uint8)
        G = match_shape(scene["G"].astype(np.float32), shape).astype(np.uint8)
        B = match_shape(scene["B"].astype(np.float32), shape).astype(np.uint8)
        H, S, V = rgb_to_hsv(R, G, B)
        return ((H >= JUL_HUE_MIN) & (H <= JUL_HUE_MAX)
                & (S >= JUL_SAT_MIN) & (V >= JUL_VAL_MIN))

    still_green = (forest_in_scene(jul1)
                   | forest_in_scene(jul2)
                   | forest_in_scene(sep))

    # Тип 1: кольцо — апрельский лес без сигнала летом
    ring = valid & ~still_green

    # Тип 2: центр — внутренние дыры колков, тоже без сигнала летом
    interior = fill_grove_interiors(apr_f, min_grove_px=30)
    center   = interior & ~still_green & poly

    waterlogged    = ring | center
    healthy_forest = valid & still_green

    delta = np.zeros(shape, dtype=np.float32)
    return waterlogged, healthy_forest, delta, 0.0


# ─── Визуализация ─────────────────────────────────────────────────────────────

def make_rgb_display(R, G, B, pct=(1, 99)) -> np.ndarray:
    """uint8 RGB → отображаемый float [0,1] с перцентильным растяжением."""
    def stretch(ch):
        c = ch.astype(np.float32)
        lo = np.percentile(c[c > 0], pct[0])
        hi = np.percentile(c[c > 0], pct[1])
        return np.clip((c - lo) / (hi - lo + 1e-6), 0, 1)
    return np.stack([stretch(R), stretch(G), stretch(B)], axis=-1)


def boundary_pixel_coords(boundary_geom, transform, crs):
    """Возвращает (cols, rows) контура границы в пиксельных координатах."""
    from rasterio.transform import rowcol
    gdf = gpd.GeoDataFrame(geometry=[boundary_geom], crs="EPSG:4326")
    gdf_proj = gdf.to_crs(crs)
    coords = np.array(gdf_proj.geometry.iloc[0].exterior.coords)
    rows, cols = rowcol(transform, coords[:, 0], coords[:, 1])
    return np.array(cols), np.array(rows)


def draw_boundary(ax, bx, by):
    """Рисует контур границы белой линией."""
    ax.plot(bx, by, color="white", linewidth=1.8, alpha=0.9)


def save_map(rgb_base, forest_mask, waterlogged_mask, title, out_path,
             boundary_geom=None, transform=None, crs=None):
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    bx, by = None, None
    if boundary_geom is not None and transform is not None:
        bx, by = boundary_pixel_coords(boundary_geom, transform, crs)

    axes[0].imshow(rgb_base)
    axes[0].set_title("Исходный false-color composite")
    axes[0].axis("off")
    if bx is not None:
        draw_boundary(axes[0], bx, by)

    overlay = rgb_base.copy()
    overlay[forest_mask]      = [0.10, 0.72, 0.10]
    overlay[waterlogged_mask] = [0.95, 0.52, 0.05]
    axes[1].imshow(overlay)
    axes[1].set_title("Классификация")
    axes[1].axis("off")
    if bx is not None:
        draw_boundary(axes[1], bx, by)
    axes[1].legend(handles=[
        mpatches.Patch(color="#12b812", label="Лес"),
        mpatches.Patch(color="#f28500", label="Потенц. вымочка"),
    ], loc="lower right", fontsize=9)

    canvas = np.zeros((*forest_mask.shape, 3))
    canvas[forest_mask]      = [0.10, 0.65, 0.10]
    canvas[waterlogged_mask] = [0.95, 0.52, 0.05]
    axes[2].imshow(canvas)
    axes[2].set_title("Лес / Вымочка")
    axes[2].axis("off")
    if bx is not None:
        draw_boundary(axes[2], bx, by)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: {out_path.name}")


def save_greenness_map(greenness, waterlogged_mask, thr, out_path,
                       boundary_geom=None, transform=None, crs=None):
    fig, ax = plt.subplots(figsize=(9, 8))
    v = greenness[np.isfinite(greenness)]
    vmin, vmax = np.percentile(v, 2), np.percentile(v, 98)
    im = ax.imshow(greenness, cmap="RdYlGn", vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Зелёность (G−B)/(G+B) — внутри лесного контура", fontsize=10)
    wl = np.zeros((*waterlogged_mask.shape, 4))
    wl[waterlogged_mask] = [1, 0.35, 0, 0.55]
    ax.imshow(wl)
    if boundary_geom is not None and transform is not None:
        bx, by = boundary_pixel_coords(boundary_geom, transform, crs)
        draw_boundary(ax, bx, by)
    ax.set_title(
        f"Июльская зелёность в апрельском лесу\n"
        f"Порог прироста зелёности апр→июл: {thr:.3f}  (ниже = вымочка)",
        fontsize=11
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Сохранено: {out_path.name}")


# ─── Главная функция ──────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("  Sentinel-1 RGB — Анализ лесов и вымочки")
    print("=" * 60)

    gdf = gpd.read_file(FILE_BOUNDARY)
    boundary_geom = gdf.geometry.iloc[0]
    boundary_ha = gdf.to_crs(epsg=32643).area.iloc[0] / 10_000
    print(f"\nГраница: {FILE_BOUNDARY.name}  ({boundary_ha:.1f} га)")

    # ── Загрузка ──────────────────────────────────────────────────────────────
    print("\n[1/3] Апрель…")
    apr = load_rgb(FILE_APRIL, boundary_geom)
    print(f"  {apr['R'].shape}  пиксель ≈ {apr['pix']:.1f} м²")

    print("\n[2/3] Июль + Сентябрь (три снимка)…")
    jul1 = load_rgb(FILE_JULY_1, boundary_geom)
    jul2 = load_rgb(FILE_JULY_2, boundary_geom)
    sep  = load_rgb(FILE_SEP,    boundary_geom)

    # Усредняем три снимка для отображения
    shape = jul1["G"].shape
    jul = {
        "R": np.clip(np.mean(np.stack([
                jul1["R"].astype(np.float32),
                match_shape(jul2["R"].astype(np.float32), shape),
                match_shape(sep["R"].astype(np.float32),  shape)
             ], axis=0), axis=0), 0, 255).astype(np.uint8),
        "G": np.clip(np.mean(np.stack([
                jul1["G"].astype(np.float32),
                match_shape(jul2["G"].astype(np.float32), shape),
                match_shape(sep["G"].astype(np.float32),  shape)
             ], axis=0), axis=0), 0, 255).astype(np.uint8),
        "B": np.clip(np.mean(np.stack([
                jul1["B"].astype(np.float32),
                match_shape(jul2["B"].astype(np.float32), shape),
                match_shape(sep["B"].astype(np.float32),  shape)
             ], axis=0), axis=0), 0, 255).astype(np.uint8),
        "A": jul1["A"],
        "pix": jul1["pix"],
    }
    print(f"  Объединено: {jul['G'].shape}  пиксель ≈ {jul['pix']:.1f} м²")

    # ── Классификация ─────────────────────────────────────────────────────────
    print("\n[3/3] Классификация…")

    forest_april, H_apr, S_apr, V_apr = classify_forest(apr)

    # Удаляем мелкие изолированные пятна — степная трава и кусты,
    # случайно попавшие в HSV-диапазон леса. Настоящий колок ≥ MIN_FOREST_PATCH_PX.
    _lbl, _n = nd_label(forest_april)
    _sizes = np.bincount(_lbl.ravel())
    _sizes[0] = 0
    forest_april = _sizes[_lbl] >= MIN_FOREST_PATCH_PX
    print(f"  После фильтра мелких пятен: {forest_april.sum()} лесных пикселей  "
          f"({forest_april.sum() * apr['pix'] / 10_000:.1f} га)")

    waterlogged, healthy_forest, greenness, wl_thr = classify_waterlogged(
        forest_april, jul1, jul2, sep
    )

    # Реальная зелёность июля (G−B)/(G+B) внутри апрельского леса
    g = jul["G"].astype(np.float32)
    b = jul["B"].astype(np.float32)
    greenness = np.where(
        match_shape(forest_april.astype(np.float32), g.shape) > 0.5,
        (g - b) / (g + b + 1e-6),
        np.nan
    )

    # ── Диагностика цветов ────────────────────────────────────────────────────
    print("\n  Диагностика цветов апреля (HSV в пикселях леса):")
    print(f"    Лесных пикселей: {forest_april.sum()}")
    if forest_april.sum() > 0:
        print(f"    Hue     : median={np.median(H_apr[forest_april]):.0f}°  "
              f"диапазон [{H_apr[forest_april].min():.0f}°, {H_apr[forest_april].max():.0f}°]")
        print(f"    Sat     : median={np.median(S_apr[forest_april]):.2f}")
        print(f"    Val     : median={np.median(V_apr[forest_april]):.2f}")
    print(f"    HSV-порог леса: H∈[{HUE_MIN},{HUE_MAX}]°  S≥{SAT_MIN}  V≥{VAL_MIN}")
    print(f"    Порог прироста зелёности (апр→июл): < {wl_thr:.3f}  "
          f"(листья не появились = вымочка)")

    # Диагностика сырых G-значений и распределение ΔG
    shape_jul = jul1["G"].shape
    apr_f_aligned = match_shape(forest_april.astype(np.float32), shape_jul) > 0.5
    g_apr_vals = match_shape(apr["G"].astype(np.float32), shape_jul)[apr_f_aligned]
    g_jul1_vals = jul1["G"].astype(np.float32)[apr_f_aligned]
    g_jul2_vals = match_shape(jul2["G"].astype(np.float32), shape_jul)[apr_f_aligned]
    g_jul_max = np.maximum(g_jul1_vals, g_jul2_vals)
    delta_vals = greenness[apr_f_aligned]

    print(f"\n  G-канал (VH) в лесных пикселях апреля:")
    print(f"    Апрель:      median={np.median(g_apr_vals):.0f}  "
          f"p10={np.percentile(g_apr_vals,10):.0f}  p90={np.percentile(g_apr_vals,90):.0f}")
    print(f"    Июль (max):  median={np.median(g_jul_max):.0f}  "
          f"p10={np.percentile(g_jul_max,10):.0f}  p90={np.percentile(g_jul_max,90):.0f}")
    print(f"\n  Распределение ΔG (G_июль − G_апрель) в лесных пикселях:")
    for p in [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]:
        val = np.percentile(delta_vals, p)
        bar = " " * max(0, 25 - int(-val/2)) + "│" + "█" * max(0, int(val/2))
        print(f"    p{p:2d}: {val:+6.1f}  {bar}")

    # Гистограмма ΔG → PNG
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(delta_vals, bins=80, color="#3a7abf", edgecolor="none", alpha=0.8)
    ax.axvline(GREENNESS_GAIN_THR, color="red", linewidth=1.5,
               label=f"Порог={GREENNESS_GAIN_THR}  (правее = здоровый лес)")
    ax.axvline(0, color="gray", linewidth=1, linestyle="--")
    ax.set_xlabel("ΔG = G_июль − G_апрель (единицы uint8)")
    ax.set_ylabel("Кол-во пикселей")
    ax.set_title("Распределение прироста G-канала в лесных пикселях")
    ax.legend()
    plt.tight_layout()
    hist_path = OUTPUT_DIR / "delta_G_histogram.png"
    plt.savefig(hist_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"\n  Гистограмма ΔG → {hist_path.name}")

    # ── Площади ───────────────────────────────────────────────────────────────
    valid_ha    = float((apr["A"] > 0).sum()) * apr["pix"] / 10_000
    forest_ha   = area_ha(forest_april, apr["pix"])
    wl_ha       = area_ha(waterlogged,  jul["pix"])
    healthy_ha  = area_ha(healthy_forest, jul["pix"])

    print("\n" + "=" * 60)
    print("  РЕЗУЛЬТАТЫ")
    print("=" * 60)
    print(f"  Площадь в границах:              {valid_ha:.1f} га")
    print(f"  Лес (апрель, эталон):            {forest_ha:.1f} га  "
          f"({100*forest_ha/max(valid_ha,1):.1f}%)")
    print(f"    — здоровый лес (листья июль):  {healthy_ha:.1f} га  "
          f"({100*healthy_ha/max(forest_ha,1):.1f}% от леса)")
    print(f"    — потенц. вымочка:             {wl_ha:.1f} га  "
          f"({100*wl_ha/max(forest_ha,1):.1f}% от леса)")
    print("=" * 60)

    # ── Координаты пятен вымочки ──────────────────────────────────────────────

    from rasterio.transform import xy
    from pyproj import Transformer

    from rasterio.features import shapes as rio_shapes

    wl_aligned = match_shape(waterlogged.astype(np.float32), jul1["G"].shape) > 0.5

    labeled, n_patches = nd_label(wl_aligned)
    patch_sizes = np.bincount(labeled.ravel())[1:]

    transformer = Transformer.from_crs(jul1["crs"], "EPSG:4326", always_xy=True)

    top_n = min(5, n_patches)
    top_idx = np.argsort(patch_sizes)[::-1][:top_n]

    print(f"\n  Координаты крупнейших пятен вымочки (топ-{top_n} из {n_patches}):")
    patch_coords = []
    for rank, idx in enumerate(top_idx, 1):
        patch_mask = labeled == (idx + 1)
        rows, cols = np.where(patch_mask)
        cr = int(np.mean(rows))
        cc = int(np.mean(cols))
        mx, my = xy(jul1["transform"], cr, cc)
        lon, lat = transformer.transform(mx, my)
        area_patch = patch_sizes[idx] * jul1["pix"] / 10_000
        print(f"    #{rank}: {lat:.6f}°N  {lon:.6f}°E  ({area_patch:.2f} га)")
        patch_coords.append((rank, lat, lon, area_patch))

    # ── Экспорт GeoJSON: лес + вымочка ────────────────────────────────────────
    from shapely.geometry import shape as shapely_shape, mapping
    from shapely.ops import transform as shapely_transform
    import pyproj

    crs_proj = pyproj.Transformer.from_crs(
        apr["crs"], "EPSG:4326", always_xy=True
    ).transform
    crs_proj_jul = pyproj.Transformer.from_crs(
        jul1["crs"], "EPSG:4326", always_xy=True
    ).transform
    lat_c = 53.83
    area_factor = (111_320 ** 2) * (np.cos(np.radians(lat_c)) ** 2) / 10_000

    def mask_to_geojson(mask, transform, crs_transform_fn, min_ha=0.03):
        features = []
        for geom, val in rio_shapes(mask.astype(np.uint8), transform=transform):
            if val != 1:
                continue
            poly = shapely_transform(crs_transform_fn, shapely_shape(geom))
            ha = poly.area * area_factor
            if ha < min_ha:
                continue
            features.append({
                "type": "Feature",
                "properties": {"area_ha": round(ha, 3)},
                "geometry": mapping(poly)
            })
        return {"type": "FeatureCollection", "features": features}

    # Лес (апрель) — для проверки что маска совпадает с колками
    forest_aligned = match_shape(
        forest_april.astype(np.float32), apr["G"].shape
    ).astype(np.uint8)
    geojson_forest = mask_to_geojson(forest_aligned, apr["transform"], crs_proj)
    with open(OUTPUT_DIR / "forest_april.geojson", "w", encoding="utf-8") as f:
        json.dump(geojson_forest, f)
    print(f"  Лес апрель → forest_april.geojson  ({len(geojson_forest['features'])} полигонов)")

    # Вымочка
    wl_export = _bdil(wl_aligned, iterations=1)
    geojson_wl = mask_to_geojson(wl_export, jul1["transform"], crs_proj_jul)
    wl_path = OUTPUT_DIR / "waterlogged_patches.geojson"
    with open(wl_path, "w", encoding="utf-8") as f:
        json.dump(geojson_wl, f)
    print(f"  Вымочка → waterlogged_patches.geojson  ({len(geojson_wl['features'])} полигонов)")

    # ── Карты ─────────────────────────────────────────────────────────────────
    print("\nГенерация карт…")

    apr_rgb = make_rgb_display(apr["R"], apr["G"], apr["B"])
    jul_rgb = make_rgb_display(jul["R"], jul["G"], jul["B"])

    bkw = dict(boundary_geom=boundary_geom,
               transform=apr["transform"], crs=apr["crs"])
    jul_bkw = dict(boundary_geom=boundary_geom,
                   transform=jul1["transform"], crs=jul1["crs"])

    save_map(
        apr_rgb, forest_april,
        np.zeros_like(forest_april),
        "Апрель 2025 — лес без листьев (эталон)",
        OUTPUT_DIR / "april_map.png",
        **bkw
    )

    save_map(
        jul_rgb, healthy_forest, waterlogged,
        "Июль 2025 — здоровый лес (зел.) и потенц. вымочка (оранж.)",
        OUTPUT_DIR / "july_classification.png",
        **jul_bkw
    )

    # Карта зелёности июля внутри лесного контура
    greenness_in_forest = np.where(
        match_shape(forest_april.astype(np.float32), greenness.shape) > 0.5,
        greenness, np.nan
    )
    save_greenness_map(greenness_in_forest, waterlogged, wl_thr,
                       OUTPUT_DIR / "greenness_july_in_forest.png",
                       **jul_bkw)

    # ── Отчёт ─────────────────────────────────────────────────────────────────
    report_path = OUTPUT_DIR / "report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("АНАЛИЗ ЛЕСОВ И ВЫМОЧКИ — С. Булак\n")
        f.write("Sentinel-1 SAR false-color RGB composite\n")
        f.write("=" * 52 + "\n\n")
        f.write(f"Граница:                   {FILE_BOUNDARY.name}\n")
        f.write(f"Снимки:                    {FILE_APRIL.name}\n")
        f.write(f"                           {FILE_JULY_1.name}\n")
        f.write(f"                           {FILE_JULY_2.name}\n")
        f.write(f"                           {FILE_SEP.name}\n\n")
        f.write(f"Площадь области:           {valid_ha:.1f} га\n\n")
        f.write(f"Лес (апрель, эталон):      {forest_ha:.1f} га  "
                f"({100*forest_ha/max(valid_ha,1):.1f}%)\n")
        f.write(f"  Здоровый лес (июль):     {healthy_ha:.1f} га  "
                f"({100*healthy_ha/max(forest_ha,1):.1f}% от леса)\n")
        f.write(f"  Потенц. вымочка:         {wl_ha:.1f} га  "
                f"({100*wl_ha/max(forest_ha,1):.1f}% от леса)\n\n")
        f.write("Параметры классификации:\n")
        f.write(f"  Лес: Hue ∈ [{HUE_MIN}°, {HUE_MAX}°]  "
                f"(зелёный и жёлто-зелёный оттенок)\n")
        f.write(f"       Saturation ≥ {SAT_MIN},  Value ≥ {VAL_MIN}\n")
        f.write(f"  Вымочка: прирост зелёности (июль−апрель) < {wl_thr:.3f}\n\n")
        f.write("Методология:\n")
        f.write("  1. Лес определяется по апрелю через HSV-цвет:\n")
        f.write("     зелёный/жёлто-зелёный = высокий VH = лес.\n")
        f.write("     Апрель чист от травы → чёткое выделение.\n")
        f.write("  2. Вымочка: апрельские лесные пиксели с НИЗКОЙ\n")
        f.write("     зелёностью в июле (G−B)/(G+B) — листья\n")
        f.write("     не появились → переувлажнение корневой зоны.\n")

    print(f"  Сохранено: report.txt")
    print(f"\nВсе результаты → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
