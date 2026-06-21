"""
Верификация координат пятен вымочки.
Для каждой точки вырезает кроп ~600x600м из апрельского и двух июльских снимков,
сохраняет 5 PNG в output/patch_N_verification.png
"""

import math
import numpy as np
import rasterio
from rasterio.transform import rowcol
from rasterio.windows import from_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from pyproj import Transformer

DIR = Path(__file__).parent

FILE_APRIL  = DIR / "10 apr 2025.tiff"
FILE_JULY_1 = DIR / "6 jul 2025.tiff"
FILE_JULY_2 = DIR / "18 jul 2025.tiff"
FILE_SEP    = DIR / "28 sep 2025.tiff"
OUTPUT_DIR  = DIR / "output"

PATCHES = [
    (1, 53.806405, 68.259170, 0.94),
    (2, 53.836800, 68.243936, 0.72),
    (3, 53.846148, 68.341891, 0.67),
    (4, 53.829787, 68.266787, 0.63),
    (5, 53.843901, 68.330922, 0.62),
]

HALF_M = 400  # половина стороны кропа в метрах Web Mercator


def load_crop(tiff_path: Path, lat: float, lon: float, half_m: float = HALF_M):
    with rasterio.open(tiff_path) as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        x_c, y_c = tr.transform(lon, lat)

        win = from_bounds(
            x_c - half_m, y_c - half_m,
            x_c + half_m, y_c + half_m,
            src.transform
        ).round_lengths().round_offsets()

        data = src.read([1, 2, 3], window=win)
        tf   = src.window_transform(win)

    row_c, col_c = rowcol(tf, x_c, y_c)
    return data, (int(row_c), int(col_c))


def make_rgb(data: np.ndarray, pct=(2, 98)) -> np.ndarray:
    def stretch(ch):
        c = ch.astype(np.float32)
        valid = c[c > 0]
        if len(valid) < 10:
            return np.zeros_like(c)
        lo, hi = np.percentile(valid, pct[0]), np.percentile(valid, pct[1])
        return np.clip((c - lo) / (hi - lo + 1e-6), 0, 1)
    return np.stack([stretch(data[0]), stretch(data[1]), stretch(data[2])], axis=-1)


def plot_chip(ax, rgb, center, title):
    ax.imshow(rgb, interpolation="nearest")
    r, c = center
    # Красный перекрестье в центре
    ax.axhline(r, color="red", linewidth=0.8, alpha=0.7)
    ax.axvline(c, color="red", linewidth=0.8, alpha=0.7)
    ax.plot(c, r, "o", color="red", markersize=6, markeredgewidth=1.5,
            markerfacecolor="none")
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    for rank, lat, lon, area in PATCHES:
        print(f"Точка #{rank}: {lat}°N  {lon}°E  ({area:.2f} га) …", end=" ", flush=True)

        try:
            apr_data,  apr_c  = load_crop(FILE_APRIL,  lat, lon)
            jul1_data, jul1_c = load_crop(FILE_JULY_1, lat, lon)
            jul2_data, jul2_c = load_crop(FILE_JULY_2, lat, lon)
            sep_data,  sep_c  = load_crop(FILE_SEP,    lat, lon)
        except Exception as e:
            print(f"ОШИБКА: {e}")
            continue

        apr_rgb  = make_rgb(apr_data)
        jul1_rgb = make_rgb(jul1_data)
        jul2_rgb = make_rgb(jul2_data)
        sep_rgb  = make_rgb(sep_data)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
        fig.patch.set_facecolor("#1a1a1a")
        fig.suptitle(
            f"Вымочка #{rank}   {lat:.6f}°N  {lon:.6f}°E   {area:.2f} га",
            fontsize=12, fontweight="bold", color="white"
        )

        plot_chip(axes[0], apr_rgb,  apr_c,
                  "Апрель — эталон леса")
        plot_chip(axes[1], jul1_rgb, jul1_c,
                  "6 июля — нет листьев?")
        plot_chip(axes[2], jul2_rgb, jul2_c,
                  "18 июля — нет листьев?")
        plot_chip(axes[3], sep_rgb,  sep_c,
                  "28 сентября — подтверждение")

        for ax in axes:
            ax.title.set_color("white")

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out = OUTPUT_DIR / f"patch_{rank}_verification.png"
        plt.savefig(out, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"→ {out.name}")

    print("\nГотово! Файлы в папке output/")


if __name__ == "__main__":
    main()
