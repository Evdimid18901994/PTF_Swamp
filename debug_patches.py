"""
Диагностика: что алгоритм видит в апреле на каждом пятне вымочки.
Сохраняет PNG с HSV-значениями и маской леса прямо на кропе.
"""

import math
import numpy as np
import rasterio
from rasterio.transform import rowcol
from rasterio.windows import from_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from pyproj import Transformer

DIR = Path(__file__).parent
FILE_APRIL  = DIR / "10 apr 2025.tiff"
OUTPUT_DIR  = DIR / "output"

# ── те же пороги что в analyze.py ────────────────────────────────────────────
HUE_MIN = 30;  HUE_MAX = 165
SAT_MIN = 0.20; VAL_MIN = 0.18

PATCHES = [
    (1, 53.806405, 68.259170, 0.94),
    (2, 53.836800, 68.243936, 0.72),
    (3, 53.846148, 68.341891, 0.67),
    (4, 53.829787, 68.266787, 0.63),
    (5, 53.843901, 68.330922, 0.62),
]

HALF_M = 500   # кроп 1×1 км


def load_crop(path, lat, lon, half_m=HALF_M):
    with rasterio.open(path) as src:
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


def rgb_to_hsv(R, G, B):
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


def stretch(ch):
    c = ch.astype(np.float32)
    valid = c[c > 0]
    if len(valid) < 10:
        return np.zeros_like(c)
    lo, hi = np.percentile(valid, 2), np.percentile(valid, 98)
    return np.clip((c - lo) / (hi - lo + 1e-6), 0, 1)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    for rank, lat, lon, area in PATCHES:
        print(f"\n{'='*55}")
        print(f"  Точка #{rank}:  {lat}°N  {lon}°E  ({area} га)")
        print(f"{'='*55}")

        try:
            data, (r_c, c_c) = load_crop(FILE_APRIL, lat, lon)
        except Exception as e:
            print(f"  ОШИБКА загрузки: {e}")
            continue

        R, G, B = data[0], data[1], data[2]
        H, S, V = rgb_to_hsv(R, G, B)

        # Маска леса по тем же порогам
        forest = ((H >= HUE_MIN) & (H <= HUE_MAX)
                  & (S >= SAT_MIN) & (V >= VAL_MIN))

        # Зона вокруг центра ±10 пикселей
        rlo = max(0, r_c - 10); rhi = min(R.shape[0], r_c + 10)
        clo = max(0, c_c - 10); chi = min(R.shape[1], c_c + 10)
        center_f = forest[rlo:rhi, clo:chi]

        print(f"  Центральная зона ±10px:")
        print(f"    Пикселей «лес» : {center_f.sum()} из {center_f.size}")
        if center_f.sum() > 0:
            print(f"    H (Hue) в лесных px: "
                  f"median={np.median(H[rlo:rhi, clo:chi][center_f]):.0f}°")
            print(f"    S (Sat)             : "
                  f"median={np.median(S[rlo:rhi, clo:chi][center_f]):.2f}")
            print(f"    V (Val)             : "
                  f"median={np.median(V[rlo:rhi, clo:chi][center_f]):.2f}")
        else:
            print("    В центре лесных пикселей НЕТ → координата указывает на поле?")
            # Ближайший лесной пиксель
            fy, fx = np.where(forest)
            if len(fy):
                dists = np.sqrt((fy - r_c)**2 + (fx - c_c)**2)
                nearest = np.argmin(dists)
                d_px = dists[nearest]
                print(f"    Ближайший лесной пиксель: {d_px:.0f} px "
                      f"({d_px * 10:.0f} м) от центра")

        # ── Картинка: 4 панели ────────────────────────────────────────────────
        rgb_display = np.stack([stretch(R), stretch(G), stretch(B)], axis=-1)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.patch.set_facecolor("#111")
        fig.suptitle(
            f"#{rank}  {lat:.6f}°N  {lon:.6f}°E  |  April SAR  |  "
            f"Лесных px в центре: {center_f.sum()}/{center_f.size}",
            color="white", fontsize=11
        )

        # Исходный SAR
        axes[0].imshow(rgb_display, interpolation="nearest")
        axes[0].set_title("SAR апрель (RGB)", color="white", fontsize=9)

        # Маска леса
        axes[1].imshow(forest.astype(np.float32), cmap="Greens",
                       vmin=0, vmax=1, interpolation="nearest")
        axes[1].set_title("Маска «лес»", color="white", fontsize=9)

        # Hue карта
        h_disp = np.where(forest, H / 360.0, np.nan)
        im_h = axes[2].imshow(h_disp, cmap="hsv", vmin=0, vmax=1,
                               interpolation="nearest")
        axes[2].set_title("Hue в лесных px", color="white", fontsize=9)
        plt.colorbar(im_h, ax=axes[2], fraction=0.046, pad=0.04)

        # SAR + наложение леса
        overlay = rgb_display.copy()
        overlay[forest] = [0.1, 0.85, 0.1]
        axes[3].imshow(overlay, interpolation="nearest")
        axes[3].set_title("Лес (зелёный) на SAR", color="white", fontsize=9)

        # Красный крест в центре на всех панелях
        for ax in axes:
            ax.axhline(r_c, color="red", lw=0.8, alpha=0.6)
            ax.axvline(c_c, color="red", lw=0.8, alpha=0.6)
            ax.axis("off")
            ax.title.set_color("white")

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out = OUTPUT_DIR / f"debug_{rank}_april.png"
        plt.savefig(out, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        print(f"  → {out.name}")

    print("\nГотово!")


if __name__ == "__main__":
    main()
