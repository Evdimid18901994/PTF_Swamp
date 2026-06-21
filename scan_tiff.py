import rasterio
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

DIR = Path(__file__).parent

for fname in ["10 apr 2025.tiff", "6 jul 2025.tiff"]:
    print(f"\n=== {fname} ===")
    with rasterio.open(DIR / fname) as src:
        print(f"  Каналов : {src.count}")
        print(f"  Размер  : {src.width} x {src.height}")
        print(f"  CRS     : {src.crs}")
        print(f"  Dtype   : {src.dtypes}")
        print(f"  Nodata  : {src.nodata}")
        print(f"  ColorInterp: {[str(src.colorinterp[i]) for i in range(src.count)]}")

        bands = []
        for b in range(1, src.count + 1):
            raw = src.read(b).astype(np.float32)
            nd = src.nodata
            if nd is not None:
                raw[raw == nd] = np.nan
            raw[raw <= 0] = np.nan
            v = raw[np.isfinite(raw)]
            if len(v):
                print(f"  Band {b}: min={v.min():.3f}  p5={np.percentile(v,5):.3f}"
                      f"  median={np.median(v):.3f}  p95={np.percentile(v,95):.3f}"
                      f"  max={v.max():.3f}")
            bands.append(raw)

        # Сохраняем превью как есть (первые 3 канала = RGB если их 3+)
        def norm(a):
            v = a[np.isfinite(a)]
            lo, hi = np.nanpercentile(v, 2), np.nanpercentile(v, 98)
            out = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
            out[~np.isfinite(a)] = 0
            return out

        fig, axes = plt.subplots(1, min(src.count, 3), figsize=(6 * min(src.count, 3), 6))
        if src.count == 1:
            axes = [axes]
        for i, b in enumerate(bands[:3]):
            axes[i].imshow(norm(b), cmap="gray" if src.count == 1 else None)
            axes[i].set_title(f"Band {i+1}")
            axes[i].axis("off")

        if src.count >= 3:
            # RGB composite as-is
            rgb = np.stack([norm(bands[0]), norm(bands[1]), norm(bands[2])], axis=-1)
            fig2, ax2 = plt.subplots(figsize=(8, 8))
            ax2.imshow(rgb)
            ax2.set_title(f"RGB composite: {fname}")
            ax2.axis("off")
            out2 = DIR / f"preview_rgb_{fname.replace(' ', '_').replace('.tiff', '')}.png"
            fig2.savefig(out2, dpi=120, bbox_inches="tight")
            plt.close(fig2)
            print(f"  -> RGB превью: {out2.name}")

        out = DIR / f"preview_bands_{fname.replace(' ', '_').replace('.tiff', '')}.png"
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  -> Bands превью: {out.name}")
