import argparse
import os
import time
import numpy as np

from codec import (
    MODE_ADAPTIVE,
    MODE_BASELINE,
    compress_image,
)
from test_images import load_image
from visualize import (
    build_eight_predictors_fig,
    build_mode_comparison_fig,
    build_rd_curves_fig,
    build_visual_and_modemap_fig,
    save_all_figures,
)


def print_summary_table(results) -> None:
    base = results[0]
    header = (
        f"{'Modus':<28} | {'Bytes':>8} | {'BPP':>7} | {'Endring':>8} | "
        f"{'PSNR (dB)':>9} | {'Res.MSE':>9} | {'Verifisert'}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        sav = (1.0 - r.total_bytes / max(1, base.total_bytes)) * 100.0
        sav_str = "ref" if r.mode_flag == MODE_BASELINE else f"{sav:+.2f}%"
        psnr_str = f"{r.psnr_db:>9.2f}" if np.isfinite(r.psnr_db) else f"{'inf':>9}"
        ok_str = "OK" if r.roundtrip_verified else "FEIL"
        print(
            f"{r.name:<28} | {r.total_bytes:>8,} | {r.bpp:>7.3f} | {sav_str:>8} | "
            f"{psnr_str} | {r.y_residual_energy:>9.1f} | {ok_str}"
        )


def run_cli(image_path: str | None, quality: int, max_size: int = 384) -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    img = load_image(image_path, max_size=max_size)
    label = os.path.basename(image_path) if image_path else "syntetisk testbilde"
    print(f"Kjører komprimeringsanalyse på {label} ({img.shape[1]}x{img.shape[0]}) ved Q={quality} ...")

    t0 = time.perf_counter()

    baseline = compress_image(img, quality=quality, mode_flag=MODE_BASELINE)
    fixed_results = [compress_image(img, quality=quality, mode_flag=m) for m in range(8)]
    adaptive = compress_image(img, quality=quality, mode_flag=MODE_ADAPTIVE)

    all_results = [baseline] + fixed_results + [adaptive]
    print_summary_table(all_results)

    best_fixed = min(fixed_results, key=lambda r: r.total_bytes)
    qualities = [15, 30, 50, 75, 90]
    rd_data = {
        "Baseline JPEG": [compress_image(img, q, MODE_BASELINE) for q in qualities],
        f"Beste enkelt ({best_fixed.name})": [
            compress_image(img, q, best_fixed.mode_flag) for q in qualities
        ],
        "Adaptiv (Beste av 8)": [compress_image(img, q, MODE_ADAPTIVE) for q in qualities],
    }

    figs = {
        "fig1_mode_comparison.png": build_mode_comparison_fig(all_results),
        "fig2_rd_curve.png": build_rd_curves_fig(rd_data),
        "fig3_visual_and_modemap.png": build_visual_and_modemap_fig(img, baseline, adaptive),
        "fig4_eight_predictors.png": build_eight_predictors_fig(fixed_results, baseline),
    }
    saved = save_all_figures(figs, out_dir)

    elapsed = time.perf_counter() - t0
    print(f"\nFerdig på {elapsed:.2f} s. Lagrede visualiseringer:")
    for f in saved:
        print(f"  - {os.path.basename(f)}")


def main():
    parser = argparse.ArgumentParser(
        description="Baseline JPEG vs. 8 romlige intra-prediksjonsmoduser med GUI og visualisering."
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=None,
        help="Valgfri bildefil direkte som posisjonelt argument.",
    )
    parser.add_argument("--image", type=str, default=None, help="Sti til eget bilde (valgfritt).")
    parser.add_argument("--quality", type=int, default=50, help="JPEG-kvalitet 1..100 (standard: 50).")
    parser.add_argument("--max-size", type=int, default=384, help="Maks bredde/høyde i piksler (standard: 384).")
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Kjør uten GUI og lagre kun PNG-figurer + terminaltabell.",
    )
    args = parser.parse_args()
    img_arg = args.image or args.file

    if args.no_gui:
        run_cli(img_arg, args.quality, max_size=args.max_size)
    else:
        from gui import launch_gui

        launch_gui(image_path=img_arg, quality=args.quality)


if __name__ == "__main__":
    main()
