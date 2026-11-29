import os
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from codec import CompressionResult
from predictors import MODE_SHORT


def _safe_psnr_values(psnrs: list[float]) -> tuple[list[float], list[str]]:
    """Håndter uendelig PSNR (tapsfri blokk/flate) pent uten krasj i aksegrenser."""
    finite = [p for p in psnrs if np.isfinite(p)]
    cap = (max(finite) + 4.0) if finite else 60.0
    vals = [p if np.isfinite(p) else cap for p in psnrs]
    labels = [f"{p:.2f} dB" if np.isfinite(p) else "∞ dB" for p in psnrs]
    return vals, labels


def build_mode_comparison_fig(results: list[CompressionResult]) -> Figure:
    """Figur 1: Bitrate (BPP), prosentvis besparelse vs Baseline og PSNR."""
    baseline = results[0]
    names = [r.name for r in results]
    bpps = [r.bpp for r in results]
    psnr_vals, psnr_labels = _safe_psnr_values([r.psnr_db for r in results])
    savings = [(1.0 - r.total_bytes / max(1, baseline.total_bytes)) * 100.0 for r in results]

    fig = Figure(figsize=(12.5, 5.6), dpi=110)
    ax1, ax2 = fig.subplots(1, 2)
    y_pos = np.arange(len(results))

    colors = []
    for i, s in enumerate(savings):
        if i == 0:
            colors.append("#4c72b0")
        elif i == len(results) - 1:
            colors.append("#2ca02c")
        else:
            colors.append("#55a868" if s > 0 else "#c44e52")

    bars = ax1.barh(y_pos, bpps, color=colors, edgecolor="#222222", linewidth=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Bitrate (bits per piksel, lavere er bedre)")
    ax1.set_title(f"Komprimeringseffektivitet (Q={baseline.quality})")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_xlim(0, max(bpps) * 1.35 + 1e-6)

    for bar, bpp, sav in zip(bars, bpps, savings):
        label = f"{bpp:.3f} bpp" if abs(sav) < 1e-6 else f"{bpp:.3f} bpp ({sav:+.1f}%)"
        ax1.text(
            bar.get_width() + max(bpps) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=8.5,
            fontweight="bold" if sav > 5 else "normal",
        )

    ax2.barh(y_pos, psnr_vals, color=colors, edgecolor="#222222", linewidth=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("PSNR (dB, høyere er bedre)")
    ax2.set_title(f"Bildekvalitet ved samme Q={baseline.quality}")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    p_min, p_max = min(psnr_vals), max(psnr_vals)
    pad = max(1.5, (p_max - p_min) * 0.25)
    ax2.set_xlim(max(0.0, p_min - pad), p_max + pad * 1.4)

    for i, (p, txt) in enumerate(zip(psnr_vals, psnr_labels)):
        ax2.text(p + pad * 0.08, i, txt, va="center", fontsize=8.5)

    fig.tight_layout()
    return fig


def build_rd_curves_fig(rd_data: dict[str, list[CompressionResult]]) -> Figure:
    """Figur 2: Rate-Distortion-kurver (PSNR vs BPP over flere kvalitetsnivåer)."""
    fig = Figure(figsize=(9.0, 5.6), dpi=110)
    ax = fig.subplots(1, 1)
    styles = {
        "Baseline JPEG": ("-o", "#4c72b0", 2.2),
        "Adaptiv (Beste av 8)": ("-s", "#2ca02c", 2.6),
    }

    all_finite = [
        r.psnr_db for lst in rd_data.values() for r in lst if np.isfinite(r.psnr_db)
    ]
    psnr_cap = (max(all_finite) + 4.0) if all_finite else 60.0

    for label, res_list in rd_data.items():
        bpps = [r.bpp for r in res_list]
        psnrs = [r.psnr_db if np.isfinite(r.psnr_db) else psnr_cap for r in res_list]
        fmt, col, lw = styles.get(label, ("--^", "#dd8452", 1.8))
        ax.plot(bpps, psnrs, fmt, color=col, linewidth=lw, markersize=6, label=label)
        if label in styles:
            for r, p_plot in zip(res_list, psnrs):
                offset_y = 7 if label.startswith("Adaptiv") else -12
                ax.annotate(
                    f"Q{r.quality}",
                    (r.bpp, p_plot),
                    textcoords="offset points",
                    xytext=(0, offset_y),
                    ha="center",
                    fontsize=7.5,
                    color=col,
                )

    ax.set_xlabel("Bitrate (bits per piksel)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Rate-Distortion-kurve: Baseline JPEG vs. 8-modus Intra-prediksjon")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    return fig


def build_visual_and_modemap_fig(
    original: np.ndarray,
    baseline: CompressionResult,
    adaptive: CompressionResult,
) -> Figure:
    """Figur 3: Original, rekonstruksjoner, residualenergi og fargekodet moduskart."""
    fig = Figure(figsize=(13.5, 8.2), dpi=110)
    axes = fig.subplots(2, 3)

    axes[0, 0].imshow(original)
    axes[0, 0].set_title(f"Original ({original.shape[1]}×{original.shape[0]})", fontsize=10)
    axes[0, 0].axis("off")

    b_psnr = f"{baseline.psnr_db:.2f} dB" if np.isfinite(baseline.psnr_db) else "∞ dB"
    axes[0, 1].imshow(baseline.reconstructed)
    axes[0, 1].set_title(
        f"Baseline JPEG (Q={baseline.quality})\n"
        f"{baseline.total_bytes:,} B | {baseline.bpp:.3f} bpp | {b_psnr}",
        fontsize=9.5,
    )
    axes[0, 1].axis("off")

    delta_pct = (adaptive.total_bytes / max(1, baseline.total_bytes) - 1.0) * 100.0
    a_psnr = f"{adaptive.psnr_db:.2f} dB" if np.isfinite(adaptive.psnr_db) else "∞ dB"
    axes[0, 2].imshow(adaptive.reconstructed)
    axes[0, 2].set_title(
        f"Adaptiv Intra-JPEG ({delta_pct:+.1f}% bytes)\n"
        f"{adaptive.total_bytes:,} B | {adaptive.bpp:.3f} bpp | {a_psnr}",
        fontsize=9.5,
    )
    axes[0, 2].axis("off")

    vmax = max(1.0, float(np.percentile(np.abs(baseline.y_residual_map), 98)))
    im_b = axes[1, 0].imshow(np.abs(baseline.y_residual_map), cmap="magma", vmin=0, vmax=vmax)
    axes[1, 0].set_title(
        f"Baseline DCT-inngang |Y - 128|\nEnergi (MSE): {baseline.y_residual_energy:.1f}",
        fontsize=9.5,
    )
    axes[1, 0].axis("off")
    fig.colorbar(im_b, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im_a = axes[1, 1].imshow(np.abs(adaptive.y_residual_map), cmap="magma", vmin=0, vmax=vmax)
    if baseline.y_residual_energy > 1e-9:
        e_drop = (1.0 - adaptive.y_residual_energy / baseline.y_residual_energy) * 100.0
        drop_txt = f" (-{e_drop:.1f}%)"
    else:
        drop_txt = ""
    axes[1, 1].set_title(
        f"Adaptiv Intra-residual |Y - pred|\nEnergi: {adaptive.y_residual_energy:.1f}{drop_txt}",
        fontsize=9.5,
    )
    axes[1, 1].axis("off")
    fig.colorbar(im_a, ax=axes[1, 1], fraction=0.046, pad=0.04)

    cmap_modes = ListedColormap([
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#17becf",
    ])
    mode_map = adaptive.y_mode_map
    im_m = axes[1, 2].imshow(mode_map, cmap=cmap_modes, vmin=-0.5, vmax=7.5, interpolation="nearest")
    axes[1, 2].set_title("Valgt prediktor per 8×8-blokk (Y-kanal)", fontsize=9.5)
    axes[1, 2].axis("off")

    counts = np.bincount(mode_map.ravel(), minlength=8)
    pcts = 100.0 * counts / max(1, counts.sum())
    cbar = fig.colorbar(im_m, ax=axes[1, 2], ticks=range(8), fraction=0.046, pad=0.04)
    cbar.ax.set_yticklabels([f"{MODE_SHORT[i]} ({pcts[i]:.0f}%)" for i in range(8)], fontsize=8)

    fig.tight_layout()
    return fig


def build_eight_predictors_fig(
    fixed_results: list[CompressionResult],
    baseline: CompressionResult,
) -> Figure:
    """Figur 4: Viser prediksjonsoverflate og residual-MAE for alle 8 prediksjonsmoduser."""
    fig = Figure(figsize=(14.0, 7.2), dpi=110)
    axes = fig.subplots(2, 4)
    for idx, res in enumerate(fixed_results):
        ax = axes[idx // 4, idx % 4]
        ax.imshow(res.y_prediction_map, cmap="gray", vmin=0, vmax=255)
        sav = (1.0 - res.total_bytes / max(1, baseline.total_bytes)) * 100.0
        mae = float(np.mean(np.abs(res.y_residual_map)))
        ax.set_title(
            f"{res.name}\nMAE={mae:.1f} | {res.bpp:.3f} bpp ({sav:+.1f}%)",
            fontsize=8.5,
        )
        ax.axis("off")

    fig.suptitle(
        f"Alle 8 romlige intra-prediksjonsmoduser (predikert Y-kanal, Q={baseline.quality})",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def save_all_figures(figs: dict[str, Figure], out_dir: str) -> list[str]:
    """Lagre alle figurer som PNG-filer i valgt mappe."""
    saved = []
    for filename, fig in figs.items():
        path = os.path.join(out_dir, filename)
        fig.savefig(path, dpi=150)
        saved.append(path)
    return saved
