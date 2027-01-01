from __future__ import annotations

# ================================================================================
# research_geroengine_figures_supplementary.py
# Supplementary-figure renderers restyled to the main-figure look (same
# publication rcParams, fonts scaled by --figures__font_scale/figsize_scale,
# bold panel titles, despined axes, thin white-edged markers, one threshold
# color). Renderers only DRAW: every number they show is computed by the
# calling command from saved pipeline outputs (or, for the HVG table, by the
# existing gene_selection methods) and is written next to the figure.

import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

from figures.research_geroengine_figures_lib_base import FigureGeneratorBase, scaled_figsize, scaled_fontsize
from figures.research_geroengine_figures_labels import (
    ELBOW_CUTOFF_LABEL, ELBOW_RETAINED_LABEL, ELBOW_SEED_DISPLAY, ELBOW_XLABEL, ELBOW_YLABEL,
    ELBOW_TITLE, ELBOW_HISTORICAL_TITLE,
    HVG_EXCLUDED_LABEL, HVG_SELECTED_LABEL, HVG_THRESHOLD_LABEL, HVG_TITLE, HVG_XLABEL,
    HVG_YLABEL, LOSS_HELDOUT_LABEL, LOSS_TITLE, LOSS_TRAIN_LABEL, LOSS_XLABEL, LOSS_YLABEL)

THRESHOLD_COLOR = "#b2182b"   # every cutoff / threshold line of the supplement
PPR_COLOR = "#2166ac"
NEUTRAL_DARK = "#252525"
NEUTRAL_LIGHT = "#bdbdbd"
TRAIN_COLOR = "#1b9e77"       # VAE color: these are the VAE's own training curves
HELDOUT_COLOR = "#7570b3"     # distinct from the VAE/PCA/ALS model colors


class SupplementaryFigureBase(FigureGeneratorBase):
    """Publication export (PNG + editable-text SVG) with titles kept."""
    publication_strip_titles = "False"

    def __init__(self, output_dir, dpi="600"):
        super().__init__(str(output_dir))
        self.configure_export(publication="True", debug="False",
                              statistical_annotations="False", dpi=dpi)


# ================================================================================
# S-Fig. 6: reverse-directed PPR ranking and geometric (Kneedle) elbow

class GeroRegulatorElbowFigure(SupplementaryFigureBase):

    def draw(self, cell_display, seed_key, df_clean, elbow_index, threshold_score,
             retained_genes, max_listed, filename, *, historical="False"):
        scores = df_clean["Topological_Score"].to_numpy(float)
        rank = np.arange(1, len(scores) + 1)
        retained = scores > threshold_score

        fig, ax = plt.subplots(figsize=scaled_figsize(5.8, 4.5, extra_width=1.4, extra_height=1.1))
        # Endpoint chord: the elbow is the rank farthest from this line.
        ax.plot([rank[0], rank[-1]], [scores[0], scores[-1]], color=NEUTRAL_LIGHT,
                linestyle=":", linewidth=1.3, zorder=1)
        ax.plot(rank, scores, color=PPR_COLOR, linewidth=1.5, zorder=2)
        ax.scatter(rank[~retained], scores[~retained], s=14, color=PPR_COLOR,
                   edgecolors="white", linewidths=0.3, zorder=3)
        ax.scatter(rank[retained], scores[retained], s=22, color=NEUTRAL_DARK,
                   edgecolors="white", linewidths=0.4, zorder=4)
        ax.axvline(elbow_index + 1, color=THRESHOLD_COLOR, linestyle="--", linewidth=1.4, zorder=0)

        cell_name = "microglial" if cell_display == "Microglia" else cell_display
        panel = ELBOW_SEED_DISPLAY[seed_key].format(cell=cell_name)
        subtitle = ELBOW_HISTORICAL_TITLE if historical == "True" else ELBOW_TITLE
        ax.set_title(f"{panel}\n{subtitle}", fontweight="bold", pad=12)
        ax.set_xlabel(ELBOW_XLABEL)
        ax.set_ylabel(ELBOW_YLABEL)
        ax.set_xlim(0, len(scores) + 1)
        ax.set_ylim(0, scores.max() * 1.08)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        elbow_gene = str(df_clean.iloc[elbow_index]["Gene"])
        handles = [
            mlines.Line2D([], [], marker="o", linestyle="none", markersize=6, color=NEUTRAL_DARK,
                          label=f"{ELBOW_RETAINED_LABEL}, n = {int(retained.sum())}"),
            mlines.Line2D([], [], marker="o", markersize=4, linewidth=1.5, color=PPR_COLOR,
                          label=ELBOW_YLABEL),
            mlines.Line2D([], [], color=THRESHOLD_COLOR, linestyle="--", linewidth=1.4,
                          label=f"{ELBOW_CUTOFF_LABEL} (rank {elbow_index + 1}, {elbow_gene})"),
            mlines.Line2D([], [], color=NEUTRAL_LIGHT, linestyle=":", linewidth=1.3,
                          label="Endpoint chord"),
        ]
        ax.legend(handles=handles, loc="upper right", frameon=False,
                  fontsize=scaled_fontsize(9), handletextpad=0.4, borderaxespad=0.2)

        # Retained names listed in the empty right-hand region of the L-shaped curve.
        listed = list(retained_genes)[:max_listed]
        if listed:
            text = ", ".join(listed) + (", …" if len(retained_genes) > max_listed else "")
            ax.text(0.98, 0.49, textwrap.fill(text, 45), transform=ax.transAxes,
                    ha="right", va="top", fontsize=scaled_fontsize(8), style="italic",
                    color=NEUTRAL_DARK)
        plt.tight_layout()
        self.save_fig(fig, filename)
        plt.close(fig)
        return self.last_saved_files


# ================================================================================
# S-Figs. 4-5: training and held-out loss per LOYOPO fold

FOLD_PATTERN = re.compile(r">>> Fold (\d+)/(\d+) \| Analyzing Target: (\S+) & (\S+)")
EPOCH_PATTERN = re.compile(
    r"Epoch (\d+)/(\d+) \| Train Loss: ([-+0-9.eE]+|nan|inf) \| Val Loss: ([-+0-9.eE]+|nan|inf)")


def parse_training_log(path):
    """One row per logged (fold, epoch) from saved model_train output.

    model_train prints '>>> Fold i/N | Analyzing Target: OLD & YOUNG' when a
    fold starts and 'Epoch k/E | Train Loss: a | Val Loss: b' at epoch 1 and
    every checkpoint_every epochs. Each epoch line belongs to the last fold
    header above it; lines before any header are rejected."""
    rows, fold = [], None
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            header = FOLD_PATTERN.search(line)
            if header:
                fold = {"fold": int(header.group(1)), "n_folds": int(header.group(2)),
                        "test_old": header.group(3), "test_young": header.group(4)}
                continue
            epoch = EPOCH_PATTERN.search(line)
            if epoch:
                if fold is None:
                    raise ValueError(f"Epoch line before any fold header at line {line_number}.")
                rows.append({**fold, "epoch": int(epoch.group(1)), "n_epochs": int(epoch.group(2)),
                             "train_loss": float(epoch.group(3)),
                             "heldout_loss": float(epoch.group(4)), "log_line": line_number})
    return pd.DataFrame(rows)


class TrainingLossFigure(SupplementaryFigureBase):

    def draw(self, cell_display, df_loss, log_scale, filename):
        fig, ax = plt.subplots(figsize=scaled_figsize(4.6, 3.5, extra_width=1.3, extra_height=1.1))
        for _, fold in df_loss.groupby("fold"):
            fold = fold.sort_values("epoch")
            ax.plot(fold.epoch, fold.train_loss, color=TRAIN_COLOR, alpha=0.25, linewidth=0.9)
            ax.plot(fold.epoch, fold.heldout_loss, color=HELDOUT_COLOR, alpha=0.25,
                    linewidth=0.9, linestyle="--")
        mean = df_loss.groupby("epoch")[["train_loss", "heldout_loss"]].mean().reset_index()
        ax.plot(mean.epoch, mean.train_loss, color=TRAIN_COLOR, linewidth=2.2, marker="o",
                markersize=4.5, markeredgecolor="white", markeredgewidth=0.5)
        ax.plot(mean.epoch, mean.heldout_loss, color=HELDOUT_COLOR, linewidth=2.2, marker="s",
                markersize=4.5, markeredgecolor="white", markeredgewidth=0.5, linestyle="--")
        if log_scale == "True":
            ax.set_yscale("log")
        n_folds = df_loss["fold"].nunique()
        ax.set_title(f"{LOSS_TITLE}\n{cell_display}", fontweight="bold", pad=12)
        ax.set_xlabel(LOSS_XLABEL)
        ax.set_ylabel(LOSS_YLABEL)
        ax.set_xlim(0, df_loss.epoch.max() + 2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        handles = [
            mlines.Line2D([], [], color=TRAIN_COLOR, linewidth=2.2, marker="o",
                          label=f"{LOSS_TRAIN_LABEL} (fold mean)"),
            mlines.Line2D([], [], color=HELDOUT_COLOR, linewidth=2.2, marker="s", linestyle="--",
                          label=f"{LOSS_HELDOUT_LABEL} (fold mean)"),
            mlines.Line2D([], [], color="0.55", linewidth=0.9, alpha=0.6,
                          label=f"Individual folds (n = {n_folds})"),
        ]
        ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=scaled_fontsize(9))
        plt.tight_layout()
        self.save_fig(fig, filename)
        plt.close(fig)
        return mean


# ================================================================================
# S-Fig. 1: normalized-variance distribution used for HVG selection

def nice_log_ticks(low, high, max_ticks=6):
    """3-6 readable ticks (1-2-5 series, then finer/coarser) inside [low, high]."""
    for multipliers in ((1, 2, 5), (1,), (1, 1.5, 2, 3, 5, 7)):
        ticks = [m * 10.0 ** e for e in range(-4, 5) for m in multipliers
                 if low <= m * 10.0 ** e <= high]
        if 3 <= len(ticks) <= max_ticks:
            return ticks
    ticks = [m * 10.0 ** e for e in range(-4, 5) for m in (1, 2, 5) if low <= m * 10.0 ** e <= high]
    return ticks[::max(1, len(ticks) // max_ticks + 1)] or [low, high]


class HvgVarianceFigure(SupplementaryFigureBase):

    def draw(self, cell_display, variances, cutoff, log_x, filename, n_bins=100):
        all_values = np.asarray(variances, float)
        if not np.isfinite(all_values).all():
            raise ValueError("Non-finite normalized variance in the HVG table.")
        n_retained = int((all_values > cutoff).sum())
        n_excluded = int((all_values <= cutoff).sum())
        values, n_not_shown = all_values, 0
        if log_x == "True":
            # Genes with zero normalized variance (e.g. no counts in this
            # cohort) have no position on a log axis: counted, not drawn.
            n_not_shown = int((all_values <= 0).sum())
            values = all_values[all_values > 0]
            edges = np.logspace(np.log10(values.min()), np.log10(values.max()), n_bins + 1)
        else:
            edges = np.linspace(values.min(), values.max(), n_bins + 1)
        # Keep both extrema despite logspace rounding. Selection is strictly
        # greater than the cutoff, so a tie belongs to the excluded bar.
        edges[0], edges[-1] = values.min(), values.max()
        if edges[0] == cutoff:
            # A tied minimum needs a visible bin on the excluded side.
            edges[0] = cutoff - max(abs(cutoff), 1.0) / max(n_bins, 2)
            if log_x == "True" and edges[0] <= 0:
                edges[0] = cutoff / 2
        edges = np.unique(np.r_[edges, cutoff])
        # np.histogram uses [left, right) except in its final bin. Move only
        # the counting boundary, leaving raw values and plotted edges intact.
        bins = edges.copy()
        if cutoff < edges[-1]:
            bins[bins == cutoff] = np.nextafter(float(cutoff), np.inf)
        counts, _ = np.histogram(values, bins=bins)
        left, right = edges[:-1], edges[1:]
        retained = left >= cutoff
        if counts[retained].sum() != n_retained or counts[~retained].sum() + n_not_shown != n_excluded:
            raise ValueError("HVG histogram does not reproduce the strict variance cutoff.")

        fig, ax = plt.subplots(figsize=scaled_figsize(4.6, 3.5, extra_width=1.75, extra_height=1.1))
        ax.bar(left[~retained], counts[~retained], width=(right - left)[~retained], align="edge",
               color=NEUTRAL_LIGHT, edgecolor="white", linewidth=0.3)
        ax.bar(left[retained], counts[retained], width=(right - left)[retained], align="edge",
               color=NEUTRAL_DARK, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.axvline(cutoff, color=THRESHOLD_COLOR, linestyle="--", linewidth=1.6)
        if log_x == "True":
            ax.set_xscale("log")
            # Plain decimal tick labels (0.2, 0.5, 1, 2, 5 ...) instead of 10^n.
            from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
            ax.xaxis.set_major_locator(FixedLocator(nice_log_ticks(values.min(), values.max())))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yscale("log")
        ax.set_title(f"{HVG_TITLE}\n{cell_display}", fontweight="bold", pad=12)
        ax.set_xlabel(HVG_XLABEL)
        ax.set_ylabel(HVG_YLABEL)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        handles = [
            mlines.Line2D([], [], color=THRESHOLD_COLOR, linestyle="--", linewidth=1.6,
                          label=HVG_THRESHOLD_LABEL.format(cutoff=f"{cutoff:g}")),
            mlines.Line2D([], [], marker="s", linestyle="none", markersize=9, color=NEUTRAL_DARK,
                          label=f"{HVG_SELECTED_LABEL}, n = {n_retained:,}"),
            mlines.Line2D([], [], marker="s", linestyle="none", markersize=9, color=NEUTRAL_LIGHT,
                          label=f"{HVG_EXCLUDED_LABEL}, n = {n_excluded:,}"),
        ]
        if n_not_shown:
            handles.append(mlines.Line2D([], [], linestyle="none",
                                         label=f"incl. zero variance (not shown): {n_not_shown:,}"))
        ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False,
                  fontsize=scaled_fontsize(9))
        plt.tight_layout()
        self.save_fig(fig, filename)
        plt.close(fig)
        return pd.DataFrame({"bin_left": left, "bin_right": right, "n_genes": counts,
                             "retained_bin": retained})
