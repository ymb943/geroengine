from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns

from figures.research_geroengine_figures_lib_base import FigureGeneratorBase, scaled_figsize, scaled_fontsize
from figures.research_geroengine_figures_labels import (
    CELL_DISPLAY, HYPERPARAMETER_HUE_TITLE, HYPERPARAMETER_TITLE,
    HYPERPARAMETER_USED_LABEL, HYPERPARAMETER_XLABEL, HYPERPARAMETER_YLABEL)


# ================================================================================
# S-Fig. 3: VAE hyperparameter sensitivity, drawn in the main-figure boxplot
# style (translucent boxes + one point per LOYOPO fold, same fonts/spines).
# Input: hyperparameter_search/grid_search's hyperparameter_ablation_results.csv
# (one row per fold x latent dimension x KL weight; column mean_r_shift is the
# fold's transcriptomic-shift Pearson correlation R_shift).

def beta_tick(value):
    """1e-05 -> '10$^{-5}$' (exact powers of ten), else a plain number."""
    exponent = np.log10(value)
    if np.isclose(exponent, round(exponent)):
        return f"$10^{{{int(round(exponent))}}}$"
    return f"{value:g}"


class FigureGeneratorHyperparameter(FigureGeneratorBase):
    # Sequential blues for the ORDERED latent dimension (distinct from the
    # VAE/PCA/ALS model colors, which denote algorithms elsewhere).
    latent_colors = ["#9ecae1", "#4292c6", "#08519c"]

    def __init__(self, output_dir, data_path, model_name, used_latent_dim=100, used_kl_beta=1e-3):
        super().__init__(output_dir)
        self.data_path = data_path
        self.model_name = model_name
        self.cell_display = CELL_DISPLAY.get(model_name, model_name)
        self.used_latent_dim = int(used_latent_dim)
        self.used_kl_beta = float(used_kl_beta)

    def _prep_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Cannot find hyperparameter data at: {self.data_path}")
        df = pd.read_csv(self.data_path, encoding='utf-8')
        required = {"n_latent", "kl_beta", "mean_r_shift"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Hyperparameter table lacks columns {sorted(missing)}: {self.data_path}")
        df = df.copy()
        df["n_latent"] = df["n_latent"].astype(int)
        df["kl_beta"] = df["kl_beta"].astype(float)
        df["mean_r_shift"] = pd.to_numeric(df["mean_r_shift"], errors="raise")
        return df

    def summarize(self, df):
        """Per-configuration fold summary written next to the figure."""
        grouped = df.groupby(["n_latent", "kl_beta"])["mean_r_shift"]
        summary = grouped.agg(n_folds="size", median="median", mean="mean",
                              q1=lambda v: v.quantile(0.25), q3=lambda v: v.quantile(0.75),
                              minimum="min", maximum="max").reset_index()
        summary["configuration_used"] = ((summary.n_latent == self.used_latent_dim)
                                         & np.isclose(summary.kl_beta, self.used_kl_beta))
        return summary

    def generate_boxplot(self):
        df = self._prep_data()
        self.df_hyperparameter = df
        self.df_summary = self.summarize(df)
        if not self.df_summary.configuration_used.any():
            raise ValueError(f"Configuration used (n_latent={self.used_latent_dim}, "
                             f"kl_beta={self.used_kl_beta}) is absent from {self.data_path}")

        betas = sorted(df["kl_beta"].unique())
        latents = sorted(df["n_latent"].unique())
        palette = dict(zip(latents, self.latent_colors[:len(latents)] if len(latents) <= 3
                           else sns.color_palette("Blues", len(latents))))
        df["kl_beta_label"] = df["kl_beta"].map(beta_tick)
        order = [beta_tick(b) for b in betas]

        fig, ax = plt.subplots(figsize=scaled_figsize(6.8, 3.5, extra_width=1.3, extra_height=1.1))
        sns.boxplot(data=df, x="kl_beta_label", y="mean_r_shift", hue="n_latent",
                    order=order, hue_order=latents, palette=palette, ax=ax,
                    showfliers=False, width=0.72, linewidth=1.2, boxprops=dict(alpha=0.6),
                    legend=False)
        sns.stripplot(data=df, x="kl_beta_label", y="mean_r_shift", hue="n_latent",
                      order=order, hue_order=latents, palette=palette, ax=ax, dodge=True,
                      s=3.6, alpha=0.5, linewidth=0.6, edgecolor="white", jitter=0.15,
                      legend=False)

        # Configuration used: an inverted triangle above its box.
        used_x = betas.index(min(betas, key=lambda b: abs(b - self.used_kl_beta)))
        hue_width = 0.72 / len(latents)
        used_offset = (latents.index(self.used_latent_dim) - (len(latents) - 1) / 2) * hue_width
        used_values = df.loc[(df.n_latent == self.used_latent_dim)
                             & np.isclose(df.kl_beta, self.used_kl_beta), "mean_r_shift"]
        y_low, y_high = df["mean_r_shift"].min(), df["mean_r_shift"].max()
        span = max(y_high - y_low, 1e-6)
        ax.scatter([used_x + used_offset], [used_values.max() + 0.07 * span], marker="v",
                   s=70, color="#b2182b", zorder=5, clip_on=False)
        ax.set_ylim(y_low - 0.05 * span, y_high + 0.16 * span)

        ax.set_title(f"{HYPERPARAMETER_TITLE}\n{self.cell_display}", fontweight="bold", pad=12)
        ax.set_xlabel(HYPERPARAMETER_XLABEL)
        ax.set_ylabel(HYPERPARAMETER_YLABEL)
        sns.despine(ax=ax)

        handles = [mlines.Line2D([], [], marker="s", linestyle="none", markersize=9,
                                 markerfacecolor=palette[l], markeredgecolor="none", alpha=0.8,
                                 label=str(l)) for l in latents]
        handles.append(mlines.Line2D([], [], marker="v", linestyle="none", markersize=8,
                                     color="#b2182b", label=HYPERPARAMETER_USED_LABEL))
        ax.legend(handles=handles, title=HYPERPARAMETER_HUE_TITLE, bbox_to_anchor=(1.02, 1),
                  loc="upper left", frameon=False, title_fontsize=scaled_fontsize(11))
        plt.tight_layout()
        self.save_fig(fig, "hyperparameter_ablation_boxplot.png")
        plt.close(fig)
        self.df_summary.to_csv(os.path.join(self.output_dir, "hyperparameter_ablation_summary.csv"),
                               index=False)
        return self.df_summary
