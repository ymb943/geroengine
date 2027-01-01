from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from figures.research_geroengine_figures_lib_base import FigureGenerator, scaled_figsize, scaled_fontsize
from figures.research_geroengine_figures_labels import Y_LABELS, panel_title


class LFCVarianceFigure(FigureGenerator):
    # Display-label attribute (opt-in override; default = shared label table).
    ylabel_text = Y_LABELS["lfc_variance"]
    def __init__(self, output_dir, data_paths):
        super().__init__(output_dir)
        self.data_paths = data_paths
        self.df_lfc = self._load_and_prep_lfc_data()

    def _load_and_prep_lfc_data(self):
        all_data = []
        col_mapping = {'MEAN_OF_GENE_SHIFT_VARIANCES_VAE': 'VAE', 'MEAN_OF_GENE_SHIFT_VARIANCES_PCA': 'PCA', 'MEAN_OF_GENE_SHIFT_VARIANCES_LS': 'ALS'}
        for cell_type, experiments in self.data_paths.items():
            for exp_name, path in experiments.items():
                try:
                    df = pd.read_csv(path)
                    df.columns = df.columns.str.upper()
                    existing_cols = [c for c in col_mapping.keys() if c in df.columns]
                    if not existing_cols: continue
                    df_melt = df[existing_cols].melt(var_name="Raw_Model", value_name="Score")
                    df_melt['Model'] = df_melt['Raw_Model'].map(col_mapping)
                    df_melt['Cell_Type'] = cell_type
                    df_melt['Experiment'] = exp_name
                    all_data.append(df_melt)
                except FileNotFoundError:
                    pass
        return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

    @staticmethod
    def broken_axis_window(df_subset, y_max):
        """Axis-break window (lower_top, upper_bottom) for the broken layout.

        Lower axis: 0 .. 2 x the largest ALS value, so the ~1e-4 ALS bars get
        real height. Upper axis: from 0.85 x the smallest VAE/PCA value. Same
        rule as the original broken axis; returns None when no valid window
        exists (no ALS or VAE/PCA rows, non-finite or all-zero ALS, or the two
        ranges overlap), so the caller can fall back to one continuous axis
        instead of setting NaN/inverted limits."""
        ls_values = df_subset.loc[df_subset['Model'] == 'ALS', 'Score']
        high_values = df_subset.loc[df_subset['Model'].isin(['VAE', 'PCA']), 'Score']
        if ls_values.empty or high_values.empty:
            return None
        ls_max, high_min = float(ls_values.max()), float(high_values.min())
        if not (np.isfinite(ls_max) and np.isfinite(high_min)) or ls_max <= 0:
            return None
        break_window_bottom = ls_max * 2.0
        break_window_top = high_min * 0.85
        if break_window_top >= y_max: break_window_top = y_max * 0.5
        if break_window_bottom >= break_window_top:
            return None
        return break_window_bottom, break_window_top

    def _draw_horizontal_barplot(self, df_subset, title, filename):
        if df_subset.empty: return
        # Opt-in layout only: the underlying table and estimator are unchanged.
        # Existing callers without this attribute keep the original broken axis.
        layout = getattr(self, "shift_variance_layout", "legacy_broken")
        if type(layout) is not str or layout not in ("linear", "legacy_broken"):
            raise ValueError("shift_variance_layout must be 'linear' or 'legacy_broken'.")
        y_max = df_subset['Score'].max()
        if not np.isfinite(y_max) or y_max < 0:
            raise ValueError("Shift variance requires finite nonnegative values.")
        window = self.broken_axis_window(df_subset, y_max) if layout == "legacy_broken" else None
        if layout == "legacy_broken" and window is None:
            layout = "linear_fallback"      # no gap to cut: one continuous axis
        # What was actually drawn (read by the female route's coverage/manifest).
        self.last_shift_variance_layout = layout
        if layout != "legacy_broken":
            fig, ax1 = plt.subplots(figsize=scaled_figsize(3.0, 3.5, extra_width=1.45, extra_height=1.18))
            axes = [ax1]
        else:
            fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=scaled_figsize(2.4, 3.5, extra_width=1.45 * getattr(self, 'broken_extra_width_multiplier', 1.0), extra_height=1.18 * getattr(self, 'broken_extra_height_multiplier', 1.0)), gridspec_kw={'height_ratios': [1.4, 1]})  # opt-in extra room for long female-arm titles
            axes = [ax1, ax2]
        for ax in axes:
            ax.set_xlim(-0.8, 1.8)
        model_order = ["VAE", "PCA", "ALS"]
        present_models = [m for m in model_order if m in df_subset['Model'].unique()]

        for ax in axes:
            sns.barplot(data=df_subset, x="Cell_Type", y="Score", hue="Model", hue_order=present_models, palette=self.palette, ax=ax, dodge=True, width=0.6, edgecolor=".2", linewidth=0.1, alpha=0.7, capsize=0.2, err_kws={'linewidth': 0.5, "color": ".2"}, legend=False, **self.errorbar_kwargs())
        self.apply_bar_edge_style(*axes)  # opt-in opaque-white borders (female export)

        if getattr(self, 'overlay_observation_points', 'False') == 'True':
            for overlay_ax in axes:
                # Dots follow the SAME palette as their bars (figures__all
                # colors); thin dark edge for visibility on the bar itself.
                sns.stripplot(data=df_subset, x="Cell_Type", y="Score",
                              hue="Model", hue_order=present_models, dodge=True,
                              ax=overlay_ax, palette=self.palette,
                              edgecolor=".2", linewidth=0.5, size=4,
                              jitter=0.08, legend=False)
        if layout != "legacy_broken":
            # One continuous zero-based axis; no duplicated bar segments.
            ax1.set_ylim(0, y_max * 1.25 if y_max > 0 else 1.0)
            self.ensure_ylim_covers_intervals(ax1)
            self._add_stat_annotations(ax1, df_subset, hue_order=present_models)
            ax1.set_title(title, fontweight='bold', pad=15)
            ax1.set_xlabel("")
            ax1.set_ylabel(self.ylabel_text)
            fig.tight_layout()
            self.save_fig(fig, filename)
            plt.close(fig)
            return
        break_window_bottom, break_window_top = window
        # Upper-axis headroom above the tallest bar: 1.25 leaves room for the
        # significance brackets of figures__all; annotation-free callers (the
        # female arms) set a tighter broken_top_headroom.
        ax1.set_ylim(break_window_top, y_max * getattr(self, "broken_top_headroom", 1.25))
        ax2.set_ylim(0, break_window_bottom)
        self.ensure_ylim_covers_intervals(ax1)   # SD intervals may exceed the score maximum
        # lower segment: the intervals of the bars that live there (ALS) must
        # stay inside it; a wider interval raises the segment's top
        lower_interval_top = self.interval_top_within(ax2, break_window_top)
        if np.isfinite(lower_interval_top) and lower_interval_top * 1.04 > break_window_bottom:
            ax2.set_ylim(0, lower_interval_top * 1.04)

        self._add_stat_annotations(ax1, df_subset, hue_order=present_models)

        ax1.spines['bottom'].set_visible(False)
        ax2.spines['top'].set_visible(False)
        ax1.tick_params(axis='x', which='both', top=False, bottom=False, labeltop=False, labelbottom=False)
        ax2.xaxis.tick_bottom()
        ax2.tick_params(top=False) 

        kwargs = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=10, linestyle="none", color='k', mec='k', mew=1.2, clip_on=False)
        ax1.plot([0], [0], transform=ax1.transAxes, **kwargs) 
        ax2.plot([0], [1], transform=ax2.transAxes, **kwargs) 

        ax1.set_title(title, fontweight='bold', pad=15)
        ax1.set_ylabel("") 
        ax2.set_ylabel("") 
        fig.text(-0.075, 0.5, self.ylabel_text, va='center', rotation='vertical', fontsize=scaled_fontsize(12))  # far enough left that long tick numbers (e.g. 0.0025) never reach it
        ax2.set_xlabel("")
        
        if ax2.get_legend() is not None: ax2.get_legend().remove()
        plt.tight_layout() 
        fig.subplots_adjust(hspace=0.07)
        self.save_fig(fig, filename)
        plt.close(fig)

    def draw_main(self):
        if self.df_lfc.empty: return
        df = self.df_lfc[self.df_lfc['Experiment'] == "Main (24m)"]
        self._draw_horizontal_barplot(df, panel_title("lfc_variance", "Main (24m)"), "LFC_Variance_Main.png")

    def draw_rejuvenation(self):
        if self.df_lfc.empty: return
        df = self.df_lfc[self.df_lfc['Experiment'] == "Main (3m)"]
        self._draw_horizontal_barplot(df, panel_title("lfc_variance", "Main (3m)"), "LFC_Variance_Rejuvenation.png")

    def draw_ood_18m_male(self):
        if self.df_lfc.empty: return
        df = self.df_lfc[self.df_lfc['Experiment'] == "OOD Male (18m)"]
        self._draw_horizontal_barplot(df, panel_title("lfc_variance", "OOD Male (18m)"), "LFC_Variance_OOD_Male.png")

    def draw_ood_18m_female(self):
        if self.df_lfc.empty: return
        df = self.df_lfc[self.df_lfc['Experiment'] == "Cross-Sex Female (18m)"]
        self._draw_horizontal_barplot(df, panel_title("lfc_variance", "Cross-Sex Female (18m)"), "LFC_Variance_CrossSex.png")
