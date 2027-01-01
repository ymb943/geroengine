from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from figures.research_geroengine_figures_lib_base import FigureGenerator, scaled_figsize
from figures.research_geroengine_figures_labels import Y_LABELS, condition_labels, panel_title, wrap_label


class VarianceFigure(FigureGenerator):
    # Internal Model keys of the observed populations (palette/statistics keys;
    # NOT drawn). The legend shows condition-specific names from the shared
    # label table (e.g. "Observed 3-month input" / "Observed 24-month target").
    real_young_label = "Real young"
    real_old_label = "Real old ref."
    ylabel_text = Y_LABELS["variance"]
    condition_legend_labels = "True"   # "False": draw the internal keys as before
    legend_wrap_width = 18             # wrap long observed-population names (0 = no wrap)
    def __init__(self, output_dir, data_paths):
        super().__init__(output_dir)
        self.data_paths = data_paths
        self.variance_palette = {
            self.real_young_label: "#d9d9d9",
            self.real_old_label: "#525252", 
            "VAE": self.palette["VAE"], 
            "PCA": self.palette["PCA"], 
            "ALS": self.palette["ALS"]
        }
        self.df_variance = self._load_and_prep_variance_data()

    def _load_and_prep_variance_data(self):
        all_data = []
        col_mapping = {
            'MEAN_OF_YOUNG_REAL_GENE_VARIANCES': self.real_young_label,
            'MEAN_OF_OLD_REAL_GENE_VARIANCES': self.real_old_label,
            'MEAN_OF_18M_REAL_GENE_VARIANCES': self.real_old_label, 
            'MEAN_OF_OLD_PRED_GENE_VARIANCES_VAE': 'VAE',
            'MEAN_OF_18M_PRED_GENE_VARIANCES_VAE': 'VAE', 
            'MEAN_OF_YOUNG_PRED_GENE_VARIANCES_VAE': 'VAE',
            'MEAN_OF_OLD_PRED_GENE_VARIANCES_PCA': 'PCA', 
            'MEAN_OF_18M_PRED_GENE_VARIANCES_PCA': 'PCA',
            'MEAN_OF_YOUNG_PRED_GENE_VARIANCES_PCA': 'PCA', 
            'MEAN_OF_OLD_PRED_GENE_VARIANCES_LS': 'ALS',
            'MEAN_OF_18M_PRED_GENE_VARIANCES_LS': 'ALS', 
            'MEAN_OF_YOUNG_PRED_GENE_VARIANCES_LS': 'ALS'
        }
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

    def legend_display(self, labels, df_subset):
        """Legend text for the observed-population bars of this condition."""
        if getattr(self, 'condition_legend_labels', 'True') != 'True':
            return list(labels)
        experiment = str(df_subset['Experiment'].iloc[0]) if 'Experiment' in df_subset else None
        names = condition_labels(experiment)
        display = {self.real_young_label: names['young'], self.real_old_label: names['old']}
        width = int(getattr(self, 'legend_wrap_width', 0))
        return [wrap_label(display.get(l, l), width) if width else display.get(l, l)
                for l in labels]

    def _draw_horizontal_boxplot(self, df_subset, title, filename):
        if df_subset.empty: return
        fig, ax = plt.subplots(figsize=scaled_figsize(5, 3.5, extra_width=1.35 * getattr(self, 'boxplot_extra_width', 1.0), extra_height=getattr(self, 'boxplot_extra_height', 1.0)))
        
        model_order = [self.real_young_label, self.real_old_label, "VAE", "PCA", "ALS"]
        present_models = [m for m in model_order if m in df_subset['Model'].unique()]
        
        sns.barplot(data=df_subset, x="Cell_Type", y="Score", hue="Model", hue_order=present_models, palette=self.variance_palette, ax=ax, edgecolor="white", linewidth=0.5, alpha=0.7, width=0.7, capsize=0.2, err_kws={'linewidth': 0.5, "color": ".2"}, **self.errorbar_kwargs())
        self.apply_bar_edge_style(ax)  # opt-in opaque-white borders (female export)
        if getattr(self, 'overlay_observation_points', 'False') == 'True':
            # Show the plotted observations themselves (donor summaries):
            # honest replacement for error bars when n per bar is 1-2.
            # Dots follow the SAME palette as their bars (figures__all colors);
            # the thin dark edge (err_kws color ".2") keeps a dot visible on
            # top of its same-colored bar and on the light Real-young bar.
            sns.stripplot(data=df_subset, x="Cell_Type", y="Score", hue="Model",
                          hue_order=present_models, dodge=True, ax=ax,
                          palette=self.variance_palette, edgecolor=".2",
                          linewidth=0.5, size=4, jitter=0.08, legend=False)
        ax.set_title(title, fontweight='bold', pad=15)
        ax.set_ylabel(self.ylabel_text)
        ax.set_xlabel("")
        ax.set_ylim(0, df_subset['Score'].max() * getattr(self, 'ylim_headroom', 1.05))  # opt-in top headroom
        self.ensure_ylim_covers_intervals(ax)   # SD intervals may exceed the score maximum
        self._add_stat_annotations(ax, df_subset, hue_order=present_models, include_real_baseline=True)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, self.legend_display(labels, df_subset),
                  bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
        plt.tight_layout()
        self.save_fig(fig, filename)
        plt.close(fig)

    def draw_main(self):
        if self.df_variance.empty: return
        df = self.df_variance[self.df_variance['Experiment'] == "Main (24m)"]
        self._draw_horizontal_boxplot(df, panel_title("variance", "Main (24m)"), "Variance_Denoising_Main.png")

    def draw_rejuvenation(self):
        if self.df_variance.empty: return
        df = self.df_variance[self.df_variance['Experiment'] == "Main (3m)"]
        self._draw_horizontal_boxplot(df, panel_title("variance", "Main (3m)"), "Variance_Denoising_Rejuvenation.png")

    def draw_ood_18m_male(self):
        if self.df_variance.empty: return
        df = self.df_variance[self.df_variance['Experiment'] == "OOD Male (18m)"]
        self._draw_horizontal_boxplot(df, panel_title("variance", "OOD Male (18m)"), "Variance_Denoising_OOD_Male.png")

    def draw_ood_18m_female(self):
        if self.df_variance.empty: return
        df = self.df_variance[self.df_variance['Experiment'] == "Cross-Sex Female (18m)"]
        self._draw_horizontal_boxplot(df, panel_title("variance", "Cross-Sex Female (18m)"), "Variance_Denoising_CrossSex.png")
