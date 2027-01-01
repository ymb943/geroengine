from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from figures.research_geroengine_figures_lib_base import FigureGenerator, scaled_figsize
from figures.research_geroengine_figures_labels import Y_LABELS, panel_title


class GeneGeneCorFigure(FigureGenerator):
    # Display-label attribute (opt-in override; default = shared label table).
    ylabel_text = Y_LABELS["gene_gene_cor"]

    def __init__(self, output_dir, estimator_list, data_paths):
        super().__init__(output_dir)
        self.estimator_obj=estimator_list[0]
        self.estimator_string=estimator_list[1]
        self.data_paths = data_paths
        self.df_ggcor = self._load_and_prep_ggcor_data()

    def _load_and_prep_ggcor_data(self):
        all_data = []
        col_mapping = {'GG_COR_VAE': 'VAE', 'GG_COR_PCA': 'PCA', 'GG_COR_ALS': 'ALS'}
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

    def _draw_horizontal_barplot(self, df_subset, title, filename):
        if df_subset.empty: return
        # Final undefined correlations are not zero scores. Keep them in CSVs,
        # but avoid plotting NaN/inf as a visible measurement.
        df_subset = df_subset[np.isfinite(df_subset['Score'])].copy()
        if df_subset.empty: return
        fig, ax = plt.subplots(figsize=scaled_figsize(2.6, 3.5, extra_width=1.2))
        model_order = ["VAE", "PCA", "ALS"]
        present_models = [m for m in model_order if m in df_subset['Model'].unique()]

        # Opt-in for donor-summary reporting; legacy callers keep their defaults.
        errorbar_kwargs = self.errorbar_kwargs()   # disable_errorbars / display_errorbar_mode
        sns.barplot(data=df_subset, x="Cell_Type", y="Score", hue="Model", hue_order=present_models, palette=self.palette, ax=ax, edgecolor="white", linewidth=0.5, alpha=0.7, width=0.6, capsize=0.2, err_kws={'linewidth': 0.5, "color": ".2"}, estimator=self.estimator_obj, **errorbar_kwargs)
        self.apply_bar_edge_style(ax)  # opt-in opaque-white borders (female export)
        
        if getattr(self, 'overlay_observation_points', 'False') == 'True':
            # Dots follow the SAME palette as their bars (figures__all colors);
            # the thin dark edge keeps the two donor dots visible where one
            # sits on top of its same-colored bar.
            sns.stripplot(data=df_subset, x="Cell_Type", y="Score", hue="Model",
                          hue_order=present_models, dodge=True, ax=ax,
                          palette=self.palette, edgecolor=".2", linewidth=0.5,
                          size=4, jitter=0, legend=False)
        if ax.get_legend() is not None: ax.get_legend().remove()
        ax.set_title(title, fontweight='bold', pad=15)
        ax.set_ylabel(self.ylabel_text)
        ax.set_xlabel("")
        
        if list(df_subset['Experiment'])[0] in ['Main (24m)', 'Main (3m)']: ax.set_ylim(0, 0.25)
        elif list(df_subset['Experiment'])[0]=='OOD Male (18m)':ax.set_ylim(0, 0.35)
        elif list(df_subset['Experiment'])[0]=='Cross-Sex Female (18m)':ax.set_ylim(0, 0.35)

        if getattr(self, 'auto_ggcor_ylim', 'False') == 'True':
            lower, upper = float(df_subset.Score.min()), float(df_subset.Score.max())
            pad = max(0.02, (upper-lower)*0.1)
            ax.set_ylim(min(0.0, lower-pad), max(0.05, upper+pad))
        self.ensure_ylim_covers_intervals(ax)   # SD intervals may exceed the score maximum
        self._add_stat_annotations(ax, df_subset, hue_order=present_models)
        plt.tight_layout()
        self.save_fig(fig, filename)
        plt.close(fig)

    def draw_main(self):
        if self.df_ggcor.empty: return
        df = self.df_ggcor[self.df_ggcor['Experiment'] == "Main (24m)"]
        self._draw_horizontal_barplot(df, panel_title("gene_gene_cor", "Main (24m)"), "Gene_Gene_Cor_Main.png")

    def draw_rejuvenation(self):
        if self.df_ggcor.empty: return
        df = self.df_ggcor[self.df_ggcor['Experiment'] == "Main (3m)"]
        self._draw_horizontal_barplot(df, panel_title("gene_gene_cor", "Main (3m)"), "Gene_Gene_Cor_Rejuvenation.png")

    def draw_ood_18m_male(self):
        if self.df_ggcor.empty: return
        df = self.df_ggcor[self.df_ggcor['Experiment'] == "OOD Male (18m)"]
        self._draw_horizontal_barplot(df, panel_title("gene_gene_cor", "OOD Male (18m)"), "Gene_Gene_Cor_Age_Gen.png")

    def draw_ood_18m_female(self):
        if self.df_ggcor.empty: return
        df = self.df_ggcor[self.df_ggcor['Experiment'] == "Cross-Sex Female (18m)"]
        self._draw_horizontal_barplot(df, panel_title("gene_gene_cor", "Cross-Sex Female (18m)"), "Gene_Gene_Cor_CrossSex_Gen.png")
