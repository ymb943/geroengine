from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from figures.research_geroengine_figures_lib_base import FigureGenerator, scaled_figsize
from figures.research_geroengine_figures_labels import Y_LABELS, panel_title


class StateAccuracyFigure(FigureGenerator):
    # Display-label attribute (opt-in override; default = shared label table).
    ylabel_text = Y_LABELS["state_accuracy"]
    def __init__(self, output_dir, data_paths):
        super().__init__(output_dir, data_paths)
        self.df_r2 = self._load_and_prep_metric_data(metric_prefix="R2_")

    def _draw_horizontal_boxplot(self, df_subset, title, filename):
        if df_subset.empty: return
        fig, ax = plt.subplots(figsize=scaled_figsize(2.9, 3.5, extra_width=getattr(self, 'boxplot_extra_width', 1.0), extra_height=getattr(self, 'boxplot_extra_height', 1.0)))
        sns.boxplot(data=df_subset, x="Cell_Type", y="Score", hue="Model", palette=self.palette, ax=ax, showfliers=False, width=0.6, linewidth=1.2, boxprops=dict(alpha=0.6), legend=False)
        sns.stripplot(data=df_subset, x="Cell_Type", y="Score", hue="Model", s=3.6, dodge=True, palette=self.palette, alpha=0.4, linewidth=0.6, edgecolor='white', ax=ax, legend=False, jitter=0.2)
        ax.set_title(title, fontweight='bold', pad=12)
        ax.set_ylabel(self.ylabel_text)
        ax.set_xlabel("")
        y_max = df_subset['Score'].max()
        y_min = df_subset['Score'].min()
        ax.set_ylim(y_min - 0.03, y_max + 0.03)
        self._add_stat_annotations(ax, df_subset)
        plt.tight_layout()
        self.save_fig(fig, filename)
        plt.close(fig)

    def draw_main(self):
        df = self.df_r2[self.df_r2['Experiment'] == "Main (24m)"]
        self._draw_horizontal_boxplot(df, panel_title("state_accuracy", "Main (24m)"), "State_Accuracy_Main.png")

    def draw_rejuvenation(self):
        df = self.df_r2[self.df_r2['Experiment'] == "Main (3m)"]
        self._draw_horizontal_boxplot(df, panel_title("state_accuracy", "Main (3m)"), "State_Accuracy_Rejuvenation.png")

    def draw_ood_18m_male(self):
        df = self.df_r2[self.df_r2['Experiment'] == "OOD Male (18m)"]
        self._draw_horizontal_boxplot(df, panel_title("state_accuracy", "OOD Male (18m)"), "State_Accuracy_OOD_Male.png")

    def draw_ood_18m_female(self):
        df = self.df_r2[self.df_r2['Experiment'] == "Cross-Sex Female (18m)"]
        self._draw_horizontal_boxplot(df, panel_title("state_accuracy", "Cross-Sex Female (18m)"), "State_Accuracy_CrossSex.png")
