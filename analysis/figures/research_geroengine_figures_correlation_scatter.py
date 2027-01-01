from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

from figures.research_geroengine_figures_lib_base import scaled_fontsize
from scipy.stats import pearsonr


from figures.research_geroengine_figures_lib_base import FigureGeneratorBase, scaled_figsize, clear_suptitle_overlap
from figures.research_geroengine_figures_labels import METRIC_TITLES, condition_labels


class CorrelationScatterFigure(FigureGeneratorBase):
    def __init__(self, data_dir, output_dir):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.palette = {
            "GeroSimOld pred.": "#D95F02", 
            "GeroSimYoung pred.": "#D95F02"
        }

    def load_and_calc_averages(self, source_id, target_id, fold_id, direction):
        print(f"Calculating gene averages for Fold {fold_id} ({source_id} -> {target_id})...")
        
        if direction == 'old':
            target_path = f"{self.data_dir}/real_old_{target_id}_{fold_id}.csv"
        else:
            target_path = f"{self.data_dir}/real_young_{target_id}_{fold_id}.csv"
            
        paths = {
            "Real Target": target_path,
            "VAE": f"{self.data_dir}/vae_simulated_{direction}_{source_id}_to_{target_id}_model_{fold_id}.csv",
            "PCA": f"{self.data_dir}/pca_simulated_{direction}_{source_id}_to_{target_id}_model_{fold_id}.csv",
            "ALS": f"{self.data_dir}/als_simulated_{direction}_{source_id}_to_{target_id}_model_{fold_id}.csv"
        }
        
        averages = {}
        for group, path in paths.items():
            if not os.path.exists(path):
                print(f"Error: Could not find {path}")
                return None
                
            df = pd.read_csv(path, index_col=0)
            averages[group] = df.mean(axis=0).values 
            
        return averages

    # Evaluation condition of the plotted pair (internal experiment name, e.g.
    # "OOD Male (18m)"); set by the calling command. Selects month-specific
    # axis names from the shared label table; None = neutral young/old names.
    condition_key = None

    def _draw_3_panel_scatter(self, averages, title, filename, direction):
        fig, axes = plt.subplots(1, 3, figsize=scaled_figsize(9, 3.5, extra_width=1.2, extra_height=1.12))
        
        models = ["VAE", "PCA", "ALS"]
        
        pred_label = "GeroSimOld pred." if direction == 'old' else "GeroSimYoung pred."   # palette key only
        names = condition_labels(self.condition_key, direction)
        
        all_vals = np.concatenate(list(averages.values()))
        vmin, vmax = all_vals.min(), all_vals.max()
        
        padding = (vmax - vmin) * 0.05
        vmin -= padding
        vmax += padding

        for i, model in enumerate(models):
            ax = axes[i]
            x = averages["Real Target"]
            y = averages[model]
            
            ax.scatter(x, y, color=self.palette[pred_label], alpha=0.5, 
                       s=7, edgecolors='none', zorder=2)
            
            ax.plot([vmin, vmax], [vmin, vmax], color='black', linestyle='--', 
                    linewidth=1.5, alpha=0.7, zorder=1)
            
            r, _ = stats.pearsonr(x, y)
            r2 = r**2
            
            ax.text(0.05, 0.95, f"$R^2$ = {r2:.3f}\n$r$ = {r:.3f}", 
                    transform=ax.transAxes, fontsize=scaled_fontsize(11),
                    verticalalignment='top', 
                    bbox=dict(boxstyle="round,pad=0.4", facecolor='white', alpha=0.8, edgecolor='white'))
            
            ax.set_title(f"{model}", fontweight='bold', pad=10, fontsize=scaled_fontsize(12))
            ax.tick_params(labelsize=scaled_fontsize(10))
            if i == 0:
                # Two lines: the single-line label is taller than the axes,
                # so its lower end ran into the x-tick row at the corner.
                ax.set_ylabel(names["scatter_y"], fontsize=scaled_fontsize(12), labelpad=10)
            
            ax.set_xlim(vmin, vmax)
            ax.set_ylim(vmin, vmax)
            ax.set_aspect('equal', adjustable='box') 
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        # One shared x label (the three panels share the same reference axis);
        # per-panel copies collided/overflowed at the enlarged font size.
        fig.supxlabel(names["scatter_x"], fontsize=scaled_fontsize(12), y=0.015)
        fig.suptitle(title, fontweight='bold', fontsize=scaled_fontsize(14))
        plt.tight_layout()
        # Fixed-aspect panels keep their box, so tight_layout alone cannot
        # reserve the title band; pin the top explicitly below the suptitle.
        fig.subplots_adjust(wspace=0.2, top=0.845, bottom=0.17)  # tighter suptitle<->panel-title gap; clear band under the tick numbers for the shared x label
        clear_suptitle_overlap(fig)  # no-op for one-line titles; clears a two-line (female arm) title
        if getattr(self, "export_options", None) is None:
            plt.savefig(f"{self.output_dir}/{filename}", dpi=300, bbox_inches='tight')
        else:
            self.save_fig(fig, filename)
        plt.close()
        print(f"Saved: {filename}")

    def generate_all_plots(self, source_id, target_id, fold_id, direction, title_prefix="Simulation"):
        averages = self.load_and_calc_averages(source_id, target_id, fold_id, direction)
        if averages is None: return
        
        line = condition_labels(self.condition_key, direction)["title_line"]
        base_title = f"{title_prefix} | {METRIC_TITLES['scatter']}" + (f"\n{line}" if line else "")
        self._draw_3_panel_scatter(averages, base_title, f"Fig_Scatter_MeanExp_{direction}_{source_id}_to_{target_id}_Fold_{fold_id}.png", direction)
