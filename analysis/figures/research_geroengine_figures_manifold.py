from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

from figures.research_geroengine_figures_lib_base import scaled_fontsize


from figures.research_geroengine_figures_lib_base import FigureGeneratorBase, scaled_figsize, clear_suptitle_overlap
from figures.research_geroengine_figures_labels import METRIC_TITLES, condition_labels


class ManifoldFigure(FigureGeneratorBase):
    def __init__(self, data_dir, output_dir):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.palette = {
            "Held-out young": "#4DAF4A",          
            "Held-out young ref.": "#4DAF4A",     
            "Held-out old": "#0954A0",            
            "Held-out old ref.": "#0954A0",       
            "GeroSimOld pred.": "#D95F02",        
            "GeroSimYoung pred.": "#D95F02"       
        }

    def load_and_concat_fold(self, source_id, target_id, fold_id, direction):
        import anndata as ad
        print(f"Loading data for Fold {fold_id} ({source_id} -> {target_id})...")
        
        if direction == 'old':
            source_label = "Held-out young"
            target_label = "Held-out old ref."
            source_path = f"{self.data_dir}/real_young_{source_id}_{fold_id}.csv"
            target_path = f"{self.data_dir}/real_old_{target_id}_{fold_id}.csv"
        else:
            source_label = "Held-out old"
            target_label = "Held-out young ref."
            source_path = f"{self.data_dir}/real_old_{source_id}_{fold_id}.csv"
            target_path = f"{self.data_dir}/real_young_{target_id}_{fold_id}.csv"
            
        paths = {
            source_label: source_path,
            target_label: target_path,
            "VAE": f"{self.data_dir}/vae_simulated_{direction}_{source_id}_to_{target_id}_model_{fold_id}.csv",
            "PCA": f"{self.data_dir}/pca_simulated_{direction}_{source_id}_to_{target_id}_model_{fold_id}.csv",
            "ALS": f"{self.data_dir}/als_simulated_{direction}_{source_id}_to_{target_id}_model_{fold_id}.csv"
        }
        
        adatas = []
        for group, path in paths.items():
            if not os.path.exists(path):
                print(f"Error: Could not find {path}")
                return None
                
            df = pd.read_csv(path, index_col=0)
            adata = ad.AnnData(X=df.values)
            adata.obs['Group'] = group
            adatas.append(adata)
            
        adata_concat = ad.concat(adatas, join='outer')
        adata_concat.obs_names_make_unique()
        return adata_concat

    def compute_embeddings(self, adata, run_pca=True, run_tsne=True, run_umap=True):
        import scanpy as sc
        if run_pca or run_tsne or run_umap:
            print("Computing PCA...")
            sc.tl.pca(adata, svd_solver='arpack')
            
        if run_umap:
            print("Computing Neighbors...")
            sc.pp.neighbors(adata, n_neighbors=15, n_pcs=40, metric='cosine')
            print("Computing UMAP...")
            sc.tl.umap(adata)
            
        if run_tsne:
            print("Computing t-SNE... (this may take a minute)")
            sc.tl.tsne(adata, n_pcs=40)
            
        return adata

    # Evaluation condition of the plotted pair (internal experiment name); set
    # by the calling command. Selects the month-specific legend names from
    # the shared label table; None = neutral young/old names.
    condition_key = None

    def _draw_3_panel_plot(self, adata, embedding_key, title, filename, direction):
        # Opt-in layout for the female examples (pca_panel_layout attribute):
        # "classic" (default) keeps the historical manifolds_scatters output
        # unchanged; "square_shared" draws square panels (box aspect 1), ONE
        # shared x/y axis label pair for the whole row, and a legend pulled
        # tight to the last panel with long entries wrapped onto two lines.
        layout = getattr(self, "pca_panel_layout", "classic")
        if type(layout) is not str or layout not in ("classic", "square_shared"):
            raise ValueError("pca_panel_layout must be 'classic' or 'square_shared'.")
        import textwrap
        def legend_label(label):
            return textwrap.fill(label, 20) if layout == "square_shared" else label
        fig, axes = plt.subplots(1, 3, figsize=scaled_figsize(10.2, 3.5))
        
        coords = adata.obsm[embedding_key]
        adata.obs['x_coord'] = coords[:, 0]
        adata.obs['y_coord'] = coords[:, 1]
        
        models = ["VAE", "PCA", "ALS"]
        
        if direction == 'old':
            source_label = "Held-out young"
            target_label = "Held-out old ref."
            pred_label = "GeroSimOld pred."
        else:
            source_label = "Held-out old"
            target_label = "Held-out young ref."
            pred_label = "GeroSimYoung pred."
        
        # Drawn names (the Group values above stay internal palette keys).
        names = condition_labels(self.condition_key, direction)
        source_display = getattr(self, "source_display_label", None) or names["input"]
        target_display = names["old"] if direction == 'old' else names["young"]
        pred_display = names["prediction"]

        for i, model in enumerate(models):
            ax = axes[i]
            
            df_source = adata.obs[adata.obs['Group'] == source_label]
            ax.scatter(df_source['x_coord'], df_source['y_coord'], 
                       c=self.palette[source_label], label=legend_label(source_display), 
                       s=7, alpha=0.4, edgecolors='none', zorder=1)
            
            df_target = adata.obs[adata.obs['Group'] == target_label]
            ax.scatter(df_target['x_coord'], df_target['y_coord'], 
                       c=self.palette[target_label], label=legend_label(target_display), 
                       s=7, alpha=0.4, edgecolors='none', zorder=2)
                       
            df_model = adata.obs[adata.obs['Group'] == model]
            ax.scatter(df_model['x_coord'], df_model['y_coord'], 
                       c=self.palette[pred_label], label=legend_label(pred_display), 
                       s=7, alpha=0.6, edgecolors='white', linewidth=0.3, zorder=3)
            
            embedding_name = {"X_pca": "PCA", "X_tsne": "t-SNE", "X_umap": "UMAP"}.get(
                embedding_key, embedding_key.replace("X_", "").upper())
            ax.set_title(f"{model}", fontweight='bold', pad=10, fontsize=scaled_fontsize(12))
            ax.set_xticks([])
            ax.set_yticks([])
            if layout == "classic":
                ax.set_xlabel(f"{embedding_name} 1", fontsize=scaled_fontsize(12))
                ax.set_ylabel(f"{embedding_name} 2", fontsize=scaled_fontsize(12))
            else:
                ax.set_box_aspect(1)   # square axes box per panel
                # ONE "{embedding} 1" under the center panel, ONE
                # "{embedding} 2" beside the left panel.
                ax.set_xlabel(f"{embedding_name} 1" if i == 1 else "",
                              fontsize=scaled_fontsize(12))
                ax.set_ylabel(f"{embedding_name} 2" if i == 0 else "",
                              fontsize=scaled_fontsize(12))
            ax.tick_params(labelsize=scaled_fontsize(10))
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            if i == 2:
                if layout == "classic":
                    ax.legend(bbox_to_anchor=(1, 1), loc='upper left', frameon=False, scatterpoints=1, fontsize=scaled_fontsize(10), markerscale=2.0)
                else:
                    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left',
                              frameon=False, scatterpoints=1,
                              fontsize=scaled_fontsize(10), markerscale=2.0,
                              borderaxespad=0.0, handletextpad=0.4,
                              borderpad=0.0)

        fig.suptitle(title, fontweight='bold', fontsize=scaled_fontsize(14))
        plt.tight_layout()
        fig.subplots_adjust(wspace=0.2)
        clear_suptitle_overlap(fig)  # no-op for one-line titles; clears a two-line (female arm) title
        if getattr(self, "export_options", None) is None:
            plt.savefig(f"{self.output_dir}/{filename}", dpi=300, bbox_inches='tight')
        else:
            self.save_fig(fig, filename)
        plt.close()
        print(f"Saved: {filename}")

    def generate_all_plots(self, source_id, target_id, fold_id, direction, title_prefix="Simulation", run_pca=True, run_tsne=True, run_umap=True):
        adata = self.load_and_concat_fold(source_id, target_id, fold_id, direction)
        if adata is None: return
        
        adata = self.compute_embeddings(adata, run_pca, run_tsne, run_umap)
        line = condition_labels(self.condition_key, direction)["title_line"]
        def base_title(embedding):
            # Each embedding names itself ("2D PCA Projection", "2D TSNE ..."),
            # plus the condition line of non-primary evaluations.
            return (f"{title_prefix} | {METRIC_TITLES['manifold'].format(embedding=embedding)}"
                    + (f"\n{line}" if line else ""))
        
        if run_pca:
            self._draw_3_panel_plot(adata, 'X_pca', base_title("PCA"), f"Fig_Manifold_PCA_{direction}_{source_id}_to_{target_id}_Fold_{fold_id}.png", direction)
        if run_tsne:
            self._draw_3_panel_plot(adata, 'X_tsne', base_title("t-SNE"), f"Fig_Manifold_tSNE_{direction}_{source_id}_to_{target_id}_Fold_{fold_id}.png", direction)
        if run_umap:
            self._draw_3_panel_plot(adata, 'X_umap', base_title("UMAP"), f"Fig_Manifold_UMAP_{direction}_{source_id}_to_{target_id}_Fold_{fold_id}.png", direction)

