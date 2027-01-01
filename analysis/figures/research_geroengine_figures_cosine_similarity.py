from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from figures.research_geroengine_figures_lib_base import FigureGenerator, scaled_figsize
from figures.research_geroengine_figures_labels import METRIC_TITLES, Y_LABELS


class CosineSimilarityFigure(FigureGenerator):
    def __init__(self, output_dir, data_paths):
        super().__init__(output_dir)
        # data_paths here is the FLAT {cell_type: cross_sex_r_square_csv} map
        self.data_paths = data_paths
        self.df_cs = self._load_and_prep_cs_data()

    def _load_and_prep_cs_data(self):
        """One score per frozen checkpoint; do not count repeated target rows.

        Legacy OOD tables repeat Male_Model_Fold across female source/target
        evaluations. A generic evaluation `fold` counter is not that identity.
        Repeated checkpoint scores must agree; none are averaged away.
        """
        all_data = []
        self.input_audit = []
        for cell_type, path in self.data_paths.items():
            try:
                df = pd.read_csv(path, float_precision='round_trip')
            except FileNotFoundError:
                self.input_audit.append({'cell_type':cell_type, 'path':str(path),
                                         'status':'MISSING'})
                continue  # Preserve the original optional-file discovery behavior.
            df.columns = df.columns.str.upper()
            if df.columns.duplicated().any():
                raise ValueError('Duplicated cosine columns: ' + str(path))
            if 'VECTOR_COSINE_SIM' not in df.columns:
                self.input_audit.append({'cell_type':cell_type, 'path':str(path),
                                         'status':'NO_COSINE_COLUMN'})
                continue
            score = pd.to_numeric(df['VECTOR_COSINE_SIM'], errors='raise')
            if not np.isfinite(score).all() or (score.abs() > 1.0000001).any():
                raise ValueError('Nonfinite or out-of-range cosine: ' + str(path))
            key = next((k for k in ('MALE_MODEL_FOLD','CHECKPOINT_SHA256','CHECKPOINT')
                        if k in df.columns), None)
            if key is None:
                # A fold-only input is accepted only when every row has a
                # unique identifier, as in the dedicated 12-row diagnostic.
                if 'FOLD' not in df or df['FOLD'].isna().any() or df['FOLD'].duplicated().any():
                    raise ValueError('A unique checkpoint/fold identifier is required: ' + str(path))
                key = 'FOLD'
            if df[key].isna().any() or df[key].astype(str).str.strip().eq('').any():
                raise ValueError('Missing checkpoint identity: ' + str(path))
            records = []
            for checkpoint, indices in df.groupby(key, sort=False).groups.items():
                values = score.loc[indices].to_numpy(float)
                if not np.allclose(values, values[0], rtol=0, atol=1e-7):
                    raise ValueError('Conflicting cosine values for checkpoint ' + str(checkpoint))
                records.append({'Cell_Type':cell_type, 'Score':float(values[0]),
                                'Model':'VAE', 'Checkpoint':str(checkpoint)})
            if not records:
                raise ValueError('Empty cosine input: ' + str(path))
            all_data.append(pd.DataFrame(records))
            self.input_audit.append({'cell_type':cell_type, 'path':str(path),
                'identity_column':key,'source_rows':len(df),'checkpoint_rows':len(records),
                'repeated_rows_removed':len(df)-len(records),'status':'VALIDATED'})
        return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

    def draw_cross_sex_cs(self):
        if self.df_cs.empty: return
        fig, ax = plt.subplots(figsize=scaled_figsize(2.5, 3.5, extra_width=1.2))
        self.cosine_summary = self.df_cs.groupby('Cell_Type', sort=False)['Score'].agg(
            mean='mean', sd_ddof0=lambda values: float(np.std(values, ddof=0)),
            checkpoint_count='size').reset_index()
        self.df_cs.to_csv(Path(self.output_dir)/'cosine_plot_values.csv', index=False)
        self.cosine_summary.to_csv(Path(self.output_dir)/'cosine_plot_summary.csv', index=False)
        (Path(self.output_dir)/'cosine_input_audit.json').write_text(
            json.dumps(self.input_audit, indent=2)+'\n', encoding='utf-8')
        vae_color = self.palette.get("VAE", "#4DAF4A") 
        sns.barplot(data=self.df_cs, x="Cell_Type", y="Score", color=vae_color, ax=ax, estimator=np.mean, errorbar=None, edgecolor="white", linewidth=0.5, alpha=0.7, width=0.45, capsize=0.2, err_kws={'linewidth': 0.5, "color": ".2"})
        self.apply_bar_edge_style(ax)  # opt-in opaque-white borders (--figures__bar_edge_style)
        # Enforce the bar width on the patches themselves: some seaborn
        # versions ignore barplot(width=...), which rendered the two bars
        # touching. 0.4 data units leaves a clear 0.6-unit gap between them.
        for patch in ax.patches:
            patch_center = patch.get_x() + patch.get_width() / 2.0
            patch.set_width(0.4)
            patch.set_x(patch_center - 0.2)
        # Exact descriptive SD (divisor N), not seaborn's default bootstrap CI.
        ax.errorbar(np.arange(len(self.cosine_summary)), self.cosine_summary['mean'],
                    yerr=self.cosine_summary['sd_ddof0'], fmt='none', ecolor='.2',
                    elinewidth=0.5, capsize=3, capthick=0.5, zorder=3)
        sns.stripplot(data=self.df_cs, x="Cell_Type", y="Score", color=vae_color, s=3.6, dodge=False, alpha=0.3, linewidth=0.6, edgecolor='white', ax=ax, jitter=0.2)
        ax.set_title(METRIC_TITLES["cosine"], fontweight='bold', pad=15)
        ax.set_ylabel(Y_LABELS["cosine"])
        ax.set_xlabel("")
        y_max = max(self.df_cs['Score'].max(), (self.cosine_summary['mean']+self.cosine_summary['sd_ddof0']).max())
        y_min = min(self.df_cs['Score'].min(), (self.cosine_summary['mean']-self.cosine_summary['sd_ddof0']).min())
        ax.set_ylim(min(0, y_min - 0.1), min(1.05, y_max + 0.15))
        ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
        plt.tight_layout()
        self.save_fig(fig, "Cosine_Similarity_Dimorphism.png")
        plt.close(fig)
