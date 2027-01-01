from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from research_geroengine_base import ResearchGeroengineConfig
from figures.research_geroengine_figures_base import (
    ResearchGeroengineFiguresCommand,
)

# ================================================================================
# One thin command per second mode, mirroring the original __main__
# figure_type dispatch of figure_generator.py. The figure logic itself lives
# verbatim in the per-figure modules (research_geroengine_figures_{name}.py);
# these commands only build the injected paths and call the original
# draw_* sequences.

KNOWN_MODEL_NAMES = ("microglial_cell_Brain_Myeloid", "hematopoietic_stem_cell_Marrow")


def require_model_name(model_name):
    """Fail fast with a clear message when --figures__model_name is missing or
    unknown — otherwise the hyperparameter figure dies later with a cryptic
    AttributeError and the manifolds stage silently routes to the wrong cell."""
    if model_name not in KNOWN_MODEL_NAMES:
        raise ValueError(
            f"--figures__model_name={model_name!r} must be one of {KNOWN_MODEL_NAMES}. "
            "Set --figures__model_name explicitly."
        )


class FiguresStateAccuracyCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_state_accuracy import StateAccuracyFigure
        fig = self.figure = StateAccuracyFigure(self.config.output_dir, self.build_metric_data_paths("r_square"))
        fig.draw_main(); fig.draw_rejuvenation(); fig.draw_ood_18m_male(); fig.draw_ood_18m_female()
        return {"output_dir": self.config.output_dir, "figure": "state_accuracy"}


class FiguresTrajectoryAlignmentCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_trajectory_alignment import TrajectoryAlignmentFigure
        fig = self.figure = TrajectoryAlignmentFigure(self.config.output_dir, self.build_metric_data_paths("r_square"))
        fig.draw_main(); fig.draw_rejuvenation(); fig.draw_ood_18m_male(); fig.draw_ood_18m_female()
        return {"output_dir": self.config.output_dir, "figure": "directional_trajectory_alignment"}


class FiguresVarianceCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_variance import VarianceFigure
        fig = self.figure = VarianceFigure(self.config.output_dir, self.build_metric_data_paths("variance"))
        fig.draw_main(); fig.draw_rejuvenation(); fig.draw_ood_18m_male(); fig.draw_ood_18m_female()
        return {"output_dir": self.config.output_dir, "figure": "mean_of_gene_variances"}


class FiguresLfcVarianceCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_lfc_variance import LFCVarianceFigure
        fig = self.figure = LFCVarianceFigure(self.config.output_dir, self.build_metric_data_paths("variance"))
        fig.draw_main(); fig.draw_rejuvenation(); fig.draw_ood_18m_male(); fig.draw_ood_18m_female()
        return {"output_dir": self.config.output_dir, "figure": "mean_of_lfc_variances"}


class FiguresGeneGeneCorCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_gene_gene_cor import GeneGeneCorFigure
        fig = self.figure = GeneGeneCorFigure(self.config.output_dir, self.estimator_list, self.build_metric_data_paths("gene_gene_cor"))
        fig.draw_main(); fig.draw_rejuvenation(); fig.draw_ood_18m_male(); fig.draw_ood_18m_female()
        return {"output_dir": self.config.output_dir, "figure": "gene_gene_cor"}


class FiguresMmdCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_mmd import MMDFigure
        fig = self.figure = MMDFigure(self.config.output_dir, self.estimator_list, self.build_metric_data_paths("mmd"))
        fig.draw_main(); fig.draw_rejuvenation(); fig.draw_ood_18m_male(); fig.draw_ood_18m_female()
        return {"output_dir": self.config.output_dir, "figure": "mmd"}


class FiguresDimorphismCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_cosine_similarity import CosineSimilarityFigure
        # 1. Resolve explicit inputs or the original cross-sex table mapping.
        self.cosine_paths = self.cross_sex_r_square_paths()
        # 2. Read/deduplicate checkpoint values and retain their identities.
        self.cosine_figure = CosineSimilarityFigure(self.config.output_dir, self.cosine_paths)
        self.cosine_values = self.cosine_figure.df_cs
        explicit = self.config.app.cosine_microglia_csv or self.config.app.cosine_hsc_csv
        if explicit:
            counts = self.cosine_values.groupby('Cell_Type').size().to_dict()
            if counts != {'HSC':12, 'Microglia':12}:
                raise ValueError('Dedicated primary cross-sex plot requires 12 checkpoints per cell type.')
        # 3. Reuse the existing renderer; only the point unit/SD is explicit.
        self.cosine_figure.configure_export(publication='True', debug='False',
                                            statistical_annotations='False', dpi='600')
        self.cosine_figure.publication_strip_titles = 'False'
        self.cosine_figure.draw_cross_sex_cs()
        # 4. Retain the exact summaries used to draw the panel.
        self.cosine_summary = getattr(self.cosine_figure, 'cosine_summary', None)
        return {"output_dir": self.config.output_dir, "figure": "dimorphism",
                "points":len(self.cosine_values), "error_bars":"descriptive SD, ddof=0"}


# Arm wording (panel second line, manifest/caption text) lives in the shared
# label table; re-exported here because existing code imports it from run.py.
from figures.research_geroengine_figures_labels import (  # noqa: E402
    ARM_DISPLAY, ARM_TITLE_LINE, FEMALE_HEADING, METRIC_TITLES, Y_LABELS, panel_title)

# Provenance identity for the variance dedup: everything that determines a
# prediction-derived variance value EXCEPT the older reference it is later
# compared against (and the per-target bookkeeping that repeats with it).
VARIANCE_NON_IDENTITY_COLUMNS = ("Target_Old_Female", "fold", "pair_index",
                                 "pair_number", "n_target_cells")


def build_female_figure_classes(arm_title_line, lfc_layout="legacy_broken"):
    """Subclasses of the EXISTING figure classes for the female arms.
    Labels/ylabels/panel titles/palette keys are the UNCHANGED figures__all
    wording (no overrides), so both routes share one label rule. Only the
    cross-sex draw titles differ: the classic two-line format with the arm's
    experiment meaning as the second line. Statistical overlays stay
    suppressed via configure_export; titles are kept at export
    (publication_strip_titles = "False") so the rendered look matches
    figures__all while PNG+SVG are still written."""
    from figures.research_geroengine_figures_state_accuracy import StateAccuracyFigure
    from figures.research_geroengine_figures_trajectory_alignment import TrajectoryAlignmentFigure
    from figures.research_geroengine_figures_variance import VarianceFigure
    from figures.research_geroengine_figures_lfc_variance import LFCVarianceFigure
    from figures.research_geroengine_figures_mmd import MMDFigure

    class FemaleStateAccuracyFigure(StateAccuracyFigure):
        publication_strip_titles = "False"
        boxplot_extra_width = 1.3
        boxplot_extra_height = 1.2                # three-line title room

        def draw_ood_18m_female(self):
            df = self.df_r2[self.df_r2['Experiment'] == "Cross-Sex Female (18m)"]
            self._draw_horizontal_boxplot(
                df, panel_title("state_accuracy", extra_line=arm_title_line),
                "State_Accuracy_CrossSex.png")

    class FemaleTrajectoryAlignmentFigure(TrajectoryAlignmentFigure):
        publication_strip_titles = "False"
        boxplot_extra_width = 1.3
        boxplot_extra_height = 1.2

        def draw_ood_18m_female(self):
            df = self.df_r_shift[self.df_r_shift['Experiment'] == "Cross-Sex Female (18m)"]
            self._draw_horizontal_boxplot(
                df, panel_title("trajectory_alignment", extra_line=arm_title_line),
                "Trajectory_Alignment_CrossSex.png")

    class FemaleVarianceFigure(VarianceFigure):
        publication_strip_titles = "False"
        display_errorbar_mode = "legacy"      # per-instance pin: unaffected by the classic run switch
        bar_edge_style = "opaque_white"          # visible white borders at the dpi-600 export
        bar_edge_linewidth = "0.6"
        ylim_headroom = 1.18                      # air above the tallest bar
        overlay_observation_points = "True"       # donor points instead of n<=2 error bars
        boxplot_extra_height = 1.1

        def draw_ood_18m_female(self):
            if self.df_variance.empty: return
            df = self.df_variance[self.df_variance['Experiment'] == "Cross-Sex Female (18m)"]
            self._draw_horizontal_boxplot(
                df, panel_title("variance", extra_line=arm_title_line),
                "Variance_Denoising_CrossSex.png")

    class FemaleLFCVarianceFigure(LFCVarianceFigure):
        publication_strip_titles = "False"
        display_errorbar_mode = "legacy"      # per-instance pin: unaffected by the classic run switch
        bar_edge_style = "opaque_white"          # visible white borders at the dpi-600 export
        bar_edge_linewidth = "0.6"
        # "legacy_broken": the same broken y-axis as
        # figures__all LFC_Variance_* - lower axis 0..2x the largest ALS value,
        # so the ~1e-4 ALS bars are visible next to VAE/PCA ~1e-1.
        # "linear": ONE continuous zero-based axis (ALS bars collapse to ~0).
        # Selected by --figures__female_lfc_layout.
        shift_variance_layout = lfc_layout
        broken_top_headroom = 1.15              # no significance brackets on female panels
        overlay_observation_points = "True"     # donor points instead of n<=2 error bars
        broken_extra_width_multiplier = 1.15    # three-line arm titles
        broken_extra_height_multiplier = 1.15

        def draw_ood_18m_female(self):
            if self.df_lfc.empty: return
            df = self.df_lfc[self.df_lfc['Experiment'] == "Cross-Sex Female (18m)"]
            self._draw_horizontal_barplot(
                df, panel_title("lfc_variance", extra_line=arm_title_line),
                "LFC_Variance_CrossSex.png")

    class FemaleMMDFigure(MMDFigure):
        publication_strip_titles = "False"
        display_errorbar_mode = "legacy"      # per-instance pin: unaffected by the classic run switch
        bar_edge_style = "opaque_white"          # visible white borders at the dpi-600 export
        bar_edge_linewidth = "0.6"
        auto_mmd_ylim = "True"                    # headroom when a bar reaches 1.0
        split_hspace = 0.02        # narrower axis-break band
        split_extra_width = 1.1    # keeps the fig.text ylabel clear of ticks

        def draw_ood_18m_female(self):
            df = self.df_mmd[self.df_mmd['Experiment'] == "Cross-Sex Female (18m)"]
            self._draw_split_barplot(
                df, panel_title("mmd", extra_line=arm_title_line),
                "MMD_CrossSex_Gen.png")

    from figures.research_geroengine_figures_gene_gene_cor import GeneGeneCorFigure

    class FemaleGeneGeneCorFigure(GeneGeneCorFigure):
        publication_strip_titles = "False"
        display_errorbar_mode = "legacy"      # per-instance pin: unaffected by the classic run switch
        bar_edge_style = "opaque_white"          # visible white borders at the dpi-600 export
        bar_edge_linewidth = "0.6"
        disable_errorbars = "True"
        overlay_observation_points = "True"
        auto_ggcor_ylim = "True"

        def draw_ood_18m_female(self):
            if self.df_ggcor.empty:
                return
            df = self.df_ggcor[self.df_ggcor['Experiment'] == "Cross-Sex Female (18m)"]
            self._draw_horizontal_barplot(
                df, panel_title("gene_gene_cor", extra_line=arm_title_line),
                "Gene_Gene_Cor_CrossSex_Gen.png")

    return {"state": FemaleStateAccuracyFigure,
            "trajectory": FemaleTrajectoryAlignmentFigure,
            "variance": FemaleVarianceFigure,
            "lfc_variance": FemaleLFCVarianceFigure,
            "mmd": FemaleMMDFigure, "gene_gene_cor": FemaleGeneGeneCorFigure}


_LAST_FEMALE_COMMAND = None


def get_last_female_command():
    """Inspect intermediates after executing the root main in the same kernel."""
    return _LAST_FEMALE_COMMAND


class FiguresFemaleArmsCrosssexCommand(ResearchGeroengineFiguresCommand):
    """Audit-corrected cross-sex figures for one female-model arm.

    Uses existing figure classes
    and frozen scores only; display-label subclasses; per-table metadata
    assertions BEFORE the permissive loaders melt columns; provenance-aware
    variance dedup; publication export (narrative titles and statistical
    overlays suppressed, PNG+SVG, MMD reference identities whitelisted);
    explicit coverage and figure-manifest sidecars instead of silent skips.
    """

    def __init__(self, config):
        from inference.research_geroengine_inference_female_completion import validate_parent_config, flag
        for name in ('female_complete_metrics', 'female_examples', 'female_debug_figures'):
            flag(getattr(config.app, name), name)
        if config.app.female_arm not in ARM_DISPLAY:
            raise ValueError('Unknown female_arm.')
        if config.app.female_complete_metrics == "True" or config.app.female_examples == "True":
            validate_parent_config(config)
        super().__init__(config)
        global _LAST_FEMALE_COMMAND
        _LAST_FEMALE_COMMAND = self

    def _sha256(self, path):
        import hashlib
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _assert_and_describe(self, path, arm):
        """Metadata assertions on one metric table before any melting.
        Returns (None, None) for absent files: only the cross-sex tables exist
        in the female release; the loaders themselves skip missing paths."""
        import os
        import pandas as pd
        if not os.path.exists(path):
            return None, None
        frame = pd.read_csv(path)
        info = {"path": path, "sha256": self._sha256(path), "rows": int(len(frame))}
        if "arm" in frame.columns:
            arms = sorted(set(frame["arm"].astype(str)))
            assert arms == [arm], f"{path}: arm column {arms} != requested {arm!r}"
            info["arm_column_checked"] = True
        else:
            info["arm_column_checked"] = False   # donor summaries carry no arm column
        if "clamp" in frame.columns:
            clamp_values = sorted(set(frame["clamp"].astype(str)))
            assert clamp_values in (["True"], ["1"], ["1.0"]), f"{path}: clamp {clamp_values}"
            info["clamp"] = clamp_values[0]
        if "age_scale" in frame.columns:
            scales = sorted(set(frame["age_scale"].astype(str)))
            assert len(scales) == 1, f"{path}: mixed age_scale {scales}"
            info["age_scale"] = scales[0]
        if "young_input_seen" in frame.columns:
            seen = sorted(set(frame["young_input_seen"].astype(str)))
            assert len(seen) == 1, f"{path}: mixed young_input_seen {seen}"
            info["young_input_seen"] = seen[0]
        for column in ("Input_Young_Female", "Target_Old_Female", "seed", "job_id"):
            if column in frame.columns:
                info[f"unique_{column}"] = sorted(set(frame[column].astype(str)))
        return frame, info

    def _dedup_variance(self, frame, path, prepared_dir, cell_type, info):
        """Drop rows repeated only because of the older target: variance
        quantities do not depend on the reference. Grouped by provenance
        identity; within-group equality of every metric column is ASSERTED
        (never deduplicate merely coincident values)."""
        import os
        import pandas as pd
        identity_columns = [c for c in frame.columns
                            if c not in VARIANCE_NON_IDENTITY_COLUMNS]
        metric_columns = [c for c in frame.columns
                          if c.lower().startswith("mean_of_")]
        provenance_columns = [c for c in identity_columns if c not in metric_columns]
        if provenance_columns:
            # Collapse ONLY true target-repetitions: groups whose metric
            # values are identical across the repeated older targets (the
            # A/B pattern). Groups whose metrics DIFFER across targets are
            # legitimate distinct observations (the female-only LOPO donor
            # summaries average different held-out checkpoints per target)
            # and are kept whole — never dropped, never asserted away.
            grouped = frame.groupby(provenance_columns, dropna=False, sort=False)
            kept_parts, collapsed_groups, intact_groups = [], 0, 0
            for _, group in grouped:
                identical = all(group[metric].nunique(dropna=False) <= 1
                                for metric in metric_columns)
                if identical and len(group) > 1:
                    kept_parts.append(group.head(1)); collapsed_groups += 1
                else:
                    kept_parts.append(group)
                    intact_groups += 1 if len(group) > 1 else 0
            deduplicated = pd.concat(kept_parts, ignore_index=True)
            info["target_repeated_groups_collapsed"] = collapsed_groups
            info["target_dependent_groups_kept"] = intact_groups
        else:
            deduplicated = frame.drop_duplicates()
        # Per-cell subdirectory: both cell types share the same CSV basename,
        # so a flat prepared_inputs/ would let the second write overwrite the
        # first and route BOTH cells to one table.
        cell_dir = os.path.join(prepared_dir, cell_type)
        os.makedirs(cell_dir, exist_ok=True)
        out_path = os.path.join(cell_dir, os.path.basename(path))
        deduplicated.to_csv(out_path, index=False)
        info["variance_rows_before_dedup"] = int(len(frame))
        info["variance_rows_after_dedup"] = int(len(deduplicated))
        info["dedup_identity_columns"] = provenance_columns
        return out_path

    def execute(self) -> dict[str, Any]:
        from pathlib import Path
        import json
        import numpy as np
        import pandas as pd
        from figures import research_geroengine_figures_female_adapter as adapter

        self.app = self.config.app
        self.arm = str(self.app.female_arm)
        self.row_level = str(self.app.female_row_level)
        self.output_root = Path(self.config.output_dir)
        self.output_dir = str(self.output_root)
        self.figure_objects = {}; self.figure_records = []; self.coverage = []
        self.completion = None; self.example_renderers = []
        try:
            # 1. Complete the missing metric and expression aliases using frozen data.
            if self.app.female_complete_metrics == 'True' or self.app.female_examples == 'True':
                from inference.research_geroengine_inference_female_completion import FemaleFigureCompletionCommand
                self.completion = FemaleFigureCompletionCommand(self.config)
                self.completion_result = self.completion.execute()
                if self.app.female_completion_phase == 'preflight':
                    self.result = self.completion_result
                    adapter.write_json(self.output_root/'run_summary.json', self.result)
                    return self.result
                for cohort, cell in [('microglia','Microglia'),('hsc','HSC')]:
                    self.condition_dirs[cell]['Cross-Sex Female (18m)'] = self.completion.legacy_paths[cohort][self.row_level]
            # 2. Adapt only filenames/paths; existing classes keep their loaders.
            def available_paths(kind):
                return {cell: {exp:p for exp,p in exps.items() if Path(p).is_file()}
                        for cell,exps in self.build_metric_data_paths(kind).items()}
            self.metric_paths = {k: available_paths(k) for k in ('r_square','variance','mmd','gene_gene_cor')}
            self.input_records = []
            for kind, mapping in self.metric_paths.items():
                for cell, experiments in mapping.items():
                    for path in experiments.values():
                        frame, info = self._assert_and_describe(path, self.arm)
                        info.update({'cell_type':cell, 'metric':kind})
                        self.input_records.append(info)
            # 3. Retain the current variance reporting convention (no new metric).
            self.variance_paths = {}
            for cell, experiments in self.metric_paths['variance'].items():
                self.variance_paths[cell] = {}
                for experiment, path in experiments.items():
                    frame, info = self._assert_and_describe(path, self.arm)
                    self.variance_paths[cell][experiment] = self._dedup_variance(
                        frame,path,str(self.output_root/'prepared_inputs'),cell,info)
            # 4. Instantiate EXISTING renderers via the existing display subclasses.
            self.classes = build_female_figure_classes(
                ARM_TITLE_LINE[self.arm], lfc_layout=self.app.female_lfc_layout)
            self.figure_objects['state_accuracy'] = self.classes['state'](self.output_dir,self.metric_paths['r_square'])
            self.figure_objects['trajectory_alignment'] = self.classes['trajectory'](self.output_dir,self.metric_paths['r_square'])
            self.figure_objects['variance'] = self.classes['variance'](self.output_dir,self.variance_paths)
            self.figure_objects['lfc_variance'] = self.classes['lfc_variance'](self.output_dir,self.variance_paths)
            self.figure_objects['mmd'] = self.classes['mmd'](self.output_dir,self.estimator_list,self.metric_paths['mmd'])
            if any(self.metric_paths['gene_gene_cor'].values()):
                self.figure_objects['gene_gene_correlation'] = self.classes['gene_gene_cor'](
                    self.output_dir,self.estimator_list,self.metric_paths['gene_gene_cor'])
            # 5. Render the summary panels; no significance overlays are added.
            for name, self.renderer in self.figure_objects.items():
                self.renderer.configure_export(debug=self.app.female_debug_figures)
                if name == 'gene_gene_correlation' and not np.isfinite(self.renderer.df_ggcor.Score).any():
                    self.coverage.append({'panel':name,'status':'UNDEFINED_ALL_SCORES','note':'Computed, not zero-filled'})
                    continue
                self.renderer.draw_ood_18m_female()
                files = getattr(self.renderer,'last_saved_files',[])
                if not files or any(not Path(p).is_file() or Path(p).stat().st_size == 0 for p in files):
                    raise ValueError('Renderer did not produce requested panel: ' + name)
                # Shift-variance axis actually drawn (legacy_broken / linear /
                # linear_fallback when ALS and VAE/PCA leave no gap to cut).
                note = ('shift-variance axis: ' + getattr(self.renderer, 'last_shift_variance_layout', '')
                        if name == 'lfc_variance' else '')
                self.coverage.append({'panel':name,'status':'GENERATED','figure_class':type(self.renderer).__name__,'note':note})
                self.figure_records.append({'kind':name,'class':type(self.renderer).__name__,'files':files})
            # 6. Preserve the existing shared algorithm legend.
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
            legend = plt.figure(figsize=(2.4,0.6))
            state = self.figure_objects['state_accuracy']
            legend.legend(handles=[mpatches.Patch(facecolor=state.palette[m],label=m)
                                   for m in ('VAE','PCA','ALS')],loc='center',ncol=3,frameon=False)
            for extension in ('png','svg'):
                legend.savefig(self.output_root/f'Algorithm_Legend.{extension}',dpi=600,bbox_inches='tight')
            plt.close(legend)
            # 7. Load verified, fixed-rule examples through ORIGINAL expression loaders.
            self.example_records = self.completion.example_records if self.completion else []
            if self.example_records:
                from figures.research_geroengine_figures_correlation_scatter import CorrelationScatterFigure
                from figures.research_geroengine_figures_manifold import ManifoldFigure
                for self.example in self.example_records:
                    e = self.example
                    destination = self.output_root/'examples'/e['cohort']/e['Target_Old_Female']
                    destination.mkdir(parents=True,exist_ok=True)
                    # Titles follow the classic manifolds_scatters pattern
                    # ("{Cell} | Observed versus Predicted Mean Expression" /
                    # "{Cell} | 2D PCA Projection"), with the arm line
                    # (shared label table) on a second line so the three
                    # arms' otherwise identical-looking examples stay
                    # distinguishable.
                    cell_display = {'microglia': 'Microglia', 'hsc': 'HSC'}[e['cohort']]
                    scatter_title = (cell_display + ' | ' + METRIC_TITLES['scatter'] + '\n'
                                     + ARM_TITLE_LINE[self.arm])
                    manifold_title = (cell_display + ' | ' + METRIC_TITLES['manifold'].format(embedding='PCA')
                                      + '\n' + ARM_TITLE_LINE[self.arm])
                    # Mouse identities in the file names, using the SAME
                    # pattern as the classic manifolds_scatters route
                    # (Fig_..._{direction}_{source}_to_{target}_Fold_{fold}).
                    example_stem = ('old_' + e['Input_Young_Female'] + '_to_'
                                    + e['Target_Old_Female'] + '_Fold_' + str(e['fold_id']))
                    self.scatter_renderer = CorrelationScatterFigure(e['data_dir'],str(destination))
                    self.scatter_renderer.configure_export(debug=self.app.female_debug_figures)
                    # Keep the suptitle and the per-panel R^2 / r boxes at
                    # publication export, exactly like the classic scatters
                    # (the default export strips every title and text).
                    self.scatter_renderer.publication_strip_titles = 'False'
                    # Female 3->18-month axis names from the shared label table.
                    self.scatter_renderer.condition_key = 'Cross-Sex Female (18m)'
                    self.gene_averages = self.scatter_renderer.load_and_calc_averages(
                        e['Input_Young_Female'],e['Target_Old_Female'],e['fold_id'],'old')
                    if self.gene_averages is None:
                        raise ValueError('Original scatter loader failed on verified examples.')
                    # 8. Original scatter drawing, titled and scored like the classic route.
                    self.scatter_renderer._draw_3_panel_scatter(
                        self.gene_averages,scatter_title,'Fig_Scatter_MeanExp_'+example_stem+'.png','old')
                    self.figure_records.append({'kind':'scatter','cohort':e['cohort'],
                        'target':e['Target_Old_Female'],'class':'CorrelationScatterFigure',
                        'files':self.scatter_renderer.last_saved_files})
                    # 9. Original JOINT display-PCA; never refit a prediction baseline.
                    self.manifold_renderer = ManifoldFigure(e['data_dir'],str(destination))
                    self.manifold_renderer.configure_export(debug=self.app.female_debug_figures)
                    self.manifold_renderer.publication_strip_titles = 'False'  # keep the suptitle
                    # Square panels, one shared PCA 1 / PCA 2 label pair, and
                    # a tight two-line legend (see ManifoldFigure).
                    self.manifold_renderer.pca_panel_layout = 'square_shared'
                    self.manifold_renderer.condition_key = 'Cross-Sex Female (18m)'
                    self.manifold_renderer.source_display_label = (
                        'Observed 3-month female input (seen in training)' if e['young_input_seen'] == 'True'
                        else 'Observed 3-month female input (held out)')
                    self.example_adata = self.manifold_renderer.load_and_concat_fold(
                        e['Input_Young_Female'],e['Target_Old_Female'],e['fold_id'],'old')
                    if self.example_adata is None:
                        raise ValueError('Original manifold loader failed on verified examples.')
                    self.example_adata = self.manifold_renderer.compute_embeddings(
                        self.example_adata,run_pca=True,run_tsne=False,run_umap=False)
                    self.manifold_renderer._draw_3_panel_plot(
                        self.example_adata,'X_pca',manifold_title,'Fig_Manifold_PCA_'+example_stem+'.png','old')
                    self.figure_records.append({'kind':'pca','cohort':e['cohort'],
                        'target':e['Target_Old_Female'],'class':'ManifoldFigure',
                        'files':self.manifold_renderer.last_saved_files})
                    # 10. Compact numerical examples, with original gene/cell identities.
                    first = pd.read_csv(Path(e['data_dir'])/f"real_young_{e['Input_Young_Female']}_{e['fold_id']}.csv",index_col=0)
                    pd.DataFrame(self.gene_averages,index=first.columns).rename_axis('gene').to_csv(destination/'gene_means.csv')
                    groups = ['Held-out young','Held-out old ref.','VAE','PCA','ALS']
                    n_source, n_target = int(e['n_source_cells']), int(e['n_target_cells'])
                    group_names = sum(([g]*n for g,n in zip(groups,[n_source,n_target,n_source,n_source,n_source])),[])
                    if group_names != self.example_adata.obs['Group'].astype(str).tolist():
                        raise ValueError('Unexpected original display-PCA concatenation order.')
                    coords = pd.DataFrame(self.example_adata.obsm['X_pca'][:,:2],columns=['PC1','PC2'])
                    coords['Group'] = group_names
                    coords['display_row_id'] = self.example_adata.obs_names.astype(str)
                    group_files = [
                        f"real_young_{e['Input_Young_Female']}_{e['fold_id']}.csv",
                        f"real_old_{e['Target_Old_Female']}_{e['fold_id']}.csv",
                        *[f"{m}_simulated_old_{e['Input_Young_Female']}_to_{e['Target_Old_Female']}_model_{e['fold_id']}.csv" for m in ('vae','pca','als')]]
                    coords['input_cell_id'] = sum((pd.read_csv(Path(e['data_dir'])/n,usecols=[0]).iloc[:,0].astype(str).tolist() for n in group_files),[])
                    display = {'Held-out young': self.manifold_renderer.source_display_label,
                               'Held-out old ref.': 'Observed 18-month female target'}
                    coords['Group_display'] = coords.Group.map(lambda g: display.get(g,g))
                    coords.to_csv(destination/'pca_coordinates.csv',index=False)
                    variance = self.example_adata.uns.get('pca',{}).get('variance_ratio')
                    if variance is not None:
                        pd.DataFrame({'component':np.arange(1,len(variance)+1),'explained_variance_ratio':variance}).to_csv(destination/'pca_explained_variance.csv',index=False)
                    self.example_renderers.append((self.scatter_renderer,self.manifold_renderer))
            # 11. Sidecars describe ACTUAL settings/coverage, not template promises.
            if 'gene_gene_correlation' not in self.figure_objects:
                self.coverage.append({'panel':'gene_gene_correlation','status':'NOT_REQUESTED_OR_NOT_AVAILABLE'})
            self.coverage.extend([
                {'panel':'scatter_and_pca','status':'GENERATED' if self.example_records else 'NOT_REQUESTED',
                 'note':f'{len(self.example_records)} fixed-rule donor examples; separate joint display PCA per example/arm'},
                {'panel':'latent_vector_cosine','status':'NOT_DEFINED','note':'No surrogate cosine added'},
                {'panel':'observed_old_variance_bar','status':'NOT_EXPORTED','note':'Existing variance figures are unchanged'}])
            pd.DataFrame(self.coverage).to_csv(self.output_root/'PANEL_COVERAGE.csv',index=False)
            adapter.write_json(self.output_root/'figure_manifest.json',{
                'heading':FEMALE_HEADING,'arm':self.arm,'arm_display':ARM_DISPLAY[self.arm],
                'male_training_ages':'3m,24m' if self.arm != 'female_only_lopo' else 'not applicable',
                'female_training_ages':'3m,18m' if self.arm == 'female_only_lopo' else ('3m' if self.arm == 'young_female_inclusive' else 'none'),
                'prediction_ages':'female 3m to 18m','row_level':self.row_level,
                'inputs':self.input_records,'figures':self.figure_records,
                'examples':self.example_records,'statistical_annotations':'disabled',
                'summary_titles':'corrected experiment headings retained',
                'example_annotations':'narrative titles and score boxes removed; axes/model labels/legend retained',
                'gene_gene_errorbars':'none; mean bars and donor-summary points',
                'other_errorbars':'existing seaborn bootstrap interval convention unchanged; not independent-mouse inference',
                'lfc_layout':self.app.female_lfc_layout,
                'lfc_layout_drawn':getattr(self.figure_objects['lfc_variance'],'last_shift_variance_layout',''),
                'dpi':600})
            (self.output_root/'ARM_HEADING.txt').write_text(FEMALE_HEADING+'\n'+ARM_DISPLAY[self.arm]+'\n')
            (self.output_root/'CAPTIONS.md').write_text(
                '# Female model figures\n\n'+ARM_DISPLAY[self.arm]+'.\n\n'
                'R_ggc is the original correlation of upper-triangle gene-gene correlation entries against observed older female cells. '
                'Undefined entries within each correlation matrix retain the original zero-replacement convention; an undefined final score is not filled. '
                'The published gene-gene points are older-target-donor summaries after averaging fits, seeds and sources, not individual folds or independent gene pairs. '
                'No p-values or significance stars are added.\n\n'
                'Scatters show gene means; PCA illustrates cell distributions in the jointly fitted display space of observed young, observed old, VAE, PCA and ALS for that example. '
                'Different examples/arms have separately fitted display bases and are not directly comparable by coordinate position. '
                'Selection is fixed by young donor, seed, both older donors, and smallest compatible pair index, not by score. '
                'Training-pair index and expression filename evaluation ID are distinct. '
                'Young female inputs were seen by the young-female-inclusive representation; the older-female state was withheld. '
                'The PCA display is not a refitted prediction baseline.\n')
            if self.completion:
                adapter.immutable_inputs(self.completion.tracked)
            self.result = {'status':'FEMALE_FIGURES_COMPLETED','arm':self.arm,
                'output_dir':self.output_dir,'metric_figure_groups':sum(x['kind'] not in ('pca','scatter') for x in self.figure_records),
                'example_evaluations':len(self.example_records),'figure_groups':len(self.figure_records),
                'completion':self.completion_result if self.completion else None,
                'new_training':'False','new_predictions':'False','new_mmd':'False'}
            adapter.write_json(self.output_root/'run_summary.json',self.result)
            lock = {str(p.relative_to(self.output_root)):adapter.sha256(p)
                    for p in sorted(self.output_root.rglob('*')) if p.is_file()}
            adapter.write_json(self.output_root/'FEMALE_FIGURE_LOCK.json',lock)
            return self.result
        except Exception as error:
            adapter.write_json(self.output_root/'FAILURE.json',{
                'error_type':type(error).__name__,'error':str(error),'arm':self.arm})
            raise


class FiguresForwardReverseOverlapCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_forward_reverse_overlap import ForwardReverseTargetOverlapFigure
        overlap_fig = ForwardReverseTargetOverlapFigure(
            self.config.output_dir, self.consensus_base_dir, condition_specs=self.overlap_condition_specs)
        overlap_fig.print_summary()
        overlap_fig.validate_orientation()
        overlap_fig.draw_all_separate()
        return {"output_dir": self.config.output_dir, "figure": "forward_reverse_overlap"}


class FiguresForwardReverseLfcCorrelationCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_forward_reverse_lfc_correlation import ForwardReverseContinuousCorrelationFigure
        corr_fig = ForwardReverseContinuousCorrelationFigure(
            output_dir=self.config.output_dir, lfc_base_dir=self.lfc_base_dir)
        corr_fig.print_summary()
        corr_fig.draw_all_separate()
        return {"output_dir": self.config.output_dir, "figure": "forward_reverse_lfc_correlation"}


class FiguresManifoldsScattersCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        require_model_name(self.model_name)
        from figures.research_geroengine_figures_lib_base import discover_plot_configs
        from figures.research_geroengine_figures_manifold import ManifoldFigure
        from figures.research_geroengine_figures_correlation_scatter import CorrelationScatterFigure

        cell_label_map = {"Microglia": "MIC", "HSC": "HSC"}
        cell_label, exp_dirs = self.expression_dirs_for_model()
        current_tissue = cell_label_map[cell_label]

        plot_configs = []
        for exp_name, data_dir in exp_dirs:
            plot_configs.extend(discover_plot_configs(exp_name, data_dir, max_plots=self.max_plots_per_condition))

        generated = []
        for cfg in plot_configs:
            print(f"\n{'='*60}")
            print(f"Generating Manifolds: {cell_label} | {cfg['exp_name']} | Fold {cfg['fold']}")
            print(f"Source: {cfg['source']} -> Target: {cfg['target']} (Direction: {cfg['direction']})")
            print(f"{'='*60}")

            safe_exp_name = cfg['exp_name'].replace(' ', '_').replace('(', '').replace(')', '')

            # --- 1. Run Manifolds ---
            manifold_dir = f"{self.config.output_dir}/manifolds/{current_tissue}/{safe_exp_name}"
            manifold_gen = ManifoldFigure(cfg['dir'], manifold_dir)
            # "square_shared": square panels + one shared PCA 1 / PCA 2 label
            # pair (--figures__pca_panel_layout); "classic" = previous output.
            manifold_gen.pca_panel_layout = self.pca_panel_layout
            # Month-specific legend/title names for this evaluation condition.
            manifold_gen.condition_key = cfg['exp_name']
            manifold_gen.generate_all_plots(
                source_id=cfg['source'], target_id=cfg['target'], fold_id=cfg['fold'], direction=cfg['direction'],
                title_prefix=f"{cell_label}",
                run_pca=self.run_pca == "True", run_tsne=self.run_tsne == "True", run_umap=self.run_umap == "True"
            )

            # --- 2. Run Correlation Scatters ---
            scatter_dir = f"{self.config.output_dir}/scatter_plots/{current_tissue}/{safe_exp_name}"
            scatter_gen = CorrelationScatterFigure(cfg['dir'], scatter_dir)
            scatter_gen.condition_key = cfg['exp_name']   # month-specific axis names
            scatter_gen.generate_all_plots(
                source_id=cfg['source'], target_id=cfg['target'], fold_id=cfg['fold'], direction=cfg['direction'],
                title_prefix=f"{cell_label}"
            )
            generated.append(cfg)

        return {"output_dir": self.config.output_dir, "figure": "manifolds_scatters",
                "model_name": self.model_name, "num_plot_configs": len(generated)}


class FiguresHyperparameterCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        require_model_name(self.model_name)
        from figures.research_geroengine_figures_hyperparameter import FigureGeneratorHyperparameter
        # 1. Renderer for this model's grid-search table (fold x latent dim x KL weight).
        self.hp_generator = FigureGeneratorHyperparameter(
            output_dir=self.config.output_dir, data_path=self.hp_data_path, model_name=self.model_name,
            used_latent_dim=self.hp_used_latent_dim, used_kl_beta=self.hp_used_kl_beta)
        # 2. Publication export (PNG + SVG) with the title kept, like the other supplementary panels.
        self.hp_generator.configure_export(publication="True", debug="False",
                                           statistical_annotations="False", dpi="600")
        self.hp_generator.publication_strip_titles = "False"
        # 3. Draw; the per-configuration fold summary is returned and saved as CSV.
        self.hp_summary = self.hp_generator.generate_boxplot()
        return {"output_dir": self.config.output_dir, "figure": "hyperparameter", "model_name": self.model_name,
                "configurations": int(len(self.hp_summary))}


class FiguresAllCommand(ResearchGeroengineFiguresCommand):
    """The original figure_type == "all" bundle (the two-cell-type metric and
    forward/reverse figures; the per-model manifolds_scatters/hyperparameter
    stages stay separate second modes exactly because they sweep model_name).
    Writes figure_manifest.json: per metric panel the plotted unit, row counts
    per bar/box, estimator, annotation and interval policy (for captions)."""

    PANEL_FRAMES = {"FiguresStateAccuracyCommand": ("df_r2", "boxplot: median/quartiles of the plotted rows"),
                    "FiguresTrajectoryAlignmentCommand": ("df_r_shift", "boxplot: median/quartiles of the plotted rows"),
                    "FiguresVarianceCommand": ("df_variance", "bar"), "FiguresLfcVarianceCommand": ("df_lfc", "bar"),
                    "FiguresGeneGeneCorCommand": ("df_ggcor", "bar"), "FiguresMmdCommand": ("df_mmd", "bar")}
    ROW_UNIT = {"Main (24m)": "LOYOPO partition (one held-out young-older pair; 12 per cell type, same 7 animals)",
                "Main (3m)": "LOYOPO partition (one held-out older-young pair; 12 per cell type, same 7 animals)",
                "OOD Male (18m)": "fitted partition x held-out 3-month source x 18-month target donor (dependent evaluation rows)",
                "Cross-Sex Female (18m)": "fitted partition x young female source x 18-month female target (dependent evaluation rows)"}

    def execute(self) -> dict[str, Any]:
        import json
        from figures.research_geroengine_figures_lib_base import STATISTICAL_ANNOTATIONS
        results, self.manifest = {}, []
        for command_cls in [FiguresStateAccuracyCommand, FiguresTrajectoryAlignmentCommand,
                            FiguresVarianceCommand, FiguresLfcVarianceCommand,
                            FiguresGeneGeneCorCommand, FiguresMmdCommand,
                            FiguresDimorphismCommand, FiguresForwardReverseOverlapCommand,
                            FiguresForwardReverseLfcCorrelationCommand]:
            command = command_cls(self.config)
            results[command_cls.__name__] = command.execute()["figure"]
            figure = getattr(command, "figure", None)
            frame_name, geometry = self.PANEL_FRAMES.get(command_cls.__name__, (None, None))
            frame = getattr(figure, frame_name, None) if frame_name else None
            if frame is None or len(frame) == 0:
                continue
            score_column = "MMD_Score" if "MMD_Score" in frame.columns else "Score"
            group_cols = [c for c in ("Experiment", "Cell_Type", "Model", "Target") if c in frame.columns]
            counts = frame.groupby(group_cols, observed=True)[score_column].agg(n="size", n_finite=lambda v: int(np.isfinite(v).sum()))
            self.manifest.append({
                "command": command_cls.__name__, "figure_class": type(figure).__name__,
                "files": getattr(figure, "all_saved_files", []),
                "geometry": geometry if geometry != "bar" else "bar: " + self.estimator_list[1].lower() + " of the plotted rows",
                "interval": figure.errorbar_description() if geometry == "bar" else "box: quartiles; whiskers: seaborn default",
                "model_comparison_annotations": "none" if (STATISTICAL_ANNOTATIONS == "False"
                                                           or getattr(figure, "statistical_annotations", "True") == "False")
                                                 else "paired Wilcoxon + BH stars (rows are not independent animals)",
                "row_unit_by_condition": self.ROW_UNIT,
                "rows_per_group": [{**dict(zip(group_cols, key if isinstance(key, tuple) else (key,))), "n": int(r.n), "n_finite": int(r.n_finite)}
                                   for key, r in counts.iterrows()]})
        with open(Path(self.config.output_dir) / "figure_manifest.json", "w") as handle:
            json.dump({"output_dir": self.config.output_dir, "statistical_annotations": STATISTICAL_ANNOTATIONS,
                       "panels": self.manifest}, handle, indent=2)
        return {"output_dir": self.config.output_dir, "figures": list(results.values())}
