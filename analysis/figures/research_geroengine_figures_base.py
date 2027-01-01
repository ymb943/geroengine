from __future__ import annotations

import ast
import os

from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)

# ================================================================================
# Common base command for the figures app — publication-figure generation from
# the finished pipeline outputs. Ported from figure_generator.py +
# figure_generator_base.py; each original figure class lives
# verbatim in its own research_geroengine_figures_{name}.py module, with the
# paths supplied through the arguments below.
# This app is pandas/matplotlib/seaborn (scanpy only in manifolds) — it does
# NOT import research_geroengine_env; the FigureGeneratorBase publication
# rcParams take over styling.
# All outputs go under self.config.output_dir.

class ResearchGeroengineFiguresCommand(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

        app = self.config.app  # ResearchGeroengineFiguresConfig

        # ================================================================================
        # Convert string arguments (all CLI values arrive as strings)

        self.time_label = self.config.time_label
        self.code_name = app.code_name
        self.model_name = app.model_name

        # Original __main__: mean_in_bar -> np.mean/"Mean", median_in_bar -> np.median/"Median"
        import numpy as np
        if app.estimator == "mean_in_bar":
            self.estimator_list = [np.mean, "Mean"]
        elif app.estimator == "median_in_bar":
            self.estimator_list = [np.median, "Median"]
        else:
            raise ValueError(f"Unknown estimator={app.estimator!r} (use 'mean_in_bar' or 'median_in_bar').")

        # ================================================================================
        # The four inference-condition run directories per cell type — the
        # replacement for the repeated hardcoded data_paths dicts.

        self.condition_dirs = {
            "Microglia": {
                "Main (24m)": app.microglia_main_dir,
                "Main (3m)": app.microglia_rejuvenation_dir,
                "OOD Male (18m)": app.microglia_ood_male_dir,
                "Cross-Sex Female (18m)": app.microglia_ood_female_dir,
            },
            "HSC": {
                "Main (24m)": app.hsc_main_dir,
                "Main (3m)": app.hsc_rejuvenation_dir,
                "OOD Male (18m)": app.hsc_ood_male_dir,
                "Cross-Sex Female (18m)": app.hsc_ood_female_dir,
            },
        }

        # forward_reverse stages
        self.consensus_base_dir = app.consensus_base_dir
        self.overlap_condition_specs = ast.literal_eval(app.overlap_condition_specs)
        self.lfc_base_dir = app.lfc_base_dir

        # manifolds_scatters / hyperparameter stages
        self.max_plots_per_condition = int(app.max_plots_per_condition)
        self.run_pca = app.run_pca      # "True"/"False" strings
        self.run_tsne = app.run_tsne
        self.run_umap = app.run_umap
        if app.pca_panel_layout not in ("classic", "square_shared"):
            raise ValueError(f"Unknown pca_panel_layout={app.pca_panel_layout!r} "
                             "(use 'classic' or 'square_shared').")
        self.pca_panel_layout = app.pca_panel_layout
        self.hp_data_path = app.hp_data_path
        self.hp_used_latent_dim = int(app.hp_used_latent_dim)
        self.hp_used_kl_beta = float(app.hp_used_kl_beta)

        # supplementary stages (geroregulator_elbow / training_loss / hvg_variance)
        def true_false(value, name):
            if type(value) is not str or value not in ("True", "False"):
                raise ValueError(f"{name} must be the string 'True' or 'False'.")
            return value
        self.elbow_excluded_gene_prefixes = ast.literal_eval(app.elbow_excluded_gene_prefixes)
        self.elbow_max_listed_genes = int(app.elbow_max_listed_genes)
        self.loss_expected_folds = int(app.loss_expected_folds)
        self.loss_log_scale = true_false(app.loss_log_scale, "loss_log_scale")
        self.hvg_gene_selection_flags = ast.literal_eval(app.hvg_gene_selection_flags)
        self.hvg_log_x = true_false(app.hvg_log_x, "hvg_log_x")
        # paired_contrasts stage
        self.contrast_test_train_ratio = float(app.contrast_test_train_ratio)
        if not 0.0 < self.contrast_test_train_ratio < 1.0:
            raise ValueError("contrast_test_train_ratio must be in (0, 1), e.g. '0.4' for 2 test / 5 training mice.")
        self.contrast_corrected_conditions = list(ast.literal_eval(app.contrast_corrected_conditions))
        self.contrast_latex = true_false(app.contrast_latex, "contrast_latex")
        self.contrast_enable_nb = true_false(app.contrast_enable_nb, "contrast_enable_nb")
        if app.female_lfc_layout not in ("linear", "legacy_broken"):
            raise ValueError(f"Unknown female_lfc_layout={app.female_lfc_layout!r} "
                             "(use 'linear' or 'legacy_broken').")

        # global font scaling (reviewer revision): one multiplier for every
        # text of every saved figure; layout/arrangement untouched.
        self.font_scale = float(app.font_scale)
        self.figsize_scale = float(app.figsize_scale)
        from figures.research_geroengine_figures_lib_base import (
            set_font_scale,
            set_figsize_scale,
            set_bar_edge_style,
            set_statistical_annotations,
            set_display_errorbar_mode,
        )
        set_font_scale(self.font_scale)
        set_figsize_scale(self.figsize_scale)
        # Opt-in opaque-white bar borders (see apply_bar_edge_style). The
        # config default "classic" keeps every existing route byte-identical;
        # figures__all can opt in via --figures__bar_edge_style.
        set_bar_edge_style(app.bar_edge_style, app.bar_edge_linewidth)
        set_statistical_annotations(app.statistical_annotations)
        set_display_errorbar_mode(app.display_errorbar_mode)

        # ================================================================================
        # Output directory from --output_dir

        if not os.path.exists(self.config.output_dir): os.makedirs(self.config.output_dir)

    # ================================================================================
    # Helpers shared by the run commands

    def build_metric_data_paths(self, metric_key):
        from figures.research_geroengine_figures_lib_base import build_data_paths
        return build_data_paths(self.condition_dirs, metric_key)

    def cross_sex_r_square_paths(self):
        # Flat {cell_type: csv} map used by the dimorphism figure.
        from figures.research_geroengine_figures_lib_base import METRIC_FILE_MAPS
        fn = METRIC_FILE_MAPS["r_square"]["Cross-Sex Female (18m)"]
        paths = {cell: f"{dirs['Cross-Sex Female (18m)']}/{fn}"
                 for cell, dirs in self.condition_dirs.items()}
        for cell, field in [('Microglia', 'cosine_microglia_csv'), ('HSC', 'cosine_hsc_csv')]:
            explicit = getattr(self.config.app, field, '')
            if type(explicit) is not str:
                raise ValueError(field + ' must be a string.')
            if explicit:
                if not os.path.isabs(explicit) or not os.path.isfile(explicit):
                    raise ValueError('Missing absolute cosine input: ' + explicit)
                paths[cell] = explicit
        return paths

    def expression_dirs_for_model(self):
        # Per-model expression_data dirs in the original __main__ order.
        cell = "Microglia" if self.model_name == "microglial_cell_Brain_Myeloid" else "HSC"
        dirs = self.condition_dirs[cell]
        return cell, [
            ("Main (24m)", f"{dirs['Main (24m)']}/expression_data"),
            ("Main (3m) Rejuvenation", f"{dirs['Main (3m)']}/expression_data"),
            ("OOD Male (18m)", f"{dirs['OOD Male (18m)']}/expression_data"),
            ("Cross-Sex Female (18m)", f"{dirs['Cross-Sex Female (18m)']}/expression_data"),
        ]
