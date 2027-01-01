from __future__ import annotations

from typing import Any

from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)

# ================================================================================
# Second-level main: a THIN router mirroring the original figure_type
# dispatch of figure_generator.py. Heavy modules are imported lazily inside
# the run commands.
#
# Second modes of the figures app:
#   "export_dpi"                       : checked PNG sets for the manuscript at 700/800/900 DPI
#   "assemble"                         : complete plates from the verified panel inventory
#   "revision_labels"                  : B99 approved publication labels, pinned data
#   "state_accuracy"                    : mean-expression R^2 boxplots (4 conditions)
#   "directional_trajectory_alignment"  : r-shift boxplots
#   "mean_of_gene_variances"            : variance-denoising barplots
#   "mean_of_lfc_variances"             : shift-variance broken-axis barplots
#   "gene_gene_cor"                     : regulatory-correlation barplots
#   "mmd"                               : split noised/denoised MMD barplots
#   "dimorphism"                        : cross-sex cosine-similarity bar
#   "forward_reverse_overlap"           : forward/reverse consensus-target overlap panels
#   "forward_reverse_lfc_correlation"   : forward/reverse continuous LFC correlation
#   "all"                               : the nine figures above in sequence
#   "manifolds_scatters"                : per-model expression manifolds + scatter panels
#   "female_arms_crosssex"              : cross-sex metric figures for one female-model arm (existing loaders)
#   "depth_variance"                    : completed count-depth sensitivity panels/tables
#   "hyperparameter"                    : per-model hyperparameter-search boxplot (S-Fig. 3)
#   "geroregulator_elbow"               : PPR ranking + geometric elbow panels (S-Fig. 6)
#   "training_loss"                     : per-fold VAE training / held-out loss (S-Figs. 4-5)
#   "hvg_variance"                      : per-model normalized-variance distribution (S-Fig. 1)

_LAST_COMMAND = None

def get_last_command():
    """Inspection only, after executing the root main in this same kernel."""
    return _LAST_COMMAND

class ResearchGeroengineFiguresMain(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        if config.mode_main == ["figures", "female_transfer_review"]:
            # Reject source/output overlap BEFORE the base class creates output_dir.
            from figures.research_geroengine_figures_female_review import validate_config
            validate_config(config)
        if config.mode_main == ["figures", "female_transfer_s8s9"]:
            from figures.research_geroengine_figures_female_s8s9 import validate_config
            validate_config(config)
        if config.mode_main == ["figures", "female_transfer_existing"]:
            from figures.research_geroengine_figures_female_adapter import validate_config
            validate_config(config)
        if config.mode_main == ["figures", "reviewer_evidence"]:
            from figures.research_geroengine_figures_reviewer_evidence import validate_config
            validate_config(config)
        if config.mode_main == ["figures", "depth_variance"]:
            from figures.research_geroengine_figures_depth_run import validate_depth_config
            validate_depth_config(config)
        if config.mode_main == ["figures", "revision_labels"]:
            from figures.research_geroengine_figures_revision_labels import validate_revision
            validate_revision(config)
        if config.mode_main == ["figures", "export_dpi"]:
            from figures.research_geroengine_figures_export_dpi import validate_export
            validate_export(config)
        if config.mode_main == ["figures", "assemble"]:
            from figures.research_geroengine_figures_assembly import validate_assembly
            validate_assembly(config)
        super().__init__(config)

    def execute(self) -> dict[str, Any]:

        # Second-level distribution by --mode_main[1]
        second_mode = self.config.mode_main[1] if len(self.config.mode_main) > 1 else ""

        global _LAST_COMMAND
        if second_mode == "export_dpi":
            from figures.research_geroengine_figures_export_dpi import DpiExportCommand
            _LAST_COMMAND = DpiExportCommand(self.config)
            return _LAST_COMMAND.execute()

        if second_mode == "assemble":
            from figures.research_geroengine_figures_assembly import FigureAssemblyCommand
            _LAST_COMMAND = FigureAssemblyCommand(self.config)
            return _LAST_COMMAND.execute()

        if second_mode == "revision_labels":
            from figures.research_geroengine_figures_revision_labels import RevisionLabelsCommand
            _LAST_COMMAND = RevisionLabelsCommand(self.config)
            return _LAST_COMMAND.execute()

        if second_mode == "depth_variance":
            from figures.research_geroengine_figures_depth_run import DepthVarianceCommand
            _LAST_COMMAND = DepthVarianceCommand(self.config)
            return _LAST_COMMAND.execute()

        if second_mode == "reviewer_evidence":
            from figures.research_geroengine_figures_reviewer_evidence_run import ReviewerEvidenceCommand
            _LAST_COMMAND = ReviewerEvidenceCommand(self.config)
            return _LAST_COMMAND.execute()

        if second_mode == "female_transfer_existing":
            from figures.research_geroengine_figures_female_adapter_run import FemaleTransferExistingCommand
            _LAST_COMMAND = FemaleTransferExistingCommand(self.config)
            return _LAST_COMMAND.execute()

        if second_mode == "female_transfer_s8s9":
            from figures.research_geroengine_figures_female_s8s9_run import FemaleTransferS8S9Command
            _LAST_COMMAND = FemaleTransferS8S9Command(self.config)
            return _LAST_COMMAND.execute()

        if second_mode == "female_transfer_review":
            from figures.research_geroengine_figures_female_review_run import FemaleTransferReviewCommand
            _LAST_COMMAND = FemaleTransferReviewCommand(self.config)
            return _LAST_COMMAND.execute()

        supplementary_modes = {"geroregulator_elbow": "GeroRegulatorElbowCommand",
                               "training_loss": "TrainingLossCommand",
                               "hvg_variance": "HvgVarianceCommand",
                               "paired_contrasts": "PairedContrastsCommand"}
        if second_mode in supplementary_modes:
            from figures import research_geroengine_figures_supplementary_run as supplementary_module
            _LAST_COMMAND = getattr(supplementary_module, supplementary_modes[second_mode])(self.config)
            return _LAST_COMMAND.execute()

        from figures import research_geroengine_figures_run as run_module

        command_map = {
            "state_accuracy": run_module.FiguresStateAccuracyCommand,
            "directional_trajectory_alignment": run_module.FiguresTrajectoryAlignmentCommand,
            "mean_of_gene_variances": run_module.FiguresVarianceCommand,
            "mean_of_lfc_variances": run_module.FiguresLfcVarianceCommand,
            "gene_gene_cor": run_module.FiguresGeneGeneCorCommand,
            "mmd": run_module.FiguresMmdCommand,
            "dimorphism": run_module.FiguresDimorphismCommand,
            "forward_reverse_overlap": run_module.FiguresForwardReverseOverlapCommand,
            "forward_reverse_lfc_correlation": run_module.FiguresForwardReverseLfcCorrelationCommand,
            "manifolds_scatters": run_module.FiguresManifoldsScattersCommand,
            "female_arms_crosssex": run_module.FiguresFemaleArmsCrosssexCommand,
            "hyperparameter": run_module.FiguresHyperparameterCommand,
            "all": run_module.FiguresAllCommand,
        }

        if second_mode in command_map:
            _LAST_COMMAND = command_map[second_mode](self.config)
            return _LAST_COMMAND.execute()

        raise ValueError(
            f"Unknown mode_main[1]={second_mode!r} for figures. "
            f"Available: {sorted(list(command_map) + list(supplementary_modes) + ['revision_labels', 'depth_variance', 'reviewer_evidence', 'female_transfer_existing', 'female_transfer_s8s9', 'female_transfer_review'])}."
        )
