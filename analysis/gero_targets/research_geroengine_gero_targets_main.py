from __future__ import annotations

from typing import Any

from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)

# ================================================================================
# Second-level main: a THIN router. Heavy modules are imported lazily inside
# each branch.
#
# Planned second modes of the gero_targets app (further-analysis pipeline on
# the inference app's base results):
#   "consensus"  : find consensus genes (100% agreement across LOPO folds)
#   "gsea"       : Enrichr pathway enrichment of the consensus gerotargets
#   "merge_lfc"  : merge the consensus stage's per-fold LFC files into the
#                  Reverse{R}_Clamp{C}_{marker}_{model_name}.csv tables the
#                  figures app's forward_reverse_lfc_correlation stage reads
#   (master-regulator discovery/filtering live in the gero_regulators app,
#   the geronetwork drawing in the gero_networks app.)

class ResearchGeroengineGeroTargetsMain(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    def execute(self) -> dict[str, Any]:

        # Second-level distribution by --mode_main[1]
        second_mode = self.config.mode_main[1] if len(self.config.mode_main) > 1 else ""

        if second_mode == "consensus":
            from gero_targets.research_geroengine_gero_targets_run import (
                GeroTargetsConsensusCommand,
            )
            result = GeroTargetsConsensusCommand(self.config).execute()
            return result

        if second_mode == "gsea":
            from gero_targets.research_geroengine_gero_targets_run import (
                GeroTargetsGseaCommand,
            )
            result = GeroTargetsGseaCommand(self.config).execute()
            return result

        if second_mode == "merge_lfc":
            from gero_targets.research_geroengine_gero_targets_run import (
                GeroTargetsMergeLfcCommand,
            )
            result = GeroTargetsMergeLfcCommand(self.config).execute()
            return result

        raise ValueError(
            f"Unknown mode_main[1]={second_mode!r} for gero_targets. "
            "Add a branch for it in ResearchGeroengineGeroTargetsMain.execute()."
        )
