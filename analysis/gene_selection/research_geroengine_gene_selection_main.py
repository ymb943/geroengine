from __future__ import annotations

from typing import Any

from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)

# ================================================================================
# Second-level main: a THIN router. It inherits the light root base command
# (not the heavy app base), so seeding / device setup / scanpy settings run
# exactly once — inside the run command it dispatches to. Heavy modules are
# imported lazily inside each branch.

class ResearchGeroengineGeneSelectionMain(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    def execute(self) -> dict[str, Any]:

        # Second-level distribution by --mode_main[1]
        second_mode = self.config.mode_main[1] if len(self.config.mode_main) > 1 else ""

        if second_mode == "sequencing_depth_variance":
            from gene_selection.research_geroengine_gene_selection_depth_run import (
                SequencingDepthVarianceCommand,
            )
            # Kept on the router for stepwise Jupyter inspection after execute().
            self.last_command = SequencingDepthVarianceCommand(self.config)
            return self.last_command.execute()

        if second_mode == "select_hvg":
            from gene_selection.research_geroengine_gene_selection_run import (
                GeneSelectionCommand,
            )
            result = GeneSelectionCommand(self.config).execute()
            return result

        raise ValueError(
            f"Unknown mode_main[1]={second_mode!r} for gene_selection. "
            "Add a branch for it in ResearchGeroengineGeneSelectionMain.execute()."
        )
