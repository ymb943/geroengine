from __future__ import annotations

from typing import Any

from research_geroengine_base import (
    ResearchGeroengineBaseCommand,
    ResearchGeroengineConfig,
)

# ================================================================================
# Second-level main: a THIN router. It inherits the light root base command
# (not the heavy app base), so seeding / device setup runs exactly once —
# inside the run command it dispatches to. Heavy modules are imported lazily
# inside each branch.

class ResearchGeroengineHyperparameterSearchMain(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    def execute(self) -> dict[str, Any]:

        # Second-level distribution by --mode_main[1]
        second_mode = self.config.mode_main[1] if len(self.config.mode_main) > 1 else ""

        if second_mode == "grid_search":
            from hyperparameter_search.research_geroengine_hyperparameter_search_run import (
                HyperparameterSearchCommand,
            )
            result = HyperparameterSearchCommand(self.config).execute()
            return result

        raise ValueError(
            f"Unknown mode_main[1]={second_mode!r} for hyperparameter_search. "
            "Add a branch for it in ResearchGeroengineHyperparameterSearchMain.execute()."
        )
