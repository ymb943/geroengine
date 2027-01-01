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

_LAST_COMMAND = None

def get_last_command():
    """Last new-mode command for inspection in the SAME Jupyter kernel."""
    return _LAST_COMMAND

class ResearchGeroengineModelTrainMain(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    def execute(self) -> dict[str, Any]:

        # Second-level distribution by --mode_main[1]
        second_mode = self.config.mode_main[1] if len(self.config.mode_main) > 1 else ""

        if second_mode == "female_transfer":
            from model_train.research_geroengine_model_train_female_run import FemaleTransferTrainCommand
            global _LAST_COMMAND
            _LAST_COMMAND = FemaleTransferTrainCommand(self.config)
            return _LAST_COMMAND.execute()

        if second_mode == "train":
            from model_train.research_geroengine_model_train_run import (
                ModelTrainCommand,
            )
            result = ModelTrainCommand(self.config).execute()
            return result

        raise ValueError(
            f"Unknown mode_main[1]={second_mode!r} for model_train. "
            "Add a branch for it in ResearchGeroengineModelTrainMain.execute()."
        )
