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
#
# Planned second modes of the inference app:
#   "base"       : main LOPO validation with trained VAE + PCA/ALS baselines (this file)
#   "ood_18male" : OOD validation (18 months, male)       — this file
#   "ood_18female" : cross-sex OOD validation (18 months, female) — this file
#   "reverse"    : rejuvenation validation (old -> young)  — this file

_LAST_COMMAND = None

def get_last_command():
    """Last new-mode command for inspection in the SAME Jupyter kernel."""
    return _LAST_COMMAND

class ResearchGeroengineInferenceMain(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    def execute(self) -> dict[str, Any]:

        # Second-level distribution by --mode_main[1]
        second_mode = self.config.mode_main[1] if len(self.config.mode_main) > 1 else ""

        if second_mode == "female_transfer":
            from inference.research_geroengine_inference_female_run import FemaleTransferInferenceCommand
            global _LAST_COMMAND
            _LAST_COMMAND = FemaleTransferInferenceCommand(self.config)
            return _LAST_COMMAND.execute()

        if second_mode == "gerovector_cosine":
            from inference.research_geroengine_inference_cosine_run import GeroVectorCosineCommand
            _LAST_COMMAND = GeroVectorCosineCommand(self.config)
            return _LAST_COMMAND.execute()

        if second_mode == "base":
            from inference.research_geroengine_inference_run import (
                InferenceBaseCommand,
            )
            result = InferenceBaseCommand(self.config).execute()
            return result

        if second_mode == "ood_18male":
            from inference.research_geroengine_inference_run import (
                InferenceOod18maleCommand,
            )
            result = InferenceOod18maleCommand(self.config).execute()
            return result

        if second_mode == "ood_18female":
            from inference.research_geroengine_inference_run import (
                InferenceOod18femaleCommand,
            )
            result = InferenceOod18femaleCommand(self.config).execute()
            return result

        if second_mode == "reverse":
            from inference.research_geroengine_inference_run import (
                InferenceReverseCommand,
            )
            result = InferenceReverseCommand(self.config).execute()
            return result

        raise ValueError(
            f"Unknown mode_main[1]={second_mode!r} for inference. "
            "Add a branch for it in ResearchGeroengineInferenceMain.execute()."
        )
