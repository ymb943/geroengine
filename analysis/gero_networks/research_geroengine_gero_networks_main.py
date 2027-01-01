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
# Second modes of the gero_networks app (the final geronetwork stage):
#   "paths_of_aging_genes" : trace geroregulator -> gerotarget paths and export
#                            Cytoscape-ready edge + node-attribute tables — this file
#   "unify_data_for_integrated_network" : merge up/down pathways into one
#                            integrated network (SHARED edges, typed + scored nodes)
#   (future) further network drawings/exports can be added as second modes.

class ResearchGeroengineGeroNetworksMain(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        super().__init__(config)

    def execute(self) -> dict[str, Any]:

        # Second-level distribution by --mode_main[1]
        second_mode = self.config.mode_main[1] if len(self.config.mode_main) > 1 else ""

        if second_mode == "paths_of_aging_genes":
            from gero_networks.research_geroengine_gero_networks_run import (
                GeroNetworksPathsOfAgingGenesCommand,
            )
            result = GeroNetworksPathsOfAgingGenesCommand(self.config).execute()
            return result

        if second_mode == "unify_data_for_integrated_network":
            from gero_networks.research_geroengine_gero_networks_run import (
                GeroNetworksUnifyDataForIntegratedNetworkCommand,
            )
            result = GeroNetworksUnifyDataForIntegratedNetworkCommand(self.config).execute()
            return result

        raise ValueError(
            f"Unknown mode_main[1]={second_mode!r} for gero_networks. "
            "Add a branch for it in ResearchGeroengineGeroNetworksMain.execute()."
        )
