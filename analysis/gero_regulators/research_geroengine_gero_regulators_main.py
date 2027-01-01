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
# Planned second modes of the gero_regulators app:
#   "gene_network_construction" : download the DoRothEA mouse GRN edge table — this file
#   "find_geroregulators"       : personalized PageRank on the reversed network
#                                 seeded by the gero_targets consensus genes
#   "filtering1_for_geroregulators" : Kneedle elbow cutoff on the upstream ranking
#   "filtering2_for_geroregulators" : target-coverage test + min-targets/min-score cutoff
#   "random_seed_control"       : audit of the saved network file, the current
#                                 lists reproduced with the unchanged stage code,
#                                 the same pipeline on random gene sets, and the
#                                 effect of each proposed correction
#   "gene_symbol_control"       : the same command with a custom
#                                 control_name_source so that the network
#                                 names that are UniProt accessions are
#                                 replaced by gene symbols before the control
#   The gene-symbol control can also audit its statistics and render Figure 6.

class ResearchGeroengineGeroRegulatorsMain(ResearchGeroengineBaseCommand):

    def __init__(self, config: ResearchGeroengineConfig):
        if config.mode_main[1:2] == ["cytoscape_export"]:
            from gero_regulators.figure6_production import cytoscape_export_paths
            # The base constructor creates output_dir. Protect the archived run first.
            self.cytoscape_paths = cytoscape_export_paths(config.app.cytoscape_source_dir, config.output_dir)
        if config.mode_main[1:2] == ["render_geronetworks"]:
            from gero_regulators.geronetwork_figure6.figure_run import output_path
            output_path(config.output_dir)
        super().__init__(config)

    def execute(self) -> dict[str, Any]:

        # Second-level distribution by --mode_main[1]
        second_mode = self.config.mode_main[1] if len(self.config.mode_main) > 1 else ""

        if second_mode == "render_geronetworks":
            from gero_regulators.geronetwork_figure6.figure_run import (
                decode_style_overrides, resolve_inputs, stage_render, publish_results,
            )
            self.figure_inputs = resolve_inputs(self.config.app)
            self.full_figure_style, self.figure_style_overrides = decode_style_overrides(
                getattr(self.config.app, "figure6_style_overrides", "")
            )
            with stage_render(self.figure_inputs, output_dir=self.config.output_dir,
                              style_overrides=self.figure_style_overrides, full_style=self.full_figure_style) as (rendered, input_hashes):
                self.figure_receipt = publish_results(
                    self.figure_inputs, rendered, input_hashes, self.config.output_dir, self.config.time_label,
                    style_overrides=self.figure_style_overrides, full_style=self.full_figure_style,
                )
            self.rendered_paths = {key: entry["path"] for key, entry in self.figure_receipt["outputs"].items()}
            return self.figure_receipt

        if second_mode == "cytoscape_export":
            from gero_regulators.figure6_production import read_verified_cytoscape_source, publish_cytoscape_tables
            self.source_figure6_dir, self.export_dir = self.cytoscape_paths
            self.cytoscape_inputs = read_verified_cytoscape_source(self.source_figure6_dir)
            self.cytoscape_result = publish_cytoscape_tables(
                self.source_figure6_dir, self.export_dir, self.config.time_label, self.cytoscape_inputs
            )
            return self.cytoscape_result

        if second_mode == "gene_network_construction":
            from gero_regulators.research_geroengine_gero_regulators_run import (
                GeroRegulatorsGeneNetworkConstructionCommand,
            )
            result = GeroRegulatorsGeneNetworkConstructionCommand(self.config).execute()
            return result

        if second_mode == "find_geroregulators":
            from gero_regulators.research_geroengine_gero_regulators_run import (
                GeroRegulatorsFindGeroregulatorsCommand,
            )
            result = GeroRegulatorsFindGeroregulatorsCommand(self.config).execute()
            return result

        if second_mode == "filtering1_for_geroregulators":
            from gero_regulators.research_geroengine_gero_regulators_run import (
                GeroRegulatorsFiltering1ForGeroregulatorsCommand,
            )
            result = GeroRegulatorsFiltering1ForGeroregulatorsCommand(self.config).execute()
            return result

        if second_mode == "filtering2_for_geroregulators":
            from gero_regulators.research_geroengine_gero_regulators_run import (
                GeroRegulatorsFiltering2ForGeroregulatorsCommand,
            )
            result = GeroRegulatorsFiltering2ForGeroregulatorsCommand(self.config).execute()
            return result

        if second_mode in ["random_seed_control", "gene_symbol_control"]:
            from gero_regulators.research_geroengine_gero_regulators_run import (
                GeroRegulatorsRandomSeedControlCommand,
            )
            # Kept on the router for stepwise Jupyter inspection after execute().
            self.last_command = GeroRegulatorsRandomSeedControlCommand(self.config)
            return self.last_command.execute()

        raise ValueError(
            f"Unknown mode_main[1]={second_mode!r} for gero_regulators. "
            "Add a branch for it in ResearchGeroengineGeroRegulatorsMain.execute()."
        )
