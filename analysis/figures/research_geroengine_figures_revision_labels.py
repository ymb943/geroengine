"""Rebuild accepted publication panels using saved runs and the project's renderers.

Entry: research_geroengine_main.py, mode_main=['figures', 'revision_labels'].
Existing figure commands retain their individual settings and source validation.
"""
from __future__ import annotations

import csv
import dataclasses
import gc
import hashlib
import importlib.metadata
import json
import re
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

from research_geroengine_base import ResearchGeroengineBaseCommand

CELLS = {"microglia": "microglial_cell_Brain_Myeloid", "hsc": "hematopoietic_stem_cell_Marrow"}
ARMS = {"S8": "male_only", "S9": "young_female_inclusive", "S10": "female_only_lopo"}
METRICS = (
    ("Z006", "Trajectory_Alignment", ("Mean-shift correlation", "R_shift")),
    ("Z007", "Variance_Denoising", ("Predicted Expression Variance",)),
    ("Z008", "LFC_Variance", ("Simulated Shift Variance",)),
    ("Z009", "Gene_Gene_Cor", ("Co-expression concordance", "R_ggc")),
    ("Z010", "MMD", ("Maximum Mean Discrepancy",)),
)
CONDITIONS = {
    "F2": ("Main", "Main"),
    "F3": ("OOD_Male", "Age_Gen"),
    "F4": ("CrossSex", "CrossSex_Gen"),
    "F5": ("Rejuvenation", "Rejuvenation"),
}


def validate_revision(config):
    """Run before the app router creates a directory."""
    if (config.mode != "figures" or config.mode_main != ["figures", "revision_labels"]
            or config.mode_main_joined != "__".join(config.mode_main)
            or config.mode_run != [""] or config.mode_run_joined):
        raise ValueError("Expected figures__revision_labels with empty mode_run.")
    root, output = Path(config.app.revision_root), Path(config.output_dir)
    if not root.is_absolute() or not output.is_absolute():
        raise ValueError("Use absolute source and output paths.")
    if (output.name != config.time_label or output.parent.name != config.mode_main_joined
            or not re.fullmatch(r"\d{4}(?:_\d{2}){5}", config.time_label)
            or output.resolve() != root.resolve() / config.mode_main_joined / config.time_label):
        raise ValueError("Expected a fresh <result_root>/figures__revision_labels/<time_label>.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Refusing to reuse a nonempty run directory: {output}")
    for field in dataclasses.fields(config.app):
        name = field.name
        if name.startswith("revision_") and name not in ("revision_root", "revision_network_style"):
            if not re.fullmatch(r"\d{4}(?:_\d{2}){5}", getattr(config.app, name)):
                raise ValueError(f"A pinned source time_label is required for {name}.")
    if not config.app.revision_network_style.startswith("full."):
        raise ValueError("Set --figures__revision_network_style to the full network style.")
    if (config.app.female_examples, config.app.female_complete_metrics,
            config.app.female_row_level) != ("False", "False", "older_target_donor"):
        raise ValueError("This route uses frozen donor tables only.")
    if (config.app.estimator, config.app.statistical_annotations,
            config.app.display_errorbar_mode) != ("mean_in_bar", "False", "sd"):
        raise ValueError("Use the primary descriptive display settings.")


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def save_json(path, obj):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    part.replace(path)


def visible_svg(path):
    # Text only: embedded fonts, comments and metadata must not satisfy a check.
    svg = ET.parse(path).getroot()
    return "\n".join("".join(t.itertext()) for t in svg.iter() if t.tag.split("}")[-1] == "text")


def compact(text):
    return re.sub("[^a-z0-9]", "", text.lower())


class RevisionLabelsCommand(ResearchGeroengineBaseCommand):
    def execute(self):
        # 1. Record every explicit input run plus the display configuration.
        self.start = time.monotonic()
        self.app = self.config.app
        self.root = Path(self.app.revision_root)
        self.output = Path(self.config.output_dir)
        self.audit = self.output / "identifiable_data"
        self.audit.mkdir()
        self.groups, self.panels, self.inputs = {}, [], {}
        self.settings = {f.name: getattr(self.app, f.name) for f in dataclasses.fields(self.app)
                         if f.name.startswith("revision_") or f.name in (
                             "estimator", "font_scale", "figsize_scale", "bar_edge_style", "bar_edge_linewidth",
                             "display_errorbar_mode", "statistical_annotations", "female_row_level",
                             "female_lfc_layout", "depth_dpi", "hvg_log_x", "elbow_max_listed_genes")}
        self.settings["packages"] = {}
        for package in ("numpy", "pandas", "matplotlib", "seaborn", "scanpy", "anndata", "Pillow"):
            try:
                self.settings["packages"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                self.settings["packages"][package] = "not installed"
        save_json(self.audit / "configuration.json", self.settings)
        self._checkpoint("RUNNING")

        # 2. The current Fig. 7 is still rendered via the historical figure6 module.
        self._group("F7", self._network)
        # 3. Reuse the five affected renderer classes with the original four conditions.
        self._group("F2-F5", self._metrics)
        # 4. Read the existing forward and reverse consensus lists with both clamp settings.
        self._group("F8", self._overlap)
        # 5. Use the frozen donor-level tables, including R_ggc, independently per arm.
        for figure, arm in ARMS.items():
            self._group(figure, self._female, figure, arm)
        # 6. Check each historical elbow against the stored filtering1 list.
        self._group("S6", self._elbow)
        # 7. Reconcile saved variance summaries and redraw the depth report.
        self._group("S11", self._depth)
        # 8. Reproduce the two HVG histograms from QC settings and verify gene order.
        for panel, cohort in zip(("S1A", "S1B"), CELLS):
            self._group(panel, self._hvg, panel, cohort)

        # 9. Source changes, silently skipped panels and incomplete runs cannot pass.
        failed = [key for key, rec in self.groups.items() if rec["status"] != "PASS"]
        if not failed and len(self.panels) != 46:
            failed.append("unexpected panel count")
        try:
            for file, hash_value in self.inputs.items():
                if digest(file) != hash_value:
                    failed.append("changed input: " + file)
        except OSError as exc:
            failed.append(str(exc))
        self._checkpoint("FAILED" if failed else "PASS", failed)
        if failed:
            raise ValueError(f"Revision checks failed: {failed}. See {self.audit / 'summary.json'}")
        return {"status": "PASS", "verified_panels": len(self.panels),
                "output_dir": str(self.output), "identifiable_data": str(self.audit)}

    def _checkpoint(self, status, failures=None):
        save_json(self.audit / "summary.json", {
            "status": status, "time_label": self.config.time_label,
            "elapsed_seconds": round(time.monotonic() - self.start, 2),
            "groups": self.groups, "verified_panels": len(self.panels),
            "failures": failures or [], "training": "False", "new_predictions": "False",
        })
        save_json(self.audit / "input_sha256.json", self.inputs)
        with (self.audit / "verified_panels.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["figure", "decisions", "file", "png_sha256", "svg_sha256", "pdf_sha256"])
            writer.writeheader()
            writer.writerows(self.panels)

    def _group(self, name, run, *args):
        print(f"\n--- Revision group {name} ---", flush=True)
        started = time.monotonic()
        count = len(self.panels)
        try:
            result = run(*args)
            record = {"status": "PASS", "checks": result}
        except Exception as exc:
            traceback.print_exc()
            record = {"status": "FAILED", "type": type(exc).__name__, "error": str(exc)}
        record["verified_panels"] = len(self.panels) - count
        record["seconds"] = round(time.monotonic() - started, 2)
        self.groups[name] = record
        self._checkpoint("RUNNING")
        gc.collect()

    def _track(self, path):
        file = Path(path)
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(f"Missing frozen input: {file}")
        key = str(file)
        if key not in self.inputs:
            self.inputs[key] = digest(file)
        return self.inputs[key]

    def _verify(self, figure, decisions, stem, labels, *, pdf=False):
        svg, png = stem.with_suffix(".svg"), stem.with_suffix(".png")
        text = visible_svg(svg)
        flat = compact(text)
        for label in labels:
            if compact(label) not in flat:
                raise ValueError(f"{svg.name} missing visible label: {label}")
        from PIL import Image
        with Image.open(png) as picture:
            if picture.format != "PNG" or min(picture.size) < 100:
                raise ValueError(f"Bad PNG: {png}")
            picture.verify()
        pdf_hash = ""
        if pdf:
            path = stem.with_suffix(".pdf")
            with path.open("rb") as src:
                if src.read(5) != b"%PDF-":
                    raise ValueError(f"Bad PDF: {path}")
            pdf_hash = digest(path)
        self.panels.append(dict(figure=figure, decisions=decisions, file=stem.relative_to(self.output).as_posix(),
                                png_sha256=digest(png), svg_sha256=digest(svg), pdf_sha256=pdf_hash))
        return text

    def _config(self, name, mode, **options):
        from figures.research_geroengine_figures_config import ResearchGeroengineFiguresConfig
        # Each stage receives its own app settings. Never expose the primary female
        # condition as a source for one of the three additional female arms.
        app = ResearchGeroengineFiguresConfig(code_name="figures", font_scale=self.app.font_scale,
                                               figsize_scale=self.app.figsize_scale, **options)
        return dataclasses.replace(self.config, output_dir=str(self.output / name),
                                   mode_main=["figures", mode], mode_main_joined="figures__" + mode, app=app)

    def _network(self):
        from gero_regulators.research_geroengine_gero_regulators_config import ResearchGeroengineGeroRegulatorsConfig
        from gero_regulators.research_geroengine_gero_regulators_main import ResearchGeroengineGeroRegulatorsMain
        from gero_regulators.geronetwork_figure6.figure_run import (
            PUBLICATION_INPUT_SHA256, resolve_inputs, SOURCE_RUN,
        )
        from gero_regulators.geronetwork_figure6.geronetwork_renderer import MATCHED_RETURNS, MATCHED_RETURNS_SHA256
        if self._track(MATCHED_RETURNS) != MATCHED_RETURNS_SHA256:
            raise ValueError("Figure 7 marker source differs from B99.")
        app = ResearchGeroengineGeroRegulatorsConfig(figure6_style_overrides=self.app.revision_network_style)
        for key, path in resolve_inputs(app).items():
            fingerprint = self._track(path)
            if key in PUBLICATION_INPUT_SHA256 and fingerprint != PUBLICATION_INPUT_SHA256[key]:
                raise ValueError("Unexpected network publication table: " + str(path))
        mode = ["gero_regulators", "render_geronetworks"]
        cfg = dataclasses.replace(self.config, app=app, app_name=mode[0], mode=mode[0],
                                  mode_main=mode, mode_main_joined="__".join(mode), output_dir=str(self.output / "F7"))
        self.network_receipt = ResearchGeroengineGeroRegulatorsMain(cfg).execute()
        self._verify("F7", "Z037", self.output / "F7" / "GeroNetwork_final",
                     ["GeroRegulator: triangle area shows PPR score", "GeroTarget: circle",
                      "GeroRegulator and GeroTarget", "Within-list matched q ≤ 0.05",
                      "Matched return rate < 10%"], pdf=True)
        svg = ET.parse(self.output / "F7" / "GeroNetwork_final.svg")
        labels = {t.get("data-label-for"): "".join(t.itertext()) for t in svg.iter() if t.get("data-label-for")}
        stars = {k for k, v in labels.items() if "*" in v}
        daggers = {k for k, v in labels.items() if "†" in v}
        links = sum(1 for t in svg.iter() if t.get("data-edge-id"))
        if (len(labels) != 86 or links != 136 or stars != {"hsc:Mycn", "hsc:E2f3"} or
                daggers != stars | {"microglia:Foxo3", "hsc:E2f2", "hsc:Creb1", "hsc:Elk1", "hsc:Foxo3"}):
            raise ValueError("Figure 7 changed in node count, links or regulator markers.")
        return {"source": SOURCE_RUN, "labels": len(labels), "links": links,
                "starred": sorted(stars), "marked_low_return": sorted(daggers), "receipt": "F7/identifiable_data/identifiable_data.json"}

    def _performance_settings(self):
        return dict(estimator=self.app.estimator, bar_edge_style=self.app.bar_edge_style,
                    bar_edge_linewidth=self.app.bar_edge_linewidth, display_errorbar_mode=self.app.display_errorbar_mode,
                    statistical_annotations=self.app.statistical_annotations)

    def _verify_metrics(self, group, figure, suffixes):
        for (z, stem, texts), suffix in zip(METRICS, [suffixes[0]] * 3 + [suffixes[1]] * 2):
            self._verify(figure, z, self.output / group / f"{stem}_{suffix}", texts)

    def _metrics(self):
        from figures.research_geroengine_figures_run import FiguresTrajectoryAlignmentCommand
        from figures.research_geroengine_figures_trajectory_alignment import TrajectoryAlignmentFigure
        from figures.research_geroengine_figures_variance import VarianceFigure
        from figures.research_geroengine_figures_lfc_variance import LFCVarianceFigure
        from figures.research_geroengine_figures_gene_gene_cor import GeneGeneCorFigure
        from figures.research_geroengine_figures_mmd import MMDFigure

        paths = self._performance_settings()
        for key, cell in CELLS.items():
            for which, run, label in (
                ("main", "base", self.app.revision_base),
                ("rejuvenation", "reverse", self.app.revision_reverse),
                ("ood_male", "ood_18male", self.app.revision_male),
                ("ood_female", "ood_18female", self.app.revision_female),
            ):
                paths[f"{key}_{which}_dir"] = str(self.root / ("inference__" + run) / cell / label)
        cfg = self._config("F2-F5", "all", **paths)
        classic = FiguresTrajectoryAlignmentCommand(cfg)
        self.metric_sources = {}
        for metric in ("r_square", "variance", "gene_gene_cor", "mmd"):
            tables = classic.build_metric_data_paths(metric)
            for condition_map in tables.values():
                for path in condition_map.values():
                    self._track(path)
            self.metric_sources[metric] = tables
        self.main_figures = {}
        for renderer, metric, params in (
            (TrajectoryAlignmentFigure, "r_square", ()),
            (VarianceFigure, "variance", ()),
            (LFCVarianceFigure, "variance", ()),
            (GeneGeneCorFigure, "gene_gene_cor", (classic.estimator_list,)),
            (MMDFigure, "mmd", (classic.estimator_list,)),
        ):
            panel = renderer(cfg.output_dir, *params, self.metric_sources[metric])
            self.main_figures[renderer.__name__] = panel
            panel.configure_export(statistical_annotations="False", dpi="600")
            panel.publication_strip_titles = "False"
            panel.draw_main()
            panel.draw_rejuvenation()
            panel.draw_ood_18m_male()
            panel.draw_ood_18m_female()
        for figure, suffixes in CONDITIONS.items():
            self._verify_metrics("F2-F5", figure, suffixes)
        return {"input_tables": 32, "errorbars": "sd", "annotations": "False"}

    def _female(self, figure, arm):
        from figures.research_geroengine_figures_run import FiguresFemaleArmsCrosssexCommand
        from figures.research_geroengine_figures_female_adapter import FILES
        import pandas as pd
        source = (self.root / "figures__female_arms_crosssex" / arm / self.app.revision_arms /
                  "completion" / "legacy_inputs" / self.app.female_row_level / arm)
        for cohort in CELLS:
            for name in FILES.values():
                path = source / cohort / name
                self._track(path)
                frame = pd.read_csv(path)
                if (len(frame) != 2 or "Target_Old_Female" not in frame or
                        set(frame["Target_Old_Female"]) != {"18_46_F", "18_47_F"}):
                    raise ValueError(f"Expected two distinct older donors in {path}.")
        cfg = self._config(figure, "female_arms_crosssex", female_arm=arm, female_row_level=self.app.female_row_level,
                           female_lfc_layout=self.app.female_lfc_layout, microglia_ood_female_dir=str(source / "microglia"),
                           hsc_ood_female_dir=str(source / "hsc"), female_complete_metrics="False",
                           female_examples="False", statistical_annotations="False", display_errorbar_mode="legacy")
        command = FiguresFemaleArmsCrosssexCommand(cfg)
        self.female_result = command.execute()
        if self.female_result["metric_figure_groups"] != 6:
            raise ValueError(f"Incomplete donor metrics for {arm}")
        self._verify_metrics(figure, figure, CONDITIONS["F4"])
        return {"arm": arm, "row_level": self.app.female_row_level, "inputs": len(command.input_records)}

    def _overlap(self):
        from figures.research_geroengine_figures_run import FiguresForwardReverseOverlapCommand
        from figures.research_geroengine_figures_forward_reverse_overlap import ForwardReverseTargetOverlapFigure
        conditions = {
            "Clamped": dict(forward_timestamp=self.app.revision_clamp_forward,
                            reverse_timestamp=self.app.revision_clamp_reverse,
                            reverse_direction_mode="auto", display_name="Standard clamp"),
            "NoClamp": dict(forward_timestamp=self.app.revision_no_clamp_forward,
                            reverse_timestamp=self.app.revision_no_clamp_reverse,
                            reverse_direction_mode="auto", display_name="No-clamp ablation"),
        }
        cfg = self._config("F8", "forward_reverse_overlap", consensus_base_dir=str(self.root / "gero_targets__consensus"),
                           overlap_condition_specs=repr(conditions), **self._performance_settings())
        cmd = FiguresForwardReverseOverlapCommand(cfg)
        self.overlap = ForwardReverseTargetOverlapFigure(cfg.output_dir, cmd.consensus_base_dir, cmd.overlap_condition_specs)
        for spec in conditions.values():
            for cell in self.overlap.CELL_TYPES:
                for model in self.overlap.MODELS:
                    for direction, age in (("forward", "old"), ("reverse", "young")):
                        self._track(self.overlap._consensus_path(cell, model, age, spec[direction + "_timestamp"]))
        self.overlap.configure_export(statistical_annotations="False", dpi="600")
        self.overlap.publication_strip_titles = "False"
        summary = self.overlap.print_summary()
        # F8a-b, union size and shared sign-consistent count in VAE, PCA, ALS order.
        # These are assertions on the computed values, never inputs to the plot.
        expected = {
            ("Clamped", "Microglia"): ((58, 22), (86, 50), (151, 92)),
            ("Clamped", "HSC"): ((76, 29), (100, 64), (141, 99)),
            ("NoClamp", "Microglia"): ((54, 23), (86, 58), (107, 107)),
            ("NoClamp", "HSC"): ((75, 26), (96, 63), (105, 105)),
        }
        if len(summary) != 12:
            raise ValueError("Expected 12 overlap comparisons.")
        for (condition, cell), pairs in expected.items():
            table = summary[(summary.Condition_Display == conditions[condition]["display_name"]) &
                            (summary.Cell_Type == cell)].set_index("Model")
            observed = tuple((int(table.loc[model, "Union_n"]), int(table.loc[model, "Shared_sign_consistent_n"]))
                             for model in ("VAE", "PCA", "ALS"))
            if observed != pairs:
                raise ValueError(f"F8 differs from B99 for {condition}/{cell}: {observed}, expected {pairs}.")
        summary.to_csv(self.audit / "F8_counts.csv", index=False)
        self.orientation = self.overlap.validate_orientation()
        for condition in conditions:
            self.overlap.draw_condition(condition)
            self._verify("F8", "Z019", Path(cfg.output_dir) / ("Forward_Reverse_Target_Overlap_" + condition),
                         ["Shared sign-inconsistent", "Shared sign-consistent"])
        return {"conditions": list(conditions), "orientation_rows_with_different_signs": len(self.orientation)}

    def _elbow(self):
        from figures.research_geroengine_figures_supplementary_run import GeroRegulatorElbowCommand
        flags = dict(model_name="geroregulator_elbow", elbow_excluded_gene_prefixes="['A0A', 'Gm']",
                     elbow_max_listed_genes=self.app.elbow_max_listed_genes)
        run_pair = (self.app.revision_find, self.app.revision_filter)
        if run_pair != GeroRegulatorElbowCommand.HISTORICAL_RUNS:
            raise ValueError(f"S6 expects find and filtering1 respectively: "
                             f"{GeroRegulatorElbowCommand.HISTORICAL_RUNS}, received {run_pair}.")
        # Recorded in 2026_11_30_20_39_47/inputs_copy/manifest.json.
        expected = {
            "microglial_cell_Brain_Myeloid/find/upstream_genes_Up_regulated_aging_genes.csv": "c99eace81c3b4fa66ace665bde8dca8058e2dd97ad681cd933bb4441f8073358",
            "microglial_cell_Brain_Myeloid/find/upstream_genes_Down_regulated_aging_genes.csv": "a5ad0fb139152dee896fa7c5c66064e0e17e06abc979f37f2ec8b23d52624860",
            "microglial_cell_Brain_Myeloid/filtering1/upstream_genes_Up_regulated_aging_genes.csv": "1d95f528b86121ccdde6ec99ae081dcd82e3366a9f7e166fb84494de8b6c605b",
            "microglial_cell_Brain_Myeloid/filtering1/upstream_genes_Down_regulated_aging_genes.csv": "0a62008e952079e4348ae99579b7040b02e1ea653198e45e3ed6cc528d1a94e9",
            "hematopoietic_stem_cell_Marrow/find/upstream_genes_Up_regulated_aging_genes.csv": "22bc62939b840a0e976a507572027a3b468dfa88b87f901d6b953fb3fff4b9ce",
            "hematopoietic_stem_cell_Marrow/find/upstream_genes_Down_regulated_aging_genes.csv": "83033e682b66f63e14259104d97d5ff83b818c2dc9269e8a03d2d44b18d2486b",
            "hematopoietic_stem_cell_Marrow/filtering1/upstream_genes_Up_regulated_aging_genes.csv": "cd54d25e042c3c371ef510bfc7a4e77af13a4755fa576e9f34c5ccb631489d6a",
            "hematopoietic_stem_cell_Marrow/filtering1/upstream_genes_Down_regulated_aging_genes.csv": "579ac00e24d24330b29c8f4586e2dba918495b2081262f781806bfe014e5ffc4"
        }
        packaged = Path(__file__).resolve().parent / "resources" / "s6_september"
        inventory = []
        missing = []
        mismatched = []
        for key, cell in CELLS.items():
            dirs = {
                "find": self.root / "gero_regulators__find_geroregulators" / cell / run_pair[0],
                "filtering1": self.root / "gero_regulators__filtering1_for_geroregulators" / cell / run_pair[1],
            }
            for direction, name in GeroRegulatorElbowCommand.SEED_FILES.items():
                for stage in ("find", "filtering1"):
                    relative = f"{cell}/{stage}/{name}"
                    original = dirs[stage] / name
                    row = dict(cell=cell, stage=stage, direction=direction, file=str(original),
                               expected_sha256=expected[relative], relative=relative)
                    if not original.exists():
                        missing.append(str(original))
                        row["status"] = "absent"
                    elif not original.is_file() or self._track(original) != expected[relative]:
                        mismatched.append(str(original))
                        row["status"] = "mismatch"
                    else:
                        row["status"] = "match"
                    inventory.append(row)
        check_path = self.audit / "S6_sources.json"
        receipt = dict(run_labels=list(run_pair), sources=inventory, missing=missing,
                       mismatched=mismatched, selected="pending")
        save_json(check_path, receipt)
        if mismatched:
            raise ValueError(f"S6 input differs from the archived original: {mismatched}")
        # A partial archive must never mix with a second set. Stage the complete,
        # byte-identical snapshot in this new output tree only if originals are missing.
        receipt["selected"] = "verified_snapshot" if missing else "original"
        print(f"S6 source: {receipt['selected']}, missing originals: {len(missing)}", flush=True)
        for row in inventory:
            path = Path(row["file"])
            if missing:
                archived = packaged / row["relative"]
                if self._track(archived) != row["expected_sha256"]:
                    raise ValueError(f"Wrong S6 snapshot digest: {archived}")
                path = self.output / "S6_inputs" / row["cell"] / path.parent.name / path.name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as staged:
                    staged.write(archived.read_bytes())
                if self._track(path) != row["expected_sha256"]:
                    raise ValueError(f"Wrong S6 staged digest: {path}")
            row["used"] = str(path)
            key = next(k for k, name in CELLS.items() if name == row["cell"])
            if row["stage"] == "find":
                flags[f"elbow_{key}_{row['direction']}_csv"] = str(path)
            else:
                flags[f"elbow_{key}_filtered_dir"] = str(path.parent)
        save_json(check_path, receipt)
        cfg = self._config("S6", "geroregulator_elbow", **flags)
        self.elbow = GeroRegulatorElbowCommand(cfg)
        self.elbow.execute()
        genes = {}
        for record in self.elbow.elbow_records:
            cell, direction = record["cell_type"], record["seed_set"]
            key = f"{cell}_{direction.capitalize()}"
            genes[key] = record["elbow_gene"]
            if record["filtering1_agreement"] != "MATCH":
                raise ValueError(f"Unverified historical cutoff {key}")
            cell_name = "microglial" if cell == "Microglia" else cell
            self._verify("S6", "Z022 Z023 Z024", Path(cfg.output_dir) / ("Elbow_" + key),
                         [f"{direction}-regulated {cell_name} GeroTargets as seeds",
                          "PPR scores and elbow cutoff on the historical network", "PPR score", genes[key]])
        receipt["cutoffs"] = genes
        receipt["verified_panels"] = len(genes)
        if len(genes) != 4:
            raise ValueError("S6 requires four distinct verified panels.")
        save_json(check_path, receipt)
        return genes

    def _depth_dir(self, key):
        return self.root / "gene_selection__sequencing_depth_variance" / CELLS[key] / self.app.revision_depth

    def _depth(self):
        from figures.research_geroengine_figures_depth_run import DepthVarianceCommand
        cfg = self._config("S11", "depth_variance", model_name="depth_variance",
                           depth_microglia_dir=str(self._depth_dir("microglia")), depth_hsc_dir=str(self._depth_dir("hsc")),
                           depth_make_figures=self.app.depth_make_figures, depth_dpi=self.app.depth_dpi)
        self.depth = DepthVarianceCommand(cfg)
        result = self.depth.execute()
        for record in self.depth.input_hashes:
            if self._track(record["path"]) != record["sha256"]:
                raise ValueError(f"Depth source changed: {record['path']}")
        for stem in ("01_Donor_variance_original", "02_Donor_variance_equalized"):
            self._verify("S11", "Z038", Path(cfg.output_dir) / "figures" / stem,
                         ["Mean gene-wise expression variance per mouse"], pdf=True)
        return {"status": result["status"], "donor_panels": 2}

    def _hvg(self, panel, cohort):
        from figures.research_geroengine_figures_supplementary_run import HvgVarianceCommand
        model = CELLS[cohort]
        manifest = self._depth_dir(cohort) / "run_manifest.json"
        frozen = self.root / "gene_selection__select_hvg" / model / self.app.revision_hvg / "gene_names" / "gene_names.csv"
        self._track(manifest)
        self._track(frozen)
        cfg = self._config(panel, "hvg_variance", model_name=model, hvg_source_manifest=str(manifest),
                           hvg_gene_names_csv=str(frozen), hvg_log_x=self.app.hvg_log_x)
        command = HvgVarianceCommand(cfg)
        result = command.execute()
        if (result["frozen_gene_names_agreement"] != "MATCH" or result["cutoff"] != 1.3
                or result["n_hvgs"] != {"microglia": 3182, "hsc": 2908}[cohort]):
            raise ValueError("HVG count, cutoff or frozen gene order differs from the manuscript.")
        self._verify(panel, "Z020", Path(cfg.output_dir) / "HVG_Variance_Distribution", ["Standardized variance"])
        return {k: result[k] for k in ("n_hvgs", "n_cells", "cutoff", "frozen_gene_names_agreement")}
