"""Supplementary figures S-Fig. 1, 4-6 in the main-figure style.

Run through research_geroengine_main.py -> figures -> {geroregulator_elbow,
training_loss, hvg_variance}. Supply input files explicitly. No automatic
discovery or refitting takes place.

  geroregulator_elbow : find_geroregulators rankings -> the SAME filtering1
                        prefix cleaning and Kneedle elbow (imported from the
                        gero_regulators app, not re-implemented).
  training_loss       : saved model_train output -> per-fold losses.
  hvg_variance        : the EXISTING gene_selection QC/filter/HVG methods on
                        the original input -> normalized-variance table.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from figures.research_geroengine_figures_base import ResearchGeroengineFiguresCommand
from figures.research_geroengine_figures_labels import CELL_DISPLAY


def write_json(path, content):
    Path(path).write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n")


def require_file(path, name):
    if type(path) is not str or not path or not Path(path).is_absolute() or not Path(path).is_file():
        raise ValueError(f"{name} must be an absolute path to an existing file.")
    return path


# ================================================================================
# S-Fig. 6 - reverse-directed PPR scores and geometric elbow selection

class GeroRegulatorElbowCommand(ResearchGeroengineFiguresCommand):

    # The September rankings precede accession reconciliation. Never attach
    # this provenance to a new PPR run or to an unchecked filtering result.
    HISTORICAL_CUTOFFS = {
        ("Microglia", "up"): "Spib", ("Microglia", "down"): "Bmal1",
        ("HSC", "up"): "Bmal1", ("HSC", "down"): "Znf263",
    }
    SEED_FILES = {"up": "upstream_genes_Up_regulated_aging_genes.csv",
                  "down": "upstream_genes_Down_regulated_aging_genes.csv"}

    HISTORICAL_RUNS = ("2026_09_09_15_58_00", "2026_09_09_17_57_21")

    @staticmethod
    def _align_selection(retained, saved_path):
        # Different NumPy/pandas sorts may permute equal scores. Preserve the
        # saved tie order only after checking all scores and gene-score pairs.
        saved = pd.read_csv(saved_path, encoding="utf-8")
        columns = ["Gene", "Topological_Score"]
        if not all(key in saved.columns for key in columns):
            raise ValueError(f"Missing filtering1 Gene or Topological_Score: {saved_path}")
        for frame in (retained, saved):
            if (frame["Gene"].isna().any() or frame["Gene"].duplicated().any()
                    or not np.isfinite(frame["Topological_Score"].to_numpy(dtype=float)).all()):
                raise ValueError(f"Invalid gene or score in elbow comparison: {saved_path}")
        values = retained["Topological_Score"].to_numpy(dtype=float)
        observed = saved["Topological_Score"].to_numpy(dtype=float)
        if not np.array_equal(values, observed):
            raise ValueError(f"Filtering1 count or rank scores differ: {saved_path}")
        # Index alignment catches missing and extra genes, and exchanges across ranks.
        clean_index = retained.set_index("Gene", drop=False)
        if not saved["Gene"].isin(clean_index.index).all():
            raise ValueError(f"Filtering1 gene identity differs: {saved_path}")
        aligned = clean_index.loc[saved["Gene"].tolist()]
        if not np.array_equal(aligned["Topological_Score"].to_numpy(dtype=float), observed):
            raise ValueError(f"Filtering1 gene-score assignment differs: {saved_path}")
        moved = int(np.count_nonzero(retained["Gene"].to_numpy() != saved["Gene"].to_numpy()))
        return aligned.reset_index(drop=True), moved

    def execute(self) -> dict[str, Any]:
        app = self.config.app
        from gero_regulators.research_geroengine_gero_regulators_run import (
            GeroRegulatorsFiltering1ForGeroregulatorsCommand as Filtering1)
        from figures.research_geroengine_figures_supplementary import GeroRegulatorElbowFigure

        # 1. Explicit inputs: find_geroregulators rankings per cell type and seed set.
        self.elbow_inputs = {
            ("Microglia", "up"): app.elbow_microglia_up_csv,
            ("Microglia", "down"): app.elbow_microglia_down_csv,
            ("HSC", "up"): app.elbow_hsc_up_csv,
            ("HSC", "down"): app.elbow_hsc_down_csv,
        }
        self.elbow_inputs = {k: v for k, v in self.elbow_inputs.items() if v}
        if not self.elbow_inputs:
            raise ValueError("Set at least one --figures__elbow_*_csv input.")
        for (cell, seed), path in self.elbow_inputs.items():
            require_file(path, f"elbow input {cell}/{seed}")
        self.filtered_dirs = {"Microglia": app.elbow_microglia_filtered_dir, "HSC": app.elbow_hsc_filtered_dir}

        # 2. The pipeline's own cleaning and elbow methods (they only read
        #    self.excluded_gene_prefixes), so the figure cannot drift from filtering1.
        self.filtering1_settings = types.SimpleNamespace(excluded_gene_prefixes=self.elbow_excluded_gene_prefixes)
        self.renderer = GeroRegulatorElbowFigure(self.config.output_dir)

        self.elbow_records, self.cleaned_rankings = [], {}
        for (cell, seed), path in self.elbow_inputs.items():
            # 3. Clean + rank exactly as filtering1 (prefix exclusion, descending score).
            df_clean = Filtering1.load_and_clean(self.filtering1_settings, path)
            if len(df_clean) < 2:
                raise ValueError(f"Fewer than two ranked candidates after cleaning: {path}")
            # 4. Geometric elbow = max perpendicular distance to the endpoint chord.
            elbow_index = int(Filtering1.detect_elbow_index(self.filtering1_settings, df_clean))
            threshold_score = float(df_clean.iloc[elbow_index]["Topological_Score"])
            retained = df_clean[df_clean["Topological_Score"] > threshold_score]
            retained_genes = retained["Gene"].astype(str).tolist()
            # 5. Optional exact agreement with the saved filtering1 output.
            agreement = "NOT_CHECKED"
            tied_rows_reordered = 0
            if self.filtered_dirs[cell]:
                saved_path = Path(self.filtered_dirs[cell]) / self.SEED_FILES[seed]
                require_file(str(saved_path), f"filtering1 output {cell}/{seed}")
                aligned, tied_rows_reordered = self._align_selection(retained, saved_path)
                if tied_rows_reordered:
                    df_clean = pd.concat([aligned, df_clean.iloc[len(aligned):]], ignore_index=True)
                    retained_genes = aligned["Gene"].astype(str).tolist()
                agreement = "MATCH"
            historical = "False"
            if (agreement == "MATCH" and
                    (Path(path).parent.name, Path(self.filtered_dirs[cell]).name) == self.HISTORICAL_RUNS):
                expected = self.HISTORICAL_CUTOFFS[(cell, seed)]
                found = str(df_clean.iloc[elbow_index]["Gene"])
                if found != expected:
                    raise ValueError(f"Historical elbow for {cell}/{seed}: expected {expected}, found {found}")
                historical = "True"
            # 6. Draw the panel and keep the exact plotted ranking.
            stem = f"Elbow_{cell}_{seed.capitalize()}"
            files = self.renderer.draw(CELL_DISPLAY.get(cell.lower(), cell), seed, df_clean,
                                       elbow_index, threshold_score, retained_genes,
                                       self.elbow_max_listed_genes, stem + ".png", historical=historical)
            ranking = df_clean.assign(rank=np.arange(1, len(df_clean) + 1),
                                      retained=df_clean["Topological_Score"] > threshold_score)
            ranking.to_csv(Path(self.config.output_dir) / f"{stem}_ranking.csv", index=False)
            self.cleaned_rankings[(cell, seed)] = ranking
            self.elbow_records.append({
                "cell_type": cell, "seed_set": seed, "input_csv": path,
                "n_candidates_after_prefix_filter": int(len(df_clean)),
                "elbow_rank": elbow_index + 1, "elbow_gene": str(df_clean.iloc[elbow_index]["Gene"]),
                "threshold_score": threshold_score, "n_retained_above_elbow": len(retained_genes),
                "retained_genes": ";".join(retained_genes), "filtering1_agreement": agreement,
                "tied_rows_reordered": tied_rows_reordered,
                "figure_files": ";".join(files)})

        # 7. Summary table of every panel.
        self.elbow_summary = pd.DataFrame(self.elbow_records)
        self.elbow_summary.to_csv(Path(self.config.output_dir) / "elbow_summary.csv", index=False)
        return {"output_dir": self.config.output_dir, "figure": "geroregulator_elbow",
                "panels": len(self.elbow_records)}


# ================================================================================
# S-Figs. 4-5 - VAE training and held-out loss per LOYOPO fold

class TrainingLossCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        app = self.config.app
        from figures.research_geroengine_figures_supplementary import TrainingLossFigure, parse_training_log

        # 1. Saved model_train output per cell type.
        self.loss_inputs = {"Microglia": app.loss_microglia_log, "HSC": app.loss_hsc_log}
        self.loss_inputs = {k: v for k, v in self.loss_inputs.items() if v}
        if not self.loss_inputs:
            raise ValueError("Set --figures__loss_microglia_log and/or --figures__loss_hsc_log.")
        self.renderer = TrainingLossFigure(self.config.output_dir)

        self.loss_tables, self.loss_records = {}, []
        for cell, path in self.loss_inputs.items():
            # 2. Parse fold headers and logged epoch lines.
            require_file(path, f"training log {cell}")
            df_loss = parse_training_log(path)
            if df_loss.empty:
                raise ValueError(f"No 'Epoch k/N | Train Loss | Val Loss' lines found for {cell}.")
            # 3. Completeness checks: expected folds, identical logged epochs, finite values.
            folds = sorted(df_loss["fold"].unique())
            if len(folds) != self.loss_expected_folds:
                raise ValueError(f"{cell}: {len(folds)} folds parsed, expected {self.loss_expected_folds} "
                                 "(pass the log of ONE complete model_train run per cell type).")
            if df_loss.duplicated(["fold", "epoch"]).any():
                raise ValueError(f"{cell}: repeated (fold, epoch) lines - the log mixes several runs.")
            epoch_sets = df_loss.groupby("fold")["epoch"].apply(tuple).unique()
            if len(epoch_sets) != 1:
                raise ValueError(f"{cell}: folds logged different epochs {list(epoch_sets)}")
            if not np.isfinite(df_loss[["train_loss", "heldout_loss"]].to_numpy()).all():
                raise ValueError(f"{cell}: non-finite logged loss.")
            # 4. Save the parsed values, draw, save the fold means shown in bold.
            stem = f"Training_Loss_{cell}"
            parsed = Path(self.config.output_dir) / f"{stem}_parsed.csv"
            df_loss.to_csv(parsed, index=False)
            fold_mean = self.renderer.draw(CELL_DISPLAY.get(cell.lower(), cell), df_loss,
                                           self.loss_log_scale, stem + ".png")
            fold_mean.to_csv(Path(self.config.output_dir) / f"{stem}_fold_mean.csv", index=False)
            self.loss_tables[cell] = df_loss
            self.loss_records.append({
                "cell_type": cell, "folds": len(folds),
                "parsed_sha256": hashlib.sha256(parsed.read_bytes()).hexdigest(),
                "logged_epochs": list(epoch_sets[0]), "n_epochs": int(df_loss["n_epochs"].iloc[0]),
                "resolution_note": ("model_train logs losses at epoch 1 and every checkpoint_every "
                                    "epochs; intermediate epochs are not in the log"),
                "heldout_loss_definition": ("same composite objective as training "
                                            "(reconstruction + beta*KL) on the held-out mice")})

        # 5. Provenance of what was plotted.
        write_json(Path(self.config.output_dir) / "training_loss_summary.json", self.loss_records)
        return {"output_dir": self.config.output_dir, "figure": "training_loss",
                "cell_types": list(self.loss_inputs)}


# ================================================================================
# S-Fig. 1 - normalized gene-variance distribution and the HVG threshold

class HvgVarianceCommand(ResearchGeroengineFiguresCommand):

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_run import require_model_name
        from figures.research_geroengine_figures_supplementary import HvgVarianceFigure
        from gene_selection.research_geroengine_gene_selection_config import ResearchGeroengineGeneSelectionConfig
        from gene_selection.research_geroengine_gene_selection_run import GeneSelectionCommand
        require_model_name(self.model_name)
        app = self.config.app

        # 1. The gene_selection arguments of this model: a saved run manifest
        #    (configuration block) and/or explicit option values (override).
        known_fields = {f.name for f in dataclasses.fields(ResearchGeroengineGeneSelectionConfig)}
        self.hvg_manifest_flags = {}
        if app.hvg_source_manifest:
            require_file(app.hvg_source_manifest, "hvg_source_manifest")
            manifest = json.loads(Path(app.hvg_source_manifest).read_text())
            configuration = manifest.get("configuration", manifest)
            self.hvg_manifest_flags = {k: str(v) for k, v in configuration.items() if k in known_fields}
            # the manifest's model_name/code_name/save flags only named that run's outputs
            for key in ("model_name", "code_name", "save_variance_plot"):
                self.hvg_manifest_flags.pop(key, None)
        flags = dict(self.hvg_manifest_flags)
        flags.update({str(k): str(v) for k, v in dict(self.hvg_gene_selection_flags).items()})
        if not flags.get("path_input_h5ad"):
            raise ValueError("No path_input_h5ad: set --figures__hvg_source_manifest (a gene_selection "
                             "run_manifest.json) or put it in --figures__hvg_gene_selection_flags.")
        if flags.get("model_name", self.model_name) != self.model_name:
            raise ValueError("hvg_gene_selection_flags model_name differs from --figures__model_name.")
        cohort_name = f"{flags.get('cell_type_name', '').replace(' ', '_')}_{flags.get('tissue_type_name', '')}"
        if cohort_name != self.model_name:
            raise ValueError(f"gene_selection cell/tissue ({cohort_name}) differs from --figures__model_name "
                             f"({self.model_name}); check hvg_source_manifest / hvg_gene_selection_flags.")
        flags["model_name"] = self.model_name
        flags["save_variance_plot"] = "False"       # the old plot is replaced by this figure
        self.gene_selection_app = ResearchGeroengineGeneSelectionConfig(**flags)

        # 2. A gene_selection command writing only below this output directory.
        self.gene_selection_config = dataclasses.replace(
            self.config, app=self.gene_selection_app, app_name="gene_selection",
            output_dir=str(Path(self.config.output_dir) / "gene_selection_rerun"))
        self.gene_selection = GeneSelectionCommand(self.gene_selection_config)

        # 3. The EXISTING QC / filtering / HVG steps (no model fitting).
        self.adata_raw = self.gene_selection.load_raw_data()
        self.adata_raw = self.gene_selection.apply_qc(self.adata_raw)
        self.adata = self.gene_selection.filter_data(self.adata_raw)
        self.adata = self.gene_selection.preprocess_genes(self.adata)
        self.adata_hvg = self.gene_selection.select_hvg(self.adata)

        # 4. Normalized-variance table for every candidate gene.
        columns = [c for c in ("means", "variances", "variances_norm", "highly_variable")
                   if c in self.adata.var.columns]
        self.variance_table = self.adata.var[columns].rename_axis("gene").reset_index()
        cutoff = float(self.gene_selection.variance_cutoff)

        # 5. Exact agreement with the frozen HVG list (when supplied).
        self.hvg_agreement = "NOT_CHECKED"
        if app.hvg_gene_names_csv:
            require_file(app.hvg_gene_names_csv, "hvg_gene_names_csv")
            frozen = pd.read_csv(app.hvg_gene_names_csv)["gene_names"].astype(str).tolist()
            recomputed = [str(g) for g in self.adata_hvg.var_names]
            if frozen != recomputed:
                raise ValueError("Recomputed HVG list differs from the frozen gene_names.csv "
                                 f"({len(recomputed)} vs {len(frozen)} genes).")
            self.hvg_agreement = "MATCH"

        # 6. Draw and save.
        cell_display = CELL_DISPLAY.get(self.model_name, self.model_name)
        self.renderer = HvgVarianceFigure(self.config.output_dir)
        self.histogram = self.renderer.draw(cell_display, self.variance_table["variances_norm"],
                                            cutoff, self.hvg_log_x, "HVG_Variance_Distribution.png")
        self.variance_table.to_csv(Path(self.config.output_dir) / "hvg_variance_table.csv", index=False)
        self.histogram.to_csv(Path(self.config.output_dir) / "hvg_variance_histogram.csv", index=False)
        self.hvg_summary = {"model_name": self.model_name, "cutoff": cutoff,
                            "n_candidate_genes": int(self.adata.n_vars),
                            "n_hvgs": int(self.adata_hvg.n_vars), "n_cells": int(self.adata_hvg.n_obs),
                            "frozen_gene_names_agreement": self.hvg_agreement,
                            "gene_selection_arguments": {k: v for k, v in flags.items()},
                            "source_manifest": app.hvg_source_manifest,
                            "selection_rule": "variances_norm > cutoff (seurat_v3 on raw counts)"}
        write_json(Path(self.config.output_dir) / "hvg_summary.json", self.hvg_summary)
        return {"output_dir": self.config.output_dir, "figure": "hvg_variance", **self.hvg_summary}


# ================================================================================
# Paired model contrasts (statistics tables for Figs. 2-5; no figures drawn)

class ReleaseBlocked(ValueError):
    """Raised after all diagnostics are written when a blocking integrity
    failure prevents publication promotion (non-zero process exit)."""


class PairedContrastsCommand(ResearchGeroengineFiguresCommand):
    """Descriptive paired differences, evaluation-row omission by donor (no
    refitting), the Nadeau-Bengio overlap-adjusted sensitivity diagnostics
    (primary LOYOPO conditions, one prespecified family) and an audit-only
    reconstruction of the historical Wilcoxon + BH overlay. Reads the SAME
    metric CSVs as figures__all (the eight condition directories).

    Order of operations: validate (design, paths, inputs, identities, finite
    pairs) -> analyze -> decide the gate -> export. Publication tables are
    written to the run directory only when the gate passes; otherwise every
    output goes to blocked_candidate/ and the command exits non-zero."""

    def execute(self) -> dict[str, Any]:
        from figures.research_geroengine_figures_lib_base import build_data_paths
        from figures import research_geroengine_figures_paired_contrasts as pc
        app = self.config.app
        out = Path(self.config.output_dir)
        self.blocking = []          # (status_code, detail) that block publication

        # 1. Design registry (sidecar): declared donors, cells, test/train counts,
        #    seed/clamp/gene-panel/reference evidence. Fixed BEFORE any score is read.
        self.design = self.stage_design(pc, app)

        # 2. Input paths from the eight condition directories; output/input separation.
        self.panel_paths = self.stage_paths(pc, build_data_paths, out)

        # 3. Input manifest with hashes; identity-preserving rows per table.
        self.input_manifest, self.panel_rows = self.stage_load(pc)

        # 4. Loader reconciliation (values and counts, as the figures load them).
        self.loader_reconciliation = self.stage_loader_reconciliation(pc)

        # 5. Identity audit against the scenario schema and the design registry.
        self.coverage_audit = self.stage_identity_audit(pc)

        # 6. Finite-pair audit, matched rows, descriptive summaries, omission, legacy.
        (self.contrast_audit, self.descriptive_summary, self.paired_contrast_rows,
         self.omission_rows, self.legacy_tests, self.nb_inputs) = self.stage_contrasts(pc)

        # 7. NB diagnostics for the fixed 56-slot family (every slot reported).
        self.nb_results = self.stage_nb(pc)

        # 8. Source immutability: input hashes unchanged since loading.
        self.stage_rehash(pc)

        # 9. Gate, then export (publication paths only on PASS).
        self.validation_summary = self.stage_gate(pc)
        self.export_manifest = self.stage_export(pc, out)
        if self.validation_summary["descriptive_release_gate"] != "PASS":
            raise ReleaseBlocked("Publication release blocked: " + "; ".join(f"{c}: {d}" for c, d in self.blocking[:8])
                                 + f" (see {out / 'validation_summary.json'})")
        return {"output_dir": self.config.output_dir, "figure": "paired_contrasts",
                "descriptive_release_gate": self.validation_summary["descriptive_release_gate"],
                "nb_planned": self.validation_summary["nb_family"]["planned"],
                "nb_computed": self.validation_summary["nb_family"]["computed"]}

    # ---- stages -------------------------------------------------------------
    def stage_design(self, pc, app):
        if not app.contrast_design_sidecar:
            raise ValueError("--figures__contrast_design_sidecar is required (declared donors, cells, test/train "
                             "counts, seed, clamp, gene panel, training complement, reference policy).")
        require_file(app.contrast_design_sidecar, "contrast_design_sidecar")
        design = pc.load_design(app.contrast_design_sidecar)
        if abs(design["test_train_ratio"] - self.contrast_test_train_ratio) > 1e-9:
            raise ValueError(f"--figures__contrast_test_train_ratio {self.contrast_test_train_ratio} conflicts with the design "
                             f"sidecar ({design['n_test_donors']} test / {design['n_train_donors']} training mice = "
                             f"{design['test_train_ratio']:.4f}). Change the sidecar, not the ratio.")
        if sorted(self.contrast_corrected_conditions) != sorted(pc.NB_CONDITIONS_DEFAULT):
            raise ValueError("contrast_corrected_conditions must be exactly the two primary conditions "
                             f"{list(pc.NB_CONDITIONS_DEFAULT)} under analysis contract {design['analysis_contract']}; "
                             "use --figures__contrast_enable_nb 'False' to switch the diagnostic off.")
        self.nb_enabled = self.contrast_enable_nb
        return design

    def stage_paths(self, pc, build_data_paths, out):
        out_resolved = out.resolve()
        for cell, dirs in self.condition_dirs.items():
            for condition, directory in dirs.items():
                resolved = Path(directory).resolve()
                if out_resolved == resolved or resolved in out_resolved.parents:
                    raise ValueError(f"Output directory lies inside input directory {directory}")
        return {panel: build_data_paths(self.condition_dirs, spec["file_key"]) for panel, spec in pc.PANELS.items()}

    def stage_load(self, pc):
        manifest, rows_by_table = [], {}
        for panel, paths in self.panel_paths.items():
            for cell, experiments in paths.items():
                for condition, path in experiments.items():
                    entry = {"panel": panel, "cell_type": cell, "condition": condition, "path": path}
                    if not Path(path).is_file():
                        entry["status"] = "MISSING"; manifest.append(entry)
                        self.blocking.append(("missing_input_file", path)); continue
                    rows, raw_columns = pc.load_panel_rows(path, panel)
                    entry.update({"sha256": pc.sha256_file(path), "bytes": Path(path).stat().st_size,
                                  "raw_columns": raw_columns, "n_rows": int(len(rows)) if rows is not None else 0,
                                  "status": "LOADED" if rows is not None else "NO_PANEL_COLUMNS"})
                    if rows is None:
                        self.blocking.append(("no_panel_columns", f"{panel}: {path}")); manifest.append(entry); continue
                    if rows.attrs.get("malformed_numeric"):
                        entry["malformed_numeric"] = rows.attrs["malformed_numeric"]
                        self.blocking.append(("malformed_numeric", f"{path}: {rows.attrs['malformed_numeric']}"))
                    manifest.append(entry); rows_by_table[(panel, cell, condition)] = rows
        if not rows_by_table:
            raise ValueError("No metric rows found under the condition directories.")
        return manifest, rows_by_table

    def stage_loader_reconciliation(self, pc):
        try:
            return self.check_against_figure_loaders(pc)
        except ValueError as error:
            self.blocking.append(("loader_mismatch", str(error)))
            return {"status": "MISMATCH", "detail": str(error)}

    def stage_identity_audit(self, pc):
        records = []
        for (panel, cell, condition), rows in self.panel_rows.items():
            status, detail = pc.validate_identities(rows, condition, self.design)
            records.append({"panel": panel, "cell_type": cell, "condition": condition,
                            "scenario": pc.SCENARIOS.get(condition, {}).get("id", "unknown"), "n_rows": int(len(rows)),
                            "identity_status": status, "detail": detail,
                            "identity_columns": [c for c in pc.IDENTITY_COLUMNS if c in rows.columns]})
            if status not in ("ok", "complete_grid"):
                self.blocking.append((status, f"{panel}/{cell}/{condition}: {detail}"))
        return pd.DataFrame(records)

    def stage_contrasts(self, pc):
        audit, descriptive, matched, omission, legacy, nb_inputs = [], [], [], [], [], {}
        identity = self.coverage_audit.set_index(["panel", "cell_type", "condition"])["identity_status"]
        for (panel, cell, condition), rows in self.panel_rows.items():
            spec = pc.SCENARIOS.get(condition, {})
            table_status = identity.loc[(panel, cell, condition)]
            for a, b in pc.PANELS[panel]["pairs"]:
                status, detail, n_bad = pc.pair_status(rows, a, b)
                key = {"panel": panel, "metric": pc.panel_display(panel).replace("\n", " "),
                       "reference": pc.PANELS[panel]["reference"], "direction_note": pc.PANELS[panel]["direction_note"],
                       "condition": condition, "scenario": spec.get("id", "unknown"), "cell_type": cell,
                       "model_a": a, "model_b": b}
                audit.append({**key, "identity_status": table_status, "pair_status": status, "detail": detail,
                              "n_rows": int(len(rows)), "n_nonfinite": n_bad})
                if status != "complete":
                    self.blocking.append((status, f"{panel}/{cell}/{condition} {a}-{b}: {detail}"))
                    continue
                summary, pair = pc.describe_pair(rows, a, b)
                descriptive.append({**key, **summary, "identity_status": table_status,
                                    "rows_are_independent_animals": "no",
                                    "n_distinct_source": int(pair[spec["source"]].nunique()) if spec.get("source") in pair.columns else np.nan,
                                    "n_distinct_target": int(pair[spec["target"]].nunique()) if spec.get("target") in pair.columns else np.nan})
                id_cols = [c for c in pc.IDENTITY_COLUMNS if c in pair.columns]
                for _, r in pair.iterrows():
                    matched.append({**key, **{c.lower(): r[c] for c in id_cols}, "source_row": int(r["source_row"]),
                                    "score_a": r[a], "score_b": r[b], "difference": r["difference"]})
                legacy.append({**key, "n_pairs": summary["n_pairs"], "wilcoxon_p": pc.wilcoxon_p(pair[a], pair[b]),
                               "test": "scipy.stats.wilcoxon two-sided, zero_method=wilcox (statannotations default)",
                               "valid_as_independent_animal_inference": "no"})
                if table_status == "complete_grid":
                    for record in pc.evaluation_row_omission(pair, spec["young"], spec["older"]):
                        omission.append({**key, **record})
                    if (a, b) != pc.BASELINE_PAIR and summary["n_pairs"] == pc.PRIMARY_GRID["young"] * pc.PRIMARY_GRID["older"]:
                        nb_inputs[(condition, cell, panel, a, b)] = pair["difference"].to_numpy(dtype=float)
        return (pd.DataFrame(audit), pd.DataFrame(descriptive), pd.DataFrame(matched),
                pd.DataFrame(omission), pd.DataFrame(legacy), nb_inputs)

    def stage_nb(self, pc):
        audit = self.contrast_audit.set_index(["condition", "cell_type", "panel", "model_a", "model_b"]) if len(self.contrast_audit) else None
        records = []
        for slot in pc.nb_family(self.design["cell_types"], conditions=list(pc.NB_CONDITIONS_DEFAULT)):
            key = (slot["condition"], slot["cell_type"], slot["panel"], slot["model_a"], slot["model_b"])
            if self.nb_enabled == "False":              # string flag (rule 1.8)
                result = {"status": "nb_disabled", "k": np.nan, "t": np.nan, "p": np.nan, "variance_multiplier": np.nan, "df": np.nan}
            elif key in self.nb_inputs:
                result = pc.nadeau_bengio(self.nb_inputs[key], self.design["test_train_ratio"])
            elif audit is not None and key in audit.index:
                row = audit.loc[key]
                reason = row["identity_status"] if row["identity_status"] != "complete_grid" else row["pair_status"]
                result = {"status": str(reason), "k": int(row["n_rows"]), "t": np.nan, "p": np.nan, "variance_multiplier": np.nan, "df": np.nan}
            else:
                result = {"status": "input_table_missing", "k": 0, "t": np.nan, "p": np.nan, "variance_multiplier": np.nan, "df": np.nan}
            records.append({**slot, "metric": pc.panel_display(slot["panel"]).replace("\n", " "),
                            "reference": pc.PANELS[slot["panel"]]["reference"], "status": result["status"], "K": result["k"],
                            "test_train_ratio": self.design["test_train_ratio"], "variance_multiplier": result["variance_multiplier"],
                            "df": result["df"], "nb_t": result["t"], "nb_p": result["p"]})
        nb = pd.DataFrame(records)
        nb["family_id"] = f"{self.design['analysis_contract']}_{len(nb)}"
        internal_p = nb["nb_p"].fillna(1.0).to_numpy()            # placeholders keep the family size
        adjusted = pc.benjamini_hochberg(internal_p)
        nb["nb_p_bh_family"] = np.where(nb["status"] == "computed", adjusted, np.nan)
        nb["approximate"] = "yes"
        return nb

    def stage_rehash(self, pc):
        changed = [m["path"] for m in self.input_manifest if m.get("sha256") and pc.sha256_file(m["path"]) != m["sha256"]]
        if changed:
            self.blocking.append(("input_changed_during_run", ", ".join(changed)))

    def stage_gate(self, pc):
        gate = "PASS" if not self.blocking else "BLOCKED"
        unstable = self.omission_rows[self.omission_rows["sign_relation_to_baseline"] != "unchanged"] if len(self.omission_rows) else self.omission_rows
        return {
            "analysis_contract": self.design["analysis_contract"], "design_sidecar": {"path": self.design["path"], "sha256": self.design["sha256"]},
            "descriptive_release_gate": gate,
            "blocking_failures": [{"status": c, "detail": d} for c, d in self.blocking],
            "loader_reconciliation": self.loader_reconciliation,
            "tables_loaded": int(len(self.panel_rows)),
            "identity_audit": self.coverage_audit[["panel", "cell_type", "condition", "identity_status", "detail"]].to_dict("records"),
            "contrasts_not_complete": self.contrast_audit[self.contrast_audit.pair_status != "complete"]
                                       [["panel", "cell_type", "condition", "model_a", "model_b", "pair_status", "detail"]].to_dict("records")
                                       if len(self.contrast_audit) else [],
            "nb_family": {"id": str(self.nb_results["family_id"].iloc[0]), "enabled": self.nb_enabled,
                          "planned": int(len(self.nb_results)), "computed": int((self.nb_results.status == "computed").sum()),
                          "not_computed": self.nb_results[self.nb_results.status != "computed"]
                                          [["condition", "cell_type", "panel", "model_a", "model_b", "status"]].to_dict("records")},
            "omission_records": int(len(self.omission_rows)),
            "omission_sign_not_unchanged": unstable[["panel", "condition", "cell_type", "model_a", "model_b", "omitted_donor",
                                                     "sign_relation_to_baseline"]].to_dict("records") if len(unstable) else [],
            "legacy_overlay_reconstructed": int(len(self.legacy_tests)),
        }

    def stage_export(self, pc, out):
        publication = out if self.validation_summary["descriptive_release_gate"] == "PASS" else out / "blocked_candidate"
        for stale in ("paired_contrasts.csv", "paired_contrast_rows.csv", "evaluation_row_omission_sensitivity.csv",
                      "nb_sensitivity.csv", "paired_contrasts_table.tex", "nb_sensitivity_table.tex"):
            if (out / stale).exists() and publication != out:
                (out / stale).unlink()                       # never leave stale approved tables
        publication.mkdir(parents=True, exist_ok=True); (out / "audit").mkdir(parents=True, exist_ok=True)
        self.descriptive_summary.to_csv(publication / "paired_contrasts.csv", index=False)
        self.paired_contrast_rows.to_csv(publication / "paired_contrast_rows.csv", index=False)
        self.omission_rows.to_csv(publication / "evaluation_row_omission_sensitivity.csv", index=False)
        self.nb_results.to_csv(publication / "nb_sensitivity.csv", index=False)
        if self.contrast_latex == "True" and len(self.descriptive_summary):   # string flag (rule 1.8)
            (publication / "paired_contrasts_table.tex").write_text(pc.latex_descriptive_table(self.descriptive_summary))
            (publication / "nb_sensitivity_table.tex").write_text(pc.latex_nb_table(self.nb_results, self.design["test_train_ratio"]))
        self.coverage_audit.to_csv(out / "audit" / "coverage_audit.csv", index=False)
        self.contrast_audit.to_csv(out / "audit" / "contrast_audit.csv", index=False)
        if len(self.legacy_tests):
            # the historical overlay adjusted within each drawn panel (metric x
            # condition, across cell types and pairs): reconstructed, audit only
            self.legacy_tests["wilcoxon_p_bh_panel"] = np.nan
            for _, index in self.legacy_tests.groupby(["panel", "condition"]).groups.items():
                self.legacy_tests.loc[index, "wilcoxon_p_bh_panel"] = pc.benjamini_hochberg(self.legacy_tests.loc[index, "wilcoxon_p"])
        self.legacy_tests.to_csv(out / "audit" / "legacy_tests.csv", index=False)
        write_json(out / "input_manifest.json", {"inputs": self.input_manifest, "condition_dirs": self.condition_dirs,
                                                  "design": {k: v for k, v in self.design.items()},
                                                  "sign_tolerance_abs": pc.SIGN_TOLERANCE})
        if self.design["synthetic_profile"]:
            (out / "SYNTHETIC_TEST_PROFILE_NOT_STUDY_DATA.txt").write_text(
                "Outputs of a synthetic test profile; never use for the manuscript.\n")
        write_json(out / "validation_summary.json", self.validation_summary)
        return {"publication_dir": str(publication), "gate": self.validation_summary["descriptive_release_gate"]}

    def check_against_figure_loaders(self, pc):
        """The figure classes' own loaders must yield the same per-model score
        multiset (values AND counts) as the identity-preserving rows used here."""
        from figures.research_geroengine_figures_state_accuracy import StateAccuracyFigure
        from figures.research_geroengine_figures_trajectory_alignment import TrajectoryAlignmentFigure
        from figures.research_geroengine_figures_variance import VarianceFigure
        from figures.research_geroengine_figures_lfc_variance import LFCVarianceFigure
        from figures.research_geroengine_figures_gene_gene_cor import GeneGeneCorFigure
        from figures.research_geroengine_figures_mmd import MMDFigure
        scratch = str(Path(self.config.output_dir) / "audit" / "loader_check")
        loaded = {
            "state_accuracy": StateAccuracyFigure(scratch, self.panel_paths["state_accuracy"]).df_r2,
            "trajectory_alignment": TrajectoryAlignmentFigure(scratch, self.panel_paths["trajectory_alignment"]).df_r_shift,
            "variance": VarianceFigure(scratch, self.panel_paths["variance"]).df_variance,
            "lfc_variance": LFCVarianceFigure(scratch, self.panel_paths["lfc_variance"]).df_lfc,
            "gene_gene_cor": GeneGeneCorFigure(scratch, self.estimator_list, self.panel_paths["gene_gene_cor"]).df_ggcor,
        }
        mmd = MMDFigure(scratch, self.estimator_list, self.panel_paths["mmd_observed"]).df_mmd
        loaded["mmd_observed"] = mmd[mmd["Target"] == "Noised Target"].rename(columns={"MMD_Score": "Score"})
        loaded["mmd_reconstructed"] = mmd[mmd["Target"] == "Denoised Target"].rename(columns={"MMD_Score": "Score"})
        checked = 0
        for (panel, cell, condition), rows in self.panel_rows.items():
            frame = loaded[panel]
            for model in [m for m in pc.PANELS[panel]["columns"].values() if m in rows.columns]:
                mine = rows[model].to_numpy(dtype=float)
                theirs = frame[(frame["Cell_Type"] == cell) & (frame["Experiment"] == condition) & (frame["Model"] == model)]["Score"].to_numpy(dtype=float)
                same = (len(mine) == len(theirs) and np.array_equal(np.sort(mine[np.isfinite(mine)]), np.sort(theirs[np.isfinite(theirs)]))
                        and (~np.isfinite(mine)).sum() == (~np.isfinite(theirs)).sum())
                if not same:
                    raise ValueError(f"Loader mismatch for {panel}/{cell}/{condition}/{model}: {len(mine)} rows here vs {len(theirs)} in the figure loader.")
                checked += 1
        return {"status": "MATCH", "model_series_checked": checked, "comparison": "exact values and counts"}
