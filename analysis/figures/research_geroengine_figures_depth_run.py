"""Read-only publication reporting of completed count-depth variance sensitivity.

No count thinning, model fitting, significance testing, or expression-matrix loading.
Use research_geroengine_main.py -> figures -> depth_variance. Inputs are explicit
completed run directories; no latest-run discovery or score-dependent selection.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figures.research_geroengine_figures_base import ResearchGeroengineFiguresCommand

COHORTS = {
    "microglia": ("Microglia", "microglial cell", "Brain_Myeloid"),
    "hsc": ("HSC", "hematopoietic stem cell", "Marrow"),
}
METRICS = (
    "pooled_cell_variance_ddof0", "mean_within_mouse_variance_ddof0",
    "mean_within_mouse_variance_ddof1", "between_mouse_mean_variance_ddof0",
    "balanced_mixture_variance_ddof0",
)
PRIMARY = METRICS[2]
JSON_FILES = ("run_summary.json", "run_manifest.json", "baseline_parity.json", "QC_checks.json")
CSV_FILES = (
    "donor_inventory.csv", "depth_plan.csv", "state_index.csv", "variance_by_mouse.csv",
    "variance_summary.csv", "age_contrast_summary.csv", "depth_effect_summary.csv",
    "leave_one_mouse_out.csv", "thinning_audit.csv",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message):
    require(np.allclose(actual, expected, rtol=1e-7, atol=1e-10, equal_nan=False), message)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, content):
    Path(path).write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def validate_depth_config(config):
    """Called before the router/base creates any output directory."""
    app = config.app
    keys = ast.literal_eval(app.depth_cohorts)
    require(isinstance(keys, list) and keys and len(set(keys)) == len(keys)
            and all(k in COHORTS for k in keys), "depth_cohorts must be a nonempty unique subset of ['microglia','hsc'].")
    require(config.output_dir and Path(config.output_dir).is_absolute(), "An absolute output_dir is required.")
    output = Path(config.output_dir).resolve()
    inputs = {}
    for key in keys:
        raw = getattr(app, "depth_" + key + "_dir")
        require(type(raw) is str and raw and Path(raw).is_absolute(), key + ": supply an absolute completed run directory.")
        path = Path(raw).resolve()
        require(path.is_dir(), "Missing input directory: " + str(path))
        require(path != output and path not in output.parents and output not in path.parents,
                "Input and output trees must not overlap: " + str(path))
        inputs[key] = path
    require(len(set(inputs.values())) == len(inputs), "Two cohorts cannot use the same directory.")
    require(app.estimator == "mean_in_bar", "Depth-variance reporting is defined using arithmetic means, not medians.")
    require(app.depth_make_figures in ("True", "False"), "depth_make_figures must be a string True/False.")
    require(str(app.depth_dpi).isdigit() and int(app.depth_dpi) >= 100, "depth_dpi must be an integer string >=100.")
    for field in ("font_scale", "figsize_scale"):
        require(np.isfinite(float(getattr(app, field))) and float(getattr(app, field)) > 0, field + " must be positive.")
    for name in ("figures", "tables", "source_data", "captions", "input_manifest.json", "run_summary.json"):
        require(not (output / name).exists(), "Use a new output directory; refusing to overwrite " + str(output / name))
    return inputs


def load_run(path, key):
    loaded = {}
    hashes = []
    for name in JSON_FILES + CSV_FILES:
        p = path / name
        require(p.is_file(), "Required completed-run input is missing: " + str(p))
        hashes.append({"cohort": key, "path": str(p), "sha256": file_hash(p), "bytes": p.stat().st_size})
        loaded[name] = json.loads(p.read_text()) if name.endswith(".json") else pd.read_csv(p, keep_default_na=False)
    return loaded, hashes


def validate_run(data, key):
    """Reconcile saved summaries, preserving their estimands and replicate units."""
    def check(condition, message):
        require(condition, key + ": " + message)
    def same(a, b, message):
        close(a, b, key + ": " + message)
    manifest = data["run_manifest.json"]
    conf = manifest["configuration"]
    check((conf["cell_type_name"], conf["tissue_type_name"]) == COHORTS[key][1:], "cell-type/tissue metadata mismatch.")
    check((conf["young_val"], conf["old_val"], conf["sex_info"]) == ("3m", "24m", "male"), "This report is for primary male 3m/24m cohorts.")
    check(data["run_summary.json"]["status"] == "COMPLETED_DEPTH_VARIANCE", "Incomplete/skipped run; resolve the analysis status before publication export.")
    check(not data["run_summary.json"].get("skipped_targets"), "Skipped depth targets are not accepted by this complete-run report.")
    for name in ("current_baseline_parity", "raw_integer_counts", "matched_cells_and_features", "exact_depths_and_counts_bounds", "pooled_decomposition"):
        check(data["QC_checks.json"].get(name) == "PASS", "Nonpassing recorded QC: " + name)
    check(data["baseline_parity.json"].get("current_shared_loader") == "PASS", "Baseline parity did not pass.")
    inventory, plan = data["donor_inventory.csv"], data["depth_plan.csv"]
    states, donors = data["state_index.csv"], data["variance_by_mouse.csv"]
    ages, contrasts = data["variance_summary.csv"], data["age_contrast_summary.csv"]
    effects, audit = data["depth_effect_summary.csv"], data["thinning_audit.csv"]
    omission = data["leave_one_mouse_out.csv"]
    # CSV strings used as category identifiers are never interpreted as missing.
    check(not inventory["mouse.id"].duplicated().any(), "Duplicate inventory donors.")
    check(set(inventory["age"]) == {"3m", "24m"} and set(inventory["sex"]) == {"male"}, "Unexpected age/sex metadata.")
    check((inventory.groupby("age").size() >= 2).all(), "At least two donors per group are needed for sample SD and omission checks.")
    check(not states["state_index"].duplicated().any(), "Duplicate state indices.")
    check(set(states["state"]) == {"original_full", "eligible_unthinned", "equalized"}, "Unexpected/missing state labels.")
    check(not donors.duplicated(["state_index", "mouse.id"]).any(), "Duplicate per-mouse/state rows.")
    check(not ages.duplicated(["state_index", "age"]).any(), "Duplicate age/state rows.")
    check(not contrasts.duplicated(["state_index", "metric"]).any(), "Duplicate metric/state rows.")
    check(not effects.duplicated(["target_depth", "metric"]).any(), "Duplicate depth/metric rows.")
    check(not omission.duplicated(["state", "target_depth", "omitted_mouse"]).any(), "Duplicate omission rows.")
    for table, cols in ((donors, ["variance_ddof0", "variance_ddof1"]), (ages, list(METRICS)),
                        (contrasts, ["young", "old", "old_minus_young", "old_over_young"])):
        check(np.isfinite(table[cols].to_numpy(dtype=float)).all(), "Nonfinite saved metric values.")
    check((donors[["variance_ddof0", "variance_ddof1"]] >= 0).all().all(), "Negative within-mouse variance.")
    check((donors["n_cells_mouse"] >= 2).all(), "Undefined sample variance (fewer than two cells).")
    same(donors.variance_ddof1, donors.variance_ddof0 * donors.n_cells_mouse / (donors.n_cells_mouse - 1), "ddof0/ddof1 mismatch.")
    seeds = manifest["seeds"]
    check(len(seeds) >= 2 and len(set(seeds)) == len(seeds), "Invalid repetition seeds.")
    check((plan.status == "READY").all() and not plan.target_depth.duplicated().any(), "Expected unique completed depth targets.")
    targets = sorted(plan.target_depth.astype(int).tolist())
    check(len(states) == 1 + len(targets) * (1 + len(seeds)), "Incomplete state grid.")
    check(set(donors.state_index) == set(states.state_index) == set(ages.state_index) == set(contrasts.state_index), "State-table coverage mismatch.")
    check(len(audit) == len(targets) * len(seeds), "Incomplete thinning audit.")
    check(set(audit.state_index) == set(states.loc[states.state == "equalized", "state_index"]), "Audit state mismatch.")
    check(not audit.state_index.duplicated().any(), "Duplicate audit rows.")
    check((audit.status == "PASS").all() and (audit.achieved_total_min == audit.target_depth).all()
          and (audit.achieved_total_max == audit.target_depth).all(), "Recorded exact-depth checks do not pass.")
    all_ids = set(inventory["mouse.id"])
    full = states.loc[states.state == "original_full"]
    check(len(full) == 1 and int(full.iloc[0].target_depth) == 0 and int(full.iloc[0].seed) == -1, "Invalid full baseline state.")
    check(int(full.iloc[0].n_cells) == int(inventory.n_cells.sum()), "Baseline inventory count mismatch.")
    baseline_donors = donors.loc[donors.state_index == full.iloc[0].state_index].set_index("mouse.id")
    same(baseline_donors.n_cells_mouse.sort_index(), inventory.set_index("mouse.id").n_cells.sort_index(), "Baseline per-donor inventory mismatch.")
    check(int(data["run_summary.json"]["n_states"]) == len(states), "Recorded state count mismatch.")
    check(int(data["run_summary.json"]["n_thinning_repeats"]) == len(audit), "Recorded repetition count mismatch.")
    check(int(manifest["counts_shape"][0]) == int(inventory.n_cells.sum()), "Manifest cell count mismatch.")
    for state in states.to_dict("records"):
        sid = state["state_index"]
        d = donors.loc[donors.state_index == sid]
        check(set(d["mouse.id"]) == all_ids and int(d.n_cells_mouse.sum()) == int(state["n_cells"]), "Missing donor or cell count at state " + str(sid))
        for field in ("state", "target_depth", "seed", "n_cells", "cell_ids_sha256"):
            check((d[field] == state[field]).all(), "State metadata mismatch: " + field)
        check(d.set_index("mouse.id").age.to_dict() == inventory.set_index("mouse.id").age.to_dict(), "Donor age mismatch.")
        a = ages.loc[ages.state_index == sid].set_index("age")
        check(set(a.index) == {"3m", "24m"}, "Missing age group.")
        for age in ("3m", "24m"):
            sub = d.loc[d.age == age]
            same(sub.variance_ddof1.mean(), a.loc[age, PRIMARY], "Within-mouse mean does not match saved group value.")
            same(sub.variance_ddof0.mean(), a.loc[age, METRICS[1]], "Within-mouse ddof0 mean mismatch.")
            check(int(a.loc[age, "n_mice"]) == len(sub) and int(a.loc[age, "n_cells_age"]) == int(sub.n_cells_mouse.sum()), "Group counts mismatch.")
        same(a[METRICS[4]], a[METRICS[1]] + a[METRICS[3]], "Balanced variance decomposition mismatch.")
        c = contrasts.loc[contrasts.state_index == sid].set_index("metric")
        check(set(c.index) == set(METRICS), "Missing metric at state " + str(sid))
        for metric in METRICS:
            y, o = float(a.loc["3m", metric]), float(a.loc["24m", metric])
            same(c.loc[metric, ["young", "old", "old_minus_young"]].astype(float), [y, o, o-y], "Age contrast mismatch.")
            same(float(c.loc[metric, "old_over_young"]), o/y, "Age ratio mismatch.")
    for depth in targets:
        eligible = states.loc[(states.target_depth == depth) & (states.state == "eligible_unthinned")]
        eq = states.loc[(states.target_depth == depth) & (states.state == "equalized")]
        check(len(eligible) == 1 and int(eligible.iloc[0].seed) == -1 and set(eq.seed) == set(seeds) and len(eq) == len(seeds), "Incomplete repetition grid.")
        check(eq.cell_ids_sha256.eq(eligible.iloc[0].cell_ids_sha256).all()
              and eq.n_cells.eq(eligible.iloc[0].n_cells).all(), "Thinning did not preserve the eligible cohort.")
        check(int(eligible.iloc[0].n_cells) == int(plan.set_index("target_depth").loc[depth, "n_eligible"]), "Eligibility count mismatch.")
        expected_counts = donors.loc[donors.state_index == eligible.iloc[0].state_index].set_index("mouse.id").n_cells_mouse
        for sid in eq.state_index:
            same(donors.loc[donors.state_index == sid].set_index("mouse.id").n_cells_mouse.sort_index(), expected_counts.sort_index(), "Per-donor eligibility changes across seeds.")
        aa = audit.loc[audit.target_depth == depth]
        check(set(aa.seed) == set(seeds) and aa.cell_ids_sha256.eq(eligible.iloc[0].cell_ids_sha256).all()
              and aa.n_cells.eq(eligible.iloc[0].n_cells).all(), "Audit repetition metadata mismatch.")
        for metric in METRICS:
            v = contrasts.loc[(contrasts.metric == metric) & (contrasts.target_depth == depth)]
            eqv = v.loc[v.state == "equalized", "old_minus_young"].to_numpy()
            before = float(v.loc[v.state == "eligible_unthinned", "old_minus_young"].iloc[0])
            orig = float(contrasts.loc[(contrasts.state == "original_full") & (contrasts.metric == metric), "old_minus_young"].iloc[0])
            row = effects.loc[(effects.target_depth == depth) & (effects.metric == metric)].iloc[0]
            check(int(row.n_repeats) == len(seeds), "Effect repetition count mismatch.")
            same(row[["full_contrast", "eligible_unthinned_contrast", "equalized_contrast_mean", "equalized_contrast_min", "equalized_contrast_max", "thinning_SD_ddof1", "fraction_repeats_old_gt_young", "selection_change", "mean_thinning_change_on_same_cells"]].astype(float),
                 [orig, before, eqv.mean(), eqv.min(), eqv.max(), eqv.std(ddof=1), (eqv > 0).mean(), before-orig, eqv.mean()-before], "Depth-effect summary mismatch.")
    averaged = donors.groupby(["state", "target_depth", "mouse.id", "age"], as_index=False).variance_ddof1.mean()
    check(len(omission) == (1 + 2*len(targets)) * (len(inventory)+1), "Incomplete donor-omission table.")
    for (state, depth), group in averaged.groupby(["state", "target_depth"]):
        saved = omission.loc[(omission.state == state) & (omission.target_depth == depth)].set_index("omitted_mouse")
        check(set(saved.index) == all_ids | {"NONE"}, "Omission identities mismatch.")
        for donor in saved.index:
            sub = group if donor == "NONE" else group.loc[group["mouse.id"] != donor]
            v = sub.groupby("age").variance_ddof1.mean()
            same(saved.loc[donor, ["young", "old", "old_minus_young"]].astype(float), [v["3m"], v["24m"], v["24m"]-v["3m"]], "Omission arithmetic mismatch.")
    return {"cohort": key, "status": "PASS", "n_states": len(states), "n_donor_rows": len(donors),
            "n_repeats_per_depth": len(seeds), "target_depths": targets,
            "historical_reference": data["baseline_parity.json"].get("historical_reference", "NOT_RECORDED"),
            "batch_metadata_status": manifest.get("batch_metadata_status", {}),
            "raw_counts_or_gene_moments_recomputed": "False", "effect_sign_used_as_acceptance_condition": "False"}


def prepare_tables(runs):
    """Summaries of already-calculated metrics; never expression reanalysis."""
    design, values, donor_rows, robustness = [], [], [], []
    for key, data in runs.items():
        label = COHORTS[key][0]
        raw = data["variance_by_mouse.csv"]
        c = data["age_contrast_summary.csv"]
        c = c.loc[c.metric == PRIMARY]
        totals = data["donor_inventory.csv"].groupby("age").n_cells.sum()
        original = c.loc[c.state == "original_full"].iloc[0]
        low = int(data["depth_plan.csv"].target_depth.min())
        for (state, depth), group in raw.groupby(["state", "target_depth"], sort=False):
            per_donor = group.groupby(["mouse.id", "age"], as_index=False).agg(
                variance=("variance_ddof1", "mean"), n_cells=("n_cells_mouse", "first"), repeats=("seed", "size"))
            for row in per_donor.to_dict("records"):
                donor_rows.append({"cell_type": label, "state": state, "target_depth": int(depth),
                                   "lowest_target": low, **row})
            a = per_donor.groupby("age").variance.agg(["mean", "std"])
            cc = c.loc[(c.state == state) & (c.target_depth == depth)]
            values.append({"cell_type": label, "state": state, "target_depth": int(depth),
                "young_mean": a.loc["3m", "mean"], "old_mean": a.loc["24m", "mean"],
                "young_donor_SD_ddof1": a.loc["3m", "std"], "old_donor_SD_ddof1": a.loc["24m", "std"],
                "old_minus_young": float(cc.old_minus_young.mean()),
                "old_excess_percent": 100*(a.loc["24m", "mean"]/a.loc["3m", "mean"]-1),
                "thinning_min": float(cc.old_minus_young.min()), "thinning_max": float(cc.old_minus_young.max()),
                "n_repeats": len(cc), "n_young_mice": int((per_donor.age == "3m").sum()),
                "n_old_mice": int((per_donor.age == "24m").sum())})
        for p in data["depth_plan.csv"].to_dict("records"):
            depth = int(p["target_depth"])
            g = raw.loc[(raw.state == "eligible_unthinned") & (raw.target_depth == depth)]
            counts = g.groupby("age").n_cells_mouse.sum()
            design.append({"cell_type": label, "quantile": p["quantile"], "target_depth": depth,
                "young_retained": int(counts["3m"]), "old_retained": int(counts["24m"]),
                "total_retained": int(counts.sum()), "young_retained_percent": 100*counts["3m"]/totals["3m"],
                "old_retained_percent": 100*counts["24m"]/totals["24m"],
                "total_retained_percent": 100*counts.sum()/totals.sum(),
                "n_genes": data["run_manifest.json"]["counts_shape"][1],
                "n_young_mice": int((g.age == "3m").sum()), "n_old_mice": int((g.age == "24m").sum()),
                "n_repeats": len(data["run_manifest.json"]["seeds"])})
            e = data["depth_effect_summary.csv"]
            e = e.loc[(e.metric == PRIMARY) & (e.target_depth == depth)].iloc[0]
            lo = data["leave_one_mouse_out.csv"]
            lo = lo.loc[(lo.state == "equalized") & (lo.target_depth == depth) & (lo.omitted_mouse != "NONE")]
            robustness.append({"cell_type": label, "target_depth": depth,
                "eligible_contrast": e.eligible_unthinned_contrast, "equalized_contrast": e.equalized_contrast_mean,
                "thinning_change": e.mean_thinning_change_on_same_cells,
                "thinning_change_min": e.equalized_contrast_min-e.eligible_unthinned_contrast,
                "thinning_change_max": e.equalized_contrast_max-e.eligible_unthinned_contrast,
                "selection_change": e.selection_change, "full_contrast": float(original.old_minus_young),
                "omission_min": float(lo.old_minus_young.min()), "omission_max": float(lo.old_minus_young.max()),
                "n_omissions": len(lo)})
    return {"depth_design": pd.DataFrame(design), "variance_summary": pd.DataFrame(values),
            "donor_values": pd.DataFrame(donor_rows), "robustness": pd.DataFrame(robustness)}


def tex_escape(value):
    text = str(value)
    return "".join({"_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$"}.get(c, c) for c in text)


def latex_table(path, caption, columns, rows, note):
    body = [r"\begin{table}[p]", r"\centering\small", r"\caption{" + caption + "}",
            r"\label{tab:depth_" + Path(path).stem + "}", r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{" + "l" * len(columns) + "}", r"\toprule",
            " & ".join(columns) + r" \\", r"\midrule"]
    body += [" & ".join(map(tex_escape, row)) + r" \\" for row in rows]
    body += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip", r"\begin{minipage}{0.98\linewidth}\footnotesize " + note + r"\end{minipage}", r"\end{table}", ""]
    Path(path).write_text("\n".join(body))


def export_tables(output, tables, runs):
    directory = output / "tables"
    directory.mkdir()
    for name, table in tables.items():
        table.to_csv(directory / (name + ".csv"), index=False, float_format="%.17g")
    design = tables["depth_design"]
    latex_table(directory/"depth_design.tex", "Count-depth targets and retained cells.",
        ["Cell type", "$q$", "Counts/cell", "Young cells", "Older cells", "Retained (\\%)", "Repeats"],
        [[r.cell_type, f"{r.quantile:.2f}", f"{r.target_depth:,}", f"{r.young_retained:,}", f"{r.old_retained:,}", f"{r.total_retained_percent:.1f}", r.n_repeats] for r in design.itertuples()],
        r"Targets are the minimum donor-specific count quantiles, rounded down. Each target defines its own eligible subset; the same eligible cells are used before and after thinning. All donors are retained. Repeats are count-sampling realizations, not biological replicates.")
    names = {"original_full": "Full cohort", "eligible_unthinned": "Eligible", "equalized": "Equalized"}
    latex_table(directory/"variance_summary.tex", "Donor-balanced mean within-mouse gene variance.",
        ["Cell type", "Counts/cell", "State", "Young", "Older", "Older--young", "Excess (\\%)"],
        [[r.cell_type, "--" if r.target_depth == 0 else f"{r.target_depth:,}", names[r.state], f"{r.young_mean:.6f}", f"{r.old_mean:.6f}", f"{r.old_minus_young:+.6f}", f"{r.old_excess_percent:.2f}"] for r in tables["variance_summary"].itertuples()],
        r"Within each mouse, sample gene variance (divisor $n_{cells}-1$) is averaged over the fixed gene panel. Mouse values are averaged equally within each age group. Equalized values first average the thinning repeats within each mouse. Excess is $100(V_{old}/V_{young}-1)$, not the fraction of genes with increased variance. No significance test is implied.")
    rows = []
    for key in runs:
        label = COHORTS[key][0]
        donor = tables["donor_values"].loc[tables["donor_values"].cell_type == label]
        full = donor.loc[donor.state == "original_full"].sort_values(["age", "mouse.id"], key=lambda s: s.map({"3m":0,"24m":1}) if s.name == "age" else s)
        eq = donor.loc[(donor.state == "equalized") & (donor.target_depth == donor.lowest_target)].set_index("mouse.id")
        for r in full.to_dict("records"):
            v = eq.loc[r["mouse.id"]]
            rows.append([label, r["mouse.id"], r["age"], f"{r['n_cells']:,}", f"{int(v.n_cells):,}", f"{r['variance']:.6f}", f"{v.variance:.6f}"])
    latex_table(directory/"donor_values.tex", "Individual donors before and after equalization at the lowest tested depth.",
        ["Cell type", "Mouse ID", "Age", "Full cells", "Eligible cells", "Full variance", "Equalized variance"], rows,
        r"Equalized donor values are means across thinning repeats. Different cell types use their own lowest target; see the target table. Repeated use of the same mouse across cell types does not create an additional animal.")
    latex_table(directory/"robustness.tex", "Same-cell thinning effects and single-mouse omission sensitivity.",
        ["Cell type", "Counts/cell", "Thinning change", "Min--max across repeats", "Min--max across omissions"],
        [[r.cell_type, f"{r.target_depth:,}", f"{r.thinning_change:+.7f}", f"{r.thinning_change_min:+.7f} to {r.thinning_change_max:+.7f}", f"{r.omission_min:+.6f} to {r.omission_max:+.6f}"] for r in tables["robustness"].itertuples()],
        r"Thinning change is the equalized minus eligible-unthinned older--young variance contrast on the same cells. Omission ranges describe the equalized older--young contrast after removing each single mouse, with repeats averaged before the omission comparison. Neither range is a biological confidence interval.")
    book = r"""\documentclass[12pt]{article}
\usepackage[a4paper,landscape,margin=18mm]{geometry}
\usepackage{booktabs,helvet}
\renewcommand{\familydefault}{\sfdefault}
\renewcommand{\arraystretch}{1.12}
\pagestyle{empty}
\makeatletter\setlength{\@fptop}{0pt}\makeatother
\begin{document}
"""
    for name in tables:
        book += "\\input{" + name + "}\n\\clearpage\n"
    book += "\\end{document}\n"
    (directory/"Depth_variance_tables.tex").write_text(book)


class DepthVarianceCommand(ResearchGeroengineFiguresCommand):
    def __init__(self, config):
        self.input_dirs = validate_depth_config(config)
        super().__init__(config)

    def execute(self):
        # 1. Read fixed completed runs, retaining the source tables in memory.
        self.runs, self.input_hashes = {}, []
        for key, path in self.input_dirs.items():
            self.runs[key], records = load_run(path, key)
            self.input_hashes.extend(records)
        # 2. Reconcile per-mouse, age, thinning, and omission summaries.
        self.validation = [validate_run(data, key) for key, data in self.runs.items()]
        # 3. Prepare auditable plotting/table values; no expression recomputation.
        self.tables = prepare_tables(self.runs)
        # 4. Export full-precision tables, LaTeX, and original plotted-source rows.
        self.output = Path(self.config.output_dir)
        export_tables(self.output, self.tables, self.runs)
        self.export_source_data()
        # 5. Use the existing publication base and variance colors to draw panels.
        self.figure = None
        if self.config.app.depth_make_figures == "True":
            from figures.research_geroengine_figures_depth import DepthVarianceFigure
            self.figure = DepthVarianceFigure(self.output/"figures", self.tables, self.runs, self.config.app.depth_dpi)
            self.figure.draw_all()
        # 6. Export captions, provenance, and a completion marker only on success.
        self.export_captions()
        for record in self.input_hashes:
            require(file_hash(record["path"]) == record["sha256"], "An input changed during reporting: " + record["path"])
        write_json(self.output/"input_manifest.json", {"inputs": self.input_hashes, "validation": self.validation,
            "source_code_sha256": {p.name: file_hash(p) for p in [Path(__file__), Path(__file__).with_name("research_geroengine_figures_depth.py"), Path(__file__).with_name("research_geroengine_figures_lib_base.py"), Path(__file__).with_name("research_geroengine_figures_variance.py")]},
            "configuration": vars(self.config.app), "time_label": self.config.time_label,
            "operation": "Read-only reporting of saved variance results; no new biological analysis."})
        outputs = [str(p.relative_to(self.output)) for p in sorted(self.output.rglob("*")) if p.is_file()]
        result = {"status": "COMPLETED_DEPTH_VARIANCE_FIGURES", "output_dir": str(self.output),
                  "cohorts": list(self.runs), "n_figure_panels": len(self.figure.panels) if self.figure is not None else 0,
                  "tables": list(self.tables), "files": outputs}
        write_json(self.output/"run_summary.json", result)
        return result

    def export_source_data(self):
        for key, data in self.runs.items():
            d = self.output/"source_data"/key
            d.mkdir(parents=True)
            # Keep all five metric families even though plots emphasize within-mouse variance.
            for name in CSV_FILES:
                data[name].to_csv(d/name, index=False, float_format="%.17g")
            for name in JSON_FILES:
                write_json(d/name, data[name])

    def export_captions(self):
        from figures.research_geroengine_figures_depth import make_captions
        directory = self.output/"captions"
        directory.mkdir()
        captions = make_captions(self.tables, self.runs)
        (directory/"FIGURE_CAPTIONS.md").write_text(captions)
        note = ("# Reading these panels\n\n"
                "Use panels 01-04 as the compact supplementary figure; panels 05-07 provide optional detail. "
                "All are separate editable SVG/vector-PDF panels. PNGs use the configured DPI.\n\n"
                "Donor bars/points describe mice; donor error bars are sample SD across mice. Equalized donor points average count-thinning repeats first. "
                "Depth/thinning ranges are minima and maxima across sampling repeats, NOT biological confidence intervals. "
                "Omission points are dependent sensitivity estimates, not additional animals. No p-values or stars are generated.\n\n"
                "The full-cohort horizontal reference uses all cells; eligibility differs by depth. "
                "Compare eligible and equalized at the SAME target to isolate the thinning effect. "
                "All source metrics are retained in source_data, including pooled and between-mouse statistics.\n\n"
                "Input QC and baseline-parity results are recorded diagnostics. This reporting run does not re-open raw expression or prove absence of batch effects. "
                "No manuscript is modified. LaTeX tables can be included with booktabs; the standalone tablebook can be compiled separately.\n")
        (self.output/"README.md").write_text(note)
