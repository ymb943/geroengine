from __future__ import annotations

# ================================================================================
# research_geroengine_figures_paired_contrasts.py
# Dependence-aware summaries of the model contrasts drawn in Figs. 2-5
# (VAE vs PCA, VAE vs ALS; observed young vs observed older variance).
#
# Why: the 12 LOYOPO partitions re-use the same seven primary mice (3 young x
# 4 older; each fit trains on five and evaluates on two), so the 12 paired
# score differences of one metric are NOT independent replicates. BH-FDR
# only adjusts for multiplicity between tests; it cannot repair a p-value
# whose rows are dependent. This module therefore provides, per panel:
#   1. descriptive paired differences (what the figures show, in numbers),
#   2. evaluation-row omission by donor, WITHOUT refitting,
#   3. the Nadeau-Bengio overlap-adjusted paired t-test as an explicitly
#      approximate sensitivity diagnostic (primary forward / reverse only,
#      one prespecified report-wide family), and
#   4. the historical paired Wilcoxon + panel-local BH values in an
#      audit-only table (never beside the publication numbers).
# OOD (18-month male) and cross-sex rows re-evaluate a fixed external target
# set with every fitted partition and its held-out source; no inferential
# model is prespecified for them, so they receive descriptive summaries only.
#
# Pairing: every metric CSV row is ONE evaluation computed in one loop
# iteration of the inference app, with all models as columns of that row.
# Model scores are therefore paired within the row (never by sorting or by a
# fold counter); the identity columns are kept and verified before use.
# No metric is recomputed.

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from figures.research_geroengine_figures_labels import CONDITIONS, METRIC_TITLES

MODEL_PAIRS = [("VAE", "PCA"), ("VAE", "ALS")]
BASELINE_PAIR = ("Real young", "Real old ref.")      # donor-group contrast: descriptive only
SIGN_TOLERANCE = 1e-12                                # absolute, score units

# Metric panels exactly as the figure loaders melt them (upper-cased columns).
PANELS = {
    "state_accuracy": {"file_key": "r_square", "columns": {"R2_VAE": "VAE", "R2_PCA": "PCA", "R2_LS": "ALS"},
                       "pairs": MODEL_PAIRS, "reference": "observed target",
                       "direction_note": "higher = stronger mean-expression association"},
    "trajectory_alignment": {"file_key": "r_square",
                             "columns": {"R_SHIFT_VAE": "VAE", "R_SHIFT_PCA": "PCA", "R_SHIFT_LS": "ALS"},
                             "pairs": MODEL_PAIRS, "reference": "observed target",
                             "direction_note": "higher = higher shift correlation"},
    "variance": {"file_key": "variance",
                 "columns": {"MEAN_OF_YOUNG_REAL_GENE_VARIANCES": "Real young",
                             "MEAN_OF_OLD_REAL_GENE_VARIANCES": "Real old ref.",
                             "MEAN_OF_18M_REAL_GENE_VARIANCES": "Real old ref.",
                             "MEAN_OF_OLD_PRED_GENE_VARIANCES_VAE": "VAE", "MEAN_OF_18M_PRED_GENE_VARIANCES_VAE": "VAE",
                             "MEAN_OF_YOUNG_PRED_GENE_VARIANCES_VAE": "VAE",
                             "MEAN_OF_OLD_PRED_GENE_VARIANCES_PCA": "PCA", "MEAN_OF_18M_PRED_GENE_VARIANCES_PCA": "PCA",
                             "MEAN_OF_YOUNG_PRED_GENE_VARIANCES_PCA": "PCA",
                             "MEAN_OF_OLD_PRED_GENE_VARIANCES_LS": "ALS", "MEAN_OF_18M_PRED_GENE_VARIANCES_LS": "ALS",
                             "MEAN_OF_YOUNG_PRED_GENE_VARIANCES_LS": "ALS"},
                 "pairs": MODEL_PAIRS + [BASELINE_PAIR], "reference": "prediction only",
                 "direction_note": "positive = higher variance (no intrinsic better direction)"},
    "lfc_variance": {"file_key": "variance",
                     "columns": {"MEAN_OF_GENE_SHIFT_VARIANCES_VAE": "VAE", "MEAN_OF_GENE_SHIFT_VARIANCES_PCA": "PCA",
                                 "MEAN_OF_GENE_SHIFT_VARIANCES_LS": "ALS"},
                     "pairs": MODEL_PAIRS, "reference": "prediction only",
                     "direction_note": "positive = higher shift variance (no intrinsic better direction)"},
    "gene_gene_cor": {"file_key": "gene_gene_cor",
                      "columns": {"GG_COR_VAE": "VAE", "GG_COR_PCA": "PCA", "GG_COR_ALS": "ALS"},
                      "pairs": MODEL_PAIRS, "reference": "observed target",
                      "direction_note": "higher = higher co-expression correlation"},
    "mmd_observed": {"file_key": "mmd",
                     "columns": {"MMD_VAE_VS_NOISED": "VAE", "MMD_PCA_VS_NOISED": "PCA", "MMD_LS_VS_NOISED": "ALS"},
                     "pairs": MODEL_PAIRS, "reference": "observed target",
                     "direction_note": "lower = lower squared MMD to the observed target"},
    "mmd_reconstructed": {"file_key": "mmd",
                          "columns": {"MMD_VAE_VS_DENOISED": "VAE", "MMD_PCA_VS_DENOISED": "PCA",
                                      "MMD_LS_VS_DENOISED": "ALS"},
                          "pairs": MODEL_PAIRS, "reference": "VAE-reconstructed target",
                          "direction_note": "lower = lower squared MMD to the VAE-reconstructed target"},
}
PANEL_ORDER = list(PANELS)

PANEL_DISPLAY = {"mmd_observed": METRIC_TITLES["mmd"] + " (observed target)",
                 "mmd_reconstructed": METRIC_TITLES["mmd"] + " (VAE-reconstructed target)"}

# Row-identity columns written by the inference app (upper-cased) and their roles.
SCENARIOS = {
    "Main (24m)": {"id": "primary_forward", "source": "TEST_YOUNG", "target": "TEST_OLD",
                   "young": "TEST_YOUNG", "older": "TEST_OLD", "nb_eligible": True},
    "Main (3m)": {"id": "primary_reverse", "source": "SOURCE_OLD", "target": "TARGET_YOUNG",
                  "young": "TARGET_YOUNG", "older": "SOURCE_OLD", "nb_eligible": True},
    "OOD Male (18m)": {"id": "ood_male", "source": "TEST_YOUNG", "target": "TEST_OLD_18M",
                       "partition": ("TEST_OLD_24M", "TEST_YOUNG"), "nb_eligible": False,
                       "reason": "fixed external target donors re-evaluated by every fitted partition"},
    "Cross-Sex Female (18m)": {"id": "ood_female", "source": "INPUT_YOUNG_FEMALE", "target": "TARGET_OLD_FEMALE",
                               "partition": ("MALE_MODEL_FOLD",), "nb_eligible": False,
                               "reason": "fixed external target donors re-evaluated by every fitted partition"},
}
IDENTITY_COLUMNS = ("FOLD", "TEST_YOUNG", "TEST_OLD", "SOURCE_OLD", "TARGET_YOUNG", "TEST_OLD_24M",
                    "TEST_OLD_18M", "MALE_MODEL_FOLD", "INPUT_YOUNG_FEMALE", "TARGET_OLD_FEMALE")
PRIMARY_GRID = {"young": 3, "older": 4}
NB_CONDITIONS_DEFAULT = ("Main (24m)", "Main (3m)")


# --------------------------------------------------------------------------------
# Design registry: a small JSON sidecar (--figures__contrast_design_sidecar)
# that states the facts the metric CSVs do not carry. Nothing in it is
# invented by the code; absent facts leave NB ineligible, never "assumed".
DESIGN_REQUIRED_KEYS = ("analysis_contract", "cell_types", "primary_young_ids", "primary_older_ids",
                        "n_test_donors", "n_train_donors", "seed", "clamp", "gene_panel",
                        "training_complement", "reference_policy", "author_review")

# Fixed analysis contract of this release. A sidecar naming it must repeat
# exactly these values (no silent re-parameterization); a SYNTHETIC_TEST
# profile keeps the same shape but may use toy gene-panel markers.
CONTRACTS = {
    "primary_report_v1": {
        "cell_types": ["Microglia", "HSC"], "n_test_donors": 2, "n_train_donors": 5,
        "primary_young_ids": ["3_8_M", "3_9_M", "3_10_M"],
        "primary_older_ids": ["24_58_M", "24_59_M", "24_60_M", "24_61_M"],
        "seed": "42", "clamp": "True",
        "gene_panel_n_genes": {"microglia": 3182, "hsc": 2908},      # the fixed primary HVG panels
    },
}
SYNTHETIC_PROFILE_SUFFIX = "_SYNTHETIC_TEST_PROFILE"
PLACEHOLDER_MARKERS = ("VERIFY", "REPLACE", "TODO", "TBD")


def _placeholders(value, trail=""):
    """Paths of unresolved placeholder / empty strings inside a nested dict."""
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            found += _placeholders(v, f"{trail}.{k}" if trail else str(k))
    elif isinstance(value, (list, tuple)):
        for n, v in enumerate(value):
            found += _placeholders(v, f"{trail}[{n}]")
    elif isinstance(value, str):
        if value.strip() == "" or any(m in value.upper() for m in PLACEHOLDER_MARKERS):
            found.append(trail)
    return found


def check_gene_panel(entry, label, contract_n=None):
    """Gene-panel file: exists, 'gene_names' column, unique ids, expected count.
    Returns a record with sha256 and n_genes. Ordering against the trained
    checkpoints is NOT checked here (declared under author_review)."""
    spec = entry if isinstance(entry, dict) else {"path": entry}
    path = Path(str(spec.get("path", "")))
    if not path.is_file():
        raise ValueError(f"design sidecar gene_panel.{label}: file not found: {path}")
    frame = pd.read_csv(path, keep_default_na=True)
    if "gene_names" not in frame.columns:
        raise ValueError(f"design sidecar gene_panel.{label}: column 'gene_names' absent in {path}")
    raw = frame["gene_names"]
    if raw.isna().any():
        raise ValueError(f"design sidecar gene_panel.{label}: {int(raw.isna().sum())} missing gene id(s) in {path}")
    genes = raw.astype(str)
    if genes.duplicated().any() or (genes.str.strip() == "").any() \
            or genes.str.strip().str.lower().isin(["nan", "none", "null"]).any():
        raise ValueError(f"design sidecar gene_panel.{label}: duplicated, blank or null-like gene ids in {path}")
    expected = spec.get("expected_n_genes")
    if expected is not None and int(expected) != len(genes):
        raise ValueError(f"design sidecar gene_panel.{label}: {len(genes)} genes in {path}, declared {expected}")
    if contract_n is not None and int(contract_n) != len(genes):
        raise ValueError(f"design sidecar gene_panel.{label}: {len(genes)} genes in {path}, the analysis contract fixes {contract_n}")
    return {"path": str(path), "sha256": sha256_file(path), "n_genes": int(len(genes)),
            "first_gene": str(genes.iloc[0]), "last_gene": str(genes.iloc[-1])}


def load_design(path):
    """Validated design sidecar -> dict with derived test/train ratio and the
    software-checked / author-declared evidence split."""
    import json
    design = json.loads(Path(path).read_text())
    missing = [k for k in DESIGN_REQUIRED_KEYS if k not in design]
    if missing:
        raise ValueError(f"design sidecar {path} lacks keys {missing}")
    contract = str(design["analysis_contract"])
    synthetic = contract.endswith(SYNTHETIC_PROFILE_SUFFIX)
    base_contract = contract[:-len(SYNTHETIC_PROFILE_SUFFIX)] if synthetic else contract
    if base_contract not in CONTRACTS:
        raise ValueError(f"design sidecar: unknown analysis_contract {contract!r}; known: {sorted(CONTRACTS)}")
    fixed = CONTRACTS[base_contract]
    review = design["author_review"]
    if not isinstance(review, dict) or str(review.get("status", "")).lower() != "reviewed":
        raise ValueError("design sidecar: author_review.status must be 'reviewed' (the declared training membership, "
                         "seed, clamp and gene-panel ordering are author-declared facts, not software checks).")
    for key in ("by", "date", "checked"):
        if not str(review.get(key, "")).strip():
            raise ValueError(f"design sidecar: author_review.{key} must be filled (who reviewed, when, what was checked).")
    unresolved = _placeholders({k: v for k, v in design.items() if k not in ("note",)})
    if unresolved:
        raise ValueError(f"design sidecar: unresolved placeholder/empty fields {unresolved}")
    young, older = [str(v) for v in design["primary_young_ids"]], [str(v) for v in design["primary_older_ids"]]
    cells = [str(c) for c in design["cell_types"]]
    n_test, n_train = int(design["n_test_donors"]), int(design["n_train_donors"])
    conflicts = []
    if sorted(cells) != sorted(fixed["cell_types"]): conflicts.append(f"cell_types {cells} != {fixed['cell_types']}")
    if (n_test, n_train) != (fixed["n_test_donors"], fixed["n_train_donors"]):
        conflicts.append(f"n_test/n_train {n_test}/{n_train} != {fixed['n_test_donors']}/{fixed['n_train_donors']}")
    if sorted(young) != sorted(fixed["primary_young_ids"]) or sorted(older) != sorted(fixed["primary_older_ids"]):
        conflicts.append("primary donor universe differs from the contract")
    if str(design["seed"]) != fixed["seed"]: conflicts.append(f"seed {design['seed']!r} != {fixed['seed']!r}")
    if str(design["clamp"]) != fixed["clamp"]: conflicts.append(f"clamp {design['clamp']!r} != {fixed['clamp']!r}")
    if conflicts:
        raise ValueError(f"design sidecar conflicts with analysis contract {base_contract}: " + "; ".join(conflicts))
    gene_panel = design["gene_panel"]
    checked = {}
    if synthetic and isinstance(gene_panel, str):
        checked = {"synthetic_marker": gene_panel}
    else:
        if not isinstance(gene_panel, dict) or set(gene_panel) != {"microglia", "hsc"}:
            raise ValueError("design sidecar: gene_panel must map 'microglia' and 'hsc' to the ordered gene_names.csv files")
        for label, entry in gene_panel.items():
            checked[label] = check_gene_panel(entry, label, fixed.get("gene_panel_n_genes", {}).get(label))
    design = dict(design)
    design.update({"primary_young_ids": young, "primary_older_ids": older, "cell_types": cells,
                   "test_train_ratio": n_test / n_train, "sha256": sha256_file(path), "path": str(path),
                   "synthetic_profile": synthetic, "base_contract": base_contract,
                   "verification": {
                       "checked_by_software": ["sidecar keys and placeholders", "contract values (cells, 2/5 donors, donor universe, seed, clamp)",
                                               "gene-panel files: existence, gene_names column, unique ids, declared count, sha256"] + ([] if synthetic else []),
                       "declared_by_author": ["training complement of every partition", "clamp used in the saved runs",
                                              "seed of the saved runs", "gene-panel ordering vs. checkpoints", "reference policy"],
                       "author_review": review},
                   "gene_panel_checked": checked})
    return design


def validate_identities(rows, condition, design):
    """Identity audit of one (panel, cell, condition) table against the
    scenario schema and the declared design. Returns (status, detail);
    status 'ok' or 'complete_grid' (primary) means the table may be used."""
    spec = SCENARIOS.get(condition)
    if spec is None:
        return "unknown_condition", condition
    required = [spec["source"], spec["target"]] + list(spec.get("partition", ()))
    absent = [c for c in required if c not in rows.columns]
    if absent:
        return "missing_identity_columns", "absent: " + ", ".join(absent)
    foreign = [c for c in IDENTITY_COLUMNS if c in rows.columns and c not in required and c != "FOLD"]
    if foreign:
        return "conflicting_identity_columns", "unexpected for this scenario: " + ", ".join(foreign)
    for c in required:
        values = rows[c]
        if values.isna().any() or (values.astype(str).str.strip() == "").any() \
                or values.astype(str).str.lower().isin(["nan", "none", "null"]).any():
            return "missing_donor_identity", f"null/blank id in {c}"
    if spec["nb_eligible"]:
        young, older = rows[spec["young"]].astype(str), rows[spec["older"]].astype(str)
        undeclared_y = sorted(set(young) - set(design["primary_young_ids"]))
        undeclared_o = sorted(set(older) - set(design["primary_older_ids"]))
        if undeclared_y or undeclared_o:
            return "undeclared_donor", f"young {undeclared_y} older {undeclared_o} not in the design registry"
        if set(young) & set(older):
            return "donor_in_both_roles", ", ".join(sorted(set(young) & set(older)))
        pairs = pd.DataFrame({"y": young, "o": older})
        if pairs.duplicated().any():
            return "repeated_donor_pair", "a held-out pair occurs more than once"
        expected = PRIMARY_GRID["young"] * PRIMARY_GRID["older"]
        if young.nunique() != PRIMARY_GRID["young"] or older.nunique() != PRIMARY_GRID["older"] or len(rows) != expected:
            return "incomplete_pair_grid", f"{young.nunique()} young x {older.nunique()} older, {len(rows)} rows (expected {expected})"
        return "complete_grid", f"{young.nunique()} young x {older.nunique()} older donors, {len(rows)} partitions"
    key = required
    if rows[key].astype(str).duplicated().any():
        return "repeated_evaluation_identity", "source/target/checkpoint combination repeated"
    return "ok", f"{len(rows)} evaluation rows; {spec['reason']}"


def pair_status(rows, a, b):
    """Finite-pair audit for one contrast: ('complete' | 'missing_model_column'
    | 'nonfinite_pair', detail, n_nonfinite)."""
    absent = [m for m in (a, b) if m not in rows.columns]
    if absent:
        return "missing_model_column", "absent: " + ", ".join(absent), len(rows)
    sa, sb = rows[a].to_numpy(dtype=float), rows[b].to_numpy(dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        d = sa - sb
    bad = ~(np.isfinite(sa) & np.isfinite(sb) & np.isfinite(d))
    if bad.any():
        return "nonfinite_pair", f"{int(bad.sum())} row(s) with a non-finite score or difference (source rows " \
               + ", ".join(str(r) for r in rows.loc[bad, "source_row"].tolist()[:6]) + ")", int(bad.sum())
    return "complete", f"{len(rows)} finite pairs", 0


def panel_display(panel):
    if panel in PANEL_DISPLAY:
        return PANEL_DISPLAY[panel]
    return METRIC_TITLES[panel]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_panel_rows(path, panel):
    """One row per evaluation with the model columns renamed to display names
    and the identity columns kept (original header names recorded)."""
    df = pd.read_csv(path)
    original_columns = list(df.columns)
    df.columns = df.columns.str.upper()
    columns = {c: m for c, m in PANELS[panel]["columns"].items() if c in df.columns}
    if not columns:
        return None, original_columns
    if len(set(columns.values())) != len(columns):
        raise ValueError(f"{path}: two columns map to one model for panel {panel}: {columns}")
    identity = [c for c in IDENTITY_COLUMNS if c in df.columns]
    out = df[identity].copy()
    out.insert(0, "source_row", np.arange(len(df)))
    malformed = {}
    for c, m in columns.items():
        parsed = pd.to_numeric(df[c], errors="coerce")
        bad = parsed.isna() & df[c].notna() & ~df[c].astype(str).str.strip().str.lower().isin(["", "nan", "inf", "-inf"])
        if bad.any():
            malformed[c] = df.loc[bad, c].astype(str).tolist()[:5]
        out[m] = parsed
    out.attrs["malformed_numeric"] = malformed
    return out, original_columns


def benjamini_hochberg(pvalues):
    """BH-adjusted p-values over the finite entries (NaN kept as NaN)."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full(p.shape, np.nan)
    mask = np.isfinite(p)
    if mask.sum() == 0:
        return adjusted
    values = p[mask]
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[np.flatnonzero(mask)[order]] = np.minimum(ranked, 1.0)
    return adjusted


def wilcoxon_p(a, b):
    """Two-sided paired Wilcoxon signed-rank p, as the historical overlay computed it."""
    try:
        return float(stats.wilcoxon(a, b).pvalue)
    except ValueError:
        return np.nan


def nadeau_bengio(diff, test_train_ratio):
    """Corrected resampled paired t-test (Nadeau & Bengio 2003):
    t = mean(d) / sqrt((1/K + n_test/n_train) * s_d^2), s_d^2 with ddof=1,
    df = K - 1, two-sided p = 2 * P(T_df >= |t|). Returns a dict; a degenerate
    paired variance gives status 'degenerate_pair_variance' with null t / p."""
    d = np.asarray(diff, dtype=float)
    k = len(d)
    if k < 2 or not np.isfinite(d).all():
        return {"status": "nonfinite_or_too_few_pairs", "k": k, "t": np.nan, "p": np.nan,
                "variance_multiplier": np.nan, "df": np.nan}
    var = float(np.var(d, ddof=1))
    multiplier = 1.0 / k + float(test_train_ratio)
    if var <= SIGN_TOLERANCE ** 2:
        return {"status": "degenerate_pair_variance", "k": k, "t": np.nan, "p": np.nan,
                "variance_multiplier": multiplier, "df": k - 1}
    t = float(d.mean() / np.sqrt(multiplier * var))
    p = float(2.0 * stats.t.sf(abs(t), df=k - 1))
    return {"status": "computed", "k": k, "t": t, "p": p, "variance_multiplier": multiplier, "df": k - 1}


def sign_category(value):
    if not np.isfinite(value):
        return "undefined"
    if abs(value) <= SIGN_TOLERANCE:
        return "zero_within_tolerance"
    return "positive" if value > 0 else "negative"


def describe_pair(rows, a, b):
    """Descriptive summary of score(a) - score(b) over the rows where both are finite."""
    pair = rows.loc[rows[[a, b]].notna().all(axis=1)].copy()
    pair["difference"] = pair[a] - pair[b]
    d = pair["difference"].to_numpy(dtype=float)
    n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else np.nan
    return {
        "n_pairs": n, "n_missing_pairs": int(len(rows) - n),
        "mean_a": float(pair[a].mean()) if n else np.nan, "sd_a": float(pair[a].std(ddof=1)) if n > 1 else np.nan,
        "mean_b": float(pair[b].mean()) if n else np.nan, "sd_b": float(pair[b].std(ddof=1)) if n > 1 else np.nan,
        "mean_diff": float(d.mean()) if n else np.nan, "sd_diff": sd,
        "median_diff": float(np.median(d)) if n else np.nan,
        "q1_diff": float(np.quantile(d, 0.25)) if n else np.nan, "q3_diff": float(np.quantile(d, 0.75)) if n else np.nan,
        "min_diff": float(d.min()) if n else np.nan, "max_diff": float(d.max()) if n else np.nan,
        "n_positive": int((d > SIGN_TOLERANCE).sum()), "n_negative": int((d < -SIGN_TOLERANCE).sum()),
        "n_tied": int((np.abs(d) <= SIGN_TOLERANCE).sum()),
        "standardized_partition_difference": float(d.mean() / sd) if n > 1 and sd > 0 else np.nan,
    }, pair


def evaluation_row_omission(pair, young_column, older_column):
    """Omit every evaluation row involving one donor in turn and recompute the
    mean paired difference on the retained rows. Rows only: the omitted donor
    still contributed to the training of the retained partitions."""
    baseline = float(pair["difference"].mean())
    baseline_sign = sign_category(baseline)
    records = []
    for role, column in (("young", young_column), ("older", older_column)):
        for donor in sorted(pair[column].astype(str).unique()):
            keep = pair[column].astype(str) != donor
            retained = pair.loc[keep, "difference"]
            if len(retained) == 0:
                mean_without, relation = np.nan, "not_estimable"
            else:
                mean_without = float(retained.mean())
                if baseline_sign == "zero_within_tolerance":
                    relation = "undefined_baseline_sign"
                else:
                    relation = "unchanged" if sign_category(mean_without) == baseline_sign else "changed"
            records.append({"omitted_donor": donor, "donor_role": role,
                            "rows_removed": int((~keep).sum()), "rows_retained": int(keep.sum()),
                            "baseline_mean_diff": baseline, "mean_diff_without_donor": mean_without,
                            "absolute_change": float(abs(mean_without - baseline)) if np.isfinite(mean_without) else np.nan,
                            "sign_relation_to_baseline": relation, "refit_performed": "False"})
    return records


def nb_family(cells, pairs=MODEL_PAIRS, conditions=NB_CONDITIONS_DEFAULT, panels=PANEL_ORDER):
    """The prespecified report-wide family of NB diagnostics (fixed order):
    conditions x cell types x metric/reference panels x model pairs."""
    slots = []
    for condition in conditions:
        for cell in cells:
            for panel in panels:
                for a, b in pairs:
                    slots.append({"condition": condition, "cell_type": cell, "panel": panel, "model_a": a, "model_b": b})
    return slots


METRIC_SHORT = {"state_accuracy": "$R^2$", "trajectory_alignment": "$R_{shift}$", "variance": "$\\overline{\\hat{\\sigma}}^2$",
                "lfc_variance": "$\\overline{\\hat{\\sigma}}^2_{shift}$", "gene_gene_cor": "$R_{ggc}$",
                "mmd_observed": "MMD$^2$ (obs.)", "mmd_reconstructed": "MMD$^2$ (recon.)"}
METRIC_LEGEND = (r"$R^2$, mean-expression association; $R_{shift}$, transcriptomic-shift correlation; "
                 r"$\overline{\hat{\sigma}}^2$, predicted expression variance; $\overline{\hat{\sigma}}^2_{shift}$, "
                 r"simulated shift variance; $R_{ggc}$, gene--gene co-expression concordance; MMD$^2$ (obs.) and "
                 r"MMD$^2$ (recon.), squared MMD against the observed and the VAE-reconstructed target.")


def _tblr(colspec, header, body_rows, caption, label, font=r"\scriptsize"):
    """Page-breaking table in the manuscript's own tabularray convention
    (longtblr inside a font group, width = \\linewidth, X column absorbs the
    slack): it neither overflows the text width nor the page height."""
    lines = [r"\begingroup" + font,
             r"\begin{longtblr}[caption={" + caption + r"},label={" + label + r"}]{width=\linewidth,"
             + "colspec={" + colspec + r"},cells={valign=m},rowsep=1.5pt,colsep=3pt,row{1}={font=\bfseries},rowhead=1}",
             r"\toprule", header + r" \\", r"\midrule"] + [r + r" \\" for r in body_rows] + [r"\bottomrule", r"\end{longtblr}", r"\endgroup", ""]
    return "\n".join(lines)


def latex_descriptive_table(table, conditions=NB_CONDITIONS_DEFAULT, label="tab:paired_contrasts"):
    """Descriptive publication table: model contrasts, then (separately) the
    observed young-vs-older variance contrasts."""
    sub = table[table["condition"].isin(conditions)]
    models = sub[~((sub.model_a == BASELINE_PAIR[0]) & (sub.model_b == BASELINE_PAIR[1]))]
    baseline = sub[(sub.model_a == BASELINE_PAIR[0]) & (sub.model_b == BASELINE_PAIR[1])]
    body = [f"{_condition_label(r['condition'])} & {r['cell_type']} & {METRIC_SHORT[r['panel']]} & {_contrast_label(r)} & "
            f"{_fmt_diff(r['mean_diff'], r['sd_diff'])} & {r['n_positive']}/{r['n_pairs']}" for _, r in models.iterrows()]
    if len(baseline):
        # the observed populations are the same donors in both simulation
        # directions, so the contrast is listed once per cell type
        baseline = baseline.drop_duplicates(subset=["cell_type", "mean_diff", "sd_diff", "n_positive"])
        body.append(r"\midrule")
        body.append(r"\SetCell[c=6]{l} Observed young vs.\ observed older expression variance (same donors in both "
                    r"directions; donor-group contrast, descriptive only) & & & & &")
        body += [f"Both directions & {r['cell_type']} & {METRIC_SHORT['variance']} & {_contrast_label(r)} & "
                 f"{_fmt_diff(r['mean_diff'], r['sd_diff'])} & {r['n_positive']}/{r['n_pairs']}" for _, r in baseline.iterrows()]
    caption = (r"Paired contrasts across the 12 overlapping LOYOPO partitions (descriptive). Mean paired difference "
               r"(A $-$ B) $\pm$ sample SD across partitions and the number of partitions with a positive difference. "
               r"The partitions re-use the same seven animals; the SD describes variation across partitions, not "
               r"uncertainty across independent animals. Variance differences denote higher or lower variance, not "
               r"better performance. " + METRIC_LEGEND)
    return _tblr("Q[l,wd=1.75cm] Q[l,wd=1.25cm] Q[l,wd=1.95cm] X[l] Q[r,wd=2.55cm] Q[r,wd=1.2cm]",
                 "Condition & Cell & Metric & Contrast (A $-$ B) & Mean diff. $\\pm$ SD & Positive", body, caption, label)


def latex_nb_table(nb, test_train_ratio, label="tab:nb_sensitivity"):
    body = []
    for _, r in nb.iterrows():
        if r["status"] == "computed":
            cells = f"{r['nb_t']:.2f} & {_fmt_p(r['nb_p'])} & {_fmt_p(r['nb_p_bh_family'])}"
        else:
            cells = r"\SetCell[c=3]{l} not computed: " + str(r["status"]).replace("_", r"\_") + " & &"
        body.append(f"{_condition_label(r['condition'])} & {r['cell_type']} & {METRIC_SHORT[r['panel']]} & {_contrast_label(r)} & {cells}")
    caption = (r"Approximate overlap-adjusted sensitivity diagnostics for the primary paired model contrasts. "
               r"Nadeau--Bengio corrected resampled paired $t$-test on the 12 partition differences: the paired "
               r"variance is multiplied by $1/K + n_{\mathrm{test}}/n_{\mathrm{train}}$ with $K=12$ and "
               f"$n_{{\\mathrm{{test}}}}/n_{{\\mathrm{{train}}}}={test_train_ratio:g}$ (2 held-out / 5 training mice); "
               r"two-sided $p$ with 11 degrees of freedom. $p_{\mathrm{BH}}$: Benjamini--Hochberg adjustment over all "
               f"{len(nb)} planned diagnostics of this table as one family (slots not computed are listed with their "
               r"reason). The adaptation to the exhaustive young--old donor-pair design is approximate and does not "
               r"account for all training and feature-selection dependence; the main results remain descriptive. "
               + METRIC_LEGEND)
    return _tblr("Q[l,wd=1.75cm] Q[l,wd=1.25cm] Q[l,wd=1.95cm] X[l] Q[r,wd=1.2cm] Q[r,wd=1.3cm] Q[r,wd=1.3cm]",
                 "Condition & Cell & Metric & Contrast (A $-$ B) & $t_{\\mathrm{NB}}$ & $p$ & $p_{\\mathrm{BH}}$", body, caption, label)


def _condition_label(condition):
    return {"Main (24m)": "Fwd 3$\\to$24", "Main (3m)": "Rev 24$\\to$3"}.get(
        condition, CONDITIONS.get(condition, {}).get("title_line", condition))


def _metric_label(panel):
    return panel_display(panel).replace("\n", " ").replace("–", "--")


def _contrast_label(r):
    return (f"{r['model_a']} $-$ {r['model_b']}".replace("Real old ref.", "Obs. old")
            .replace("Real young", "Obs. young"))


def _fmt_p(p):
    if not np.isfinite(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _fmt_diff(m, s):
    """Fixed-point throughout one column: 3 decimals, 4 when |mean| < 0.01."""
    if not np.isfinite(m):
        return "--"
    digits = 3 if abs(m) >= 0.01 else 4
    return f"{m:.{digits}f} $\\pm$ {s:.{digits}f}"
