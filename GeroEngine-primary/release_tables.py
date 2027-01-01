"""Independent checks of the five reported result tables. Python standard library only."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import io
import json
import math

TARGETS = "S-Dat.csv"
REGULATORS = "GeroEngine_regulator_control_production.csv"
TESTS = "GeroEngine_S_Table_5.csv"
PAIRS = "paired_contrast_rows.csv"
ENRICHMENT = "GeroEngine_pathway_enrichment.csv"
FILES = (TARGETS, REGULATORS, TESTS, PAIRS, ENRICHMENT)
CELLS = {"microglial_cell_Brain_Myeloid": "Microglia",
         "hematopoietic_stem_cell_Marrow": "HSC"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_tables(base: Path, expected_sources=None):
    manifest = (base / "manifest.json").read_bytes()
    index = json.loads(manifest)
    require(index["schema"] == 1 and set(index["files"]) == set(FILES), "Unexpected table manifest")
    if expected_sources is not None:
        require(expected_sources == {k: index["files"][k]["sha256"] for k in (TARGETS, PAIRS)},
                "Primary source checksums differ")
    tables = {}
    for name in FILES:
        raw = (base / name).read_bytes()
        spec = index["files"][name]
        require(hashlib.sha256(raw).hexdigest() == spec["sha256"], f"SHA-256 mismatch: {name}")
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        records = list(reader)
        require(len(records) == spec["rows"] and records, f"Unexpected row count: {name}")
        require(all(None not in r and None not in r.values() for r in records), f"Ragged rows: {name}")
        tables[name] = records
    return tables, hashlib.sha256(manifest).hexdigest()


def target_counts(rows):
    require(len(rows) == len({(r["Cell_type"], r["Gene"]) for r in rows}) == 134,
            "Expected 134 unique cell type and gene combinations")
    forward_genes = set()
    result = {}
    for cell, expected in (("Microglia", (38, 42, 22)), ("HSC", (61, 44, 29))):
        forward, reverse = set(), set()
        for r in rows:
            if r["Cell_type"] != cell:
                continue
            gene, fwd, rev = r["Gene"], r["Forward_direction"], r["Reverse_direction_aging_axis"]
            require(gene and (fwd or rev) and {fwd, rev} <= {"up", "down", ""}, "Invalid target direction")
            if fwd:
                require(r["Consensus_folds"] == r["Total_folds"] == "12", f"{gene}: incomplete consensus")
                forward.add(gene)
            if rev:
                reverse.add(gene)
            if fwd and rev:
                require(fwd == rev, f"{gene}: signs disagree on the aging axis")
            label = "Shared sign-consistent" if fwd and rev else ("Forward-only" if fwd else "Reverse-only")
            require(r["Recovery_class"] == label, f"{gene}: inconsistent recovery class")
        counts = (len(forward), len(reverse), len(forward & reverse))
        require(counts == expected, f"Unexpected {cell} target counts: {counts}")
        forward_genes.update(forward)
        result[cell] = dict(zip(("forward", "reverse", "shared"), counts))
    require(len(forward_genes) == 91, "Distinct forward gene count mismatch")
    return result


def check_bh(records, test, pooled=False):
    """Recalculate Benjamini-Hochberg q values from the recorded empirical P values."""
    p_col = "Empirical_P_" + test
    q_col = "Adjusted_P_" + test + ("_all_lists" if pooled else "")
    ranked = sorted(records, key=lambda row: float(row[p_col]))
    q = 1.0
    for rank in range(len(ranked), 0, -1):
        row = ranked[rank - 1]
        p = float(row[p_col])
        require(0 <= p <= 1, "Invalid empirical P value")
        q = min(q, len(ranked) * p / rank)
        require(abs(q - float(row[q_col])) < 1e-10, f"BH mismatch for {row['Regulator']} in {q_col}")


def regulator_counts(full, tests):
    keys = {(r["Cell_type"], r["Target_direction"], r["Regulator"]) for r in full}
    require(len(full) == len(keys) == 1376, "Expected 344 transcription factors in each of four lists")
    tested = {i for i, r in enumerate(full, 1) if r["Tested"] == "yes"}
    require({int(r["production_row"]) for r in tests} == tested and len(tests) == len(tested) == 1366,
            "Tested pairs do not cover the correct 1,366 records")
    for r in tests:
        source = full[int(r["production_row"]) - 1]
        require(all(r[k] == v for k, v in source.items()), f"Table 5 mismatch at row {r['production_row']}")
    check_bh(tests, "matched", pooled=True)
    per_list = {}
    hits = {}
    for (cell, direction), expected in zip(
            (("Microglia", "up"), ("Microglia", "down"), ("HSC", "up"), ("HSC", "down")),
            ((344, 16, 11), (340, 36, 35), (340, 16, 50), (342, 20, 40))):
        group = [r for r in full if CELLS[r["Cell_type"]] == cell and r["Target_direction"] == direction]
        valid = [r for r in group if r["Tested"] == "yes"]
        selected = [r for r in group if r["In_final_list"] == "yes"]
        links = sum(int(r["Direct_links_to_target_genes"]) for r in selected)
        require(len(group) == 344 and (len(valid), len(selected), links) == expected,
                f"Regulator list mismatch: {cell} {direction}")
        for test in ("matched", "uniform", "rewired"):
            check_bh(valid, test)
        for r in valid:
            require(float(r["Adjusted_P_rewired"]) > 0.05, "Unexpected rewiring result")
            q = float(r["Adjusted_P_matched"])
            if q <= 0.05:
                hits[f"{cell} {direction} {r['Regulator']}"] = q
        per_list[cell + " " + direction] = dict(tested=len(valid), selected=len(selected), links=links)
    require(set(hits) == {"HSC down Mycn", "HSC down E2f3"}, "Unexpected within-list matched results")
    unique = len({r["Regulator"] for r in full if r["In_final_list"] == "yes"})
    require(unique == 40, "Unexpected distinct regulator count")
    return dict(by_list=per_list, distinct_regulators=unique, matched_q=hits,
                selections=sum(t["selected"] for t in per_list.values()),
                link_occurrences=sum(t["links"] for t in per_list.values()))


def paired_counts(rows):
    counts = Counter(r["scenario"] for r in rows)
    require(counts == {"primary_forward": 360, "primary_reverse": 360,
                       "ood_male": 540, "ood_female": 1800}, "Evaluation counts changed")
    for i, r in enumerate(rows, 1):
        require(abs(float(r["score_a"]) - float(r["score_b"]) - float(r["difference"])) < 1e-12,
                f"Score difference mismatch at data row {i}")
    return dict(counts)


def enrichment_counts(rows):
    keys = {(r["Cell_type"], r["Model"], r["Gene_set"], r["Term"]) for r in rows}
    require(len(rows) == len(keys) == 471, "Unexpected enrichment table")
    for r in rows:
        p = float(r["Adjusted_P_value"])
        require(0 < p < 0.05 and abs(-math.log10(p) - float(r["Negative_log10_adjusted_P"])) < 1e-9,
                "Enrichment adjusted P mismatch")
        require(len(r["Genes"].split(";")) == int(r["Hit_count"]), "Enrichment hit count mismatch")
    return dict(Counter(r["Cell_type"] + " " + r["Model"] for r in rows))


# Pin the table snapshot separately from the consumer's per-file inventory.
TABLE_MANIFEST_SHA256 = "2fa197bd7c63b7f5087579a9296ee1afe9618630a4e76e0f9e98957bc3176204"
PRIMARY_PANELS = {
    "state_accuracy": ("Mean-Expression Association", "r2"),
    "trajectory_alignment": ("Mean-Shift Correlation", "r_shift"),
}
DIRECTIONS = {"primary_forward": "forward", "primary_reverse": "reverse"}


def _link_primary(records, spec):
    """Match reported values in the replay design to the two original result tables."""
    require(spec["schema"] == 1 and set(spec["cohorts"]) == set(CELLS.values()),
            "Unknown primary reference design")
    pairs = {}
    for r in spec["folds"]:
        c, f = r["cell_type"], r["fold"]
        require(type(f) is int and 1 <= f <= 12 and c in CELLS.values() and (c, f) not in pairs,
                "Invalid primary fold")
        pairs[c, f] = r["old"], r["young"]
    require(len(pairs) == 24, "Expected 24 held-out pairs")
    for c, cohort in spec["cohorts"].items():
        old, young = cohort["older"], cohort["younger"]
        require(len(old) == 4 and len(young) == 3 and len(set(old + young)) == 7,
                "Unexpected primary donors")
        require([pairs[c, f] for f in range(1, 13)] == [(a, b) for a in old for b in young],
                "Fold order does not match the primary donors")

    scores = {}
    for r in spec["scores"]:
        key = r["cell_type"], r["fold"], r["direction"]
        require(type(key[1]) is int and key[:2] in pairs and key[2] in DIRECTIONS.values()
                and key not in scores, "Invalid or repeated score condition")
        scores[key] = r
    require(len(scores) == 48, "Expected 48 primary score conditions")

    # Every reported primary row must point to the same two donors. Only the two
    # replay metrics are linked numerically. Each VAE value occurs in two contrasts.
    donor_counts = Counter()
    contrasts = set()
    matched = set()
    for r in records[PAIRS]:
        direction = DIRECTIONS.get(r["scenario"])
        if direction is None:
            continue
        cell, fold = r["cell_type"], int(r["fold"])
        key = cell, fold, direction
        donor_pair = ((r["test_old"], r["test_young"]) if direction == "forward" else
                      (r["source_old"], r["target_young"]))
        require(key in scores and donor_pair == pairs[cell, fold] and int(r["source_row"]) == fold - 1,
                f"Donor mismatch for {key}")
        donor_counts[key] += 1
        if r["panel"] not in PRIMARY_PANELS:
            continue
        label, metric = PRIMARY_PANELS[r["panel"]]
        comparator = r["model_b"]
        contrast = key, metric, comparator
        require(r["metric"] == label and r["model_a"] == "VAE" and comparator in ("PCA", "ALS")
                and contrast not in contrasts, f"Unexpected contrast for {key}")
        contrasts.add(contrast)
        for side in ("a", "b"):
            method = r["model_" + side].lower()
            column = metric + "_" + method
            observed = float(r["score_" + side])
            expected = scores[key][column]
            require(type(expected) in (float, int) and math.isfinite(observed) and observed == expected,
                    f"Reported score mismatch for {key} {column}")
            matched.add((key, method, metric))
    require(donor_counts == Counter({k: 15 for k in scores}), "Incomplete primary donor grid")
    require(len(contrasts) == 192 and len(matched) == 288, "Incomplete reported score grid")

    signed = {c: {"forward": {}, "reverse": {}} for c in CELLS.values()}
    for r in records[TARGETS]:
        for direction, column in (("forward", "Forward_direction"),
                                  ("reverse", "Reverse_direction_aging_axis")):
            if r[column]:
                signed[r["Cell_type"]][direction][r["Gene"]] = r[column]
    require(signed == spec["targets"], "Signed GeroTargets differ from the reported table")
    return dict(conditions=len(scores), fold_pairs=len(pairs), donor_rows=sum(donor_counts.values()),
                contrast_rows=len(contrasts), score_pairs=len({(k, m) for k, m, _ in matched}),
                score_values=len(matched),
                signed_memberships=sum(len(group) for cell in signed.values() for group in cell.values()),
                source_sha256=dict(spec["source_sha256"]))


def verify(reported_folder: Path, spec: dict) -> dict:
    """Check reported tables and their primary links. No inference or refitting."""
    base = Path(reported_folder)
    require(base.is_dir() and not base.is_symlink(), "Expected a reported table directory")
    for name in (*FILES, "manifest.json"):
        path = base / name
        require(path.is_file() and not path.is_symlink(), f"Missing or linked reported file: {name}")
    require(type(spec["source_sha256"]) is dict, "Missing primary source checksums")
    records, manifest_hash = read_tables(base, spec["source_sha256"])
    require(manifest_hash == TABLE_MANIFEST_SHA256, "Reported table snapshot changed")
    return dict(table_check="PASS", manifest_sha256=manifest_hash,
                targets=target_counts(records[TARGETS]),
                regulators=regulator_counts(records[REGULATORS], records[TESTS]),
                paired_rows=paired_counts(records[PAIRS]),
                significant_enrichment_rows=enrichment_counts(records[ENRICHMENT]),
                primary_linkage=_link_primary(records, spec))

