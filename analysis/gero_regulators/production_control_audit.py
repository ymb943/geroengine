"""Cross-check publication tables against the named mouse network and the fitted stage outputs."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _bh(p):
    """Adjusted values in the original row order."""
    order = np.argsort(p, kind="stable")
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    result = np.empty_like(p)
    result[order] = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    return result


def _numbers(frame, column):
    return pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)


def _same(label, actual, expected):
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-12):
        raise ValueError(f"Production export disagrees with {label}.")


def audit_production_tables(publication, links, graph, seeds, final_regulators,
                            random_sets, rewired_graphs, threshold):
    """Derive expected edges from graph rows and stage-4 lists, then verify every test and star."""
    keys = ["Cell_type", "Target_direction"]
    edge_keys = keys + ["Regulator", "Target"]
    if publication.duplicated(keys + ["Regulator"]).any() or links.duplicated(edge_keys).any():
        raise ValueError("Repeated regulator-test or directed-link key in production exports.")
    families = set(seeds)
    if set(publication[keys].itertuples(index=False, name=None)) != families or set(final_regulators) != families:
        raise ValueError("Cell type and direction differ between stage results and regulator tests.")
    tested = publication["Tested"].eq("yes")
    stars = publication["Mark"].fillna("").eq("*")
    if (stars != (tested & pd.to_numeric(publication["Adjusted_P_matched"], errors="coerce").le(threshold))).any():
        raise ValueError("Primary stars disagree with the within-list matched adjustment.")
    _same("pooled BH", _numbers(publication[tested], "Adjusted_P_matched_all_lists"),
          _bh(_numbers(publication[tested], "Empirical_P_matched")))

    observed_edges = set(links[edge_keys].itertuples(index=False, name=None))
    expected_edges = set()
    summaries = []
    for family, frame in publication.groupby(keys, sort=True):
        cell, direction = family
        eligible = frame[frame["Tested"].eq("yes")]
        if eligible.empty:
            raise ValueError(f"No eligible regulator tests for {family}.")
        usable = _numbers(eligible, "Usable_sets_matched")
        hits = _numbers(eligible, "Sets_at_least_as_high_matched")
        if (not np.isfinite(usable).all() or not np.isfinite(hits).all()
                or (hits != np.floor(hits)).any() or (usable != np.floor(usable)).any()
                or (usable < 1).any() or (usable > random_sets).any() or (hits < 0).any() or (hits > usable).any()):
            raise ValueError(f"Invalid matched-null counts for {family}.")
        _same("plus-one matched probabilities", _numbers(eligible, "Empirical_P_matched"), (hits + 1)/(usable + 1))
        for rule in ["matched", "uniform", "rewired"]:
            p = _numbers(eligible, "Empirical_P_" + rule)
            if not np.isfinite(p).all() or (p <= 0).any() or (p > 1).any():
                raise ValueError(f"Invalid {rule} probabilities for {family}.")
            _same(rule + " within-list BH", _numbers(eligible, "Adjusted_P_" + rule), _bh(p))
            if rule == "rewired":
                b = p * (rewired_graphs + 1) - 1
                if (b < -1e-7).any() or (b > rewired_graphs + 1e-7).any():
                    raise ValueError(f"Invalid rewired-null counts for {family}.")
                _same("rewired draw count", b, np.rint(b))
        regulators = final_regulators[family]
        table_final = set(frame.loc[frame["In_final_list"].eq("yes"), "Regulator"])
        if table_final != regulators:
            raise ValueError(f"Final regulators disagree with stage 4 for {family}.")
        subset = graph[graph["Regulator"].isin(regulators) & graph["Target"].isin(seeds[family])]
        family_edges = {(cell, direction, r, t) for r,t in subset[["Regulator","Target"]].itertuples(index=False, name=None)}
        expected_edges.update(family_edges)
        drawn = {r for _,_,r,_ in family_edges}
        if drawn != set(frame.loc[frame["Drawn_in_network"].eq("yes"), "Regulator"]):
            raise ValueError(f"Drawn regulator flags disagree with direct edges for {family}.")
        marked = set(eligible.loc[eligible["Mark"].fillna("").eq("*"), "Regulator"])
        summaries.append(dict(cell_type=cell, target_direction=direction, mapped_seeds=len(seeds[family]),
                              eligible_tests=len(eligible), final_regulators=len(regulators),
                              direct_edges=len(family_edges), drawn_stars=sorted(marked & drawn)))
    if observed_edges != expected_edges:
        raise ValueError(f"Edge inventory differs from the normalized graph: "
                         f"{len(expected_edges - observed_edges)} missing, {len(observed_edges - expected_edges)} extra.")
    primary_marks = set(publication.loc[stars, keys + ["Regulator"]].itertuples(index=False, name=None))
    edge_stars = links["Regulator_mark"].fillna("").eq("*").to_numpy()
    expected = [key in primary_marks for key in links[keys + ["Regulator"]].itertuples(index=False, name=None)]
    if not np.array_equal(edge_stars, expected):
        raise ValueError("Edge marks disagree with the tissue- and direction-specific matched test.")
    return dict(status="PASSED", random_sets_per_family=random_sets, rewired_networks=rewired_graphs,
                tested_rows=int(tested.sum()), direct_edges=len(expected_edges), families=summaries)
