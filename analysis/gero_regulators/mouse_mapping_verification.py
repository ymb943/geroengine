"""Verify high-impact OmniPath identifier changes against mouse MGI marker IDs."""
import csv
import hashlib
import io
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from http.client import IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


REPORT_URL = "https://www.informatics.jax.org/downloads/reports/MRK_SwissProt_TrEMBL.rpt"
FROZEN = Path(__file__).parent / "resources" / "mouse_gene_authority_2026_11_28.json"
ACCESSION = re.compile(r"([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})")


def _write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = out.name
        out.write(data.encode("utf-8"))
    try:
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _tsv(path, fields, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _write(path, buffer.getvalue())


def _rows(table):
    if isinstance(table, (str, os.PathLike)):
        with open(table, encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    return table.fillna("").to_dict("records")


def _edges(table):
    return {(str(row["Regulator"]), str(row["Target"])) for row in _rows(table)}


def _load_evidence(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (data["schema_version"], data["taxon_id"], data["authority_report"]) != (1, 10090, REPORT_URL):
        raise ValueError("Identifier evidence must use the supported MGI mouse accession report.")
    return data


def _registry_records(accessions):
    # MGI publishes tab-separated mouse rows with space-separated protein IDs in field 7.
    # A download is used only after its full content has passed basic structural checks.
    for attempt in range(3):
        try:
            request = Request(REPORT_URL, headers={"User-Agent": "GeroEngine mouse-ID verification"})
            with urlopen(request, timeout=18) as response:
                data = response.read(32 * 1024 * 1024 + 1)
                size = response.headers.get("Content-Length")
                if size and len(data) != int(size):
                    raise IncompleteRead(data)
            break
        except (URLError, OSError, IncompleteRead) as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code != 429):
                raise OSError(f"MGI report could not be downloaded: {exc}") from exc
            time.sleep(attempt + 1)
    if len(data) > 32 * 1024 * 1024:
        raise ValueError("MGI report exceeded the verification size limit.")
    records = defaultdict(list)
    marker_rows = 0
    for row in csv.reader(io.StringIO(data.decode("utf-8-sig")), delimiter="\t"):
        if not row or not row[0].startswith("MGI:"):
            continue
        if len(row) < 7 or not re.fullmatch(r"MGI:\d+", row[0]):
            raise ValueError("MGI report row did not match the documented format.")
        marker_rows += 1
        if row[2] != "O":
            continue
        record = {"marker_id": row[0], "official_symbol": row[1], "status": row[2]}
        for accession in accessions.intersection(row[6].split()):
            if record not in records[accession]:
                records[accession].append(record)
    if marker_rows < 10000:
        raise ValueError(f"MGI returned an incomplete or unrecognised association report ({marker_rows} rows).")
    return dict(records), hashlib.sha256(data).hexdigest()


def verify_mouse_mappings(original_edges, name_table, normalized_edges, seed_symbols_by_group,
                          aliases, output_dir, *, evidence_path=None, allow_live=True):
    """Write critical-change evidence and return the audit dict; a failed check raises ValueError.

    The three tables can be paths or pandas DataFrames. Provide all input consensus seed symbols
    by group, including those absent from the original graph. A complete live report takes
    precedence. If unavailable, the official accession records frozen in evidence_path (or
    the bundled historical subset) can verify covered cases. A missing, ambiguous or conflicting
    critical identity stops the analysis. The original name-only table cannot certify identity.
    """
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    authority = _load_evidence(evidence_path or FROZEN)
    fixed_aliases = _load_evidence(FROZEN)["aliases"]
    aliases = dict(aliases)
    old_edges, new_edges = _edges(original_edges), _edges(normalized_edges)
    if not old_edges or not new_edges or not seed_symbols_by_group:
        raise ValueError("Original edges, normalized edges and all source seed groups are required.")
    if any(isinstance(values, str) for values in seed_symbols_by_group.values()):
        raise ValueError("Expected a collection of expression symbols for each seed group.")
    groups = {str(key): {str(v) for v in vals} for key, vals in seed_symbols_by_group.items()}
    if not all(groups.values()):
        raise ValueError("An empty seed group cannot establish its rescued expression identifiers.")
    old_nodes = {n for e in old_edges for n in e}
    new_nodes = {n for e in new_edges for n in e}
    regulators = {r for r, _ in old_edges}
    mapping = {n: n for n in old_nodes}
    provenance = {}
    failures = []
    for row in _rows(name_table):
        node, symbol, destination = (str(row[key]).strip() for key in ("node_name", "gene_symbol", "new_name"))
        if node in provenance or node not in old_nodes:
            raise ValueError(f"Duplicate or unexpected original node in the name table: {node}")
        expected = aliases.get(symbol or node, symbol or node)
        if destination != expected:
            failures.append(f"{node}: name table destination {destination!r} differs from {expected!r}")
        mapping[node], provenance[node] = destination, symbol
        if node in regulators and not symbol:
            failures.append(f"{node}: original TF accession has no resolved symbol")
    for node in sorted(old_nodes - provenance.keys()):
        if ACCESSION.fullmatch(node):
            failures.append(f"{node}: accession missing from the normalization name table")
    # Alias rule can also act on an original symbolic node (the historical case is Tf).
    for node in old_nodes - provenance.keys():
        mapping[node] = aliases.get(node, node)
    predicted = {(mapping[a], mapping[b]) for a, b in old_edges}
    if predicted != new_edges:
        failures.append("Named edge endpoints disagree with the supplied rename map "
                        f"({len(predicted - new_edges)} missing, {len(new_edges - predicted)} additional).")
    origins = defaultdict(set)
    for node, destination in mapping.items():
        origins[destination].add(node)
    rescued = {key: sorted((seeds & new_nodes) - old_nodes) for key, seeds in groups.items()}
    all_rescued = set().union(*(set(v) for v in rescued.values()))
    reasons, anchor_for = {}, {}
    for node, destination in sorted(mapping.items()):
        if node == destination:
            continue
        roles = []
        if node in regulators:
            roles.append("original_regulator")
        if len(origins[destination]) > 1:
            roles.append("node_merge")
        if destination in all_rescued:
            roles.append("rescued_seed")
        primary = provenance.get(node) or node
        if primary in aliases:
            roles.append("explicit_alias")
        if roles:
            reasons[node] = roles
            if node in provenance:
                anchor_for[node] = node
            else:
                anchor_for[node] = fixed_aliases.get(node, {}).get("accession", "")
    for old, new in sorted(aliases.items()):
        approved = fixed_aliases.get(old, {})
        if approved.get("to") != new or old not in (old_nodes | set(provenance.values())):
            failures.append(f"{old}->{new}: unrecognised or unused explicit mouse alias")
    source_accessions = {node for node in old_nodes if ACCESSION.fullmatch(node)}
    wanted = source_accessions | {v for v in anchor_for.values() if v}
    selected, report_hash = authority["records"], None
    source, fetch_error = "frozen", None
    if allow_live and wanted:
        try:
            selected, report_hash = _registry_records(wanted)
            source = "live"
        except OSError as error:
            # A bad or incomplete returned document is a validation failure, not an outage.
            fetch_error = str(error)
        except (ValueError, UnicodeError) as error:
            failures.append(str(error))
    coverage = []
    for node in sorted(source_accessions):
        matches = selected.get(node, [])
        ids = sorted({item["marker_id"] for item in matches})
        symbols = sorted({item["official_symbol"] for item in matches})
        if source == "frozen" and node not in selected:
            status = "NO_FROZEN_EVIDENCE"
        elif not matches:
            status = "NO_RECORD"
        elif len(ids) != 1:
            status = "MULTIPLE_LOCI"
        elif provenance.get(node) and symbols == [mapping[node]]:
            status = "MATCH"
        else:
            status = "DIFFERENT_SYMBOL"
        frozen = authority["records"].get(node)
        if source == "frozen":
            comparison = "FROZEN_ONLY"
        elif frozen is None:
            comparison = "NO_BASELINE"
        else:
            comparison = "UNCHANGED" if sorted((r["marker_id"], r["official_symbol"]) for r in frozen) == sorted(
                (r["marker_id"], r["official_symbol"]) for r in matches) else "CHANGED"
        coverage.append({"source_accession": node, "pipeline_symbol": provenance.get(node, ""),
                         "graph_destination": mapping[node], "pipeline_resolved": bool(provenance.get(node)),
                         "critical_reasons": ",".join(reasons.get(node, [])), "mouse_taxon": 10090,
                         "MGI_status": status, "MGI_marker_ids": ",".join(ids),
                         "MGI_official_symbols": ",".join(symbols), "authority_mode": source,
                         "frozen_comparison": comparison})
    audit_rows, stable_ids = [], defaultdict(set)
    for node, roles in reasons.items():
        anchor = anchor_for[node]
        destination = mapping[node]
        original_rows = authority["records"].get(anchor, [])
        matches = selected.get(anchor, [])
        markers = {item["marker_id"] for item in matches}
        symbols = {item["official_symbol"] for item in matches}
        ok = (len(markers) == 1 and symbols == {destination}
              and all(item.get("status") == "O" and re.fullmatch(r"MGI:\d+", item["marker_id"]) for item in matches))
        if not ok:
            failures.append(f"{node}->{destination}: no unique matching official mouse locus for {anchor!r}: {matches}")
        if source == "live" and original_rows and matches != original_rows:
            failures.append(f"{node}: current official record disagrees with the frozen identity")
        alias_rule = fixed_aliases.get(provenance.get(node) or node)
        if "explicit_alias" in roles and (not alias_rule or alias_rule["marker_id"] not in markers):
            failures.append(f"{node}->{destination}: alias does not link to its recorded mouse locus")
        stable_ids[destination].update(markers)
        audit_rows.append({"original_node": node, "new_node": destination, "reasons": ",".join(roles),
                           "protein_accession": anchor, "mouse_taxon": 10090,
                           "MGI_marker_ids": ",".join(sorted(markers)), "identity_matches": ok,
                           "merged_from": ",".join(sorted(origins[destination])) if "node_merge" in roles else "",
                           "source": source})
    for dest, ids in stable_ids.items():
        if len(ids) > 1:
            failures.append(f"{dest}: merged proteins resolve to different mouse loci: {sorted(ids)}")
    evidence = dict(authority)
    if source == "live":
        evidence.pop("report_marker_rows_reviewed", None)  # Count belongs to the dated frozen report.
        evidence.update(inspected_on=datetime.now(timezone.utc).date().isoformat(), report_sha256=report_hash,
                        records={a: selected.get(a, []) for a in sorted(wanted)},
                        scope="All source accession links and alias anchors from the complete mouse MGI report downloaded for this run; an empty list indicates no active official mouse locus was found.")
    # Persist portable evidence separately from audit metadata. Output from a passed run
    # can be used as evidence_path for a pinned offline replication.
    evidence["aliases"] = fixed_aliases
    evidence_text = json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    _write(folder / "mouse_mapping_evidence.json", evidence_text)
    fields = ["original_node", "new_node", "reasons", "protein_accession", "mouse_taxon",
              "MGI_marker_ids", "identity_matches", "merged_from", "source"]
    _tsv(folder / "mouse_mapping_critical.tsv", fields, audit_rows)
    fields = ["source_accession", "pipeline_symbol", "graph_destination", "pipeline_resolved", "critical_reasons",
              "mouse_taxon", "MGI_status", "MGI_marker_ids", "MGI_official_symbols", "authority_mode", "frozen_comparison"]
    _tsv(folder / "mouse_mapping_coverage.tsv", fields, coverage)
    audit = {"status": "FAIL" if failures else "PASS", "mouse_taxon_id": 10090, "authority_report": REPORT_URL,
             "authority_mode": source, "authority_error": fetch_error, "report_sha256": report_hash,
             "evidence_sha256": hashlib.sha256(evidence_text.encode()).hexdigest(),
             "critical_changes": len(audit_rows), "regulator_changes": sum("original_regulator" in v for v in reasons.values()),
             "coverage_accessions": len(coverage), "coverage_status_counts": dict(Counter(r["MGI_status"] for r in coverage)),
             "resolved_accessions": sum(r["pipeline_resolved"] for r in coverage),
             "live_frozen_differences": sum(r["frozen_comparison"] == "CHANGED" for r in coverage),
             "collisions": {k: sorted(v) for k, v in origins.items() if len(v) > 1},
             "rescued_seed_entries": sum(map(len, rescued.values())), "rescued_by_group": rescued,
             "alias_evidence": {a: fixed_aliases.get(a) for a in aliases}, "problems": failures}
    _write(folder / "mouse_mapping_audit.json", json.dumps(audit, indent=2, sort_keys=True) + "\n")
    if failures:
        raise ValueError("Mouse identity verification failed: " + " | ".join(failures))
    return audit
