"""Render the two GeroNetworks directly from one verified regulator-stage run."""

import csv
import hashlib
import io
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory


MODELS = {'microglial_cell_Brain_Myeloid': 'Microglia',
          'hematopoietic_stem_cell_Marrow': 'Hematopoietic stem cells'}
DIRECTIONS = ('up', 'down')
PILLARS = ('I', 'II', 'III', 'Unassigned')
# The manuscript's forward–reverse three-pillar table (tab:forward_reverse_pillars)
# explicitly assigns these cell-specific targets. Peripheral targets have no assigned pillar.
PILLAR_TARGETS = {
    'microglial_cell_Brain_Myeloid': {
        'I': 'C3ar1 Rab31 Slc29a3', 'II': 'Cd9 Jun Junb Lifr', 'III': 'H2-D1 Cd74'},
    'hematopoietic_stem_cell_Marrow': {
        'I': 'Mcm2 Mcm3 Mcm5 Mcm6 Serp1 Mki67 Rrm1', 'II': 'Fos Pfn1 Cd63 Cd9 Dusp1 Jun Junb',
        'III': 'Lars2 Sun2 Txnip Cd74 Egr1 Ier3 Mpo Nfkbia Rela'},
}
GROUP = {(model, gene): pillar for model, pillars in PILLAR_TARGETS.items()
         for pillar, words in pillars.items() for gene in words.split()}
STYLES = {'I': ('#42794f', '-'), 'II': ('#687684', (0, (3, 2))),
          'III': ('#b55b23', (0, (5, 1.5, 1, 1.5))), 'Unassigned': ('#81719a', (0, (1.1, 1.9)))}
PIGMENT = {'up': '#e69b99', 'down': '#96abdc'}
EDGE_FIELDS = ('Cell_type', 'Target_direction', 'Regulator', 'Regulator_display_symbol', 'Target',
               'Target_display_symbol', 'dorothea_level', 'Regulator_mark')
MARK_FIELDS = ('Cell_type', 'Target_direction', 'Regulator', 'Display_symbol', 'Observed_score',
               'In_final_list', 'Drawn_in_network', 'Direct_links_to_target_genes', 'Tested', 'Mark',
               'Adjusted_P_matched', 'Direct_link_targets')
PLOT_EDGE_FIELDS = (*EDGE_FIELDS, 'svg_id', 'target_pillar', 'direction', 'tip_x_pt', 'tip_y_pt')
PLOT_NODE_FIELDS = ('svg_id', 'cell_type', 'target_direction', 'role', 'gene', 'display_symbol', 'mark',
                    'matched_q', 'ppr_score', 'target_pillar', 'x_pt', 'y_pt', 'marker_size_pt2')


def _read(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path.name} is missing columns {sorted(missing)}')
        return list(reader)


def _reg_key(row):
    key = (row['Cell_type'], row['Target_direction'], row['Regulator'])
    if key[0] not in MODELS or key[1] not in DIRECTIONS or not key[2]:
        raise ValueError(f'Unexpected cell type, direction or regulator {key}')
    return key


def _load(run_dir):
    marks = {}
    for row in _read(run_dir / 'figure_regulator_marks.csv', MARK_FIELDS):
        key = _reg_key(row)
        if key in marks or row['Mark'] not in ('', '*') or row['In_final_list'] != 'yes':
            raise ValueError(f'Unexpected or duplicate final-regulator annotation for {key}')
        score = float(row['Observed_score'])
        if not math.isfinite(score) or score <= 0 or not row['Display_symbol']:
            raise ValueError(f'Missing label or invalid observed PPR score for {key}')
        tested = row['Tested'] == 'yes'
        q = float(row['Adjusted_P_matched']) if tested else None
        if (not (tested or row['Tested'] == 'no' or row['Tested'].startswith('no: ')) or (tested and not 0 <= q <= 1)
                or (row['Mark'] == '*') != (tested and q <= .05)):
            raise ValueError(f'Star disagrees with the within-list matched BH criterion for {key}')
        marks[key] = row

    edges = {}
    targets = defaultdict(set)
    for row in _read(run_dir / 'direct_links.csv', EDGE_FIELDS):
        key = _reg_key(row)
        pair = key + (row['Target'],)
        item = marks.get(key)
        if (not item or not row['Target'] or not row['Target_display_symbol'] or pair in edges
                or item['Display_symbol'] != row['Regulator_display_symbol']
                or item['Mark'] != row['Regulator_mark']):
            raise ValueError(f'Inconsistent regulator annotation, missing symbol, or repeated direct edge {pair}')
        edges[pair] = row
        targets[key].add(row['Target'])
    for key, row in marks.items():
        drawn = targets[key]
        listed = {word.strip() for word in row['Direct_link_targets'].split(';') if word.strip()}
        if (drawn != listed or int(row['Direct_links_to_target_genes']) != len(drawn)
                or row['Drawn_in_network'] != ('yes' if drawn else 'no')):
            raise ValueError(f'Exported direct links do not agree with regulator table for {key}')
    return [edges[k] for k in sorted(edges)], marks


def _write_csv(path, fields, rows, *, lineterminator='\r\n'):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator=lineterminator)
        writer.writeheader()
        writer.writerows(rows)


def _write_cell_type_tables(out, nodes, edges):
    """Combine both target directions for each cell type with unambiguous Cytoscape node IDs."""
    cell_types = {'microglial_cell_Brain_Myeloid': 'microglia', 'hematopoietic_stem_cell_Marrow': 'hsc'}
    inventory = {}
    for model, cell in cell_types.items():
        node_rows, edge_rows = [], []
        node_ids = {}
        for row in nodes:
            if row['cell_type'] != model:
                continue
            direction, role, gene = row['target_direction'], row['role'], row['gene']
            key = (direction, role, gene)
            if key in node_ids:
                raise ValueError(f'Duplicate Cytoscape node in {model}: {key}')
            node_ids[key] = f'{cell}_{direction}:{role}:{gene}'
            node_rows.append({**row, 'node_id': node_ids[key], 'display_label': row['display_symbol'] + row['mark'],
                              'node_size_pt': math.sqrt(float(row['marker_size_pt2'])),
                              'node_class': 'regulator' if role == 'regulator' else f'target_{direction}'})
        for row in edges:
            if row['Cell_type'] != model:
                continue
            direction = row['Target_direction']
            edge_rows.append({**row, 'source_id': node_ids[direction, 'regulator', row['Regulator']],
                              'target_id': node_ids[direction, 'target', row['Target']]})
        for kind, fields, data in (
            ('nodes', (*PLOT_NODE_FIELDS, 'node_id', 'display_label', 'node_size_pt', 'node_class'), node_rows),
            ('edges', (*PLOT_EDGE_FIELDS, 'source_id', 'target_id'), edge_rows),
        ):
            path = out / f'figure6_{kind}_{cell}.csv'
            _write_csv(path, fields, data, lineterminator='\n')
            inventory[path.name] = {'rows': len(data), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return inventory


def cytoscape_export_paths(source_dir, output_dir):
    if not source_dir or not output_dir:
        raise ValueError('Cytoscape export requires both cytoscape_source_dir and output_dir.')
    source = Path(source_dir).resolve(strict=True)
    if not source.is_dir() or not (source / 'figure6_render_audit.json').is_file():
        raise ValueError(f'Expected the published Figure 6 directory and render audit at {source}')
    output = Path(output_dir).resolve()
    if source.parent == output or source.parent in output.parents:
        raise ValueError('Choose a new output directory outside the source production run.')
    return source, output


def _verified_plot_table(source, audit, filename, fields, count):
    data = (source / filename).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != audit['output_sha256'][filename]:
        raise ValueError(f'{filename} differs from the SHA-256 recorded in the Figure 6 render audit.')
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''))
    if tuple(reader.fieldnames or ()) != fields:
        raise ValueError(f'Unexpected Figure 6 columns in {filename}.')
    rows = list(reader)
    if len(rows) != audit[count] or any(None in row or None in row.values() for row in rows):
        raise ValueError(f'Invalid row count or malformed CSV record in {filename}.')
    return rows, digest


def _matches_export_directory(staged, destination):
    if destination.is_symlink():
        raise ValueError(f'Refusing to publish through a symbolic link: {destination}')
    if not destination.exists():
        return False
    expected = {p.name for p in staged.iterdir()}
    if destination.is_dir() and expected == {p.name for p in destination.iterdir()}:
        if all((destination / name).is_file() and not (destination / name).is_symlink()
               and (destination / name).read_bytes() == (staged / name).read_bytes() for name in expected):
            return True
    raise ValueError(f'Existing output differs from this export. Choose a new output directory: {destination}')


def read_verified_cytoscape_source(source: Path) -> dict:
    """Read the exact combined table bytes attested by the render audit."""
    audit_data = (source / 'figure6_render_audit.json').read_bytes()
    audit = json.loads(audit_data)
    nodes, nodes_sha = _verified_plot_table(source, audit, 'figure6_nodes.csv', PLOT_NODE_FIELDS, 'drawn_role_nodes')
    edges, edges_sha = _verified_plot_table(source, audit, 'figure6_edges.csv', PLOT_EDGE_FIELDS, 'edge_count')
    if any(r['cell_type'] not in MODELS or r['target_direction'] not in DIRECTIONS
           or r['role'] not in ('regulator', 'target') or not r['gene'] for r in nodes):
        raise ValueError('Unexpected cell type, direction, role or gene in the plotted node table.')
    if any(r['Cell_type'] not in MODELS or r['Target_direction'] not in DIRECTIONS for r in edges):
        raise ValueError('Unexpected cell type or target direction in the plotted edge table.')
    return {'nodes': nodes, 'edges': edges, 'input_sha256': {
        'figure6_nodes.csv': nodes_sha, 'figure6_edges.csv': edges_sha,
        'figure6_render_audit.json': hashlib.sha256(audit_data).hexdigest()}}


def publish_cytoscape_tables(source: Path, output: Path, time_label: str, inputs: dict) -> dict:
    """Publish the cell-type tables and identity together, with identical retries allowed."""
    source, output = cytoscape_export_paths(source, output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.cytoscape-', dir=output) as staging:
        stage = Path(staging)
        tables = stage / 'figure6'
        identity = stage / 'identifiable_data'
        tables.mkdir()
        identity.mkdir()
        inventory = _write_cell_type_tables(tables, inputs['nodes'], inputs['edges'])
        manifest = {
            'status': 'COMPLETED', 'mode_main_joined': 'gero_regulators__cytoscape_export',
            'time_label': time_label, 'source_run_time_label': source.parent.name,
            'source_figure6_dir': str(source), 'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'input_sha256': inputs['input_sha256'],
            'cell_type_tables': inventory,
        }
        (identity / 'identifiable_data.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        # Validate all existing destinations first. An interrupted identical export can resume.
        pending = [folder for folder in (tables, identity) if not _matches_export_directory(folder, output / folder.name)]
        for folder in pending:
            destination = output / folder.name
            try:
                folder.rename(destination)
            except OSError:
                if not _matches_export_directory(folder, destination):
                    raise
    return {'time_label': time_label, 'source_figure6_dir': str(source), 'figure6_dir': str(output / 'figure6'),
            'identifiable_data': str(output / 'identifiable_data' / 'identifiable_data.json'),
            'cell_type_tables': inventory}


def _panel_order(model, rows):
    reg_targets = defaultdict(list)
    target_regs = defaultdict(list)
    for row in rows:
        reg, target = row['Regulator'], row['Target']
        reg_targets[reg].append(target)
        target_regs[target].append(reg)

    def pillar(gene):
        return PILLARS.index(GROUP.get((model, gene), 'Unassigned'))

    def neighbour_mean(neighbours, positions):
        return sum(positions[n] for n in neighbours) / len(neighbours)

    # Barycentric ordering reduces crossings while keeping the curated target groups together.
    targets = sorted(target_regs, key=lambda t: (pillar(t), t))
    regs = []
    for _ in range(4):
        target_pos = {t: i for i, t in enumerate(targets)}
        regs = sorted(reg_targets, key=lambda r: (neighbour_mean(reg_targets[r], target_pos), r))
        reg_pos = {r: i for i, r in enumerate(regs)}
        targets = sorted(targets, key=lambda t: (pillar(t), neighbour_mean(target_regs[t], reg_pos), t))
    return regs, targets


def render_figure6(run_dir: Path, output_dir: Path) -> dict:
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyArrowPatch

    """Draw every exported direct TF→target edge. Call after the upstream run passes verification."""
    run_dir, out = Path(run_dir), Path(output_dir)
    edges, marks = _load(run_dir)
    partitions = defaultdict(list)
    for row in edges:
        partitions[(row['Cell_type'], row['Target_direction'])].append(row)
    layout = {panel: _panel_order(panel[0], rows) for panel, rows in partitions.items()}
    max_score = max((float(marks[_reg_key(r)]['Observed_score']) for r in edges), default=1.)
    width = 530.
    panel_width = (width - 38.) / 2.
    sizes = {}
    for direction in DIRECTIONS:
        nrows = max((max(map(len, layout.get((model, direction), ([], [])))) for model in MODELS), default=0)
        sizes[direction] = max(77., 12.5 * max(nrows - 1, 0) + 20.)
    height = 146. + sum(sizes.values())
    out.mkdir(parents=True, exist_ok=True)
    files = ['figure6.pdf', 'figure6.svg', 'figure6_edges.csv', 'figure6_nodes.csv', 'figure6_render_audit.json']
    nodes, drawn_edges, panels = [], [], []
    with rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                     'svg.hashsalt': 'geroengine-figure6', 'text.usetex': False}):
        fig = Figure(figsize=(width / 72., height / 72.))
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0), frameon=False)
        ax.set_axis_off()

        def label(x, y, string, size=7.1, **kw):
            return ax.text(x, y, string, fontsize=size, va='center', color='#202629', **kw)

        first_y = 28.
        ystarts = {'up': first_y, 'down': first_y + sizes['up'] + 31.}
        for col, (model, title) in enumerate(MODELS.items()):
            origin = 10. + col * (panel_width + 18.)
            label(origin, 10, 'ab'[col], 10.2, fontweight='bold')
            label(origin + 13, 10, title, 10.2, fontweight='bold')
            for direction in DIRECTIONS:
                rows = partitions[model, direction]
                regs, targs = layout.get((model, direction), ([], []))
                top = ystarts[direction]
                bottom = top + sizes[direction]
                ax.plot([origin, origin + panel_width], [top - 8, top - 8], color='#b5bec1', lw=.45)
                label(origin, top, ('Higher' if direction == 'up' else 'Lower') + ' target expression with age',
                      7.8, fontweight='bold')
                label(origin + panel_width, top, f'{len(rows)} links', 6.8, ha='right')
                panels.append({'cell_type': model, 'target_direction': direction, 'regulators': len(regs),
                               'targets': len(targs), 'edges': len(rows)})
                if not rows:
                    label(origin, top + 20, 'No direct links', 7.5)
                    continue
                src_x, dest_x = origin + 47., origin + panel_width - 50.
                # Equal spacing in physical points keeps the label and arrowhead scale identical in the four panels.
                nmax = max(len(regs), len(targs))
                span = min(sizes[direction] - 20., max(0, nmax - 1) * 15.)
                mid = (top + 16. + bottom) / 2.

                def ys(genes):
                    if len(genes) == 1:
                        return {genes[0]: mid}
                    return {g: mid - span / 2. + i * span / (len(genes) - 1) for i, g in enumerate(genes)}

                reg_y, targ_y = ys(regs), ys(targs)
                aliases = {}
                for r in rows:
                    target, display = r['Target'], r['Target_display_symbol']
                    if target in aliases and display != aliases[target]:
                        raise ValueError(f'Inconsistent target display names in {model}/{direction} for {target}')
                    aliases[target] = display

                # Give incoming edges distinct port positions on the target circle.
                incoming = defaultdict(list)
                for r in rows:
                    incoming[r['Target']].append(r['Regulator'])
                ports = {}
                for target, regulators in incoming.items():
                    ordered = sorted(regulators, key=lambda g: reg_y[g])
                    for i, reg in enumerate(ordered):
                        angle = 0. if len(ordered) == 1 else -.80 + 1.6 * i / (len(ordered) - 1)
                        ports[reg, target] = (dest_x - 3.25 * math.cos(angle), targ_y[target] + 3.25 * math.sin(angle))

                for r in rows:
                    reg, target = r['Regulator'], r['Target']
                    group = GROUP.get((model, target), 'Unassigned')
                    stroke, style = STYLES[group]
                    tip = ports[reg, target]
                    eid = f'edge_{len(drawn_edges) + 1:04}'
                    patch = FancyArrowPatch((src_x + 1.4, reg_y[reg]), tip, arrowstyle='-|>', mutation_scale=5,
                                            color=stroke, alpha=.84, linewidth=.57, linestyle=style, shrinkA=0,
                                            shrinkB=0, zorder=1)
                    patch.set_gid(eid)
                    ax.add_patch(patch)
                    drawn_edges.append({k: r[k] for k in EDGE_FIELDS} | {'svg_id': eid, 'target_pillar': group,
                                       'direction': 'regulator_to_target', 'tip_x_pt': tip[0], 'tip_y_pt': tip[1]})
                for role, genes, coordinates, xpos in [('regulator', regs, reg_y, src_x),
                                                      ('target', targs, targ_y, dest_x)]:
                    for gene in genes:
                        is_reg = role == 'regulator'
                        row = marks.get((model, direction, gene), {}) if is_reg else {}
                        symbol = row['Display_symbol'] if is_reg else aliases[gene]
                        mark = row.get('Mark', '')
                        area = 75. * float(row['Observed_score']) / max_score if is_reg else 35.
                        ink = '#828e93' if is_reg else PIGMENT[direction]
                        nodeid = f'node_{len(nodes) + 1:04}'
                        art = ax.scatter([xpos], [coordinates[gene]], s=area, marker='^' if is_reg else 'o',
                                         c=ink, edgecolors='#354147', linewidths=.44, zorder=3)
                        art.set_gid(nodeid)
                        label(xpos + (-7. if is_reg else 7.), coordinates[gene], symbol + mark, 7.15,
                              ha='right' if is_reg else 'left', fontstyle='italic', zorder=4).set_gid(nodeid + '_label')
                        nodes.append({'svg_id': nodeid, 'cell_type': model, 'target_direction': direction, 'role': role,
                                      'gene': gene, 'display_symbol': symbol, 'mark': mark,
                                      'matched_q': row.get('Adjusted_P_matched', ''), 'ppr_score': row.get('Observed_score', ''),
                                      'target_pillar': '' if is_reg else GROUP.get((model, gene), 'Unassigned'),
                                      'x_pt': xpos, 'y_pt': coordinates[gene], 'marker_size_pt2': area})

        base = ystarts['down'] + sizes['down'] + 15.
        ax.plot([10, width - 10], [base - 3, base - 3], color='#b5bec1', lw=.48)
        ax.scatter([14], [base + 7], marker='^', s=35, c='#828e93', edgecolors='#354147', linewidths=.45)
        label(22, base + 7, 'Regulator (area scales with PPR score)', 7.15)
        ax.scatter([186, 272], [base + 7] * 2, s=32, c=[PIGMENT['up'], PIGMENT['down']],
                   edgecolors='#354147', linewidths=.45)
        label(193, base + 7, 'Higher target', 7.15)
        label(279, base + 7, 'Lower target', 7.15)
        label(10, base + 21, 'Target group', 7.15, fontweight='bold')
        for x, group, name in [(64, 'I', 'I  Identity / replication'), (180, 'II', 'II  Jun / Junb group'),
                                (294, 'III', 'III  Inflammatory / myeloid'), (433, 'Unassigned', 'Unassigned')]:
            ink, style = STYLES[group]
            ax.plot([x, x + 10], [base + 21] * 2, color=ink, lw=1, linestyle=style)
            label(x + 13, base + 21, name, 6.8)
        label(10, base + 35, 'Arrows show direct prior-network links from regulators to targets. Target directions refer to the young-to-old axis.', 7.)
        label(10, base + 47, '*  Enrichment against matched random gene sets, BH q ≤ 0.05 within this cell type and target direction.', 7.)
        fig.savefig(out / files[0], format='pdf', metadata={'Title': 'Figure 6. Directed GeroNetworks', 'CreationDate': None})
        fig.savefig(out / files[1], format='svg', metadata={'Title': 'Figure 6. Directed GeroNetworks', 'Date': None})
        fig.clear()

    _write_csv(out / files[2], PLOT_EDGE_FIELDS, drawn_edges)
    _write_csv(out / files[3], PLOT_NODE_FIELDS, nodes)
    # Verify the saved vector graphic against the edge and node inventories.
    svg_ids = Counter(e.attrib["id"] for e in ET.parse(out / files[1]).iter() if "id" in e.attrib)
    expected_ids = [row["svg_id"] for row in drawn_edges + nodes]
    if len(expected_ids) != len(set(expected_ids)) or any(svg_ids[key] != 1 for key in expected_ids):
        raise ValueError("Rendered SVG does not contain exactly one element for each edge and role node.")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    audit = {'files': files, 'source_sha256': {f: digest(run_dir / f) for f in ('direct_links.csv', 'figure_regulator_marks.csv')},
             'output_sha256': {f: digest(out / f) for f in files[:-1]}, 'panels': panels,
             'edge_count': len(drawn_edges), 'drawn_role_nodes': len(nodes), 'final_regulator_entries': len(marks),
             'source_pillar_table': 'Main manuscript, tab:forward_reverse_pillars (cell-specific target membership)',
             'target_group_edge_counts': dict(Counter(e['target_pillar'] for e in drawn_edges)),
             'unassigned_targets': sorted({(n['cell_type'], n['gene']) for n in nodes if n['target_pillar'] == 'Unassigned'}),
             'marked_regulator_entries': [{'cell_type': m, 'target_direction': d, 'regulator': g,
                                           'q': r['Adjusted_P_matched'], 'drawn': r['Drawn_in_network'] == 'yes'}
                                          for (m, d, g), r in sorted(marks.items()) if r['Mark']],
             'source_score_for_largest_triangle': max_score if edges else None,
             'coordinates': 'Points from upper left. A gene can have both roles. Groups without an explicit assignment remain unassigned.'}
    audit['cell_type_tables'] = _write_cell_type_tables(out, nodes, drawn_edges)
    (out / files[4]).write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return audit
