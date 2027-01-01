"""Read-only, reviewer-scoped reporting. No fitting, new metrics, or plots.

Reuses the existing female report verifier/aggregation and metric filename map.
Source excerpts are NOT certified historical runtime settings.
"""
from __future__ import annotations

import ast
import itertools
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from figures import research_geroengine_figures_female_adapter as adapter

COHORTS = ['microglia', 'hsc']
ARMS = ['male_only', 'young_female_inclusive', 'female_only_lopo']
# Only already-implemented metrics. None of the prediction-only variances gets a
# preferred direction or a method-win tally.
BASE_METRICS = {
    'r_square': {
        'pearson_squared': ('observed_old', 'higher', {'VAE':'r2_vae','PCA':'r2_pca','ALS':'r2_ls'}),
        'shift_pearson': ('observed_old_change', 'higher', {'VAE':'r_shift_vae','PCA':'r_shift_pca','ALS':'r_shift_ls'}),
    },
    'mmd': {
        'mmd_legacy': ('observed_old_adaptive_kernel', 'lower', {'VAE':'mmd_vae_vs_noised','PCA':'mmd_pca_vs_noised','ALS':'mmd_ls_vs_noised','Identity':'mmd_base_vs_noised'}),
        'mmd_reconstructed_ref': ('checkpoint_reconstructed_old_adaptive_kernel', 'lower', {'VAE':'mmd_vae_vs_denoised','PCA':'mmd_pca_vs_denoised','ALS':'mmd_ls_vs_denoised','Identity':'mmd_base_vs_denoised'}),
    },
    'variance': {
        'output_variance': ('prediction_only', 'none', {'VAE':'mean_of_old_pred_gene_variances_vae','PCA':'mean_of_old_pred_gene_variances_pca','ALS':'mean_of_old_pred_gene_variances_ls'}),
        'shift_variance': ('prediction_minus_source_only', 'none', {'VAE':'mean_of_gene_shift_variances_vae','PCA':'mean_of_gene_shift_variances_pca','ALS':'mean_of_gene_shift_variances_ls'}),
    },
    'gene_gene_cor': {
        'gene_gene_correlation': ('observed_old', 'higher', {'VAE':'gg_cor_vae','PCA':'gg_cor_pca','ALS':'gg_cor_als'}),
    },
}
SOURCE_FILES = [
    'research_geroengine_data.py', 'research_geroengine_stats.py',
    'gene_selection/research_geroengine_gene_selection_base.py',
    'gene_selection/research_geroengine_gene_selection_run.py',
    'inference/research_geroengine_inference_base.py',
    'inference/research_geroengine_inference_run.py',
    'gero_regulators/research_geroengine_gero_regulators_config.py',
    'gero_regulators/research_geroengine_gero_regulators_base.py',
    'gero_regulators/research_geroengine_gero_regulators_run.py',
    'gero_targets/research_geroengine_gero_targets_config.py',
    'gero_targets/research_geroengine_gero_targets_base.py',
    'gero_targets/research_geroengine_gero_targets_run.py',
    'gero_networks/research_geroengine_gero_networks_config.py',
    'gero_networks/research_geroengine_gero_networks_run.py',
]
TOPICS = {
    'QC_statistic_and_count_layer': r'\bmad\b|mean_absolute|median_absolute|layers\[|highly_variable_genes|normalize_total|log1p',
    'metric_definition_and_kernel': r'calc_r_square|pearsonr|calculate_r_shift|compute_mmd|median\(xy\)|sigma\s*=',
    'original_OOD_scaling_and_pooling': r'5\s*/\s*7|18\s*-\s*3|scale_factor|delta_latent|test_old_18m|old_mice_18m|target_18m',
    'network_resource_and_edge_direction': r'dorothea|omnipath|regulon|\.reverse\(|DiGraph|weight=',
    'PPR_restart_dangling_and_convergence': r'pagerank|personalization|dangling|\btol\s*=|max_iter',
    'elbow_and_filter_rules': r'KneeLocator|knee|elbow|out_degree|path_length|min_coverage|threshold|cutoff',
    'ORA_background_library_correction': r'enrichr|gene_sets|background|organism|adjusted|fdr|benjamini',
}
SECRET = re.compile(r'password|passwd|secret|token|credential|api_key|server_pw', re.I)


def setting(value, name, boolean='False'):
    if type(value) is not str:
        raise ValueError(name + ' must remain a string.')
    if boolean == 'True' and value not in ('True', 'False'):
        raise ValueError(name + ' must be a True/False string.')
    return value


def is_within(path, root):
    try:
        path.relative_to(root)
        return 'True'
    except ValueError:
        return 'False'


def validate_config(config):
    if (config.mode_main != ['figures', 'reviewer_evidence'] or config.mode != 'figures'
            or config.mode_main_joined != '__'.join(config.mode_main)
            or config.mode_run != [''] or config.mode_run_joined != ''):
        raise ValueError('Expected figures / reviewer_evidence routing with __ joins.')
    app = config.app
    for field in ('reviewer_base_summary', 'reviewer_method_evidence'):
        setting(getattr(app, field), field, 'True')
    root = Path(setting(app.reviewer_completed_dir, 'reviewer_completed_dir')).expanduser()
    if not root.is_absolute() or not root.is_dir():
        raise ValueError('Completed female-result directory must exist at an absolute runtime path.')
    base = {}
    if app.reviewer_base_summary == 'True':
        for c in COHORTS:
            value = setting(getattr(app, c + '_main_dir'), c + '_main_dir')
            p = Path(value).expanduser()
            if not p.is_absolute() or not p.is_dir():
                raise ValueError('Original base directory missing: ' + value +
                                 '. Do not substitute inference__female_transfer/male_only.')
            if 'female_transfer' in str(p):
                raise ValueError('Female-transfer male_only is not the original male benchmark.')
            base[c] = p.resolve()
    expected = setting(app.reviewer_expected_folds, 'reviewer_expected_folds')
    if not expected.isdigit() or int(expected) < 2:
        raise ValueError('reviewer_expected_folds must be an integer string >= 2.')
    records = ast.literal_eval(setting(app.reviewer_run_records, 'reviewer_run_records'))
    if not isinstance(records, list) or any(type(x) is not str for x in records):
        raise ValueError('reviewer_run_records must be a list-of-paths string.')
    record_paths = []
    for value in records:
        p = Path(value).expanduser()
        if not p.is_absolute() or not p.is_file() or p.suffix.lower() not in ('.json', '.txt', '.out', '.log'):
            raise ValueError('Explicit historical run record missing or unsupported: ' + value)
        if p.stat().st_size > 4 * 1024 * 1024:
            raise ValueError('Run-record file exceeds the 4 MiB safety limit: ' + value)
        record_paths.append(p.resolve())
    output = Path(setting(config.output_dir, 'output_dir')).expanduser()
    if not output.is_absolute():
        raise ValueError('output_dir must be absolute.')
    output = output.resolve()
    for inp in [root.resolve(), *base.values(), Path(__file__).resolve().parents[1], *record_paths]:
        if is_within(output, inp) == 'True' or is_within(inp, output) == 'True':
            raise ValueError('Output overlaps a source/result: ' + str(inp))
    # Parent router may have created an empty directory; no existing data is reused.
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError('Use a new runtime output directory: ' + str(output))
    return root.resolve(), base, record_paths, output


def read_tracked(path, tracked):
    path = Path(path)
    before = adapter.sha256(path)
    text = path.read_text(encoding='utf-8')
    if adapter.sha256(path) != before:
        raise RuntimeError('Input changed while reading: ' + str(path))
    tracked[str(path)] = before
    return text


def load_base_tables(command, base_roots, expected_folds, tracked):
    """Reuse original filename mapping; join only by recorded fold + mouse IDs."""
    # build_metric_data_paths() is inherited, rather than another filename mapper.
    pieces, inventory, raw_tables = [], [], {}
    required_ids = ['fold', 'test_old', 'test_young']
    for cohort, root in base_roots.items():
        cell = 'Microglia' if cohort == 'microglia' else 'HSC'
        anchor = None
        for metric_file, definitions in BASE_METRICS.items():
            path = Path(command.build_metric_data_paths(metric_file)[cell]['Main (24m)'])
            if path.parent.resolve() != root:
                raise ValueError('Inherited original path mapping mismatch: ' + str(path))
            if not path.is_file():
                raise FileNotFoundError('Expected original metric export: ' + str(path))
            text = read_tracked(path, tracked)
            import io
            frame = pd.read_csv(io.StringIO(text), dtype={'fold':str, 'test_old':str, 'test_young':str})
            names = [str(c).strip().lower() for c in frame.columns]
            if len(names) != len(set(names)):
                raise ValueError('Ambiguous column names: ' + str(path))
            frame.columns = names
            if not set(required_ids).issubset(frame.columns):
                raise ValueError('Original fold/donor identity columns missing: ' + str(path))
            if frame[required_ids].isna().any().any():
                raise ValueError('Missing donor/fold identity: ' + str(path))
            for column in required_ids:
                frame[column] = frame[column].astype(str)
            if not frame.fold.str.fullmatch(r'\d+').all():
                raise ValueError('Noninteger fold labels: ' + str(path))
            frame['fold'] = frame.fold.map(lambda x: str(int(x)))
            if frame.fold.duplicated().any() or frame.duplicated(['test_old','test_young']).any():
                raise ValueError('Repeated original fold or donor pair: ' + str(path))
            if len(frame) != int(expected_folds):
                raise ValueError('Original fold count differs from declared value: ' + str(path))
            if (not frame.test_young.str.fullmatch(r'3_[^_]+_M').all()
                    or not frame.test_old.str.fullmatch(r'24_[^_]+_M').all()):
                raise ValueError('Expected original male 3/24-month identities, not another task.')
            pairs = set(zip(frame.test_old,frame.test_young))
            if pairs != set(itertools.product(frame.test_old.unique(),frame.test_young.unique())):
                raise ValueError('Original exhaustive old/young holdout grid is incomplete.')
            ids = frame[required_ids].sort_values('fold').reset_index(drop=True)
            if anchor is None:
                anchor = ids
            else:
                pd.testing.assert_frame_equal(anchor,ids)
            raw_tables[(cohort,metric_file)] = frame
            inventory.append({'cohort':cohort,'file':str(path),'sha256':tracked[str(path)],
                'rows':len(frame),'young_mice':frame.test_young.nunique(),
                'old_mice':frame.test_old.nunique(),'identity':'recorded male 3/24-month holdout pairs',
                'provenance':'Fingerprint at this read; no historical lock was supplied for this base CSV',
                'clamp_scope':'Declared original clamped run; CSV alone does not certify historical runtime flags'})
            for metric,(ref,direction,cols) in definitions.items():
                for method,col in cols.items():
                    if col not in frame:
                        raise ValueError('Original metric column missing: ' + col + ' in ' + str(path))
                    score = pd.to_numeric(frame[col], errors='raise')
                    if np.isinf(score.to_numpy(float)).any():
                        raise ValueError('Infinite score: ' + str(path))
                    part=frame[required_ids].copy()
                    part['cohort']=cohort;part['metric']=metric;part['reference']=ref
                    part['preferred_direction']=direction;part['method']=method
                    part['score']=score;part['source_file']=str(path)
                    part['source_column']=col
                    pieces.append(part)
    cols = required_ids+['cohort','metric','reference','preferred_direction','method','score','source_file','source_column']
    return (pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame(columns=cols),
            pd.DataFrame(inventory),raw_tables)


def describe_base(data):
    """Descriptive B1 only: no B2 correlations, significance tests, or win tally."""
    keys=['cohort','metric','reference','preferred_direction','method']
    if data.empty:
        return (pd.DataFrame(columns=keys+['mean','sd','n_finite']),
                pd.DataFrame(columns=['cohort','fold','test_old','test_young','metric','comparator','vae_minus_comparator']),
                pd.DataFrame(columns=['cohort','metric','comparator','n_finite','mean_difference']))
    summary=data.groupby(keys,dropna=False,observed=True).agg(mean=('score','mean'),
        sd=('score','std'),n_finite=('score','count'),n_rows=('score','size'),
        old_mice=('test_old','nunique'),young_mice=('test_young','nunique')).reset_index()
    summary['unit']='overlapping original LOPO pairs; SD is descriptive, not a confidence interval'
    pairrows=[]
    for comparator in ('PCA','ALS'):
        select=data[data.preferred_direction!='none']
        pkeys=['cohort','fold','test_old','test_young','metric','reference','preferred_direction']
        joint=select[select.method=='VAE'][pkeys+['score']].merge(
            select[select.method==comparator][pkeys+['score']],on=pkeys,
            suffixes=('_vae','_comparator'),validate='one_to_one',how='outer',indicator=True)
        if set(joint['_merge']) != {'both'}:
            raise ValueError('Unpaired original algorithm comparisons.')
        joint=joint.drop(columns=['_merge'])
        joint['comparator']=comparator
        joint['vae_minus_comparator']=joint.score_vae-joint.score_comparator
        pairrows.append(joint)
    pairs=pd.concat(pairrows,ignore_index=True)
    counts=[]
    for key,g in pairs.groupby(['cohort','metric','reference','preferred_direction','comparator'],observed=True):
        delta=g.vae_minus_comparator
        finite=delta[np.isfinite(delta)]
        counts.append(dict(zip(['cohort','metric','reference','preferred_direction','comparator'],key),
            mean_difference=finite.mean(),median_difference=finite.median(),n_pairs=len(g),
            n_finite=len(finite),n_missing=len(g)-len(finite),n_negative=int((finite<0).sum()),
            n_positive=int((finite>0).sum()),n_exact_ties=int((finite==0).sum()),
            unit='dependent holdout comparisons; not animal replication or a binomial test'))
    return summary,pairs,pd.DataFrame(counts)


def source_excerpts(project_root,run_records,tracked):
    """Bounded text lookup only. Never execute source, import networks, or infer values."""
    rows=[]; inventory=[]; blocks=[]
    selected=[(Path(project_root)/rel, 'CURRENT_SOURCE_NOT_RUNTIME_PROOF') for rel in SOURCE_FILES]
    selected += [(p,'USER_SELECTED_RECORD_REQUIRES_RUN_LINKAGE') for p in run_records]
    for path,kind in selected:
        if not path.is_file():
            inventory.append({'path':str(path),'status':'MISSING','kind':kind})
            continue
        text=read_tracked(path,tracked)
        if path.suffix=='.py':
            ast.parse(text,filename=str(path))  # Syntax only; no import or execution.
        lines=text.splitlines()
        inventory.append({'path':str(path),'status':'READ','kind':kind,'sha256':tracked[str(path)]})
        for topic,pattern in TOPICS.items():
            found=[i for i,line in enumerate(lines) if re.search(pattern,line,re.I) and not SECRET.search(line)]
            for i in found:
                start,end=max(0,i-2),min(len(lines),i+3)
                snippet='\n'.join(f'{j+1}: '+('[REDACTED]' if SECRET.search(lines[j]) else lines[j]) for j in range(start,end))
                rows.append({'topic':topic,'path':str(path),'line':i+1,'kind':kind,
                             'matched_text':lines[i].strip(),'historical_value_verified':'False'})
                blocks.append(f'## {topic} | {path.name}:{i+1}\nEvidence level: {kind}\n```text\n{snippet}\n```\n')
    table=pd.DataFrame(rows,columns=['topic','path','line','kind','matched_text','historical_value_verified'])
    coverage=[]
    for topic in TOPICS:
        s=table[table.topic==topic]
        coverage.append({'topic':topic,'source_matches':len(s),
            'status':'EXCERPTS_AVAILABLE_NOT_EXECUTION_CERTIFIED' if len(s) else 'NO_MATCH_NEEDS_SOURCE',
            'required_action':'Link exact run/config/resource version before stating executed values in Methods'})
    return table,pd.DataFrame(inventory),pd.DataFrame(coverage),'\n'.join(blocks)


def action_register():
    # Scope decisions, not automatically verified completion claims.
    return pd.DataFrame([
        ('R1-major-1','Keep A/B/C methods, data coverage and all relevant controls; identify partial inclusive training accurately.','Existing results + writing','No new models'),
        ('R1-major-2','Explain individual panels of original Figures 3 and 5 in Results.','Writing/figure cross-references','No computation'),
        ('R1-major-3','Restrict Pillar I recovery interpretation to the displayed HSC support; check microglial Pillar II wording.','Writing/table consistency','No new target discovery'),
        ('R1-major-4','Replace decoder necessity, causal drivers and biological rejuvenation claims not isolated by the experiment.','Writing','No new causal experiment'),
        ('R1-minor-1-3','Promote age/sex results; legible fonts and consistent table labels.','Existing renderers/layout','No new figure implementation'),
        ('R2-Methods/Results3','Document network edges, PPR conventions, actual filters/resource versions and enrichment call.','Current-source excerpt lookup + historical-record confirmation','No defaults substituted for runtime'),
        ('R2-accessibility','Retain formal method, add short definitions and toy tutorial callouts.','Writing/tutorial polishing','No broad methodological rewrite'),
        ('Critical-tutorial','Correct the demonstrated inconsistent PPR toy fixed point in the affected tutorial version.','Toy arithmetic and diagram version check','Not evidence of a biological network bug'),
        ('Critical-metric','Ensure squared Pearson implementation, age scaling and mean-log contrast labels agree across text/tutorial/plots.','Definition/source check','Do not change existing score values'),
        ('Critical-inference','Disclose overlapping folds, two older female targets, model-conditioned references and adaptive kernel.','Reporting','No p-values added here'),
        ('Conditional-targets','Use model-output-change wording unless incremental-displacement attribution is measured.','Claim narrowing, or one targeted check only if needed','Not automatically scheduled'),
    ],columns=['review_link','action','work_type','boundary'])


def write_report(output,base_summary,base_counts,female_summary,method_coverage,scope):
    def md(frame):
        if frame.empty:return '_Not executed or no supported rows._\n'
        head='| '+' | '.join(map(str,frame.columns))+' |\n|'+'|'.join(['---']*len(frame.columns))+'|\n'
        return head+'\n'.join('| '+' | '.join((f'{x:.6g}' if isinstance(x,float) else str(x)).replace('|','/') for x in row)+' |' for row in frame.itertuples(index=False,name=None))+'\n'
    original=base_summary[base_summary.metric.isin(['pearson_squared','shift_pearson','mmd_legacy','mmd_reconstructed_ref'])] if not base_summary.empty else base_summary
    show=['cohort','metric','method','mean','sd','n_finite']
    fcols=['cohort','arm','method','pearson_squared__mean','shift_pearson__mean','mmd_legacy__mean','mmd_reconstructed_ref__mean']
    female=female_summary[female_summary.method.isin(['vae','pca','als'])][fcols]
    text='# Reviewer-focused existing-evidence report\n\n'
    text+='This is an internal reporting pass, not a new experiment or a submission-ready certification. No model fitting, new MMD, metric-correlation study, vector swapping, or figures were run.\n\n'
    text+='## Original primary male benchmark\n\n'+md(original[show] if not original.empty else original)
    text+='Paired differences and sign counts are in base_paired_differences.csv and base_pair_summary.csv. Never count overlapping folds as independent mice or aggregate metric wins into one ranking. Prediction-only variances have no preferred direction.\n\n'
    text+='## Existing female follow-up\n\n'+md(female)
    text+='Compare each metric separately, retaining the linear comparators. A/B and C differ in age interval and female-state exposure. Reconstructed targets are checkpoint-conditioned, and legacy MMD has prediction-dependent adaptive bandwidth. Neither lower own-reference MMD nor higher correlation alone establishes model necessity.\n\n'
    text+='## Methods evidence\n\n'+md(method_coverage)
    text+='These are current source excerpts or user-selected record candidates. They do not certify historical settings. Match run identifiers and resource versions before filling the manuscript. No arbitrary logs, raw H5ADs, networks or checkpoints were scanned.\n\n'
    text+='## Scope and stopping rule\n\nAddress reviewer comments and known errors. Keep the completed female analyses. Defer pooled training, representation/vector crossing, B2 metric-agreement analysis, common-kernel re-evaluation, and target re-discovery unless a retained claim cannot be supported honestly without a specific check. A confirmed computational error must be fixed even when this adds work.\n\n'
    text+='No manuscript edits or reviewer-response completion claims were made. Use reviewer_actions.csv for manual reconciliation of the actual manuscript, tutorial and response versions.\n'
    (Path(output)/'REPORT.md').write_text(text,encoding='utf-8')
    adapter.write_json(Path(output)/'scope.json',scope)
