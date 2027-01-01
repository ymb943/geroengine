"""Clamped-only S8/S9-style plots of locked, completed female-transfer results.

No fitting, checkpoint restoration, new aging predictions, MMD recalculation,
latent-vector comparison, or test-set calibration. The optional illustration
stage calls the existing ManifoldFigure.compute_embeddings for display PCA.
"""
from __future__ import annotations
import ast
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from model_train.research_geroengine_model_train_female_support import PREDICTION_METHODS, select_prediction_methods

ARMS = ['male_only', 'young_female_inclusive', 'female_only_lopo']
METHODS = ['vae', 'pca', 'als']
CONTROLS = ['vae', 'identity', 'pca', 'als']
METRICS = ['mean_rmse','pearson_squared','shift_pearson','mmd_legacy',
           'output_variance','shift_variance','gene_gene_correlation']
LABELS = {'male_only':'Male-only training',
          'young_female_inclusive':'Male + young-female training',
          'female_only_lopo':'Female-only training'}
TASKS = {'male_only':'Male 3/24 m; male-derived vector scaled by 5/7',
         'young_female_inclusive':'Male 3/24 m + female 3 m; male-derived vector scaled by 5/7',
         'female_only_lopo':'Female 3/18 m; female donor-pair holdout; vector scale 1'}
COHORTS = {'microglia':'Microglia','hsc':'HSC'}
# Matched to the uploaded original FigureGeneratorBase palette, not new scores.
PALETTE = {'vae':'#1b9e77','pca':'#377eb8','als':'#ff7f00',
           'identity':'#dedede','old_reference':'#888888'}
METHOD_LABELS = {'vae':'VAE','pca':'PCA','als':'ALS','identity':'Young input',
                 'old_reference':'Observed old'}
REQUIRED = ['report_summary.json','review_context.json','source_files_sha256.json',
            'run_status.csv','target_donor_metrics.csv','descriptive_summary.csv',
            'seed_source_target_metrics.csv']


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def clean(value):
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(x) for x in value]
    if isinstance(value,np.generic): return clean(value.item())
    if isinstance(value,Path): return str(value)
    if isinstance(value,float) and not np.isfinite(value): return None
    return value


def write_json(path,value):
    Path(path).write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def literal_list(value,name,allowed=None):
    if not isinstance(value,str): raise ValueError(name+' must be a string containing a list.')
    obj=ast.literal_eval(value)
    if not isinstance(obj,list) or not obj or any(not isinstance(x,str) or not x for x in obj):
        raise ValueError(name+' must contain a nonempty list of strings.')
    if len(obj)!=len(set(obj)): raise ValueError(name+' has duplicates.')
    if allowed is not None and any(x not in allowed for x in obj): raise ValueError('Unsupported '+name)
    return obj


def safe_child(root,relative):
    p=Path(relative)
    if p.is_absolute() or '..' in p.parts: raise ValueError('Unsafe relative path: '+str(relative))
    r=Path(root).resolve(); path=(r/p).resolve()
    if path==r or r not in path.parents: raise ValueError('Path escapes source root.')
    return path


def read_csv(path):
    return pd.read_csv(path,dtype={'clamp':str,'young_input_seen':str},float_precision='round_trip')


def validate_config(config):
    a=config.app
    if config.mode!='figures' or config.mode_main!=['figures','female_transfer_s8s9']:
        raise ValueError('Expected figures/female_transfer_s8s9 routing.')
    if config.mode_main_joined!='__'.join(config.mode_main) or config.mode_run_joined!='__'.join(config.mode_run):
        raise ValueError('Routing joins must use __.')
    if not isinstance(config.time_label,str) or not config.time_label: raise ValueError('Missing runtime time_label.')
    cohorts=literal_list(a.female_s8s9_cohorts,'cohorts',COHORTS)
    arms=literal_list(a.female_s8s9_arms,'arms',ARMS)
    targets=literal_list(a.female_s8s9_example_targets,'example targets')
    for name in ['female_s8s9_examples','female_s8s9_make_figures']:
        if type(getattr(a,name)) is not str or getattr(a,name) not in ('True','False'): raise ValueError(name+' must be True/False string.')
    if a.female_s8s9_clamp!='True': raise ValueError('This action is clamped-only. No automatic switch to unclamped results.')
    for name in ['female_s8s9_example_seed','female_s8s9_dpi','female_s8s9_csv_chunksize']:
        v=getattr(a,name)
        if type(v) is not str or not v.isdigit(): raise ValueError(name+' must be an integer string.')
    if int(a.female_s8s9_dpi)<100 or int(a.female_s8s9_csv_chunksize)<1: raise ValueError('Invalid DPI/chunk size.')
    if not a.female_s8s9_example_source or '/' in a.female_s8s9_example_source: raise ValueError('Invalid example donor.')
    roots={'review':Path(a.female_s8s9_review_dir)}
    if a.female_s8s9_examples=='True':
        for c in cohorts: roots[c]=Path(getattr(a,'female_s8s9_'+c+'_dir'))
    for name,p in roots.items():
        if not p.is_absolute() or not p.is_dir(): raise ValueError('Existing absolute input directory required: '+name+': '+str(p))
    out=Path(config.output_dir)
    if not out.is_absolute(): raise ValueError('output_dir must be absolute.')
    out=out.resolve()
    for p in roots.values():
        p=p.resolve()
        if out==p or p in out.parents or out in p.parents: raise ValueError('Output/source overlap.')
    if out.exists() and any(out.iterdir()): raise ValueError('Output directory must be new/empty.')
    return {k:p.resolve() for k,p in roots.items()},cohorts,arms,targets,out


def verify_review(root,tracked):
    lock_path=Path(root)/'REVIEW_LOCK.json'; lock=load_json(lock_path)
    if not isinstance(lock,dict) or any(n not in lock for n in REQUIRED): raise ValueError('Incomplete review lock.')
    tracked[str(lock_path)]=sha256(lock_path); rows=[]
    # Verify ALL files listed in this compact review, including archived figures.
    # Verification of an old unclamped figure is not its use in the new analysis.
    for name,wanted in lock.items():
        path=safe_child(root,name)
        if not path.is_file(): raise FileNotFoundError('Missing locked review artifact: '+str(path))
        actual=sha256(path)
        if actual!=wanted: raise ValueError('Changed review artifact: '+str(path))
        tracked[str(path)]=actual;rows.append({'relative_path':name,'sha256':actual,'status':'MATCH'})
    summary=load_json(Path(root)/'report_summary.json')
    if summary.get('status') not in ('REVIEWED_WITH_EXPRESSION_DIAGNOSTICS', 'REVIEWED_TABLES_ONLY'): raise ValueError('A completed review is required.')
    return summary,pd.DataFrame(rows)


def compare_frames(expected,actual,keys,values,label):
    if expected.duplicated(keys).any() or actual.duplicated(keys).any(): raise ValueError('Duplicate keys: '+label)
    e=expected.set_index(keys).sort_index();a=actual.set_index(keys).sort_index()
    if not e.index.equals(a.index): raise ValueError('Index/coverage mismatch: '+label)
    x=e[values].to_numpy(float); y=a[values].to_numpy(float)
    if not np.allclose(x,y,rtol=1e-10,atol=1e-12,equal_nan=True): raise ValueError('Numeric mismatch: '+label)
    finite=np.isfinite(x)&np.isfinite(y)
    return {'table':label,'rows':len(e),'finite_values':int(finite.sum()),
            'max_abs_difference':float(np.abs(x[finite]-y[finite]).max()) if finite.any() else 0.0}


def load_clamped_tables(root,cohorts,arms):
    frames={n:read_csv(Path(root)/(n+'.csv')) for n in ['target_donor_metrics','descriptive_summary','seed_source_target_metrics']}
    scope=[]
    for name,d in list(frames.items()):
        if 'clamp' not in d: continue
        if not set(d['clamp']).issubset({'True','False'}): raise ValueError('Nonliteral clamp label: '+name)
        filtered=select_prediction_methods(d[d['clamp'].eq('True')&d.cohort.isin(cohorts)&d.arm.isin(arms)], name)
        if filtered.empty: raise ValueError('No clamped rows: '+name)
        scope.append({'table':name,'source_rows':len(d),'clamped_selected_rows':len(filtered)})
        frames[name]=filtered
    seed=frames['seed_source_target_metrics']
    if not set(METHODS+['identity']).issubset(set(seed.method)): raise ValueError('Missing baseline/control method.')
    required_keys=['cohort','arm','method','Target_Old_Female','Input_Young_Female','seed']
    if seed.duplicated(required_keys).any(): raise ValueError('Duplicate seed/source/target rows.')
    for (c,arm),group in seed.groupby(['cohort','arm'],observed=True):
        if c not in cohorts or arm not in arms: raise ValueError('Unexpected scope.')
        if len(group.Target_Old_Female.unique())<2: raise ValueError('Fewer than two target donors in displayed summary.')
    if set(seed.cohort)!=set(cohorts) or set(seed.arm)!=set(arms): raise ValueError('Requested cohort/arm absent.')
    avg=seed.groupby([k for k in required_keys if k!='seed'],observed=True)[METRICS].mean().reset_index()
    donors=avg.groupby(['cohort','arm','method','Target_Old_Female'],observed=True)[METRICS].mean().reset_index()
    donors['clamp']='True'
    check1=compare_frames(donors,frames['target_donor_metrics'],['cohort','arm','method','Target_Old_Female','clamp'],METRICS,'target_donor_metrics')
    desc=donors.groupby(['cohort','arm','method','clamp'],observed=True)[METRICS].agg(['mean','std','count'])
    desc.columns=['__'.join(x) for x in desc.columns];desc=desc.reset_index()
    check2=compare_frames(desc,frames['descriptive_summary'],['cohort','arm','method','clamp'],[c for c in desc if '__' in c],'descriptive_summary')
    # Reject incomplete method/target Cartesian grids instead of silent omissions.
    for c in cohorts:
        for arm in arms:
            g=donors[donors.cohort.eq(c)&donors.arm.eq(arm)]
            targets=set(g.Target_Old_Female)
            for m in METHODS+['identity']:
                if set(g[g.method.eq(m)].Target_Old_Female)!=targets or len(targets)<2: raise ValueError('Incomplete method/target grid.')
    frames['target_donor_metrics']=donors;frames['descriptive_summary']=desc
    return frames,pd.DataFrame(scope),pd.DataFrame([check1,check2])





def panel_coverage(examples):
    rows=[('A','Mean-state accuracy','pearson_squared','AVAILABLE','Original Pearson r squared, not 1-SSE/SST.'),
          ('B','Directional trajectory alignment','shift_pearson','AVAILABLE','Original mean-expression shift Pearson r.'),
          ('C','Gene-wise expression variance','output_variance','AVAILABLE','Descriptive variance; reduced variance alone is not validated technical denoising.'),
          ('D','Gene-wise shift variance','shift_variance','AVAILABLE','Original shift variance; not a standalone heterogeneity-preservation score.'),
          ('E','Regulatory correlation preservation','gene_gene_correlation','NOT_CALCULATED','Original inference explicitly did not calculate this metric; not replaced by shift correlation.'),
          ('F','Latent GeroVector alignment','latent_cosine','NOT_CALCULATED','Expression displacement/residual cosine is a different quantity and is not substituted.'),
          ('G-left','MMD to observed old reference','mmd_legacy','AVAILABLE','Original stored adaptive MMD; not recomputed here.'),
          ('G-right','MMD to VAE-reconstructed old reference','mmd_reconstructed','NOT_CALCULATED','Not present in these inference outputs; observed-target values are not reused.'),
          ('H','Representative mean-expression scatter','saved_expression','SERVER_INPUT_REQUIRED' if examples=='True' else 'NOT_REQUESTED','Both old targets; source 3_39_F and seed 42 by declared identifiers, not score.'),
          ('I','Representative 2D PCA projection','saved_expression','SERVER_INPUT_REQUIRED' if examples=='True' else 'NOT_REQUESTED','Original joint display-PCA helper; visualization, not model-training PCA.')]
    return pd.DataFrame(rows,columns=['original_S9_panel','title','metric','status','note'])


def verify_native_helper(project_root,tracked):
    lock=load_json(Path(__file__).parent/'resources'/'female_s8s9_source_lock.json')
    rows=[]
    for rel,wanted in lock['sources'].items():
        p=safe_child(project_root,rel)
        if not p.is_file() or sha256(p)!=wanted: raise ValueError('Original plotting helper changed: '+str(p))
        tracked[str(p)]=wanted;rows.append({'path':str(p),'sha256':wanted,'status':'MATCH'})
    return rows


def prepare_examples(roots,cohorts,arms,targets,app,tracked,review_root):
    context=load_json(Path(review_root)/'review_context.json')['settings']
    known=load_json(Path(review_root)/'source_files_sha256.json');rows=[];inputs={}
    for c in cohorts:
        root=roots[c];lockpath=root/'REPORT_LOCK.json';lock=load_json(lockpath)
        original=context['female_review_'+c+'_dir']
        for name in ['REPORT_LOCK.json','long_metrics.csv','pair_manifest.csv','run_summary.json']:
            path=root/name;actual=sha256(path)
            if known.get(str(Path(original)/name))!=actual: raise ValueError('Inference input does not match reviewed run: '+name)
            if name!='REPORT_LOCK.json' and lock.get(name)!=actual: raise ValueError('Inference lock discrepancy.')
            tracked[str(path)]=actual
        metrics=read_csv(root/'long_metrics.csv'); metrics=metrics[metrics.clamp.eq('True')]
        manifest=read_csv(root/'pair_manifest.csv'); manifest=manifest[manifest.clamp.eq('True')]
        if set(manifest.Target_Old_Female)!=set(targets): raise ValueError('Show every older target; requested list does not cover this cohort.')
        inputs[c]={'root':root,'lock':lock,'metrics':metrics}
        for arm in arms:
            for target in targets:
                q=manifest[(manifest.arm==arm)&(manifest.seed==int(app.female_s8s9_example_seed))&
                    (manifest.Input_Young_Female==app.female_s8s9_example_source)&(manifest.Target_Old_Female==target)]
                if q.empty: raise ValueError('Requested deterministic example is absent; no automatic substitution.')
                row=q.sort_values(['pair_index','job_id','pair_number']).iloc[0].to_dict()
                rows.append({**row,'cohort':c,'selection_rule':'specified source, target and seed; smallest compatible training pair_index',
                    'candidate_jobs':len(q)})
    return pd.DataFrame(rows),inputs


def read_expression(path,expected_hash,tracked,chunk):
    if not Path(path).is_file(): raise FileNotFoundError(str(path))
    actual=sha256(path)
    if actual!=expected_hash: raise ValueError('Expression hash mismatch: '+str(path))
    tracked[str(path)]=actual
    with Path(path).open(newline='') as f: genes=next(csv.reader(f))[1:]
    if not genes or any(not g for g in genes) or len(genes)!=len(set(genes)): raise ValueError('Invalid ordered genes.')
    blocks=[];ids=[]
    for frame in pd.read_csv(path,index_col=0,chunksize=chunk,float_precision='round_trip'):
        if frame.columns.tolist()!=genes: raise ValueError('Expression header mismatch.')
        block=frame.to_numpy(dtype=np.float64)
        if not np.isfinite(block).all(): raise ValueError('Nonfinite expression value.')
        blocks.append(block);ids.extend(frame.index.astype(str))
    if not blocks or len(ids)!=len(set(ids)): raise ValueError('Empty/duplicated expression cells.')
    return np.concatenate(blocks),genes,list(ids)


def corr(a,b):
    a=np.asarray(a)-np.mean(a);b=np.asarray(b)-np.mean(b)
    n=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/n) if n else np.nan


def load_example(row,info,tracked,chunk):
    pair=f"{int(row['pair_number']):03d}";source=row['Input_Young_Female'];target=row['Target_Old_Female']
    rel=f"jobs/{row['job_id']}/clamp_True/expression_data/"
    names={'source':f'real_young_{source}_{pair}.csv','target':f'real_old_{target}_{pair}.csv'}
    for m in METHODS: names[m]=f'{m}_simulated_old_{source}_to_{target}_model_{pair}.csv'
    arrays={};ids={};genes=None
    for name,filename in names.items():
        key=rel+filename
        if key not in info['lock']: raise ValueError('Expression file is not in original report lock: '+key)
        x,g,i=read_expression(safe_child(info['root'],key),info['lock'][key],tracked,chunk)
        if genes is not None and genes!=g: raise ValueError('Mismatched expression gene order.')
        genes=g;arrays[name]=x;ids[name]=i
    if len(ids['source'])!=int(row['n_source_cells']) or len(ids['target'])!=int(row['n_target_cells']): raise ValueError('Source/target cell counts changed.')
    for m in METHODS:
        if ids[m]!=[x+'_simulated' for x in ids['source']]: raise ValueError('Prediction cell identity/order mismatch.')
        if np.any(arrays[m]<0): raise ValueError('Negative value in requested clamped predictions.')
    checks=[]
    for m in METHODS:
        score=info['metrics'][(info['metrics'].pair_number==int(row['pair_number']))&(info['metrics'].method==m)]
        if len(score)!=1: raise ValueError('Missing/duplicate example metric row.')
        p=arrays[m];t=arrays['target'];s=arrays['source'];pm=p.mean(0);tm=t.mean(0);sm=s.mean(0)
        values={'mean_rmse':float(np.sqrt(np.mean((pm-tm)**2))),'pearson_squared':corr(pm,tm)**2,
            'shift_pearson':corr(pm-sm,tm-sm),'output_variance':float(p.var(0).mean()),'shift_variance':float((p-s).var(0).mean())}
        for name,val in values.items():
            reported=float(score.iloc[0][name])
            if not np.isclose(val,reported,atol=2e-6,rtol=1e-5,equal_nan=True): raise ValueError('Saved-expression metric mismatch: '+name)
            checks.append({'cohort':row['cohort'],'arm':row['arm'],'target':target,'source':source,'job_id':row['job_id'],
                          'metric':name,'method':m,'reported':reported,'recomputed':val,'absolute_difference':abs(reported-val)})
    return arrays,genes,ids,checks


def original_display_pca(arrays):
    # Original projection fits ONE display PCA to concatenated source, target,
    # VAE, PCA and ALS cells. It is not used for predictions or scalar metrics.
    import anndata as ad
    from figures.research_geroengine_figures_manifold import ManifoldFigure
    order=['source','target']+METHODS
    obj=ad.AnnData(X=np.vstack([arrays[k] for k in order]))
    helper=ManifoldFigure.__new__(ManifoldFigure)
    # The original method is called directly. Source is hash-checked first.
    result=helper.compute_embeddings(obj,run_pca=True,run_tsne=False,run_umap=False)
    coordinates=np.asarray(result.obsm['X_pca'])[:,:2]
    if coordinates.shape!=(obj.n_obs,2) or not np.isfinite(coordinates).all(): raise ValueError('Invalid native display PCA.')
    groups=np.concatenate([np.repeat(k,len(arrays[k])) for k in order])
    return coordinates,groups


def seal_inputs(tracked):
    for name,expected in tracked.items():
        if sha256(name)!=expected: raise ValueError('Input changed during plotting: '+name)
