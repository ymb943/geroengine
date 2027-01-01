"""Original inference helpers; fixed targets; descriptive paired comparisons.

Forward older-female prediction is the prespecified primary task. No seed,
checkpoint, vector multiplier or gene subset is selected using target performance.
"""
from __future__ import annotations
import dataclasses
from pathlib import Path
import warnings
import anndata as ad
import numpy as np
import pandas as pd
from model_train.research_geroengine_model_train_female_support import PREDICTION_METHODS, select_prediction_methods, verify_extension_sources
import torch
from sklearn.decomposition import PCA
from inference.research_geroengine_inference_base import ResearchGeroengineInferenceCommand
from research_geroengine_models import LowLevelSCGEN
from model_train.research_geroengine_model_train_female_support import (
    validate_routing,new_output,verify_sources,write_json,read_json,package_versions,
    data_identity,dense,take,sha256,verify_lock,lock_files,failure,bool_string,string_list,extension_identity)

METRICS=['mean_rmse','pearson_squared','shift_pearson','mmd_legacy',
         'output_variance','shift_variance','gene_gene_correlation']

class FemaleTransferInferenceCommand(ResearchGeroengineInferenceCommand):
    def restore_model(self,record):
        path=self.train_root/record['checkpoint']
        if sha256(path)!=record['checkpoint_sha256']:
            raise ValueError('Checkpoint hash mismatch.')
        state=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(state,dict) or not all(torch.is_tensor(v) for v in state.values()):
            raise ValueError('Expected an original state_dict, not a serialized model object.')
        prefixed=[k.startswith('module.') for k in state]
        if any(prefixed) and not all(prefixed):
            raise ValueError('Mixed DataParallel checkpoint keys.')
        if all(prefixed): state={k[len('module.'):]:v for k,v in state.items()}
        model=LowLevelSCGEN(n_input=self.cohort.n_vars,n_latent=int(self.training['config']['n_latent']))
        model.load_state_dict(state,strict=True)
        return model.to(self.device).eval()

    def fit_baselines(self,representation,vector_young,vector_old):
        # Same original unweighted ARPACK algorithm. Representation membership
        # is the controlled intervention; age-vector centroids stay male-only
        # in BOTH main arms. Female-only LOPO uses its own training females.
        young=representation[representation.obs.age=='3m']
        old=representation[representation.obs.age==self.job['vector_old_age']]
        x=np.vstack([dense(young.X),dense(old.X)])
        if self.pca_n_components>=min(x.shape):
            raise ValueError('Original requested PCA dimension invalid; no silent reduction.')
        pca=PCA(n_components=self.pca_n_components,svd_solver='arpack',random_state=int(self.job['seed'])).fit(x)
        dp=self.get_mouse_balanced_pca_mean(pca.transform(dense(vector_old.X)),vector_old)-self.get_mouse_balanced_pca_mean(pca.transform(dense(vector_young.X)),vector_young)
        da=self.get_mouse_balanced_ambient_mean(vector_old)-self.get_mouse_balanced_ambient_mean(vector_young)
        return pca,dp,da

    def predict(self,source,delta,pca,delta_pca,delta_ambient,scale,clamp):
        x=dense(source.X); outputs=[]
        batch=int(self.config.app.female_infer_batchsize)
        if batch<1: raise ValueError('female_infer_batchsize must be positive.')
        with torch.no_grad():
            for start in range(0,len(x),batch):
                t=torch.tensor(x[start:start+batch],dtype=torch.float32,device=self.device)
                z=self.model.encoder(t)[0]
                outputs.append(self.model.final_layer(self.model.decoder_layers(z+scale*delta)).cpu().numpy())
        result={'vae':np.concatenate(outputs),
            'pca':pca.inverse_transform(pca.transform(x)+scale*delta_pca),
            'als':x+scale*delta_ambient,'identity':x.copy()}
        if clamp=='True': result={k:np.clip(v,0,None) for k,v in result.items()}
        if any(not np.isfinite(v).all() for v in result.values()):
            raise ValueError('Nonfinite decoded or baseline prediction.')
        return result

    def score_pair(self,pred,target,source):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            corr=self.calculate_r_shift(pred,target,source)[0]
            r2=self.calc_r_square(pred,target)
            v,sv=self.variance_analysis(pred,source)
            gg=self.gene_gene_correlation(pred,target)[0] if self.config.app.female_compute_gene_cor=='True' else np.nan
        return {'mean_rmse':float(np.sqrt(np.mean((pred.mean(0)-target.mean(0))**2))),
            'pearson_squared':float(r2),'shift_pearson':float(corr),
            'mmd_legacy':float(self.compute_mmd(pred,target)),
            'output_variance':float(v),'shift_variance':float(sv),'gene_gene_correlation':float(gg)}

    def export_legacy_tables(self,frame,path):
        # Preserve commonly consumed original wide-table names/columns. Extras
        # (controls/identities) remain in long_metrics.csv and task manifests.
        keys=['pair_number','job_id','arm','seed','pair_index','Input_Young_Female','Target_Old_Female','clamp']
        idx=frame[keys].drop_duplicates().rename(columns={'pair_number':'fold'}).set_index('fold')
        for filename,metric,prefix in [('r_square_ood_18m_female_cross_sex.csv','pearson_squared','r2'),
               ('mmd_ood_18m_female_cross_sex.csv','mmd_legacy','mmd')]:
            out=idx.copy()
            for method,suffix in [('vae','vae'),('pca','pca'),('als','ls')]:
                s=frame[frame.method==method].set_index('pair_number')[metric]
                out[f'{prefix}_{suffix}'+('_vs_noised' if prefix=='mmd' else '')]=s
                if prefix=='r2':
                    out[f'r_shift_{suffix}']=frame[frame.method==method].set_index('pair_number')['shift_pearson']
            if prefix=='mmd':out['mmd_base_vs_noised']=frame[frame.method=='identity'].set_index('pair_number')[metric]
            out.reset_index().to_csv(path/filename,index=False)
        # Deliberately do NOT supply model-specific reconstructed target columns
        # as primary comparison evidence or invent p-values/vector cosine values.

    def summarize(self,df):
        df=select_prediction_methods(df, 'inference summaries')
        group=['arm','clamp','method','Target_Old_Female','Input_Young_Female','seed']
        # Equal model-fold weight within source donor/target donor/seed.
        foldavg=df.groupby(group,observed=True)[METRICS].mean().reset_index()
        seedavg=foldavg.groupby([k for k in group if k!='seed'],observed=True)[METRICS].mean().reset_index()
        donors=seedavg.groupby(['arm','clamp','method','Target_Old_Female'],observed=True)[METRICS].mean().reset_index()
        summary=donors.groupby(['arm','clamp','method'],observed=True)[METRICS].agg(['mean','std','count'])
        summary.columns=['__'.join(c) for c in summary.columns];summary=summary.reset_index()
        # Pair A and B on EXACT same seed, male split, source and target.
        key=['seed','pair_index','Input_Young_Female','Target_Old_Female','clamp','method']
        a=df[df.arm=='male_only'];b=df[df.arm=='young_female_inclusive']
        paired=a[key+METRICS].merge(b[key+METRICS],on=key,suffixes=('_male','_inclusive'),validate='one_to_one')
        if len(a) and len(b) and (len(paired)!=len(a) or len(paired)!=len(b)):
            raise ValueError('Incomplete matched male/inclusive comparison.')
        for metric in METRICS: paired[metric+'__inclusive_minus_male']=paired[metric+'_inclusive']-paired[metric+'_male']
        return foldavg,donors,summary,paired

    def make_figures(self,donors,path):
        import matplotlib.pyplot as plt
        path.mkdir()
        for metric in ['mean_rmse','mmd_legacy','shift_pearson']:
            d=donors[(donors['clamp']=='True')&donors.method.isin(['vae','pca','als'])]
            labels=[f'{arm}\n{method}' for arm,method in d[['arm','method']].drop_duplicates().itertuples(index=False,name=None)]
            keys=list(d[['arm','method']].drop_duplicates().itertuples(index=False,name=None))
            fig,ax=plt.subplots(figsize=(max(8,len(labels)*1.8),5))
            for target,t in d.groupby('Target_Old_Female',observed=True):
                vals=[t[(t.arm==arm)&(t.method==method)][metric].mean() for arm,method in keys]
                ax.plot(range(len(keys)),vals,marker='o',label=str(target))
            ax.set_xticks(range(len(labels)),labels);ax.set_ylabel(metric)
            ax.set_title('Female 18-month targets: each line is one mouse\nDescriptive; folds/seeds averaged, not independent replicates')
            ax.legend();fig.tight_layout();fig.savefig(path/f'{metric}.png',dpi=180);fig.savefig(path/f'{metric}.svg');plt.close(fig)

    def execute(self):
        # 1. Validate route and explicit read-only input before creating outputs.
        validate_routing(self.config,'inference')
        app=self.config.app
        for key in ['female_save_expression','female_compute_gene_cor','female_make_figures']:
            bool_string(getattr(app,key),key)
        self.clamps=string_list(app.female_clamps,'female_clamps')
        if any(x not in ('True','False') for x in self.clamps):raise ValueError('Invalid clamp.')
        self.train_root=Path(app.female_training_run_dir)
        if not self.train_root.is_absolute() or not self.train_root.is_dir():raise ValueError('Supply the absolute path to the completed training directory.')
        self.output_root=new_output(self.config.output_dir,[self.train_root])
        try:
            # 2. Check original source, complete training artifacts and dependencies.
            self.source_identity=verify_sources()
            self.training_lock=verify_lock(self.train_root,'TRAINING_LOCK.json')
            self.training=read_json(self.train_root/'training_manifest.json')
            self.extension_check = verify_extension_sources(
                self.training['extension_identity'], extension_identity(), Path(__file__).resolve().parents[1])
            write_json(self.output_root/'training_extension_compatibility.json', self.extension_check)
            if self.training['status'] not in ('TRAINED_PILOT','TRAINED_FULL'):raise ValueError('Training is not completed.')
            if package_versions()!=read_json(self.train_root/'environment.json'):raise ValueError('Dependency versions differ from training; inspect before restoring checkpoints.')
            # 3. Restore EXACT selected normalized data; do not refit preprocessing.
            self.cohort=ad.read_h5ad(self.train_root/'selected_cohort.h5ad')
            if data_identity(self.cohort)!=self.training['cohort_identity']:raise ValueError('Selected-cohort identity mismatch.')
            self.gene_names=pd.read_csv(self.train_root/'gene_names.csv')['gene_names'].tolist()
            if list(self.cohort.var_names)!=self.gene_names:raise ValueError('Ordered gene identity mismatch.')
            self.adata_main=self.cohort[self.cohort.obs.sex=='male'].copy()
            # 4. Keep job/target manifests and identities separate from performance.
            self.jobs={j['job_id']:j for j in read_json(self.train_root/'job_plan.json')}
            self.metric_rows=[];self.pair_rows=[];self.pair_number=0
            self.model_records=self.training['jobs']
            for self.record in self.model_records:
                # 5. Restore an original state_dict with strict key/shape checks.
                self.job=self.jobs[self.record['job_id']]
                self.model=self.restore_model(self.record)
                self.job_output=self.output_root/'jobs'/self.job['job_id'];self.job_output.mkdir(parents=True)
                # 6. Resolve recorded optimizer/vector/input/target populations.
                self.representation_train=take(self.cohort,self.job['train_cell_ids'])
                self.vector_train=take(self.cohort,self.job['vector_cell_ids'])
                self.prediction_inputs=take(self.cohort,self.job['prediction_cell_ids'])
                self.evaluation_targets=take(self.cohort,self.job['target_cell_ids'])
                if set(self.job['train_cell_ids'])&set(self.job['target_cell_ids']):raise ValueError('Target leakage into training.')
                self.vector_young=self.vector_train[self.vector_train.obs.age=='3m'].copy()
                self.vector_old=self.vector_train[self.vector_train.obs.age==self.job['vector_old_age']].copy()
                if set(self.vector_train.obs.sex.astype(str))!={self.job['vector_sex']}:raise ValueError('Wrong-sex vector population.')
                # 7. Original donor-mean latent vector, computed IN THIS encoder.
                self.delta=self.get_latent_mean(self.model,self.vector_old)-self.get_latent_mean(self.model,self.vector_young)
                np.save(self.job_output/'age_vector.npy',self.delta.detach().cpu().numpy())
                # 8. Original PCA/ALS numerical algorithms, same vector-population rule.
                self.pca,self.delta_pca,self.delta_ambient=self.fit_baselines(self.representation_train,self.vector_young,self.vector_old)
                np.savez_compressed(self.job_output/'baselines.npz',pca_mean=self.pca.mean_,pca_components=self.pca.components_,delta_pca=self.delta_pca,delta_ambient=self.delta_ambient)
                # 9. Predict each female source once; older targets are never encoded to choose a prediction.
                for self.clamp in self.clamps:
                    for self.young_id in self.prediction_inputs.obs['mouse.id'].astype(str).unique():
                        self.source=self.prediction_inputs[self.prediction_inputs.obs['mouse.id']==self.young_id].copy()
                        self.predictions=self.predict(self.source,self.delta,self.pca,self.delta_pca,self.delta_ambient,self.job['age_scale'],self.clamp)
                        # 10. Compare with EVERY recorded target donor; use original metrics.
                        for self.old_id in self.evaluation_targets.obs['mouse.id'].astype(str).unique():
                            self.target=self.evaluation_targets[self.evaluation_targets.obs['mouse.id']==self.old_id].copy()
                            self.pair_number+=1
                            meta={'pair_number':self.pair_number,'job_id':self.job['job_id'],'arm':self.job['arm'],
                                 'seed':self.job['seed'],'pair_index':self.job['pair_index'],
                                 'Input_Young_Female':self.young_id,'Target_Old_Female':self.old_id,
                                 'clamp':self.clamp,'age_scale':self.job['age_scale'],
                                 'evaluation_design':self.job['evaluation_design'],
                                 'young_input_seen':self.job['young_female_input_seen'],
                                 'n_source_cells':self.source.n_obs,'n_target_cells':self.target.n_obs}
                            for self.method,self.pred in self.predictions.items():
                                self.scores=self.score_pair(self.pred,dense(self.target.X),dense(self.source.X))
                                self.metric_rows.append({**meta,'method':self.method,**self.scores})
                            self.pair_rows.append(meta)
                            # 11. Legacy expression names, new separate job/clamp directories.
                            if app.female_save_expression=='True':
                                csvdir=self.job_output/f'clamp_{self.clamp}'/'expression_data';csvdir.mkdir(parents=True,exist_ok=True)
                                pair=f'{self.pair_number:03d}'
                                pd.DataFrame(dense(self.source.X),index=self.source.obs_names,columns=self.gene_names).to_csv(csvdir/f'real_young_{self.young_id}_{pair}.csv')
                                pd.DataFrame(dense(self.target.X),index=self.target.obs_names,columns=self.gene_names).to_csv(csvdir/f'real_old_{self.old_id}_{pair}.csv')
                                for name,pred in self.predictions.items():
                                    self.save_pred_expression(pred,[f'{x}_simulated' for x in self.source.obs_names],self.gene_names,str(csvdir),f'{name}_simulated_old',self.young_id,self.old_id,fold_id=pair)
                # Save incremental numerical output, even if a subsequent job fails.
                pd.DataFrame(self.metric_rows).to_csv(self.output_root/'long_metrics.csv',index=False)
            # 12. Build donor-first descriptions and EXACT A/B paired improvements.
            self.metrics=pd.DataFrame(self.metric_rows)
            self.fold_averaged,self.donor_metrics,self.summary,self.paired_comparisons=self.summarize(self.metrics)
            for name,frame in [('seed_source_target_metrics',self.fold_averaged),('target_donor_metrics',self.donor_metrics),('descriptive_summary',self.summary),('paired_inclusive_vs_male',self.paired_comparisons),('pair_manifest',pd.DataFrame(self.pair_rows))]:
                frame.to_csv(self.output_root/f'{name}.csv',index=False)
            for (jid,clamp),frame in self.metrics.groupby(['job_id','clamp'],observed=True):
                path=self.output_root/'jobs'/jid/f'clamp_{clamp}';path.mkdir(parents=True,exist_ok=True)
                self.export_legacy_tables(frame,path)
            self.paired_donor_means=self.paired_comparisons.groupby(
                ['clamp','method','Target_Old_Female'],observed=True
            )[[m+'__inclusive_minus_male' for m in METRICS]].mean().reset_index()
            self.paired_donor_means.to_csv(self.output_root/'paired_target_donor_improvements.csv',index=False)
            # 13. Draw donor-level views without significance claims or seed selection.
            if app.female_make_figures=='True':self.make_figures(self.donor_metrics,self.output_root/'figures')
            # 14. Record honest scope and seal the report, without editing inputs.
            self.result={'status':'EVALUATED_PILOT' if self.training['profile']=='pilot' else 'EVALUATED_FULL',
                 'analysis_methods':list(PREDICTION_METHODS),'source_code_sha256':sha256(Path(__file__)),
                 'training_input':str(self.train_root),'jobs':len(self.model_records),'metric_rows':len(self.metrics),
                 'target_donors':sorted(self.metrics.Target_Old_Female.unique()),'clamps':self.clamps,
                 'gene_gene_correlation':'computed' if app.female_compute_gene_cor=='True' else 'not_requested',
                 'reference':'observed original-normalized 18-month female data',
                 'metrics':'Original Pearson-squared, shift correlation, adaptive MMD kernel sum; mean RMSE additionally labeled.',
                 'conclusion':'No automatic declaration of good accuracy, sexual dimorphism, or necessity of sex-specific models.',
                 'undefined_metrics':'NaN correlations remain NaN (e.g. identity has zero shift); they are not replaced with favorable scores.',
                 'warning':'PCA representation fit includes young females only in the inclusive arm; ALS and age-vector centroids stay male-only. Seed/fold/pair repetitions are not new animals.'}
            report_lines=[
                '# Female-transfer modeling evaluation', '',
                'Status: '+self.result['status'], '',
                'All configured checkpoints are reported. No favorable seed, epoch, vector scale or gene subset is selected.', '',
                '## Read first',
                'Inspect paired_target_donor_improvements.csv: negative inclusive-minus-male RMSE/MMD means improvement; positive shift-correlation difference means improvement.',
                'Every older female mouse remains a separate target. Seeds, source pairs, and male LOPO fits are repeated computational evaluations, not extra biological replicates.', '',
                '## Scope',
                'young_female_inclusive is a shared model trained on male young/old plus young females. It is NOT a female-only model. Good performance can support female-inclusive training; it does not establish that separate sex-specific models are necessary.',
                'female_only_lopo, if present, learns a female aging vector while holding out one young/old female donor pair. Its held-out reconstruction curve is logged by the original training routine; no test-based checkpoint selection occurs.',
                'Historical global QC, historical male-derived genes, changed training-set size, sparse donors, and regional/subtype composition limit biological attribution.', '',
                '## Output compatibility',
                'Observed/simulated expression CSV names and selected original wide metric columns are exported per job/clamp. This is not a drop-in replacement for every old figure script: reconstructed-target columns and gene-level p-value columns are intentionally absent; long_metrics.csv is the authoritative comparison.',
                'Undefined correlations remain NaN. The report makes no automatic dimorphism or model-necessity conclusion.',
            ]
            (self.output_root/'REPORT.md').write_text('\n'.join(report_lines)+'\n')
            write_json(self.output_root/'run_summary.json',self.result)
            write_json(self.output_root/'inference_config.json',dataclasses.asdict(app))
            lock_files(self.output_root,'REPORT_LOCK.json')
            return self.result
        except Exception as error:
            failure(self.output_root,error)
            raise
