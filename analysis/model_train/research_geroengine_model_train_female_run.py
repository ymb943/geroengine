"""Existing model_train app: original train_one_fold, controlled female exposure."""
from __future__ import annotations
import dataclasses
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model_train.research_geroengine_model_train_run import ModelTrainCommand
from model_train.research_geroengine_model_train_female_support import (
    validate_routing,new_output,verify_sources,write_json,read_json,package_versions,
    validate_data,join_cohorts,data_identity,donor_inventory,make_plan,take,sha256,
    job_config,observation_report,lock_files,failure,bool_string,extension_identity)

class CapturedOriginalTrainer(ModelTrainCommand):
    """Only add loss CSV output; inherit the ORIGINAL optimizer/minibatch loop."""
    def plot_loss_curve(self,train_losses,val_losses,test_old,test_young):
        self.training_history=pd.DataFrame({'epoch':range(1,len(train_losses)+1),
            'train_loss':train_losses,'heldout_reconstruction_loss':val_losses})
        if not np.isfinite(self.training_history.to_numpy()).all():
            raise ValueError('Nonfinite history; this job is not a valid completed model.')
        self.training_history.to_csv(Path(self.config.output_dir)/'training_history.csv',index=False)
        super().plot_loss_curve(train_losses,val_losses,test_old,test_young)

class FemaleTransferTrainCommand(ModelTrainCommand):
    def execute(self):
        # 1. Validate new route and settings; do not change original train defaults.
        self.app=self.config.app
        validate_routing(self.config,'model_train')
        if self.app.female_run_phase not in ('preflight','pilot','full'):
            raise ValueError('female_run_phase must be preflight, pilot, or full.')
        bool_string(self.app.female_require_cuda,'female_require_cuda')
        if self.sex_info!='male' or self.young_val!='3m' or self.old_val!='24m' or self.ood_val!='18m':
            raise ValueError('Initial loading must be M3/M24 with F3/F18 OOD; preserve labels.')
        if len(self.excluded_mouse_ids)!=1:
            raise ValueError('The original loader excludes only excluded_mouse_ids[0]; use its original single exclusion.')
        if self.train_epochs<1 or self.checkpoint_every<1 or self.train_epochs%self.checkpoint_every:
            raise ValueError('Final epoch must be saved by the ORIGINAL checkpoint rule.')
        if self.n_latent<1 or not np.isfinite([self.rl_value,self.kl_beta]).all() or self.rl_value<=0 or self.kl_beta<0:
            raise ValueError('Invalid fixed training hyperparameters.')
        if self.train_batchsize<2:
            raise ValueError('Original BatchNorm model requires minibatches of at least two cells.')
        if self.app.female_run_phase=='pilot' and (self.app.female_pair_limit!='1' or self.train_epochs!=10 or self.app.female_seeds!="['42']"):
            raise ValueError('Pilot must be one pair, seed 42 and 10 epochs; edit full settings separately.')
        # 2. Reserve a new output directory and freeze the original scientific source.
        self.output_root=new_output(self.config.output_dir,[self.path_input_h5ad,self.gene_names_file])
        try:
            self.source_identity=verify_sources()
            self.environment=package_versions()
            write_json(self.output_root/'source_identity.json',self.source_identity)
            write_json(self.output_root/'environment.json',self.environment)
            # 3. Call the existing shared loader through the existing model_train base.
            self.adata_main=self.load_and_preprocess_data(ood_sex='female')
            self.adata_female=self.adata_ood
            # 4. Validate the original ordered panel, metadata and normalized matrices.
            validate_data(self.adata_main,self.adata_female,self.gene_names)
            self.cohort=join_cohorts(self.adata_main,self.adata_female)
            self.cohort_identity=data_identity(self.cohort)
            # 5. Keep donor counts and region/subtype metadata visible before training.
            self.donor_inventory=donor_inventory(self.cohort)
            self.donor_inventory.to_csv(self.output_root/'donor_inventory.csv',index=False)
            observation_report(self.cohort,self.output_root/'cohort_metadata.csv.gz')
            # 6. Construct explicit male LOPO pairs; female-only LOPO is separately enabled.
            self.jobs=make_plan(self.cohort,self.app)
            self.plan=pd.DataFrame([{k:v for k,v in j.items() if not k.endswith('_cell_ids')} for j in self.jobs])
            self.plan.to_csv(self.output_root/'job_plan.csv',index=False)
            write_json(self.output_root/'job_plan.json',self.jobs)
            pd.DataFrame({'gene_names':self.gene_names}).to_csv(self.output_root/'gene_names.csv',index=False)
            # 7. Record settings, input hashes and limitations before accessing outcomes.
            self.manifest={'status':'PREFLIGHT_READY','profile':self.app.female_run_phase,
                'protocol':self.app.female_protocol,'config':dataclasses.asdict(self.app),
                'cohort_identity':self.cohort_identity,'gene_file_sha256':sha256(self.gene_names_file),
                'source_identity':self.source_identity,'extension_identity':extension_identity(),'planned_jobs':len(self.jobs),'jobs':[],
                'backend':'original_LowLevelSCGEN_and_ModelTrainCommand.train_one_fold',
                'checkpoint_rule':'fixed_final_epoch_no_best_test_epoch_selection',
                'limitations':[
                  'Historical global QC and fixed male-derived panel are preserved, not fully training-only preprocessing.',
                  'The young-female-inclusive arm sees female prediction inputs, not old female targets.',
                  'Equal epochs with original epoch length do not equalize optimizer steps across arms.',
                  'Per-job seed reset is explicit; no historical fitted-weight identity is claimed.',
                  'Female-only LOPO, when enabled, logs held-out female reconstruction during epochs through the original method; no early stopping or selection uses it.',
                  'Small donor counts, technical batches and subtype composition limit biological attribution.',
                  'No programmatic result establishes biological sexual dimorphism or necessity of sex-specific models.' ]}
            write_json(self.output_root/'training_manifest.json',self.manifest)
            if self.app.female_run_phase=='preflight':
                lock_files(self.output_root,'PREFLIGHT_LOCK.json')
                return {'status':'PREFLIGHT_READY','planned_jobs':len(self.jobs),'output_dir':str(self.output_root)}
            # 8. Require the requested runtime device and save an immutable inference snapshot.
            if self.app.female_require_cuda=='True' and self.device.type!='cuda':
                raise ValueError('CUDA requested but unavailable; no silent CPU training.')
            self.cohort.write_h5ad(self.output_root/'selected_cohort.h5ad',compression='gzip')
            self.manifest['status']='TRAINING'
            write_json(self.output_root/'training_manifest.json',self.manifest)
            self.completed_jobs=[]
            for self.job_index,self.job in enumerate(self.jobs):
                # 9. Keep each exact optimizer, validation, vector and target set in memory.
                self.train_subset=take(self.cohort,self.job['train_cell_ids'])
                self.validation_subset=take(self.cohort,self.job['validation_cell_ids'])
                self.vector_subset=take(self.cohort,self.job['vector_cell_ids'])
                self.target_subset=take(self.cohort,self.job['target_cell_ids'])
                self.input_subset=take(self.cohort,self.job['prediction_cell_ids'])
                self.job_membership=set(self.job['train_cell_ids']+self.job['validation_cell_ids'])
                self.adata_job=take(self.cohort,[x for x in self.cohort.obs_names if x in self.job_membership])
                # 10. Persist job membership and sampler exposure; no target enters the optimizer.
                self.job_dir=self.output_root/'jobs'/self.job['job_id']
                self.job_dir.mkdir(parents=True,exist_ok=False)
                write_json(self.job_dir/'job.json',self.job)
                observation_report(self.train_subset,self.job_dir/'training_cells.csv.gz')
                observation_report(self.validation_subset,self.job_dir/'validation_cells.csv.gz')
                self.worker=CapturedOriginalTrainer(job_config(self.config,self.job,self.job_dir))
                # 11. DIRECT call to original scientific training implementation, not a copied loop.
                self.fold_summary=self.worker.train_one_fold(self.adata_job,self.job['test_old'],self.job['test_young'],self.job_index,len(self.jobs))
                self.training_history=self.worker.training_history
                # 12. Check the fixed-final checkpoint; keep every seed and every fold.
                self.checkpoint=self.job_dir/'trained_model'/f"trained_model_ep{self.train_epochs}_test_mouse_{self.job['test_old']}_{self.job['test_young']}.pth"
                if not self.checkpoint.is_file(): raise ValueError('Original final checkpoint is missing.')
                self.checkpoint_record={**{k:v for k,v in self.job.items() if not k.endswith('_cell_ids')},
                    'job_dir':str(self.job_dir.relative_to(self.output_root)),
                    'checkpoint':str(self.checkpoint.relative_to(self.output_root)),
                    'checkpoint_sha256':sha256(self.checkpoint),'epochs':self.train_epochs,
                    'fold_summary':self.fold_summary}
                write_json(self.job_dir/'COMPLETED.json',self.checkpoint_record)
                self.completed_jobs.append(self.checkpoint_record)
                self.manifest['jobs']=self.completed_jobs
                write_json(self.output_root/'training_manifest.json',self.manifest)
            # 13. Seal all artifacts. Existing results are never overwritten/resumed.
            self.manifest['status']='TRAINED_PILOT' if self.app.female_run_phase=='pilot' else 'TRAINED_FULL'
            write_json(self.output_root/'training_manifest.json',self.manifest)
            self.artifact_hashes=lock_files(self.output_root,'TRAINING_LOCK.json')
            return {'status':self.manifest['status'],'completed_jobs':len(self.completed_jobs),
                    'next_inference_input_dir':str(self.output_root)}
        except Exception as error:
            failure(self.output_root,error)
            raise
