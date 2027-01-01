"""Explicit clamped-only plotting stages inside the existing figures app."""
from __future__ import annotations
import dataclasses
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from figures.research_geroengine_figures_base import ResearchGeroengineFiguresCommand
from figures import research_geroengine_figures_female_s8s9 as data
from figures import research_geroengine_figures_female_s8s9_plot as plotting


class FemaleTransferS8S9Command(ResearchGeroengineFiguresCommand):
    def execute(self):
        # 1. Validate input/output separation and the CLAMPED-ONLY display contract.
        self.roots,self.cohorts,self.arms,self.targets,self.output_root=data.validate_config(self.config)
        self.output_root.mkdir(parents=True,exist_ok=True)
        self.tracked_inputs={};self.figure_files=[];self.example_panels={};self.example_rows=pd.DataFrame()
        try:
            # 2. Verify the completed compact review, not large historical checkpoints.
            self.source_summary,self.integrity=data.verify_review(self.roots['review'],self.tracked_inputs)
            self.integrity.to_csv(self.output_root/'artifact_integrity.csv',index=False)
            data.write_json(self.output_root/'figure_context.json',{
                'time_label':self.config.time_label,'settings':dataclasses.asdict(self.config.app),
                'scope':'Clamped-only rendering of completed predictions. No neural-network fitting or calibration.',
                'source_summary':self.source_summary,'source_paths':self.roots,
                'code_hashes':{p.name:data.sha256(p) for p in Path(__file__).parent.glob('*female_s8s9*.py')}})

            # 3. Select clamp=True ONLY and reconstruct donor/summary tables from the saved seed table.
            self.frames,self.filter_scope,self.table_reconciliation=data.load_clamped_tables(
                self.roots['review'],self.cohorts,self.arms)
            self.donor_metrics=self.frames['target_donor_metrics']
            self.descriptive_summary=self.frames['descriptive_summary']
            self.filter_scope.to_csv(self.output_root/'clamp_filter_scope.csv',index=False)
            self.table_reconciliation.to_csv(self.output_root/'summary_reconciliation.csv',index=False)
            self.donor_metrics.to_csv(self.output_root/'clamped_target_donor_metrics.csv',index=False)
            self.descriptive_summary.to_csv(self.output_root/'clamped_descriptive_summary.csv',index=False)

            # 4. Retain the validated prediction-method scope; no component diagnostics.
            self.analysis_methods = data.CONTROLS

            # 5. Make the S9-to-current-output mapping explicit; do not invent missing panels.
            self.panel_coverage=data.panel_coverage(self.config.app.female_s8s9_examples)
            self.panel_coverage.to_csv(self.output_root/'PANEL_COVERAGE.csv',index=False)
            self.old_variance=pd.DataFrame();self.example_metrics=[];self.source_checks=[]
            plotting.apply_style()
            self.dpi=int(self.config.app.female_s8s9_dpi)

            # 6. OPTIONAL: verify native PCA helper; enumerate both targets BEFORE reading scores.
            if self.config.app.female_s8s9_examples=='True':
                self.project_root=Path(__file__).resolve().parents[1]
                self.source_checks=data.verify_native_helper(self.project_root,self.tracked_inputs)
                self.example_rows,self.example_inputs=data.prepare_examples(
                    self.roots,self.cohorts,self.arms,self.targets,self.config.app,
                    self.tracked_inputs,self.roots['review'])
                self.example_rows.to_csv(self.output_root/'example_manifest.csv',index=False)
                self.target_identities={};self.old_variance_rows=[]
                for self.example in self.example_rows.to_dict('records'):
                    # 7. Load only this saved example; check hashes, full cell/gene order and five scalar metrics.
                    self.arrays,self.genes,self.cell_ids,self.example_checks=data.load_example(
                        self.example,self.example_inputs[self.example['cohort']],self.tracked_inputs,
                        int(self.config.app.female_s8s9_csv_chunksize))
                    self.example_metrics.extend(self.example_checks)
                    self.current_example_key=(self.example['cohort'],self.example['arm'],self.example['Target_Old_Female'])
                    self.target_key=(self.example['cohort'],self.example['Target_Old_Female'])
                    self.target_signature=(tuple(self.genes),tuple(self.cell_ids['target']),
                        __import__('hashlib').sha256(self.arrays['target'].tobytes()).hexdigest())
                    if self.target_key in self.target_identities:
                        if self.target_identities[self.target_key]!=self.target_signature: raise ValueError('Same target donor has different data across arms.')
                    else:
                        self.target_identities[self.target_key]=self.target_signature
                        self.old_variance_rows.append({'cohort':self.target_key[0],'Target_Old_Female':self.target_key[1],
                             'output_variance':float(self.arrays['target'].var(0).mean()),'clamp':'True'})

                    # 8. Original display PCA, fitted jointly for visualization; no inference model is changed.
                    self.coordinates,self.coordinate_groups=data.original_display_pca(self.arrays)
                    self.coordinate_table=pd.DataFrame({'group':self.coordinate_groups,'PC1':self.coordinates[:,0],'PC2':self.coordinates[:,1]})
                    self.name='__'.join(self.current_example_key)
                    (self.output_root/'examples').mkdir(exist_ok=True)
                    self.coordinate_table.to_csv(self.output_root/'examples'/(self.name+'__pca_coordinates.csv.gz'),index=False,compression='gzip')
                    self.mean_table=pd.DataFrame({'gene':self.genes,**{k:x.mean(0) for k,x in self.arrays.items()}})
                    self.mean_table.to_csv(self.output_root/'examples'/(self.name+'__mean_expression.csv.gz'),index=False,compression='gzip')

                    # 9. Individual H/I scatter panels with fixed source/seed and BOTH old targets.
                    if self.config.app.female_s8s9_make_figures=='True':
                        for self.method in data.METHODS:
                            self.key=(*self.current_example_key,self.method)
                            self.example_panels[self.key]={
                                'scatter':plotting.scatter_panel(self.arrays,self.method,self.output_root/'panels',self.name+'__H__'+self.method,self.dpi),
                                'pca':plotting.manifold_panel(self.coordinates,self.coordinate_groups,self.method,
                                    self.example['young_input_seen'],self.output_root/'panels',self.name+'__I__'+self.method,self.dpi)}
                    # Keep the CURRENT example's arrays/coordinates for Jupyter;
                    # earlier examples' compact summaries and coordinates remain on disk.
                self.old_variance=pd.DataFrame(self.old_variance_rows)
                self.old_variance.to_csv(self.output_root/'observed_old_variance.csv',index=False)
                pd.DataFrame(self.example_metrics).to_csv(self.output_root/'example_metric_reconciliation.csv',index=False)
                pd.DataFrame(self.source_checks).to_csv(self.output_root/'native_helper_source_checks.csv',index=False)
                self.panel_coverage.loc[self.panel_coverage.original_S9_panel.isin(['H','I']),'status']='GENERATED'
                self.panel_coverage.to_csv(self.output_root/'PANEL_COVERAGE.csv',index=False)

            # 10. S8/S9-style metric panels, same method colors and common y-limits across arms.
            self.metric_panels={}
            if self.config.app.female_s8s9_make_figures=='True':
                for self.arm in self.arms:
                    self.metric_panels[self.arm]={}
                    for self.letter,self.metric,self.title,self.ylabel in plotting.METRIC_SPEC:
                        self.metric_panels[self.arm][self.letter]=plotting.plot_metric(
                            self.donor_metrics,self.arm,self.metric,self.letter,self.title,self.ylabel,
                            self.output_root/'panels',self.dpi,plotting.metric_limits(self.donor_metrics,self.metric),self.old_variance)
                    self.figure_files.extend(plotting.summary_plate(self.metric_panels,self.arm,self.output_root/'figures',self.dpi))
                    if self.config.app.female_s8s9_examples=='True':
                        for self.target in self.targets:
                            self.figure_files.extend(plotting.example_plate(self.metric_panels,self.example_panels,
                                self.arm,self.target,self.example_rows,self.output_root/'figures',self.dpi))

            # 11. Retain clamped identity/PCA/ALS comparators separately; these are NOT no-clamp tests.
            if self.config.app.female_s8s9_make_figures=='True':
                for self.cohort in self.cohorts:
                    for self.metric in ['mean_rmse','mmd_legacy']:
                        self.control_paths=plotting.control_panel(self.donor_metrics,self.cohort,self.metric,self.output_root/'figures',self.dpi)
                        self.figure_files.extend(str(p) for p in self.control_paths.values())

            # 12. Rehash every consumed source and record actual scope, not estimated accuracy.
            data.seal_inputs(self.tracked_inputs)
            data.write_json(self.output_root/'source_files_sha256.json',self.tracked_inputs)
            self.result={'status':'CLAMPED_S8S9_SUPPORTED_PANELS_WITH_EXAMPLES' if self.config.app.female_s8s9_examples=='True' else 'CLAMPED_S8S9_TABLE_PANELS_ONLY',
                'analysis_methods':list(data.METHODS)+['identity'],
                'clamp':'True','cohorts':self.cohorts,'arms':self.arms,'older_target_donors':sorted(self.donor_metrics.Target_Old_Female.unique()),
                'verified_review_artifacts':len(self.integrity),'source_review_jobs':self.source_summary.get('jobs'),
                'source_review_metric_rows':self.source_summary.get('metric_rows'),'clamped_donor_method_rows':len(self.donor_metrics),
                'new_example_evaluations':len(self.example_rows),'new_example_scalar_checks':len(self.example_metrics),
                'new_prediction_or_MMD_computation':'False','no_clamp_rows_plotted':0,
                'not_reproduced':['S9 E: gene-gene correlation','S9 F: latent cosine','S9 G-right: reconstructed-target MMD'],
                'examples':'Deterministic source/seed, smallest compatible training pair; both older targets, not selected by accuracy.',
                'statistics':'Each marker is an older target donor. Repeated fits/seeds averaged; no Wilcoxon stars or fold-level confidence intervals.',
                'output_dir':str(self.output_root)}
            data.write_json(self.output_root/'run_summary.json',self.result)

            # 13. Write figure captions/assessment and lock all newly created outputs.
            lines=['# Clamped female-transfer S8/S9-style figure report','',
                'Status: '+self.result['status'],'',
                'These are new female-transfer figures, not replacements for original Supplementary Figures S8/S9.',
                'All rendered model outputs have clamp=True. Existing unclamped artifacts remain untouched.',
                '', '## Original-panel correspondence',
                'A = Pearson-squared mean-state accuracy; B = mean-expression shift r; C = gene-wise output variance; D = gene-wise shift variance; G = original MMD to observed older targets.',
                'E (gene-gene correlation), F (latent vector cosine), and G-right (MMD to VAE-reconstructed reference) were not calculated in these inference runs. No other quantity substitutes for them.',
                'C includes observed-old variance only when the example stage actually reads all older targets. Tables-only figures show young input and predictions, without a fabricated old-reference bar.',
                '', '## Caption for summary panels',
                'Clamped female 3→18-month predictions. Colors match the original VAE/PCA/ALS palette. Bars average the two older female donor summaries; circles = 18_46_F and squares = 18_47_F. Seeds, source donors and applicable model fits are averaged within each target. No significance annotations are assigned to dependent repetitions.',
                '', '## Caption for example panels',
                'H: mean expression of the fixed example, with Pearson r and r². I: original joint display-PCA procedure on source, target and all three predictions. This display fit uses observed targets and is illustrative only, not a new predictive model or an independent accuracy test.',
                'The fixed source is '+self.config.app.female_s8s9_example_source+'; seed is '+self.config.app.female_s8s9_example_seed+'. The smallest compatible training pair_index is used. Both older female targets are displayed in separate plates. Young inputs were seen in the young-female-inclusive arm; do not label them universally held out.',
                '', '## Interpretive boundary',
                'A/B use male 3/24-month vectors with 5/7 scaling; C uses female 3/18-month training with other old females. These are not a fully pooled matched-age sex comparison.',
                '', '## No-clamp scope',
                'Unclamped results belong to the separately archived sensitivity analysis. Their archive hashes may be verified but their values are not used for new panel summaries, examples or model ranking.',
                '', '## Files to upload next',
                'run_summary.json, PANEL_COVERAGE.csv, example_manifest.csv, example_metric_reconciliation.csv, clamped_target_donor_metrics.csv, and figures/*.png. Do not upload the original cell-expression CSVs again.']
            (self.output_root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
            data.write_json(self.output_root/'FIGURE_LOCK.json',{str(p.relative_to(self.output_root)):data.sha256(p) for p in self.output_root.rglob('*') if p.is_file()})
            return self.result
        except Exception as exc:
            data.write_json(self.output_root/'FAILURE.json',{'status':'FAILED','error':str(exc),'traceback':traceback.format_exc(),
                'note':'Inputs were not changed. Partial figures are not a completed report.'})
            raise
