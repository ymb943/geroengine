"""Read-only reporting for closing the existing reviewer requests."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from figures.research_geroengine_figures_base import ResearchGeroengineFiguresCommand
from figures import research_geroengine_figures_female_adapter as adapter
from figures import research_geroengine_figures_reviewer_evidence as evidence


class ReviewerEvidenceCommand(ResearchGeroengineFiguresCommand):
    def execute(self):
        # 1. Resolve declared input roots and reject source/output overlap.
        self.completed_root, self.base_roots, self.run_records, self.output_root = evidence.validate_config(self.config)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.app = self.config.app
        self.tracked_inputs = {}
        try:
            # 2. Verify the shared report and figure-source release; no modules are refitted.
            self.project_root = Path(__file__).resolve().parents[1]
            self.source_identity = adapter.verify_source_modules(self.project_root)
            self.source_identity.to_csv(self.output_root/'source_identity.csv', index=False)
            for relative in ['figures/research_geroengine_figures_reviewer_evidence.py',
                             'figures/research_geroengine_figures_reviewer_evidence_run.py']:
                path = self.project_root/relative
                self.tracked_inputs[str(path)] = adapter.sha256(path)

            # 3. Verify/reload the complete frozen A/B/C result using the existing adapter.
            (self.female_metrics, self.female_pairs, self.female_donors, self.female_lock,
             self.integrity, self.reconciliation, self.cohort_status, self.reference_summaries,
             self.reference_locks) = adapter.load_completed_result(
                self.completed_root,evidence.COHORTS,evidence.ARMS,self.tracked_inputs)
            self.reconciliation.to_csv(self.output_root/'female_summary_reconciliation.csv',index=False)
            self.cohort_status.to_csv(self.output_root/'female_source_status.csv',index=False)

            # 4. Reuse the existing comparison builder, retaining every method and control.
            self.female_comparisons = adapter.build_original_metric_comparisons(
                self.female_metrics,self.female_donors,self.output_root/'female')
            self.female_donors.to_csv(self.output_root/'female_target_donor_metrics.csv',index=False)

            # 5. Load original primary male CSVs through inherited filename mappings.
            # Disable only explicitly; never silently substitute the refitted arm A.
            self.base_data,self.base_inventory,self.base_raw_tables = evidence.load_base_tables(
                self,self.base_roots,self.app.reviewer_expected_folds,self.tracked_inputs)
            self.base_inventory.to_csv(self.output_root/'base_input_inventory.csv',index=False)
            self.base_data.to_csv(self.output_root/'base_recorded_metrics.csv',index=False)

            # 6. Summarize existing scores and within-pair differences (descriptive B1).
            self.base_summary,self.base_pairs,self.base_pair_summary = evidence.describe_base(self.base_data)
            self.base_summary.to_csv(self.output_root/'base_metric_summary.csv',index=False)
            self.base_pairs.to_csv(self.output_root/'base_paired_differences.csv',index=False)
            self.base_pair_summary.to_csv(self.output_root/'base_pair_summary.csv',index=False)

            # 7. Collect bounded code/record excerpts for Methods, without executing them.
            if self.app.reviewer_method_evidence == 'True':
                (self.method_matches,self.method_files,self.method_coverage,
                 self.method_text) = evidence.source_excerpts(self.project_root,self.run_records,self.tracked_inputs)
            else:
                self.method_matches=pd.DataFrame();self.method_files=pd.DataFrame()
                self.method_coverage=pd.DataFrame([{'status':'EXPLICITLY_DISABLED'}])
                self.method_text='Methods-source collection was explicitly disabled.\n'
            self.method_matches.to_csv(self.output_root/'method_source_matches.csv',index=False)
            self.method_files.to_csv(self.output_root/'method_source_inventory.csv',index=False)
            self.method_coverage.to_csv(self.output_root/'method_evidence_status.csv',index=False)
            (self.output_root/'METHOD_SOURCE_EXCERPTS.md').write_text(self.method_text,encoding='utf-8')

            # 8. Record reviewer-linked manual actions; do not mark unresolved items done.
            self.actions = evidence.action_register()
            self.actions['completion']='AUTHOR_RECONCILIATION_REQUIRED'
            self.actions.to_csv(self.output_root/'reviewer_actions.csv',index=False)
            self.scope={'task':'Reviewer-focused existing-evidence report',
                'base_summary':self.app.reviewer_base_summary,'method_source_lookup':self.app.reviewer_method_evidence,
                'new_model_training':'False','new_metric_scores':'False','new_figures':'False',
                'new_statistical_tests':'False','B2_metric_correlations':'False',
                'manuscripts_modified':'False','historical_defaults_promoted_to_run_values':'False',
                'raw_expression_or_checkpoints_read':'False','completed_input':str(self.completed_root),
                'base_roots':{k:str(v) for k,v in self.base_roots.items()},
                'verification_boundary':'Locked report bytes and recorded scalar checks; no biological metric recomputation',
                'record_paths':[str(p) for p in self.run_records],
                'submission_readiness':'NOT_AUTOMATICALLY_ASSESSED'}

            # 9. Write a compact report; no new renderer or outcome-selected recommendation.
            evidence.write_report(self.output_root,self.base_summary,self.base_pair_summary,
                self.female_comparisons['arm_summary'],self.method_coverage,self.scope)

            # 10. Recheck input immutability and register provenance.
            adapter.immutable_inputs(self.tracked_inputs)
            self.source_identity_after=adapter.verify_source_modules(self.project_root)
            pd.testing.assert_frame_equal(self.source_identity,self.source_identity_after)
            pd.DataFrame(self.integrity).drop_duplicates('path').to_csv(self.output_root/'artifact_integrity.csv',index=False)
            adapter.write_json(self.output_root/'input_hashes.json',self.tracked_inputs)

            # 11. Mark reporting completion, without declaring scientific issues resolved.
            self.summary={'status':'REVIEWER_EVIDENCE_REPORT_COMPLETE','time_label':self.config.time_label,
                'female_metric_rows':len(self.female_metrics),'female_donor_method_rows':len(self.female_donors),
                'base_summary_executed':self.app.reviewer_base_summary,
                'base_metric_rows':len(self.base_data),'base_pair_rows':len(self.base_pairs),
                'method_source_matches':len(self.method_matches),'explicit_run_records':len(self.run_records),
                'historical_method_values_certified':'False','scientific_error_review':'MANUAL_REVIEW_REMAINS',
                'new_model_training':'False','new_metric_scores':'False','new_figures':'False',
                'output_dir':str(self.output_root)}
            adapter.write_json(self.output_root/'run_summary.json',self.summary)
            adapter.write_json(self.output_root/'EVIDENCE_LOCK.json',{
                str(p.relative_to(self.output_root)):adapter.sha256(p)
                for p in sorted(self.output_root.rglob('*')) if p.is_file() and p.name!='EVIDENCE_LOCK.json'})
            print(self.summary)
            return self.summary
        except Exception as error:
            adapter.write_json(self.output_root/'FAILURE.json',{'error':type(error).__name__,
                'message':str(error),'output_is_complete':'False'})
            raise
