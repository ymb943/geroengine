# Reading the result tables

Each UTF-8 CSV starts with a header. Row counts below exclude the header. The [manifest](manifest.json) records the SHA-256 of each distributed file. If a check fails after a spreadsheet editor rewrites a file, restore the original bytes before comparing results.

## Targets

[S-Dat.csv](S-Dat.csv) contains 134 unique cell type and gene combinations from the VAE simulations under standard clamping. The forward effect is simulated old expression minus observed young expression. The reverse effect on the same aging axis is observed old expression minus simulated young expression.

- Filter `Forward_direction` to nonempty values for the 99 forward entries retained in all 12 folds.
- Filter `Reverse_direction_aging_axis` to nonempty values for 86 reverse entries.
- `Recovery_class` distinguishes targets found only in one direction from those shared with consistent signs. An empty direction means absence from that consensus list. The two fold counts refer to the forward analysis and remain empty for the 35 reverse-only entries.

## Regulators

[The complete regulator table](GeroEngine_regulator_control_production.csv) contains 344 transcription factors for each of four cell type and target direction combinations. Use `Cell_type`, `Target_direction` and `Regulator` as the key. Use `Display_symbol` for presentation. Selection and display are recorded separately from test eligibility. Ten entries were target genes in the list being tested and have no test results.

[Supplementary Table 5 data](GeroEngine_S_Table_5.csv) contain only eligible combinations. The `production_row` column is a one-based index into the complete table, excluding its header. Keep the original row order for joins. Each combination has scores and results for degree-matched sampling, uniform sampling and degree-preserving rewiring. Within-list adjustment covers all eligible transcription factors in that list. The pooled matched adjustment covers all 1,366 combinations. The checker recomputes Benjamini–Hochberg adjustments from recorded empirical P values. It does not repeat the random draws.

## Model comparisons

[Paired comparisons](paired_contrast_rows.csv) contain 3,060 rows. Each row compares two models for the same evaluation. `difference` equals `score_a` minus `score_b`. Check `direction_note` before interpreting the sign. Identifiers that do not apply to a scenario are blank. The primary forward and reverse analyses contribute 360 rows each. Unseen-age male and original cross-sex comparisons contribute 540 and 1,800 rows. Donors recur across evaluations. The separate three-arm female training comparison is outside the scope of this table.

## Pathway enrichment

[Pathway results](GeroEngine_pathway_enrichment.csv) combine six cell type and model groups with 471 significant over-representation results. The two libraries are KEGG 2019 Mouse and GO Biological Process 2021. `Genes` is a semicolon-separated list, and `Hit_count` is its length. `Adjusted_P_value` is below 0.05 for each retained term. `inf` denotes an infinite value returned in the original enrichment output. The two `Old_` fields come from that output and do not denote age groups. Tables 5 and 6 show selected pathways.

