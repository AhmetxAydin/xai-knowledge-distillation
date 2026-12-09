# Evidence brief (not the final report)

Final source run: `20261209T172954_664862Z`. 48 frozen models; no new training or selection.

## RQ1 — Fidelity vs explanation agreement
Fixed validation-selected pairs across datasets: 116; test tolerance retained in 92 (79.3%). Common-SHAP median Spearman for all fixed pairs: 0.7025; retained exploratory subset: 0.7190. These pooled pair summaries are descriptive. See matched teacher–student summary for the three-way comparison.

## RQ2 — Complexity vs fidelity
HAR compact spline: 40 vs 540 functions, 92.59% reduction, 3.88% extra test logit RMSE.

## Failure analysis
Use reference subgroup, outcome, extrapolation and case tables. Do not infer a causal mechanism from attribution differences.

## Limitations
- Two datasets and one fixed teacher per dataset: no universal architecture ranking or causal dimensionality inference.
- HAR is a derived binary walking vs stairs task, not the original six-class task; 16 training, 5 validation, 9 test subjects.
- HTRU2 has unknown source-level dependence; ambiguous F003/F004/F007/F008 feature names remain IDs.
- The compact +10% selection rule was defined after development, before final test; it is exploratory.
- 116 validation-matched pairs may share models; 92 retained and 24 not retained are descriptive post-test subsets. No equivalence claim.
- SHAP is interventional on a fixed empirical 100-row training background and raw score scale. Not conditional or causal; group sums are not coalition SHAP.
- Structural size is a proxy, not human-tested interpretability; 128-leaf CART and 540-function spline need not be easy to understand.
- Training stability uses 10 repeats; pairwise comparisons are dependent. Test bootstrap uses 1000 paired resamples; nine HAR clusters limit inference.
- Failure cases selected by large absolute logit residuals are illustrative, not representative or causal. Extrapolation and subgroup patterns suggest hypotheses only.
- Spline is a regularized additive B-spline surrogate, not orthogonal PCE/HDMR. No analytic Sobol indices are claimed.
- Test files were read for preparation/audit in NB01, not used for training or model selection in NB02–08; no test-based tuning in NB09/10.
- This notebook verifies stored artifacts and recomputes summaries; it is not an independent rerun of training.

## Required remaining deliverables
Part A max 3 pages including comparison table and two justified open problems; >=10 peer-reviewed sources, >=5 from 2021 onward, DOI/stable URL. Parts A+B max 8 pages excluding references. English LaTeX PDF, GitHub reproducibility README, truthful AI disclosure. Verify source metadata and page count before submission.

## Source lineage
Every input file is checked against recorded manifests. `source_hashes.json` documents the chain; `source_table_map.json` maps loaded tables. CSVs and plots are report aids, not a final manuscript.
