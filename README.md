# Beyond Predictive Fidelity

**Explanation Agreement and Stability in Interpretable Knowledge Distillation**  
Ahmet Yasin Aydın — MSc Candidate Research Assignment, December 2026

This study investigates whether interpretable students that approximate a frozen black-box teacher also preserve its explanations, and how student complexity affects predictive fidelity and explanation stability. It compares CART regression trees and ridge-regularized additive B-spline surrogates of XGBoost teachers. These are literature-inspired interpretable surrogates, **not** implementations of polynomial chaos expansion (PCE), orthogonal HDMR or analytic Sobol indices.

## Research questions

1. When does predictive fidelity fail to preserve explanation agreement between students and their teacher?
2. How much structural simplification is possible without sacrificing fidelity or explanation agreement?

Training-resampling experiments and failure analysis complement these two questions.

## Datasets

| Dataset | Features used | Train | Validation | Test | Source |
|---|---:|---:|---:|---:|---|
| HTRU2 | 8 | 10,738 | 3,580 | 3,580 | [UCI](https://doi.org/10.24432/C5DK6R) |
| UCI HAR (binary walking vs. stairs) | 540 | 2,469 | 816 | 1,387 | [UCI](https://doi.org/10.24432/C54S4K) |

HTRU2 partitions preserve exact-input groups. HAR retains the official test subjects and uses participant-disjoint training and validation splits (16/5/9 participants); 21 duplicate columns are removed based on training data. Notebook 01 downloads the public datasets and constructs the splits. Raw datasets and fitted models are not required downloads from this repository.

## Experimental pipeline

Run the notebooks in numeric order, using one consistent workspace and environment. Each stage checks the preceding stage's recorded artifacts.

| Notebook | Purpose | Expected final status |
|---|---|---|
| 01 | Dataset acquisition, preprocessing and audit | `READY_FOR_PILOT` |
| 02 | Pilot experiments and dataset validation | `PILOT_COMPLETE` |
| 03 | Teacher optimization and freezing | `TEACHER_FROZEN` |
| 04 | CART logit distillation (36 candidates) | `CART_COMPLETE` |
| 05 | Additive spline logit distillation (40 candidates; 2 ranking fits) | `SPLINE_COMPLETE` |
| 06 | Validation fidelity, capacity representatives and locked selection | `FIDELITY_COMPLETE` |
| 07 | Explanation agreement and SHAP on validation | `EXPLANATION_COMPLETE` |
| 08 | Student training-bootstrap stability | `STABILITY_COMPLETE` |
| 09 | Final held-out test and failure analysis | `FINAL_TEST_COMPLETE` |
| 10 | Artifact verification and scientific report synthesis | `REPORT_READY` |

The two students regress the frozen teacher's raw margins. Evaluation distinguishes fidelity to the teacher from classification performance against true labels. Model selection and validation matching are completed before final evaluation. Native student explanations and a common interventional SHAP definition are evaluated separately. Structural complexity is measured using actual leaves or active univariate functions; these are proxies, not human-validated measures of interpretability.

## Reproducing the experiments in Google Colab

1. Use a CPU Colab runtime with Internet access and a Google account with sufficient Drive storage. Open notebook 01 from the `notebooks/` directory (download/open in Colab, or use Colab's GitHub tab).
2. Check the recorded environment below. If necessary, install the compatible dependencies in a separate setup cell before importing libraries. Restart the runtime after changing installed packages, then check the environment again. Use compatible, consistent versions across all ten notebooks. The following command installs the recorded direct dependencies from the repository after it has been uploaded:

   ```python
   %pip install -r https://raw.githubusercontent.com/AhmetxAydin/xai-knowledge-distillation/main/requirements.txt
   ```

   This is a Colab setup command, not a cell in the experiment notebooks. Run it only when necessary. It is not a complete transitive dependency lock; installation in a different runtime has not been tested.
3. Mount your own Google Drive when prompted. Use a **new, empty** project directory at `/content/drive/MyDrive/TUBITAK_1001_XAI`. Notebook 01 creates the directory and subdirectories. If that location already contains an experiment, choose a new directory name and update the `ROOT` assignment consistently in all ten notebooks before starting. Do not delete or overwrite an existing experiment to reproduce the study.
4. Execute notebook 01 from top to bottom. Proceed to notebook 02 only if the audit succeeds. Continue through notebook 10 in order, checking the expected final status after each stage. The datasets, protocol, fitted models, manifests, logs and figures are generated in the Drive workspace, not in the GitHub checkout.
5. Do not mix artifacts from different runs or rerun completed stages in the same workspace. Completed-manifest guards deliberately stop accidental overwrites. On a hash, environment or review error, diagnose the underlying mismatch; do not bypass the integrity checks. A fresh end-to-end reproduction should begin in a separate empty workspace.
6. Notebook 10 produces report tables, figures and an evidence ZIP under `results/10_report/<run_id>/` within the Drive workspace. The saved test model-pair agreement CSV is available under `results/09_final_test/<run_id>/explanation_agreement.csv`.

Notebook 01 reads test data for acquisition, preprocessing and auditing. Test data are not used for training or model selection in notebooks 02–08. Notebook 09 performs the locked final evaluation, and notebook 10 verifies and summarizes stored results without additional fitting or test-based reselection.

### Recorded runtime

Python 3.13.18, Linux x86-64, Google Colab CPU; random seed 42. Direct package versions were taken from the recorded notebook environment outputs: NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, joblib 1.6.0, SHAP 0.54.1, Matplotlib 3.10.0 and requests 2.34.2. `threadpoolctl` is also required; its exact historical version was not recorded. Colab supplies IPython and `google.colab`. See [Colab runtime documentation](https://research.google.com/colaboratory/runtime-version-faq.html) and [scikit-learn model persistence guidance](https://scikit-learn.org/stable/model_persistence.html).

## Recorded findings

- HTRU2: 92 of 116 validation-matched CART–spline pairs retain the probability-RMSE gap tolerance of 0.01 on test. Common-SHAP Spearman agreement is as low as 0.2143 within the retained subset. These pairwise summaries are descriptive because pairs share model endpoints.
- HAR: the compact spline uses 40 rather than 540 functions (92.59% fewer), with 3.88% higher test logit RMSE than the best-fidelity spline. Its test accuracy is 96.68%, equal to the recorded teacher accuracy. HAR has no validation-matched cross-family pairs at the fixed tolerance, so HAR agreement comparisons do not establish disagreement at equal fidelity.
- HAR explanation stability improves at coarser grouping levels, while individual feature selection is unstable across training resamples. Group-level agreement does not establish causal correctness.

Selected aggregate results are in `results/`. These files are historical evidence, not a complete replay workspace. The recorded final-test run is `20261209T172954_664862Z`; report-synthesis run is `20261209T173824_604686Z`. Notebook 10 recorded verification of 999 source files and numerical replay checks. An independent clean-environment end-to-end reproduction has not been verified. Exact numerical agreement may depend on the runtime and dependencies.

## Limitations

Two tasks and one frozen teacher per task limit generalization. HAR is a derived binary task and its nine test participants limit independent inference. The compactness rule is exploratory; structural size does not prove human interpretability. Interventional SHAP is not a causal or dependence-aware conditional explanation. Grouped attribution sums are not coalition SHAP. Training stability uses ten bootstrap refits per compact student; final-test intervals use 1,000 paired resamples. The study is preliminary evidence for future work on analytically decomposable students, not a PCE/HDMR implementation.

## Method references

- Lu and Lee, *Knowledge Distillation Decision Tree for Unravelling Black-Box Machine Learning Models* (2025), [DOI](https://doi.org/10.51387/25-NEJSDS84). CART here is a standard logit-regression-tree surrogate, not an exact KDDT replication.
- Tan et al., *Considerations When Learning Additive Explanations for Black-Box Models* (2023), [DOI](https://doi.org/10.1007/s10994-023-06335-8). The spline implementation is a B-spline/ridge adaptation.
- Lundberg et al., *From local explanations to global understanding with explainable AI for trees* (2020), [DOI](https://doi.org/10.1038/s42256-019-0138-9).
- Chen and Guestrin, *XGBoost: A Scalable Tree Boosting System* (2016), [DOI](https://doi.org/10.1145/2939672.2939785).
