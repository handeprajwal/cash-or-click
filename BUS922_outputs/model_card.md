# Model card – Payment Readiness Decision Tool

**Data:** Global Findex 2025 microdata (World Bank Development Research Group & Gallup 2025), file `findex_microdata_2025_labelled_update112425.csv`, 144,090 respondents.

**Intended use:** market- and segment-level planning of payment options by e-commerce and payment firms. Not for decisions about individual people. Cash on delivery stays available in every scenario.

## Models

* **Model A – Shops online (fin26b):** XGBoost, test ROC-AUC 0.833 (95% CI 0.825–0.842), Brier score 0.149, n = 67,734.
* **Model B – Pays only in cash on delivery (fin27):** Random forest, test ROC-AUC 0.682 (95% CI 0.660–0.705), Brier score 0.195, n = 20,522.
* **Model C – No account among connected adults:** XGBoost, test ROC-AUC 0.821 (95% CI 0.815–0.828), Brier score 0.139, n = 132,661.

## Fairness

| model   | group    | AUC_by_group                                                                                   |       gap | meets_0.05_rule   |
|:--------|:---------|:-----------------------------------------------------------------------------------------------|----------:|:------------------|
| A       | female01 | {"0.0": 0.817, "1.0": 0.85}                                                                    | 0.0323238 | True              |
| A       | age_band | {"15-24": 0.82, "25-34": 0.803, "35-44": 0.835, "45-54": 0.84, "55-64": 0.82, "65+": 0.834}    | 0.037108  | True              |
| A       | inc_cat  | {"q1_poorest": 0.814, "q2": 0.846, "q3": 0.839, "q4": 0.824, "q5_richest": 0.81}               | 0.0357013 | True              |
| B       | female01 | {"0.0": 0.674, "1.0": 0.692}                                                                   | 0.0174358 | True              |
| B       | age_band | {"15-24": 0.63, "25-34": 0.664, "35-44": 0.708, "45-54": 0.737, "55-64": 0.665, "65+": 0.755}  | 0.124775  | False             |
| B       | inc_cat  | {"q1_poorest": 0.677, "q2": 0.64, "q3": 0.678, "q4": 0.7, "q5_richest": 0.677}                 | 0.0599499 | False             |
| C       | female01 | {"0.0": 0.811, "1.0": 0.828}                                                                   | 0.0160952 | True              |
| C       | age_band | {"15-24": 0.806, "25-34": 0.812, "35-44": 0.823, "45-54": 0.818, "55-64": 0.824, "65+": 0.792} | 0.0312691 | True              |
| C       | inc_cat  | {"q1_poorest": 0.791, "q2": 0.809, "q3": 0.813, "q4": 0.827, "q5_richest": 0.841}              | 0.0494396 | True              |

## Limitations

* Survey data show associations, not causes.
* Online shopping is asked only of adults with an account, debit card or mobile money; online shopping by unbanked adults is not observed.
* The 2024 microdata have no records for the UAE or Qatar (the latest UAE microdata are from 2021 and do not ask how online purchases are paid); MENA samples are small, so MENA results have wide uncertainty.
* Shopper types (Step 8B) summarise groups of adults. They overlap, and they are not labels for individual people.
* India (Step 8C) is analysed on its own and compared with MENA. The pooled models have no country input, so India's market settings are those of the South Asia region (corrected with a market offset); attitude items are compared descriptively and are not model inputs.