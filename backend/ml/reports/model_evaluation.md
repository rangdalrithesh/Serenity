# Serenity Model Evaluation Report

- **Generated:** 2026-12-09T09:48:57.618942+00:00
- **Dataset:** `students_mental_health_survey.csv` (7022 rows)
- **Splits:** Train 4914 | Validation 1054 | Test 1054
- **Target (`Mental_Health_Risk`) train mean / std:** `0.4653` / `0.1838`
- **Verdict:** **no model beats the baseline; the data shows no usable signal for these features**

## 1. Model Comparison (Train, 5-Fold CV on Train, Test)

| Model | Train MAE | Train R² | CV MAE (± std) | Test MAE | Test RMSE | Test R² | CV MAE Δ vs Mean | Test MAE Diff [95% Boot CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (mean) | 0.1482 | 0.0000 | 0.1483 (±0.0038) | 0.1483 | 0.1825 | -0.0001 | +0.00% | +0.0000 [+0.0000, +0.0000] |
| Dummy (median) | 0.1480 | -0.0008 | 0.1480 (±0.0037) | 0.1483 | 0.1825 | -0.0004 | +0.20% | +0.0001 [-0.0002, +0.0004] |
| LinearRegression | 0.1444 | 0.0458 | 0.1452 (±0.0044) | 0.1477 | 0.1798 | 0.0291 | +2.06% | +0.0006 [-0.0015, +0.0031] |
| RidgeCV | 0.1445 | 0.0457 | 0.1452 (±0.0044) | 0.1476 | 0.1798 | 0.0292 | +2.06% | +0.0007 [-0.0013, +0.0030] |
| LassoCV | 0.1445 | 0.0452 | 0.1450 (±0.0045) | 0.1477 | 0.1798 | 0.0292 | +2.19% | +0.0007 [-0.0013, +0.0029] |
| RandomForest (current) | 0.0959 | 0.5757 | 0.1473 (±0.0031) | 0.1490 | 0.1825 | -0.0006 | +0.69% | -0.0007 [-0.0036, +0.0023] |
| RandomForest (regularized) | 0.1401 | 0.1013 | 0.1453 (±0.0042) | 0.1479 | 0.1803 | 0.0233 | +2.00% | +0.0004 [-0.0018, +0.0028] |
| HistGradientBoosting | 0.1364 | 0.1501 | 0.1466 (±0.0034) | 0.1483 | 0.1815 | 0.0099 | +1.13% | +0.0000 [-0.0024, +0.0027] |

## 2. Test-Set Permutation Importance (`LassoCV`)

| Feature | MAE Impact (Mean) | Std |
|---|---:|---:|
| Course | +0.00284 | 0.00103 |
| Residence_Type | +0.00009 | 0.00007 |
| Diet_Quality | +0.00007 | 0.00005 |
| CGPA | +0.00004 | 0.00003 |
| Semester_Credit_Load | +0.00003 | 0.00013 |
| Social_Support | +0.00002 | 0.00003 |
| Financial_Stress | +0.00001 | 0.00003 |
| Age | +0.00000 | 0.00000 |
| Sleep_Quality | +0.00000 | 0.00000 |
| Physical_Activity | -0.00000 | 0.00002 |
| Extracurricular_Involvement | +0.00000 | 0.00000 |
| Gender | +0.00000 | 0.00000 |
| Family_History | +0.00000 | 0.00000 |
| Chronic_Illness | +0.00000 | 0.00000 |
| Counseling_Service_Use | -0.00001 | 0.00006 |
| Substance_Use | -0.00006 | 0.00005 |
| Relationship_Status | -0.00009 | 0.00004 |

## 3. Feature Correlations (training_split (n=4914))

### Numeric Features

| Feature | n | Pearson r | Pearson p | Spearman rho | Spearman p |
|---|---:|---:|---:|---:|---:|
| Age | 4914 | +0.0065 | 0.6496 | -0.0022 | 0.8757 |
| CGPA | 4904 | -0.0051 | 0.7221 | -0.0119 | 0.4060 |
| Semester_Credit_Load | 4914 | +0.0229 | 0.1083 | +0.0245 | 0.0855 |
| Financial_Stress | 4914 | -0.0112 | 0.4327 | -0.0130 | 0.3621 |

### Categorical Feature Means

| Feature | Category | Count | Target Mean | Target Std |
|---|---|---:|---:|---:|
| Sleep_Quality | Average | 1895 | 0.4670 | 0.1864 |
| Sleep_Quality | Good | 2514 | 0.4645 | 0.1818 |
| Sleep_Quality | Poor | 505 | 0.4625 | 0.1836 |
| Physical_Activity | High | 997 | 0.4709 | 0.1861 |
| Physical_Activity | Low | 1498 | 0.4627 | 0.1851 |
| Physical_Activity | Moderate | 2419 | 0.4646 | 0.1820 |
| Diet_Quality | Average | 3001 | 0.4596 | 0.1825 |
| Diet_Quality | Good | 970 | 0.4774 | 0.1822 |
| Diet_Quality | Poor | 943 | 0.4711 | 0.1886 |
| Social_Support | High | 1496 | 0.4653 | 0.1841 |
| Social_Support | Low | 961 | 0.4749 | 0.1864 |
| Social_Support | Moderate | 2457 | 0.4615 | 0.1825 |
| Substance_Use | (Missing) | 12 | 0.4183 | 0.1951 |
| Substance_Use | Frequently | 283 | 0.4536 | 0.1856 |
| Substance_Use | Never | 4148 | 0.4661 | 0.1837 |
| Substance_Use | Occasionally | 471 | 0.4668 | 0.1835 |
| Counseling_Service_Use | Frequently | 484 | 0.4805 | 0.1869 |
| Counseling_Service_Use | Never | 2988 | 0.4641 | 0.1827 |
| Counseling_Service_Use | Occasionally | 1442 | 0.4626 | 0.1849 |
| Extracurricular_Involvement | High | 1011 | 0.4648 | 0.1886 |
| Extracurricular_Involvement | Low | 1501 | 0.4672 | 0.1795 |
| Extracurricular_Involvement | Moderate | 2402 | 0.4643 | 0.1844 |
| Course | Business | 506 | 0.4142 | 0.1873 |
| Course | Computer Science | 696 | 0.5178 | 0.1777 |
| Course | Engineering | 755 | 0.4167 | 0.1786 |
| Course | Law | 964 | 0.4928 | 0.1758 |
| Course | Medical | 1482 | 0.4808 | 0.1821 |
| Course | Others | 511 | 0.4193 | 0.1779 |
| Gender | Female | 2423 | 0.4645 | 0.1823 |
| Gender | Male | 2491 | 0.4661 | 0.1853 |
| Relationship_Status | In a Relationship | 1467 | 0.4637 | 0.1829 |
| Relationship_Status | Married | 951 | 0.4724 | 0.1878 |
| Relationship_Status | Single | 2496 | 0.4635 | 0.1828 |
| Residence_Type | Off-Campus | 1961 | 0.4674 | 0.1866 |
| Residence_Type | On-Campus | 1942 | 0.4612 | 0.1804 |
| Residence_Type | With Family | 1011 | 0.4690 | 0.1848 |
| Family_History | No | 3407 | 0.4642 | 0.1849 |
| Family_History | Yes | 1507 | 0.4677 | 0.1813 |
| Chronic_Illness | No | 4663 | 0.4650 | 0.1839 |
| Chronic_Illness | Yes | 251 | 0.4698 | 0.1815 |

## 4. Gating Rule
- Requires CV MAE improvement >= `5%` over `Dummy (mean)` AND test R² > `0.05`.
- `any_model_usable`: `False`
- `random_forest_usable`: `False`
