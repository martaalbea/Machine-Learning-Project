# Home Credit Default Risk: Machine Learning Project

Machine Learning [P375] · CUNEF Universidad · Final Assignment (continuation of the Initial Assignment)

## Authors

| Full name | CUNEF email |
|---|---|
| Marta Albea Hernández | m.albea@cunef.edu |
| Montserrat Rodriguez-Pina Gómez | m.rodriguezpina@cunef.edu |
| Elena Saez Pujades | e.saez@cunef.edu |

**GitHub repository:** https://github.com/martaalbea/Machine-Learning-Project

## Repository structure and how to reproduce it

```
README.md
requirements.txt
data/                      empty in the submission (the Kaggle rules forbid redistributing the data)
notebooks/
  00_data-description_target.ipynb      data types, target, TRAIN/TEST SPLIT, distributions, category frequencies
  01_missing_and_erroneous.ipynb        missing values (chi-square tests), erroneous values, cleaning
  02_outliers_target_correlation.ipynb  outliers, relation with the target, hypothesis test, redundancy
  03_feature_engineering.ipynb          transformations, ratios, aggregations, feature selection
  04_modeling.ipynb                     [Montse] base model and candidate algorithms
  05_hyperparameter_tuning.ipynb        [Montse] hyperparameter selection
  06_final_evaluation.ipynb             [Montse] final training and evaluation on test
src/
  cleaning.py              clean_data / fit_caps / DataCleaner (outlier limits learned on train)
  features.py              FeatureBuilder (new variables + feature selection)
  pipeline.py              [Montse] common modelling pipeline
```

**To reproduce:**
1. Download `application_train.csv` from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) and put it in `data/`.
2. `pip install -r requirements.txt` (tested with Python 3.13, pandas 3.0, scikit-learn 1.9, LightGBM 4).
3. Run the notebooks in order from the `notebooks/` folder (or from the repository root). Notebook 00 creates `data/train.csv` and `data/test.csv` (ignored by Git). All paths are relative to the repository.

## 1. Business problem

Home Credit offers consumer loans to people with little or no credit history, a segment that traditional banks often reject. The goal is to predict, **at application time**, whether a client will have repayment difficulties, so that the lender can approve more reliable applicants and reduce defaults.

### 1.1 Why it matters (evidence)

**Financial exclusion is large.** According to the World Bank's Global Findex 2021, 1.4 billion adults (24 % of adults worldwide) still have no financial account ([World Bank](https://blogs.worldbank.org/en/allaboutfinance/expanding-benefits-financial-services)). These people have no bank history that a standard credit score could use, and they are the market of Home Credit (see the [Kaggle competition description](https://www.kaggle.com/competitions/home-credit-default-risk)).

**A wrong decision is costly in both directions, and in our data the errors are unbalanced.** In `application_train.csv` (307,511 loans), 24,825 clients (**8.07 %**) had payment difficulties. Approving one of them causes a credit loss; rejecting one of the other 91.93 % means lost business and keeps a reliable client out of the financial system.

**The applicants are hard to score with history-based tools: the information is incomplete** (computed on the training set, notebooks 01 and 02):

| Evidence | Value |
|---|---|
| Applicants without employment history (`DAYS_EMPLOYED` = placeholder; all pensioners/unemployed) | 17.9 % |
| Applicants without the external score `EXT_SOURCE_1` / `EXT_SOURCE_3` | 56 % / 20 % |
| Applicants with no housing information at all | 47 % |
| Applicants with no credit bureau enquiry data | 13.5 % |

**The signal is weak and spread over many variables.** The strongest linear correlation of any single variable with the target is |0.18| (`EXT_SOURCE_3`); the other two external scores are -0.16 and -0.155, and everything else is below 0.08. The effects are not always monotonic (for example the default rate by quintile of `CREDIT_GOODS_RATIO` goes 6.8 %, 4.8 %, 6.8 %, 9.5 %, 11.4 %, notebook 03). Missing values are themselves informative: clients without housing data default 9.25 % against 7.01 % (chi-square p < 0.001, notebook 01).

### 1.2 Limitations of existing solutions, and why machine learning helps

- **Traditional scorecards** are, in practice, logistic regressions on a few binned variables (see the review in [this paper](https://pmc.ncbi.nlm.nih.gov/articles/pmid/39133710)). They are transparent and accepted by regulators, but they assume additive, mostly linear effects, need complete information and cannot easily use patterns such as "missing means riskier" or interactions between variables.
- **Rule-based policies** are rigid (a fixed cut-off on one or two variables) and tend to reject reliable applicants.
- **Machine learning** models (gradient boosting, random forest) can combine many weak signals, use missing-value patterns and non-linear effects. The literature reports that they often beat logistic regression in predictive accuracy, while their lack of interpretability is the obstacle to adoption ([same review](https://pmc.ncbi.nlm.nih.gov/articles/pmid/39133710)). That is why our modelling keeps a logistic regression as the **base model** and compares it with the richer algorithms.

**First evidence from our own data (notebook 03, section 18).** With a hold-out part of the training set, no tuning, and the same applicants, we compared four ways of ranking clients by risk:

| Ranking method | ROC-AUC | Default rate among the 70 % approved |
|---|---|---|
| Approve everybody | - | 8.07 % |
| One variable (`EXT_SOURCE_MEAN`) | 0.715 | 4.71 % |
| Classic scorecard (logistic regression, 14 traditional variables) | 0.734 | 4.43 % |
| Logistic regression, 72 engineered variables | 0.748 | 4.13 % |
| LightGBM, 72 engineered variables | 0.763 | 3.92 % |

At the same approval rate (70 %), LightGBM yields about **12 % fewer defaults among the approved clients** than the classic scorecard, and 14 % fewer if the lender approves only 60 %. Half of the improvement comes from better variables (feature engineering) and half from a non-linear model. This is indicative (one validation split, untuned models, no cost model); the official comparison with cross-validation is in notebook 04.

## 2. Data source

- **Dataset:** Home Credit Default Risk (Kaggle competition): https://www.kaggle.com/competitions/home-credit-default-risk
- **File used:** `application_train.csv`, one row per loan application (307,511 rows and 122 columns).

**Advantages:** large sample, many variables, a well-defined target, abundant documentation and realistic data quality problems (missing values, placeholder values, outliers).

**Disadvantages:** data from 2018 and from a single lender; many anonymised variables; strong class imbalance (8.07 % of clients with payment difficulties); many missing values; sensitive variables such as gender; no application date (so no time-based validation); and competition terms that forbid redistributing the data, so the `data/` folder is empty in the submission.

## 3. Problem formulation

| Element | Definition |
|---|---|
| Learning type | Supervised learning |
| Task | Binary classification |
| Target | `TARGET` (1 = client had payment difficulties, 0 = all other cases) |
| Features | The application variables: demographics, income, employment, loan amount, housing, external scores (`EXT_SOURCE_1/2/3`), credit bureau enquiries, etc., plus the engineered variables of section 6. The identifier `SK_ID_CURR` is excluded. |

### 3.1 Dataset partitioning (split strategy)

| Subset | Size | Use |
|---|---|---|
| **Train** | 80 % (246,008 rows, 19,860 positives) | exploration, cleaning limits, feature engineering, model selection and tuning (by stratified cross-validation **inside** train) |
| **Test** | 20 % (61,503 rows, 4,965 positives) | **opened once**, in the final evaluation (notebook 06) |

- **Stratified random split** on `TARGET` (`random_state = 42`): the default rate is 8.073 % in both subsets, so their metrics are comparable.
- **Why a test set kept apart:** it simulates new clients. Anything learned from it (a percentile, a median, a selected variable) would make the final result optimistic, so *everything learned from data is learned on train* (outlier limits, group medians, list of frequent categories, feature selection, imputation values). The first version of the project computed an outlier percentile on the whole file; this was corrected.
- **Why 80/20:** the test set keeps about 4,970 positives, enough for a stable ROC-AUC / PR-AUC estimate, and train keeps about 246,000 rows for learning.
- **Why random and not by date:** the file has no application date. A real deployment should be validated on later applications.
- **Model selection and tuning** use stratified K-fold cross-validation inside train, with the cleaning and feature steps **re-fitted in every fold** (they are scikit-learn transformers, so a validation fold never influences them).

> **[Montse]** Evaluation metric: state the chosen metric(s) and justify them (notebook 00 already concludes that accuracy is not valid for an 8 % positive class and proposes ROC-AUC and PR-AUC), model comparison, hyperparameter selection, final results and conclusions.

## 4. Exploratory analysis: main results

See notebooks 00 to 02 (each section ends with *Conclusions* and *Actions*). The hypothesis test and the statistical evidence are summarised in sections 5 and 6.

## 5. Cleaning (notebooks 01 and 02, `src/cleaning.py`)

Every decision comes from an analysis with a conclusion and an action. All of it is in **one function**, `clean_data(df, caps)`, applied identically to train, test and new clients; the only values learned from data (the outlier limits) are learned on train with `fit_caps(train)`. In a pipeline the transformer `DataCleaner` does both.

| Problem found | Evidence | Decision |
|---|---|---|
| `DAYS_EMPLOYED = 365243` (1,001 years) | 17.9 % of rows, all pensioners / unemployed; they default less (5.4 % vs 8.7 %) | Replace by `NaN` and add the indicator `DAYS_EMPLOYED_ANOM`. Rows are kept |
| `XNA` in `ORGANIZATION_TYPE` | the same 17.9 % of rows as the placeholder above | Category `"Not applicable"` |
| `XNA` in `CODE_GENDER`, `Unknown` in `NAME_FAMILY_STATUS` | 2 rows each in train | `NaN`, mode imputed later in the pipeline |
| `OCCUPATION_TYPE` missing (31 %) | missing for 100 % of pensioners and unemployed | Category `"Not reported"` |
| `OWN_CAR_AGE` missing (66 %) | missing for all 162,413 clients without a car (and for only 5 car owners) | Keep (`FLAG_OWN_CAR` already says it) |
| Housing block: 47 columns missing together (47 % of clients) | the clients default more: 9.25 % vs 7.01 % | One indicator `HOUSING_MISSING` |
| Missing values related to the target? | **Chi-square tests** (10 valid tests, Bonferroni alpha = 0.005): 8 significant, e.g. housing block odds ratio 1.35, `AMT_REQ_CREDIT_BUREAU_*` 1.38, `EXT_SOURCE_3` 1.21. Effect sizes are small (Cramér's V <= 0.041) | Missingness is kept as information; the rest is imputed with train statistics inside the pipeline |
| `OWN_CAR_AGE` peak at 64-65 years | 2,636 clients (3.2 % of car owners); default rate similar to other car owners (8.5 % vs 7.2 %) | Not provably wrong: keep |
| Isolated extreme values | Rule computed on train: largest value >= 3 x the second largest. 5 variables: `AMT_INCOME_TOTAL` (117 million vs 18 million), `OBS_30/60_CNT_SOCIAL_CIRCLE` (348 / 344 vs 47), `DEF_30/60_CNT_SOCIAL_CIRCLE` (34 / 24 vs 8 / 7) | Cap at the **99.99th percentile of train**: only 10-21 values per variable (<= 0.009 % of the rows). Rows are kept |

**Correction made after the instructor's feedback on the outliers.** The first version capped at the 99.9th percentile of the *whole file*, which changes hundreds of values per variable (not isolated ones) and used test information. Now the percentile is learned on train, it changes at most 21 values per variable, and the limits are part of `clean_data`.

**Statistical support of the main hypothesis (notebook 02, section 14.3).** Clients with `EXT_SOURCE_3` < 0.3 default 17.28 % (95 % CI 16.87-17.69) against 3.35 % (3.17-3.54) of those with `EXT_SOURCE_3` >= 0.7. Two-proportion z-test: z = 61.6, p < 1e-300; difference 13.9 points (95 % CI 13.5-14.4), relative risk 5.2 (95 % CI 4.9-5.5). The default rate falls monotonically across the deciles of the score (19.9 % to 3.3 %).

**Redundancy of the housing columns (notebook 02, section 15.2).** For the 14 housing characteristics the `_AVG`, `_MEDI` and `_MODE` versions are missing in exactly the same rows and have Spearman correlation 0.98-1.00 (`_AVG`-`_MEDI`) and 0.92-0.99 (`_AVG`-`_MODE`), with the same correlation with the target (differences <= 0.0001). We keep one version.

## 6. Features (notebook 03, `src/features.py`)

`FeatureBuilder` is a scikit-learn transformer. Stateless steps use only the row; fitted steps (group medians, frequent categories) are learned on train.

| Type | New variables | Why |
|---|---|---|
| **Transformations** | `LOG_AMT_INCOME_TOTAL`, `LOG_AMT_CREDIT`, `LOG_AMT_ANNUITY`, `LOG_AMT_GOODS_PRICE` | skewness 1.2-4.2 becomes -0.3-0.2; matters for linear models |
| **Ratios** | `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `ANNUITY_CREDIT_RATIO`, `CREDIT_GOODS_RATIO`, `INCOME_PER_PERSON`, `CHILDREN_RATIO`, `EMPLOYED_BIRTH_RATIO`, `SOCIAL_DEF_RATIO` | burden of the loan, stability of the client; non-monotonic patterns that trees can use |
| **Row aggregations** | `EXT_SOURCE_MEAN/MIN/MAX/STD/MISSING_COUNT`, `DOCUMENT_COUNT`, `BUREAU_REQ_TOTAL`, `CONTACT_COUNT`, `ADDRESS_MISMATCH_COUNT` | the mean of the 3 scores is more related to the target (0.204) than any single score (0.167) and is missing in only 0.1 % of clients; counts summarise 6-20 weak columns |
| **Group aggregations (fitted on train)** | `INCOME_VS_OCCUPATION`, `INCOME_VS_ORGANIZATION` | income relative to the median of the client's occupation / organisation |
| **Rare categories (fitted on train)** | categories below 0.5 % grouped as `"Rare category"` | e.g. `ORGANIZATION_TYPE` 58 -> 30 categories; 0.4 % of the values affected |

**Feature selection.** 145 candidates -> **72 variables**, with explicit rules decided on a *selection part* (75 % of train) and evaluated on a *validation part* (25 %) that never took part in the decisions:

| Rule | Removed | Left |
|---|---|---|
| Start: cleaned data + 23 new variables | - | 145 |
| 2. Housing `_MEDI` / `_MODE` versions (same variable, see section 5) | 28 | 117 |
| 3. Near-constant (one value in >= 99.9 % of rows): `FLAG_MOBIL` and 9 `FLAG_DOCUMENT_*` | 10 | 107 |
| 4. Redundancy: among pairs with \|Spearman\| >= 0.95 keep the one more related to the target (e.g. an amount and its log, `FLAG_EMP_PHONE` = 1 - `DAYS_EMPLOYED_ANOM`) | 14 | 93 |
| 5. Low importance in LightGBM (< 0.05 % of the gain; missing-value indicators protected) | 21 | **72** |

| Feature set (validation part, ROC-AUC) | Variables | LightGBM | Logistic regression |
|---|---|---|---|
| A. Cleaned data, no new variables | 122 | 0.7549 | 0.7445 |
| B. + all new variables | 145 | 0.7633 | 0.7494 |
| C. After rules 1-4 | 93 | 0.7629 | 0.7488 |
| D. **Final selection** | **72** | **0.7628** | **0.7482** |

The new variables improve both models (+0.0084 and +0.0049 AUC) and the selection halves the number of variables with no meaningful loss. The most important variable is the new `EXT_SOURCE_MEAN` (20 % of the gain). Imputation, scaling and encoding are done in the modelling pipeline, fitted on train.

```python
from sklearn.pipeline import Pipeline
from src.cleaning import DataCleaner
from src.features import FeatureBuilder

features = Pipeline([("clean", DataCleaner()), ("features", FeatureBuilder())])
# then: imputation, scaling, one-hot encoding and the model (everything is re-fitted in each CV fold)
```

## 7. Modelling, results and conclusions

> **[Montse]** Base model (logistic regression) and candidate algorithms (tree, random forest, XGBoost, LightGBM) with cross-validation on train; the chosen algorithm and why; hyperparameter selection; final training on the whole train set and a **single** evaluation on test; metric, results and conclusions. Coordinate the common pipeline (`src/pipeline.py`).

## 8. Final conclusions and presentation

> **[Marta]** Final conclusions, link to the presentation and the final review of the repository.
