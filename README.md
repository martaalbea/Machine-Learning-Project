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
  04_modeling.ipynb                     base model and candidate algorithms (cross-validation on train)
  05_hyperparameter_tuning.ipynb        hyperparameter selection (Optuna)
  06_final_evaluation.ipynb             final training, single evaluation on test, business view
src/
  cleaning.py              clean_data / fit_caps / DataCleaner (outlier limits learned on train)
  features.py              FeatureBuilder (new variables + feature selection)
  pipeline.py              common modelling pipeline (imputation, scaling, encoding) and metrics
  evaluation.py            stratified cross-validation with the whole pipeline fitted in each fold
```

**To reproduce:**
1. Download `application_train.csv` from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) and put it in `data/`.
2. `pip install -r requirements.txt`.
3. Run the notebooks in order from the `notebooks/` folder. Notebook 00 creates `data/train.csv` and `data/test.csv`. All paths are relative to the repository.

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

### 1.1 Why it matters

**Financial exclusion is large.** According to the World Bank's Global Findex 2021, 1.4 billion adults (24 % of adults worldwide) still have no financial account ([World Bank](https://blogs.worldbank.org/en/allaboutfinance/expanding-benefits-financial-services)). Without an account there is no bank history that a standard credit score could use. This is the population Home Credit targets: its Kaggle competition describes its aim as broadening financial inclusion for people with insufficient or non-existent credit histories ([Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk)).

**A wrong decision is costly in both directions, and in our data the errors are unbalanced.** In `application_train.csv` (307,511 loans), 24,825 clients (**8.07 %**) had payment difficulties. Approving one of them causes a credit loss; rejecting one of the other 91.93 % means lost business and keeps a reliable client out of the financial system.

**The applicants are hard to score with history-based tools: the information is incomplete** (computed on the training set, notebooks 01 and 02):

| Evidence | Value |
|---|---|
| Applicants without employment history (`DAYS_EMPLOYED` = placeholder; all pensioners/unemployed) | 17.9 % |
| Applicants without the external score `EXT_SOURCE_1` / `EXT_SOURCE_3` | 56 % / 20 % |
| Applicants with no housing information at all | 47 % |
| Applicants with no credit bureau enquiry data | 13.5 % |

**The signal is weak and spread over many variables.** The strongest linear correlation of any single variable with the target is |0.18| (`EXT_SOURCE_3`); the other two external scores are -0.16 and -0.155, and everything else is about 0.08 or less (notebook 02). The effects are not always monotonic: the default rate by quintile of `CREDIT_GOODS_RATIO` rises from 4.8 % to 11.4 % when the loan finances more than the price of the goods, but the lowest quintile (about 6.7 %) is higher than the second (notebook 03). Missing values are themselves informative: clients without housing data default 9.25 % against 7.01 % for those with it (chi-square p < 0.001, notebook 01).

### 1.2 Limitations of existing solutions and why machine learning helps

- **Traditional scorecards** are, in practice, logistic regressions on a few binned variables (see the review in [this paper](https://pmc.ncbi.nlm.nih.gov/articles/pmid/39133710)). They are transparent and accepted by regulators, but they assume additive, mostly linear effects, need complete information and cannot easily use patterns such as "missing means riskier" or interactions between variables.
- **Rule-based policies** are rigid (a fixed cut-off on one or two variables) and tend to reject reliable applicants.
- **Machine learning** models (gradient boosting, random forest) can combine many weak signals, use missing-value patterns and non-linear effects. The literature reports that they often beat logistic regression in predictive accuracy, while their lack of interpretability is the obstacle to adoption ([same review](https://pmc.ncbi.nlm.nih.gov/articles/pmid/39133710)). That is why our modelling keeps a logistic regression as the base model and compares it with the richer algorithms.

**First evidence from our own data (notebook 03, section 18).** With a hold-out part of the training set, no tuning and the same applicants, we compared four ways of ranking clients by risk:

| Ranking method | ROC-AUC | Default rate among the 70 % approved |
|---|---|---|
| Approve everybody | - | 8.07 % |
| One variable (`EXT_SOURCE_MEAN`) | 0.715 | 4.71 % |
| Classic scorecard (logistic regression, 14 traditional variables) | 0.734 | 4.43 % |
| Logistic regression, 72 engineered variables | 0.748 | 4.13 % |
| LightGBM, 72 engineered variables | 0.763 | 3.92 % |

The final comparison on the untouched test set, with cross-validated and tuned models, is in section 7.

## 2. Data source

- **Dataset:** Home Credit Default Risk (Kaggle competition): https://www.kaggle.com/competitions/home-credit-default-risk
- **File used:** `application_train.csv`, one row per loan application (307,511 rows and 122 columns).

**Advantages:** large sample, many variables, a well-defined target, abundant documentation and realistic data quality problems (missing values, placeholder values, outliers).

**Disadvantages:** data from 2018 and from a single lender; many anonymised variables; strong class imbalance (8.07 % of clients with payment difficulties); many missing values; sensitive variables such as gender; no application date (so no time-based validation); and competition terms that forbid redistributing the data, so the `data/` folder has no data files in the submission.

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

### 3.2 Evaluation metric

The output we need is a **probability of default** (a score to rank the clients and to set a cut-off), not only a class. With 8.07 % of positives:

| Metric | Role | Why |
|---|---|---|
| **ROC-AUC** | **main metric** (model selection and tuning) | Probability that a random defaulter gets a higher score than a random non-defaulter. It does not depend on a threshold, it measures what a lender needs (ranking the clients) and it is the metric of the Kaggle competition, so it can be compared with a public benchmark. |
| PR-AUC | complementary | Focuses on the positive class; a model without skill gets 0.0807. |
| KS statistic | complementary | Maximum separation between the score distributions of defaulters and non-defaulters; standard in credit scoring. |
| Brier score | complementary | Mean squared error of the probabilities: checks calibration. |
| Precision, recall, expected cost | final analysis only | They depend on a threshold, which is chosen on train data (section 7.7). |

**Accuracy is not used**: a model that approves everybody has 91.9 % accuracy and detects no defaulter (notebook 00).

## 4. Exploratory analysis: main results

Main results of notebooks 00 to 02 (each section ends with *Conclusions* and *Actions*):

- **Target:** 8.07 % of the clients have payment difficulties, so accuracy is not valid and the split is stratified.
- **Data types:** the 122 columns are 65 decimal numbers, 41 integers and 16 texts, but the meaning of a column decides its treatment: there are 36 binary variables (32 stored as 0/1, mostly `FLAG_*`, and 4 stored as text), and the discrete variables are ordered levels or counts that are kept as numbers; many counts are decimals only because they contain missing values.
- **Categories:** men default more than women (10.1 % against 7.0 %), and the default rate falls as education rises (11.1 % lower secondary, 8.9 % secondary, 5.4 % higher education). Several categories have extreme rates but very few clients (`Unemployed`: 29 % with 17 clients), so their rates are not reliable; categories below 0.5 % are grouped as "Rare category" (e.g. `ORGANIZATION_TYPE` goes from 58 to 30 categories).
- **Missing values and anomalies:** see section 5.
- **Relation with the target:** the signal is weak and spread over many variables (section 1.1 and notebook 02); the three external scores are the strongest. 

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
| **Row aggregations** | `EXT_SOURCE_MEAN/MIN/MAX/STD/MISSING_COUNT`, `DOCUMENT_COUNT`, `BUREAU_REQ_TOTAL`, `CONTACT_COUNT`, `ADDRESS_MISMATCH_COUNT` | the mean of the 3 scores has a Spearman correlation with the target of 0.204 in absolute value, higher than any single score (0.167 for the best one), and it is missing in only 0.1 % of clients; counts summarise 6-20 weak columns |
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

All the models are trained on the **train set** and compared with the same 5 stratified folds (`random_state = 42`). The test set is opened once, in notebook 06.

### 7.1 Pipeline

One common pipeline is used for **all** the models, so that the comparison is fair and the code is written once (`src/pipeline.py`):

`DataCleaner` → `FeatureBuilder` → drop `CODE_GENDER` → imputation (median plus a "was missing" indicator for numeric variables, most frequent value for text) → scaling → one-hot encoding (categories below 0.5 % are grouped) → model.

Every step that learns from the data is fitted with the training part of each fold only (`src/evaluation.py`), so the validation fold never influences the preprocessing. Scaling does not change the order of the values, so it does not affect tree models; the missing-value indicators keep the information that a missing value is a signal itself (notebook 01).

### 7.2 Base model and candidate algorithms (notebook 04)

The **base model** is a logistic regression (simple, interpretable, the classical credit-scoring algorithm). Candidates: decision tree, random forest, XGBoost and LightGBM; a dummy model that predicts the base rate gives the floor.

| Model | CV ROC-AUC | std | PR-AUC | KS | Train AUC |
|---|---|---|---|---|---|
| Dummy (base rate) | 0.5000 | 0.0000 | 0.0807 | 0.0000 | 0.5000 |
| **Logistic regression (base)** | 0.7489 | 0.0021 | 0.2301 | 0.3716 | 0.7515 |
| Decision tree | 0.7240 | 0.0035 | 0.1999 | 0.3313 | 0.7348 |
| Random forest | 0.7468 | 0.0029 | 0.2277 | 0.3672 | 0.8213 |
| XGBoost | 0.7632 | 0.0015 | 0.2468 | 0.3952 | 0.8213 |
| **LightGBM** | **0.7633** | 0.0012 | 0.2477 | 0.3960 | 0.8358 |

- The two gradient-boosting models are about **0.0144 AUC above the logistic regression**, and the best one wins in all 5 folds (mean paired difference 0.0144, std 0.0022): the gap is much larger than the variation between folds.
- XGBoost and LightGBM are **tied** (difference 0.0001). **LightGBM is chosen as a tie-break**: highest PR-AUC and KS, the most stable score across folds, and a standard efficient choice for tuning.
- A single tree is too simple (0.7240), and the random forest does not beat the linear model (0.7468) while being more than 10 times slower.
- The boosting models overfit the training folds (training AUC 0.836 against 0.763 in validation); the regularisation tuned in 7.5 reduces this gap.

### 7.3 Decision on `CODE_GENDER`

`CODE_GENDER` is a sensitive attribute. Removing it costs only **0.0012 AUC** (0.7644 with it, 0.7633 without it), below the tolerance of 0.005 fixed beforehand, so it is **removed** from all the models.

### 7.4 Class imbalance

Weighting the defaulters hardly changes the AUC (0.7633 without weights, 0.7641 with `scale_pos_weight = 3`, 0.7637 with `class_weight = balanced`) and distorts the probabilities: the mean predicted probability goes from 0.0805 (true rate 0.0807) to 0.1825 and 0.3908. We therefore **do not use class weights**; the imbalance is handled with the metrics (AUC, PR-AUC) and with the choice of the threshold.

### 7.5 Hyperparameter selection (notebook 05)

LightGBM is tuned in two stages with 3 and 5 stratified folds of the train set:

1. **Bayesian optimisation (Optuna, TPE sampler, median pruner)**, 25 trials, learning rate 0.1 and early stopping, over `num_leaves`, `min_child_samples`, `colsample_bytree`, `subsample`, `reg_alpha` and `reg_lambda`. The best 3-fold AUC is 0.7650, against 0.7583 for the starting values. The best trials share one pattern: small trees (8 to 16 leaves), many rows per leaf (186 to 461) and a strong L2 penalty. The best `num_leaves` (8) is the lowest value of the range.
2. **Learning rate 0.02** and number of trees by early stopping in the 5 folds: **0.7671** (std 0.0018) against 0.7658 (std 0.0026) for the untuned model under the same protocol, +0.0013 and better in 4 of 5 folds. The final model uses 3,102 trees.

Final hyperparameters: `num_leaves = 8`, `min_child_samples = 197`, `colsample_bytree = 0.83`, `subsample = 0.87`, `reg_alpha = 0.018`, `reg_lambda = 17.7`, `learning_rate = 0.02` (`reports/best_params.json`). The gain from tuning is small and it is reported as such.

### 7.6 Final evaluation on the test set (notebook 06)

The final pipeline is trained on the whole train set and evaluated **once** on the test set (61,503 clients).

| Model | ROC-AUC | 95 % interval | PR-AUC | KS | Brier |
|---|---|---|---|---|---|
| **Final LightGBM (tuned)** | **0.7717** | 0.7651 to 0.7787 | 0.2635 | 0.4043 | 0.0668 |
| LightGBM, starting values | 0.7686 | 0.7618 to 0.7752 | 0.2579 | 0.3999 | 0.0671 |
| Logistic regression (base) | 0.7507 | 0.7438 to 0.7578 | 0.2392 | 0.3714 | 0.0681 |

The intervals come from 1,000 bootstrap resamples of the test clients. The final model is **+0.0210 AUC** over the base model (interval 0.0182 to 0.0239) and **+0.0032** over the untuned LightGBM (interval 0.0017 to 0.0047), both positive in 100 % of the resamples. The test AUC is consistent with the cross-validation (0.7671), so the model generalises, and tuning reduced the gap between training and test AUC from 0.056 to 0.031.

### 7.7 Business view

- **Ranking:** the riskiest 10 % of the clients contains 35.6 % of the defaulters (lift 3.56) and the riskiest 20 % contains 54.3 %. The default rate rises steadily from 0.98 % in the safest decile to 28.78 % in the riskiest.
- **Why machine learning:** at the same approval rate the default rate among approved clients is always lowest with the final model. At an 80 % approval rate it is **4.61 %**, against 4.92 % with the logistic regression scorecard, 5.37 % with a rule on the external score and 8.07 % with no model. (Point estimates on the test set, without intervals. They are at an 80 % approval rate; the table of section 1.2 uses 70 % on a validation split of train, so the two are not comparable.)
- **Cut-off:** chosen on the out-of-fold predictions of the **train** set, with an **illustrative** cost of 5 to 1 between approving a defaulter and rejecting a good client. It rejects 12.3 % of the test applications, detects 40.8 % of the defaulters, lowers the default rate among the approved to 5.44 % and reduces the cost per client by 18.6 % against the best naive policy (8.7 % with a ratio of 3, 36.1 % with 10). The real margins and losses of the lender are needed to fix the threshold.

### 7.8 What the model uses, and a fairness check

- The model relies mainly on the external scores: `EXT_SOURCE_MEAN` alone gives 33.9 % of the gain of the final model (20 % in the selection model of section 6, which had other variables still in competition), and five of the six most important variables are engineered ones (notebook 03). Importance explains how the model works, not what causes a default. Age is among the main variables, and regulation on its use should be checked in a real decision.
- `CODE_GENDER` is not used, and the AUC is about 0.77 for women and men. The model rejects more men (16.5 % against 10.1 %) because the observed default rate is also higher (10.17 % against 6.99 %). Not using the variable does not guarantee equal outcomes, since other variables can act as proxies; this is a first check, not a complete fairness analysis.

### 7.9 Conclusions of the modelling and limitations

- The selected model (**LightGBM, small and strongly regularised trees**) reaches a test **ROC-AUC of 0.7717**, clearly above the base logistic regression (0.7507) and above simple decision rules.
- The cleaning and feature work of notebooks 01 to 03 matters: the engineered variables are among the most important ones.
- The tuning gives a small but consistent improvement.
- **Limitations:** the split is random because there is no application date, so a temporal validation was not possible; the cost ratio is an assumption; the model depends strongly on the external scores; only `application_train.csv` is used, and the other Home Credit tables would probably improve the result; the fairness analysis is a first check.

## 8. Final conclusions

- **Can we predict who will have payment problems?** Yes, reasonably well. The final model (tuned LightGBM) reaches a test ROC-AUC of **0.7717**, clearly above a classic logistic regression (0.7507) and above simple rules.
- **What does it mean for the lender?** The model separates safe and risky applicants: the default rate goes from 0.98 % in the safest tenth of applicants to 28.78 % in the riskiest. Approving the same 80 % of applications, the default rate among approved clients falls from 8.07 % (choosing the 80 % at random) to 4.61 %.
- **What mattered most?** Preparing the data well (cleaning impossible values, using missing information, creating new variables such as the external score average) mattered more than fine-tuning the model (the new variables add +0.0084 AUC in LightGBM, notebook 03, while the tuning adds only +0.0013 in cross-validation, notebook 05).
- **What should be kept in mind?** The model depends strongly on external credit scores, gender is not used but rejection rates still differ between men and women, and the cost used to choose the cut-off is an assumption. The model should be tested in a pilot before real use.
- **Limitations:** random split (no application dates), only `application_train.csv` is used and the fairness analysis is a first check.

## 9. References

- World Bank, *Global Findex 2021*: https://blogs.worldbank.org/en/allaboutfinance/expanding-benefits-financial-services
- Kaggle, *Home Credit Default Risk* competition and data: https://www.kaggle.com/competitions/home-credit-default-risk
- Hlongwane, R., Ramaboa, K. and Mongwe, W. (2024). *A novel framework for enhancing transparency in credit scoring: Leveraging Shapley values for interpretable credit scorecards*. PLOS ONE. https://doi.org/10.1371/journal.pone.0308718

