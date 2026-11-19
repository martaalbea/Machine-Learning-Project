# Machine-Learning-Project
# Home Credit Default Risk: Exploratory Data Analysis

Machine Learning [P375] · CUNEF Universidad · Initial Assignment

## Authors

| Full name | CUNEF email |
|---|---|
| Marta Albea Hernández | m.albea@cunef.edu |
| Montserrat Rodriguez-Pina Gómez | m.rodriguezpina@cunef.edu |
| Elena Saez Pujades | e.saez@cunef.edu |

**GitHub repository:** https://github.com/martaalbea/Machine-Learning-Project

## 1. Business problem

Home Credit offers consumer loans to people with little or no credit history, a segment that traditional banks often reject. The goal is to predict, at application time, whether a client will have repayment difficulties, so that the lender can approve more reliable applicants and reduce defaults.

**Why it matters.** A wrong decision is costly in both directions: approving a client who will not repay causes credit losses, and rejecting a reliable one means lost business and financial exclusion.

**Limitations of existing solutions.** Traditional scorecards depend on credit bureau history, which this population does not have, and rule-based policies are rigid and tend to reject reliable applicants.

## 2. Data source

- **Dataset:** Home Credit Default Risk (Kaggle competition): https://www.kaggle.com/competitions/home-credit-default-risk
- **File used:** `application_train.csv`, one row per loan application (307,511 rows and 122 columns).

**Advantages:** large sample, many variables, a well-defined target, abundant documentation and realistic data quality problems (missing values, placeholder values, outliers).

**Disadvantages:** data from 2018 and from a single lender; many anonymised variables; strong class imbalance (8.07 % of clients with payment difficulties); many missing values; sensitive variables such as gender; and competition terms that forbid redistributing the data, so the `data/` folder is empty in the submission.

## 3. Problem formulation

| Element | Definition |
|---|---|
| Learning type | Supervised learning |
| Task | Binary classification |
| Target | `TARGET` (1 = client had payment difficulties, 0 = all other cases) |
| Features | The application variables: demographics, income, employment, loan amount, housing, external scores (`EXT_SOURCE_1/2/3`), credit bureau enquiries, etc. The identifier `SK_ID_CURR` is excluded. |