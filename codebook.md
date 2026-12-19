# Codebook: BUAN / ECON 381 Predictive Analytics Project

Running `python scripts/clean_data.py` from the project folder reproduces both cleaned files, byte for byte, from the two untouched raw downloads in `data/raw/` (the County Health Rankings CSV and the UCI zip).

---

## 1. Regression task: County Health Rankings 2025, life expectancy

**Prediction problem.** Predict a U.S. county's life expectancy from its median household income, education, health-insurance coverage, unemployment and rurality. The prediction would help insurers, hospital systems and public-health agencies decide which counties to target, based on economic conditions alone.

**Dataset history.** The approved proposal used College Scorecard for this task. It was replaced by County Health Rankings, with the instructor's approval, for two reasons: the Scorecard relationship was nearly straight, and its raw file (3,000+ columns) was impractical to work with.

**Source**
- Publisher: University of Wisconsin Population Health Institute, County Health Rankings & Roadmaps, 2025 Annual Data Release.
- URL: https://www.countyhealthrankings.org/health-data/methodology-and-sources/rankings-data-documentation
- File: `analytic_data2025_v3.csv` (2025 CHR CSV Analytic Data).
- Collection method: compiled from national data sources. Life expectancy comes from National Center for Health Statistics natality and mortality files. Median household income comes from the Census Bureau's Small Area Income and Poverty Estimates. Some college comes from American Community Survey 5-year estimates (2019–2023). Uninsured comes from the Census Bureau's Small Area Health Insurance Estimates. Unemployment comes from the Bureau of Labor Statistics (2023). % rural comes from the Census Bureau.
- Variable dictionary: County Health Rankings 2025 Data Dictionary and the 2025 Measures, Data Sources and Years table, both on the URL above.
- Citation: University of Wisconsin Population Health Institute. County Health Rankings & Roadmaps 2025. www.countyhealthrankings.org.
- One row = one county or county-equivalent (parish, borough, Connecticut planning region).

**Cleaning steps**

| Step | Action | Rows remaining |
|---|---|---|
| 0 | Raw file (796 columns), including a second line of variable codes | 3,205 |
| 1 | Skipped the second header line, which holds short variable codes (v001_rawvalue, …) rather than data | 3,204 |
| 2 | Dropped the national and state summary rows (County FIPS Code = 0) | 3,152 |
| 3 | Kept the 6 "raw value" columns used in the model, plus FIPS code, state and county name | 3,152 |
| 4 | Dropped counties missing any kept variable. Mostly small counties without a published life expectancy | 3,060 |
| 5 | Renamed the variables; rescaled income to thousands of dollars; converted the four proportions (some college, uninsured, unemployment, rural) to percents by multiplying by 100, so coefficients read "per percentage point" (table below) | 3,060 |
| 6 | Added `region` (Census region of the state) for coloring plots. It is not a model input | 3,060 |

**Variables in `data/clean/county_health_clean.csv`**

| Name | Source variable | Role | Type | Units | Definition |
|---|---|---|---|---|---|
| fips | 5-digit FIPS Code | ID | — | — | County identifier |
| county | Name | ID | — | — | County name |
| state | State Abbreviation | ID | — | — | State |
| region | derived from state | Display only | Categorical | 4 levels | Census region: Northeast, Midwest, South, West |
| life_exp | Life Expectancy raw value | Output | Numeric | Years | Average years a newborn is expected to live at current age-specific death rates |
| income_k | Median Household Income raw value ÷ 1000 | Input (key input) | Numeric | $ thousands | Income at which half of households earn more and half earn less |
| some_college | Some College raw value × 100 | Input | Numeric | Percent 0–100 | Share of adults aged 25–44 with some post-secondary education |
| uninsured | Uninsured raw value × 100 | Input | Numeric | Percent 0–100 | Share of people under 65 without health insurance |
| unemployment | Unemployment raw value × 100 | Input | Numeric | Percent 0–100 | Unemployment rate: share of the civilian labor force aged 16+ that is unemployed |
| rural | % Rural raw value × 100 | Input | Numeric | Percent 0–100 | Share of the population living in a rural area |

**Summary of cleaned data (n = 3,060)**

| Variable | Mean | SD | Min | Max | r with life_exp |
|---|---|---|---|---|---|
| life_exp | 75.13 | 3.63 | 53.98 | 94.22 | 1.000 |
| income_k | 65.53 | 16.53 | 28.58 | 173.66 | 0.698 |
| some_college | 58.95 | 11.55 | 16.81 | 93.21 | 0.598 |
| uninsured | 10.43 | 4.60 | 2.15 | 34.82 | −0.307 |
| unemployment | 3.60 | 1.21 | 1.14 | 17.27 | −0.325 |
| rural | 63.29 | 33.51 | 0.00 | 100.00 | −0.243 |

Counties by region: South 1,402; Midwest 1,029; West 420; Northeast 209.

**Notes**
- Key input: `income_k`, the input with the highest absolute correlation with the output (r = 0.698). The relationship is curved: a polynomial in income explains 48.7% of the variance at degree 1 and 53.2% at degree 2 (whole sample).
- Input selection is deliberate. The question is how well a county's *economic and access* conditions predict its life expectancy, so health behaviours (smoking, obesity, physical inactivity, drinking) are not inputs. Adding adult smoking to the five inputs lowers 5-fold cross-validated RMSE of a linear model only from 2.46 to 2.28 years. That trade-off is discussed in Part 9.
- Leakage removed: every other mortality measure in the file (premature death, premature age-adjusted mortality, child and infant mortality, injury deaths, and similar) is built from the same death records as life expectancy and is excluded.
- Outliers kept: Buffalo County, SD (53.98 years) and Pitkin County, CO (94.22 years) are reported values for small counties. They are kept and flagged in Part 1.
- `income_k` and `some_college` are correlated (r = 0.62), which is relevant for the lasso results in Part 4.
- Redistribution: the data are publicly downloadable from County Health Rankings & Roadmaps, and the cleaned file cites the source. Confirm the site's terms of use before publishing on GitHub Pages.

---


## 2. Classification task: UCI Predict Students' Dropout and Academic Success

**Prediction problem.** Predict whether a university student will drop out from information known at enrollment, so that the university can target advising and financial support before the first semester begins.

**Source**
- Publisher: UCI Machine Learning Repository, dataset 697.
- URL: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- Creators: V. Realinho, M. Vieira Martins, J. Machado, L. Baptista, Instituto Politécnico de Portalegre, Portugal. Funded by the SATDAP program (POCI-05-5762-FSE-000191). Donated December 12, 2021.
- Collection method: compiled from several of the institution's internal databases (academic path, demographics, socio-economic factors, and first- and second-semester performance). The creators handled anomalies, outliers and missing values before release.
- Variable dictionary: the variables table on the UCI page.
- License: CC BY 4.0.
- One row = one student.

**Cleaning steps**

| Step | Action | Rows remaining |
|---|---|---|
| 0 | Raw `data.csv` (semicolon-separated, 37 columns) | 4,424 |
| 1 | Stripped a stray tab character from the column name "Daytime/evening attendance" | 4,424 |
| 2 | Recoded Target: "Dropout" → 1; "Graduate" and "Enrolled" → 0 | 4,424 |
| 3 | Removed the 12 "Curricular units 1st/2nd sem" variables as leakage: they are recorded after enrollment | 4,424 |
| 4 | Removed "Debtor" and "Tuition fees up to date" as likely leakage. The source does not state when they are recorded, and their dropout gaps (62% vs 28%, and 87% vs 25%) suggest payment behaviour during the term | 4,424 |
| 5 | Removed the macroeconomic variables (unemployment, inflation, GDP): they take only a few values tied to the enrollment year and are nearly uncorrelated with dropout (r ≤ 0.05 in absolute value) | 4,424 |
| 6 | Removed the high-cardinality coded categoricals (Course, Application mode, parents' qualifications and occupations, Nationality) to keep M1–M3 to one shared signal of manageable size | 4,424 |
| 7 | Renamed the kept variables (table below). No missing values | 4,424 |

**Variables in `data/clean/dropout_clean.csv`**

| Name | Source variable | Role | Type | Units | Definition |
|---|---|---|---|---|---|
| dropout | Target | Output | Categorical | 0/1 | 1 = dropped out; 0 = graduated or still enrolled |
| age | Age at enrollment | Input | Numeric | Years | Age when the student enrolled |
| admission_grade | Admission grade | Input | Numeric | 0–200 | The admission score that got the student into the degree program (higher = stronger applicant). Portugal's national higher-education access competition (CNAES) ranks applicants by it; it typically combines secondary-school grades and national entrance-exam results. Known on enrollment day. |
| prev_grade | Previous qualification (grade) | Input | Numeric | 0–200 | Final grade of the qualification held before enrolling (usually the secondary-school diploma). The grade itself, not the admission score built partly from it. |
| scholarship | Scholarship holder | Input | Categorical | 0/1 | 1 = holds a scholarship |
| male | Gender | Input | Categorical | 0/1 | 1 = male, 0 = female |
| displaced | Displaced | Input | Categorical | 0/1 | 1 = studies away from home region |
| daytime | Daytime/evening attendance | Input | Categorical | 0/1 | 1 = daytime, 0 = evening |

All four 0/1 inputs are categorical, but each has only two levels, so each enters the models as a single indicator. That is the same as treating it as categorical.

**Summary of cleaned data (n = 4,424)**

| Variable | Mean | SD | Min | Max | r with dropout |
|---|---|---|---|---|---|
| dropout | 0.321 | 0.467 | 0 | 1 | 1.000 |
| age | 23.27 | 7.59 | 17 | 70 | 0.254 |
| admission_grade | 126.98 | 14.48 | 95 | 190 | −0.096 |
| prev_grade | 132.61 | 13.19 | 95 | 190 | −0.078 |
| scholarship | 0.25 | 0.43 | 0 | 1 | −0.245 |
| male | 0.35 | 0.48 | 0 | 1 | 0.204 |
| displaced | 0.55 | 0.50 | 0 | 1 | −0.107 |
| daytime | 0.89 | 0.31 | 0 | 1 | −0.080 |

**Notes**
- Class balance: 1,421 dropouts (32.1%) and 3,003 non-dropouts (67.9%). Predicting "no dropout" for every student gives 67.9% accuracy, which is the baseline every model must beat.
- Check with these inputs: a standardized logit model gave 71.7% 5-fold cross-validated accuracy and an AUC of 0.73.
- The regression output (county life expectancy) and this output (student dropout) come from different sources and are different variables. The binary output is not a cut of the regression output.

---

## 3. Model candidates (from the proposal)

| Task | Candidate | Default setting |
|---|---|---|
| Regression | Polynomial in income_k, degree 1–4 | Degree chosen by CV |
| Regression | Natural cubic regression spline in income_k | 3 interior knots at training quartiles |
| Regression | Linear multivariate (all five inputs) | — |
| Regression | Regression tree (CART), all five inputs | Max depth 4 |
| Classification | M1 Linear probability model | 50% threshold |
| Classification | M2 Logit | 50% threshold |
| Classification | M3 Probit | 50% threshold |
| Classification | M4 k-nearest neighbors, standardized inputs | k = 15 |

Regression error metric: RMSE, in years of life expectancy.
