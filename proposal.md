# Dataset proposal

BUAN / ECON 381 · Andrew Lennon · Dr. Steven Levkoff

Both datasets were approved verbally by Dr. Levkoff before the build. The first proposal used College Scorecard for the regression task; replacing it with County Health Rankings was also approved verbally (reasons in `codebook.md`). This page is the written record of the approved proposal.

## Regression task: county life expectancy

- **Prediction problem.** Predict a U.S. county's life expectancy from its economic and access conditions, to help insurers, hospital systems and public-health agencies decide which counties to target.
- **Dataset.** County Health Rankings & Roadmaps 2025 Annual Data Release, University of Wisconsin Population Health Institute (`analytic_data2025_v3.csv`), https://www.countyhealthrankings.org. One row = one county; 3,060 counties after cleaning.
- **Output.** `life_exp`: life expectancy in years.
- **Inputs (5).** `income_k` (median household income, $ thousands; the key input, most correlated with the output), `some_college` (%), `uninsured` (%), `unemployment` (%), `rural` (%). Other mortality measures in the file (premature death, infant mortality and similar) are left out as leakage, since they come from the same death records.
- **Model candidates.**
  1. Polynomial in income, degree 1 to 4 (degree chosen by cross-validation)
  2. Natural cubic regression spline in income
  3. Linear regression on all five inputs
  4. Regression tree (CART) on all five inputs
- **Error metric.** RMSE, in years of life expectancy.

## Classification task: student dropout

- **Prediction problem.** Predict whether a university student will drop out, using only information known at enrollment, so the university can target advising and financial support before the first semester.
- **Dataset.** UCI Machine Learning Repository dataset 697, Predict Students' Dropout and Academic Success (Realinho et al., Instituto Politécnico de Portalegre; CC BY 4.0), https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success. One row = one student; 4,424 students.
- **Output.** `dropout`: 1 = dropped out, 0 = graduated or still enrolled.
- **Inputs (7, all known on enrollment day).** `age`, `admission_grade`, `prev_grade`, `scholarship` (0/1), `male` (0/1), `displaced` (0/1), `daytime` (0/1). Semester results, debt and tuition-payment status are left out as leakage, since they are recorded after enrollment.
- **Model candidates.**
  1. M1 Linear probability model
  2. M2 Logit
  3. M3 Probit
  4. M4 k-nearest neighbors on standardized inputs
- **Metrics.** Accuracy at the 50% threshold and AUC.

Full sources, variable definitions and every cleaning step are in `codebook.md`.
