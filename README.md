# Selecting a Predictive Model: County Life Expectancy and Student Dropout

**Andrew Lennon · Dr. Steven Levkoff · BUAN / ECON 381**

An interactive, single-page activity that teaches model selection on two prediction problems:

- **Regression:** predict a U.S. county's life expectancy from median household income, education (some college), the uninsured rate, unemployment and rurality (3,060 counties, County Health Rankings 2025).
- **Classification:** predict whether a university student drops out from seven facts known on enrollment day (4,424 students, UCI dataset 697).

Each task follows the same steps: explore the data, propose candidate models, partition and cross-validate to benchmark them, then tune or regularize. Models are selected by cross-validated error; the holdout partition is used only to report expected out-of-sample error.

**Live page:** https://alennon95.github.io/buan381-project/ (once GitHub Pages is turned on)

**Repository:** https://github.com/alennon95/buan381-project

## Opening the activity

Open `index.html` in any current browser. It is one self-contained file: the data, the models and the charts are all inside it, so it works offline and makes no network requests. Every model is estimated live in the browser from the page's seed.

## Repository layout

```
index.html        the interactive activity (Parts 0 to 9)
README.md         this file
proposal.md       the dataset proposal: both tasks, sources, inputs and model candidates
codebook.md       data sources, every cleaning step, and the variable definitions
prompt-log.md     the prompts that produced the page
data/
  raw/            the original downloads (County Health Rankings 2025; UCI dropout zip)
  clean/          county_health_clean.csv, dropout_clean.csv
  partitions/     the training/holdout rows and folds exported from the page (default settings)
  page_values.csv the page's 350 benchmark and tuning numbers at the default settings
scripts/          clean_data.py (raw → cleaned data), replication.R, replication.py and seed_stress.py
build/            the source the page is built from (python3 build/build_page.py writes index.html)
```

## Reproducing the cleaned data

`python scripts/clean_data.py` (run from the repository folder; needs pandas) rebuilds both files in `data/clean/` from the two raw downloads in `data/raw/`, byte for byte, and prints the row counts at each cleaning step. Every step is documented in `codebook.md`.

## Running the replication scripts

The R and Python scripts re-estimate every model on the page and compare 350 numbers (every coefficient, error, accuracy, AUC and tuning result) with the page's own values.

```
# from the repository folder
Rscript scripts/replication.R       # base R only, no packages needed
python scripts/replication.py       # needs numpy and pandas
```

Each script prints the files it used, then its value, the page's value and the difference for every number, and flags any difference beyond three significant digits. It also compares with the other script's output once both have run. Results are written to `output/`.

At the default settings (seed 381, exact 70/30 split, K = 5 folds, spline with 3 knots, tree depth 4, kNN k = 15) both scripts match all 350 numbers, with no difference beyond three significant digits, and agree with each other.

**Other settings.** The page's random number generator is its own, so a seed typed into R or Python does not reproduce the page's split. To check a different seed, split or K: change it on the page, download the two partition files (Parts 3 and 7) and the page's numbers (Part 9) into `data/partitions/` and `data/`, and rerun. The scripts read K from the fold column. Leave-one-out is not supported by the scripts.

**Seed stress test.** `python scripts/seed_stress.py` (about 3 minutes; needs numpy and pandas) reruns the Part 3 and Part 7 benchmarks at seeds 1 to 300, using `replication.py`'s own port of the page's random number generator, partition and model fits, and reports how often each model wins. Pass a number to change how many seeds it runs (for example `python scripts/seed_stress.py 50`). Per-seed results go to `output/seed_stress.csv`.

**Where the scripts look for files:** the repository layout first (`data/clean/`, `data/partitions/`, `data/`), then the script's own folder, then the folder you run it from. A flat folder holding the scripts and all the files works too.

## Data sources and credits

- **County Health Rankings & Roadmaps.** University of Wisconsin Population Health Institute. County Health Rankings & Roadmaps. [www.countyhealthrankings.org](https://www.countyhealthrankings.org). 2025 Annual Data Release (`analytic_data2025_v3.csv`). Used for non-commercial, educational purposes under the [CHR&R terms of use](https://www.countyhealthrankings.org/terms-use); no endorsement by CHR&R or UW–Madison is implied.
- **Predict Students' Dropout and Academic Success.** Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. UCI Machine Learning Repository, [dataset 697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success). Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Described in Realinho et al. (2022), *Data* 7(11), 146, [doi:10.3390/data7110146](https://doi.org/10.3390/data7110146).

Neither dataset contains personal identifiers: one row is a county or an anonymized student record.
