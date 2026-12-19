"""Clean the two raw datasets for the BUAN 381 project.
Run from the project folder: python scripts/clean_data.py
Reads the untouched raw files in data/raw/, writes data/clean/*.csv and prints a log for the codebook."""
import zipfile
import pandas as pd

# ---------- Regression: County Health Rankings 2025 ----------
# Row 2 of the raw file holds short variable codes (v001_rawvalue, ...), not data: skip it.
raw = pd.read_csv('data/raw/analytic_data2025_v3.csv', low_memory=False, skiprows=[1])
print('CHR raw rows:', len(raw))
chr_ = raw[raw['County FIPS Code'] != 0]          # drop the US and state summary rows
print('After dropping US/state summary rows:', len(chr_))
keep = {
    'Life Expectancy raw value': 'life_exp',
    'Median Household Income raw value': 'income',
    'Some College raw value': 'some_college',
    'Uninsured raw value': 'uninsured',
    'Unemployment raw value': 'unemployment',
    '% Rural raw value': 'rural',
}
num = chr_[list(keep)].rename(columns=keep).apply(pd.to_numeric, errors='coerce')
out = pd.concat([chr_[['5-digit FIPS Code', 'State Abbreviation', 'Name']], num], axis=1).dropna()
print('After dropping counties missing any kept variable:', len(out))

# Census region of each state: a categorical variable for coloring the scatter plot (not a model input)
REGION = {}
for r, states in {
    'Northeast': 'CT ME MA NH RI VT NJ NY PA',
    'Midwest':   'IL IN MI OH WI IA KS MN MO NE ND SD',
    'South':     'DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX',
    'West':      'AZ CO ID MT NV NM UT WY AK CA HI OR WA'}.items():
    for s in states.split():
        REGION[s] = r

reg = pd.DataFrame({
    'fips': out['5-digit FIPS Code'].astype(int).astype(str).str.zfill(5),
    'county': out['Name'],
    'state': out['State Abbreviation'],
    'region': out['State Abbreviation'].map(REGION),
    'life_exp': out.life_exp.round(3),               # years
    'income_k': (out.income / 1000).round(3),        # median household income, $ thousands
    'some_college': (100 * out.some_college).round(2),   # % of adults 25-44 with some college
    'uninsured': (100 * out.uninsured).round(2),         # % of people under 65 without insurance
    'unemployment': (100 * out.unemployment).round(2),   # % of labor force unemployed
    'rural': (100 * out.rural).round(2)})                # % of population living in rural areas
assert reg.region.notna().all()
reg.to_csv('data/clean/county_health_clean.csv', index=False)

# ---------- Classification: UCI dropout ----------
with zipfile.ZipFile('data/raw/predict_students_dropout_and_academic_success.zip') as z:
    d = pd.read_csv(z.open('data.csv'), sep=';')
d.columns = [c.strip() for c in d.columns]
print('Dropout raw rows:', len(d))
dr = pd.DataFrame({
    'dropout': (d.Target == 'Dropout').astype(int),
    'age': d['Age at enrollment'],
    'admission_grade': d['Admission grade'],
    'prev_grade': d['Previous qualification (grade)'],
    'scholarship': d['Scholarship holder'],
    'male': d['Gender'],
    'displaced': d['Displaced'],
    'daytime': d['Daytime/evening attendance']})
dr.to_csv('data/clean/dropout_clean.csv', index=False)
print('Dropout share:', round(dr.dropout.mean(), 4))
