# Do handheld device bans save lives?

[Read the analysis](https://grantbw4.github.io/texting-ban-did/)

I compared changes in deaths per 100 million vehicle miles in 20 adopting states with 26 controls during 2010–2022. The estimated change was near zero, with meaningful uncertainty in both directions.

## Reproduce the article

Use Python 3.12 or 3.13 in a clean virtual environment.

```sh
pip install -r requirements.txt
python code/report.py
```

The report reads the included panel and law calendar. It rebuilds the tables, state map, event study and article offline. The original numbered analyses 02–05 and output/figures are historical. Use report.py for the corrected estimates.

To acquire the inputs again, run code/00_download_data.py and code/01_clean.py first. External providers can revise historical data. Sources are NHTSA FARS fatalities, FHWA VM-2 vehicle miles, and the IIHS/GHSA policy calendar in data/raw/law_dates.csv. The calendar is hand-coded and requires independent legislative verification for policy use.

## Calculation

The main analysis excludes five jurisdictions already treated in 2010. It compares each cohort’s change since the year before adoption with the same change among states untreated throughout the sample. Weights give each observed treated state-year equal importance. The event study averages states observed at each horizon. Standard errors combine contributions across years within each state, and simultaneous bands use a seeded multiplier bootstrap. The full-year check omits partial years and retains the last unexposed baseline.

A separate two-way fixed effects regression uses state-clustered covariance. The Goodman–Bacon breakdown counts informative state and time pairs and must reconstruct the fitted coefficient. The joint leads test uses the full covariance matrix.

Grant Williams · MIT
