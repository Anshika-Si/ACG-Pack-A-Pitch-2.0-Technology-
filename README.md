# SmartBuy

A buyer has to cover three months of aluminium and PVC demand. Should they order early, split the order or wait? SmartBuy estimates the price path and applies a simple rule to the change between June and September 2026.

This is a competition prototype by Shivanee Shrivas and Anshika Singh. The monthly prices and drivers are simulated. The aluminium and PVC labels describe the markets being modelled. The files contain no exchange quotes or supplier records.

## Open the dashboard

Open **dashboard.html** in a browser. Choose Aluminium or PVC resin. Hover over the chart to see each price in USD per tonne.

**Past data only** uses inputs from earlier months. **Original deck** reproduces the submitted calculation, which included all eight driver values for the month being predicted. Those values would generally be unknown when placing an order. Use this second view only to compare with the slides.

## What the model does

Ridge and LightGBM predict the monthly price change. Add 60% of the Ridge estimate and 40% of the LightGBM estimate to the previous price. Repeat for three months, holding the external drivers fixed and using each new estimate as the next starting price.

The inputs include price history, recent averages and volatility, the calendar month, and eight drivers. These are Brent crude, gas and energy costs, USD/INR, ethylene, ocean freight, China manufacturing PMI, alumina and the US tariff premium.

- BUY when the three-month increase is at least 2.5%.
- WAIT on optional orders when the decrease is at least 2.5%.
- STAGGER purchases in between.

The threshold is a planning assumption. A buyer still needs to check stock and delivery times.

## One-month backtest

The series runs from January 2019 through June 2026. Thirteen months provide history for the features. The first fit uses 36 rows. The training window then grows one month at a time, giving 41 predictions from February 2023 to June 2026. The baseline repeats the previous price.

| Version | Material | Baseline MAPE | Model MAPE | Error reduction | Direction correct |
|---|---|---:|---:|---:|---:|
| Past data only | Aluminium | 2.35% | 1.92% | 18.3% | 26/41 (63.4%) |
| Past data only | PVC | 3.83% | 2.94% | 23.2% | 28/41 (68.3%) |
| Original deck | Aluminium | 2.35% | 1.89% | 19.6% | 27/41 (65.9%) |
| Original deck | PVC | 3.83% | 2.95% | 23.0% | 29/41 (70.7%) |

MAPE averages the absolute error as a percentage of the observed price. For consistency with the slides, the reduction uses the two rounded MAPEs. The monthly values in **backtest.csv** retain more precision.

The generator builds cost relationships into the simulated prices. These results describe the simulation only. Third-month accuracy and purchasing savings remain untested. The next steps would be to verify dated quotes, run a buyer pilot and consider purchasing-system integration after evaluation.

## Reproduce the results

Tested with Python 3.12. Run these commands from the extracted folder.

```sh
python -m pip install -r requirements.txt
python pipeline.py
```

The script reads **dataset_monthly.csv**, writes **backtest.csv** and refreshes the data in **dashboard.html**. Keep the HTML file in the same folder and reload it after running. The optional **python build_dataset.py** command recreates the original 90 simulated rows and overwrites the input CSV.
