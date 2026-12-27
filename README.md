# India's Imports: China vs Alternative Suppliers

How dependent is India on China, is that changing, and what comes next?

This project analyses India's imports of 25 major commodities from China and compares them with 8 other suppliers: USA, Japan, South Korea, Germany, Vietnam, Taiwan, Hong Kong and Singapore.

**Team:** Logesh, Vipin, Alfahad, Vidhur Karthikeyan

## Key findings

- Imports from China (25 commodities) were US$ 127.4 bn in Nov 2025 to Oct 2026, up 28% on the previous 12 months.
- China's share rose from 46% to 51% (rolling 12 months, Dec 2020 to Oct 2026).
- China's share rose for 18 of the 25 commodities, and 6 commodities get 70% or more from China.
- The forecast for the next 12 months is US$ 158.5 bn.

## Data

Source: TradeStat, Ministry of Commerce and Industry, Government of India. Monthly values from January 2020 to October 2026. The 25 commodities are about 82% of imports from China in FY 2025-26.

| File | Contents |
|---|---|
| `data/raw/tradestat_imports_top25.csv` | Raw monthly extract used by the code |
| `data/india_imports_top25_2020_2026.xlsx` | Data workbook with data dictionary and commodity list |

`01_data_preparation.py` creates the cleaned tables in `data/processed/`.

## Forecasting

| Model | WAPE | Avg sMAPE |
|---|---|---|
| SARIMA | 20.8% | 22.3% |
| Prophet | 21.4% | 23.4% |
| LightGBM | 21.7% | 20.5% |
| Seasonal naive (baseline) | 24.6% | 25.1% |

The model with the lowest sMAPE for each commodity makes its final forecast.

## Tools

Python (pandas, NumPy, Matplotlib, statsmodels, Prophet, LightGBM), MySQL 8, Power BI, Excel.

## Repository structure

```
python/        data preparation, EDA, forecasting and SQL analysis scripts
sql/           schema, data load, views and analysis queries
dashboard/     Power BI project (.pbip)
presentation/  project slides
data/          raw extract and data workbook
```

## How to run

You need Python and MySQL 8.

```bash
pip install -r python/requirements.txt
```

Set `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER` and `MYSQL_PASSWORD` as environment variables if the defaults (localhost, 3306, root, empty password) don't suit you.

```bash
cd python
python 01_data_preparation.py   # build the star schema CSV files
python load_to_mysql.py         # create the database, load data, create views
python 02_eda.py                # charts
python 03_forecasting.py        # train models and forecast
python 04_sql_analysis.py       # run the SQL business questions
```

Some comments and messages in the code refer to `src/` and `notebooks/`. In this repository those files are in `python/`.

## Dashboard

1. Open `dashboard/India China Trade Dashboard.pbip` in an up-to-date Power BI Desktop.
2. Go to Home > Transform data > Edit parameters and set `DataFolder` to your `data\processed` folder. Run the data preparation and forecasting scripts first to create its files.
3. Apply changes, then Refresh.

The dashboard reads the CSV files, so it does not need MySQL. It has four pages: Executive Summary, Dependency Risk, Alternative Suppliers and Forecast Outlook.

## Limitations

Only 9 suppliers are compared. Values are in US$, not quantities. Recent months are provisional. Policy shocks are not forecast.
