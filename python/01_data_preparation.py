# # 01 · Data preparation
# **Project:** India's imports — China vs alternative suppliers (Jan 2020 – Oct 2026)
# 
# This notebook turns the raw TradeStat download into a clean **star schema**:
# 
# | Table | Grain | Rows |
# |---|---|---|
# | `dim_commodity` | one principal commodity | 25 |
# | `dim_country` | one supplier country | 9 |
# | `dim_date` | one month (Jan 2020 – Oct 2027, incl. forecast months) | 94 |
# | `fact_imports` | commodity × country × month | 18,450 |
# 
# **Source:** TradeStat (Ministry of Commerce & Industry), *Import → Commodity x Country wise (Monthly)*,
# downloaded 22 Dec 2026. The 25 commodities are India's largest imports from China in FY 2025-26
# (Apr 2025 – Mar 2026), which together are about 82% of all imports from China.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd().parent / "src"))
from db import RAW, PROCESSED

pd.set_option("display.width", 160)
raw = pd.read_csv(RAW / "tradestat_imports_top25.csv")
print(raw.shape)
raw.head()

# ## 1. Data quality checks

MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
raw["month_no"] = raw["month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
raw["month_start"] = pd.to_datetime(dict(year=raw.year, month=raw.month_no, day=1))

checks = {
    "commodities": raw["code"].nunique(),
    "countries": raw["country_code"].nunique(),
    "first month": raw["month_start"].min().date(),
    "last month": raw["month_start"].max().date(),
    "duplicate rows": int(raw.duplicated(["code", "country_code", "month_start"]).sum()),
    "missing values": int(raw[["rs_crores", "usd_millions"]].isna().sum().sum()),
    "negative values": int((raw[["rs_crores", "usd_millions"]] < 0).sum().sum()),
}
checks

# Every commodity-country series should have 82 months (Jan 2020 - Oct 2026).
months_per_series = raw.groupby(["commodity", "country_code"]).size()
months_per_series[months_per_series != 82]

# TradeStat leaves out months with **no recorded trade**. Two series (fertilisers from Vietnam and
# Hong Kong) have such gaps. For time-series work every month must exist, so the gaps are added with value 0.

all_months = pd.date_range("2020-01-01", "2026-10-01", freq="MS")
keys = raw[["rank", "code", "commodity", "fy2026_china_usd_mn"]].drop_duplicates()
grid = (keys.merge(pd.DataFrame({"country_code": raw["country_code"].unique()}), how="cross")
            .merge(pd.DataFrame({"month_start": all_months}), how="cross"))
full = grid.merge(raw[["code", "country_code", "month_start", "rs_crores", "usd_millions"]],
                  on=["code", "country_code", "month_start"], how="left")
filled = full[full["usd_millions"].isna()]
print(f"Months added with 0: {len(filled)}")
full[["rs_crores", "usd_millions"]] = full[["rs_crores", "usd_millions"]].fillna(0.0)
assert len(full) == 25 * 9 * 82
filled[["commodity", "country_code", "month_start"]]

# ## 2. Dimension tables

LABEL = {
    "ELECTRONICS COMPONENTS": "Electronics Components",
    "TELECOM INSTRUMENTS": "Telecom Instruments",
    "INDL. MACHNRY FOR DAIRY ETC": "Industrial Machinery (Dairy etc.)",
    "COMPUTER HARDWARE, PERIPHERALS": "Computer Hardware & Peripherals",
    "ELECTRIC MACHINERY AND EQUIPME": "Electric Machinery & Equipment",
    "ORGANIC CHEMICALS": "Organic Chemicals",
    "ELECTRONICS INSTRUMENTS": "Electronics Instruments",
    "ACCUMULATORS AND BATTERIES": "Accumulators & Batteries",
    "PLASTIC RAW MATERIALS": "Plastic Raw Materials",
    "RESIDUL CHEMICL AND ALLED PROD": "Residual Chemicals & Allied Products",
    "BULK DRUGS, DRUG INTERMEDIATES": "Bulk Drugs & Intermediates",
    "OTHER MISC. ENGINEERING ITEMS": "Other Misc. Engineering Items",
    "ALUMINIUM, PRODUCTS OF ALUMINM": "Aluminium & Products",
    "PRODUCTS OF IRON AND STEEL": "Products of Iron & Steel",
    "AC, REFRIGERATION MACHNRY ETC": "AC & Refrigeration Machinery",
    "FERTILEZERS MANUFACTURED": "Fertilisers (Manufactured)",
    "AUTO COMPONENTS/PARTS": "Auto Components & Parts",
    "MANMADE YARN,FABRICS,MADEUPS": "Man-made Yarn & Fabrics",
    "CONSUMER ELECTRONICS": "Consumer Electronics",
    "CRANES, LIFTS AND WINCHES": "Cranes, Lifts & Winches",
    "GLASS AND GLASSWARE": "Glass & Glassware",
    "MACHINE TOOLS": "Machine Tools",
    "PLASTC SHT, FILM, PLTS ETC": "Plastic Sheets & Film",
    "IRON AND STEEL": "Iron & Steel",
    "OTHER CONSTRUCTION MACHINERY": "Other Construction Machinery",
}
SECTOR = {
    "Electronics": ["ELECTRONICS COMPONENTS", "TELECOM INSTRUMENTS", "COMPUTER HARDWARE, PERIPHERALS",
                    "ELECTRONICS INSTRUMENTS", "CONSUMER ELECTRONICS"],
    "Machinery & Electrical": ["INDL. MACHNRY FOR DAIRY ETC", "ELECTRIC MACHINERY AND EQUIPME",
                               "ACCUMULATORS AND BATTERIES", "AC, REFRIGERATION MACHNRY ETC",
                               "CRANES, LIFTS AND WINCHES", "MACHINE TOOLS", "OTHER CONSTRUCTION MACHINERY"],
    "Chemicals": ["ORGANIC CHEMICALS", "RESIDUL CHEMICL AND ALLED PROD"],
    "Fertilisers": ["FERTILEZERS MANUFACTURED"],
    "Pharmaceuticals": ["BULK DRUGS, DRUG INTERMEDIATES"],
    "Plastics": ["PLASTIC RAW MATERIALS", "PLASTC SHT, FILM, PLTS ETC"],
    "Metals": ["ALUMINIUM, PRODUCTS OF ALUMINM", "PRODUCTS OF IRON AND STEEL", "IRON AND STEEL"],
    "Engineering Goods": ["OTHER MISC. ENGINEERING ITEMS"],
    "Automotive": ["AUTO COMPONENTS/PARTS"],
    "Textiles": ["MANMADE YARN,FABRICS,MADEUPS"],
    "Glass & Ceramics": ["GLASS AND GLASSWARE"],
}
SECTOR_OF = {c: s for s, cs in SECTOR.items() for c in cs}

dim_commodity = (keys.sort_values("rank").reset_index(drop=True)
    .rename(columns={"code": "commodity_code", "commodity": "commodity_name",
                     "rank": "fy2026_rank", "fy2026_china_usd_mn": "fy2026_china_usd_mn"}))
dim_commodity.insert(0, "commodity_id", dim_commodity["fy2026_rank"])
dim_commodity["commodity_label"] = dim_commodity["commodity_name"].map(LABEL)
dim_commodity["sector"] = dim_commodity["commodity_name"].map(SECTOR_OF)
assert dim_commodity[["commodity_label", "sector"]].notna().all().all()
dim_commodity = dim_commodity[["commodity_id", "commodity_code", "commodity_name", "commodity_label",
                               "sector", "fy2026_rank", "fy2026_china_usd_mn"]]
dim_commodity

dim_country = pd.DataFrame([
    # tradestat_code, name, region, supplier_group
    (77,  "China",       "East Asia",      "China"),
    (423, "USA",         "North America",  "Advanced economy"),
    (205, "Japan",       "East Asia",      "Advanced economy"),
    (217, "South Korea", "East Asia",      "Advanced economy"),
    (147, "Germany",     "Europe",         "Advanced economy"),
    (437, "Vietnam",     "Southeast Asia", "China+1 alternative"),
    (75,  "Taiwan",      "East Asia",      "China+1 alternative"),
    (179, "Hong Kong",   "East Asia",      "Transshipment hub"),
    (359, "Singapore",   "Southeast Asia", "Transshipment hub"),
], columns=["tradestat_code", "country_name", "region", "supplier_group"])
dim_country.insert(0, "country_id", range(1, len(dim_country) + 1))
dim_country["is_china"] = (dim_country["country_name"] == "China").astype(int)
dim_country

months = pd.date_range("2020-01-01", "2027-10-01", freq="MS")   # actuals + 12 forecast months
fy_start = np.where(months.month >= 4, months.year, months.year - 1)
dim_date = pd.DataFrame({
    "date_key": months.strftime("%Y%m%d").astype(int),
    "month_start": months.date,
    "year": months.year,
    "month_no": months.month,
    "month_name": months.strftime("%b"),
    "quarter": "Q" + months.quarter.astype(str),
    "fiscal_year": [f"{s}-{str(s + 1)[2:]}" for s in fy_start],
    "fy_quarter": ["Q" + str(((m - 4) % 12) // 3 + 1) for m in months.month],
    "fy_month_no": ((months.month - 4) % 12) + 1,
    "period_ym": months.strftime("%Y-%m"),
    "has_actuals": (months <= "2026-10-01").astype(int),
})
dim_date.iloc[[0, 3, 81, 82, -1]]

# ## 3. Fact table

fact_imports = (full
    .merge(dim_commodity[["commodity_id", "commodity_code"]], left_on="code", right_on="commodity_code")
    .merge(dim_country[["country_id", "tradestat_code"]], left_on="country_code", right_on="tradestat_code")
    .assign(date_key=lambda d: d["month_start"].dt.strftime("%Y%m%d").astype(int))
    .rename(columns={"rs_crores": "value_inr_cr", "usd_millions": "value_usd_mn"})
    [["date_key", "commodity_id", "country_id", "value_inr_cr", "value_usd_mn"]]
    .sort_values(["commodity_id", "country_id", "date_key"]).reset_index(drop=True))
print(fact_imports.shape)
fact_imports.head()

# ## 4. Validation
# The monthly China values for Apr 2025 – Mar 2026 should add up to the FY 2025-26 annual values
# that TradeStat reported (used for the ranking).

fy26 = (fact_imports[(fact_imports.country_id == 1) & fact_imports.date_key.between(20250401, 20260301)]
        .groupby("commodity_id")["value_usd_mn"].sum())
check = dim_commodity.set_index("commodity_id")[["commodity_label", "fy2026_china_usd_mn"]].assign(
    monthly_sum=fy26.round(2))
check["difference"] = (check["monthly_sum"] - check["fy2026_china_usd_mn"]).round(2)
print("Largest difference (US$ mn):", check["difference"].abs().max())
assert check["difference"].abs().max() < 0.1
check.head(10)

# ## 5. Save

PROCESSED.mkdir(parents=True, exist_ok=True)
for name, df in {"dim_commodity": dim_commodity, "dim_country": dim_country,
                 "dim_date": dim_date, "fact_imports": fact_imports}.items():
    df.to_csv(PROCESSED / f"{name}.csv", index=False)
    print(f"{name:<14} {df.shape}")

# **Next:** load these files into MySQL with `python src/load_to_mysql.py`
# (or run the cell below), then continue with `02_eda.ipynb`.

LOAD_TO_MYSQL = True   # set False if you only want the CSV files
if LOAD_TO_MYSQL:
    from load_to_mysql import main as load_main
    try:
        load_main()
    except Exception as e:
        print("Could not load into MySQL:", e)
        print("Check MYSQL_USER / MYSQL_PASSWORD in src/db.py or your environment variables.")
