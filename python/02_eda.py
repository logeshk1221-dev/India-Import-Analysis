# # 02 · Exploratory data analysis
# Questions explored here:
# 1. How fast are imports from China growing, and in which sectors?
# 2. How dependent is India on China for each commodity — and is that changing?
# 3. Are alternative suppliers (Vietnam, Taiwan, Korea, …) gaining ground?
# 4. Is there seasonality that the forecasting models should capture?
# 
# Data is read from the MySQL view `vw_monthly_imports` (falls back to the CSV files if MySQL is not running).
# 
# > **Note on "share":** the data covers 9 suppliers, so *China's share* means China's share of imports
# > from these 9 countries, not of India's imports from the whole world.

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

sys.path.insert(0, str(Path.cwd().parent / "src"))
from db import load_monthly, FIGURES
import style
style.apply()

df = load_monthly()
print("Source:", df.attrs["source"], "|", df.shape)
china = df[df.is_china == 1]
full_fy = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
df.head(3)

# ## 1. Growth of imports from China

monthly = china.groupby("month_start")["value_usd_mn"].sum() / 1000
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(monthly.index, monthly.values, color=style.SERIES[0], lw=1.2, alpha=0.45, label="Monthly")
ax.plot(monthly.index, monthly.rolling(12).mean(), color=style.SERIES[0], lw=2.2, label="12-month average")
ax.annotate("Apr 2020: COVID-19 lockdown", xy=(pd.Timestamp("2020-04-01"), monthly.loc["2020-04-01"]),
            xytext=(pd.Timestamp("2020-09-01"), 2.0), fontsize=9, color=style.TEXT2,
            arrowprops=dict(arrowstyle="-", color=style.GREY))
ax.set_title("Imports of the top 25 commodities from China (US$ bn per month)")
ax.set_ylim(0, None); ax.legend(loc="upper left")
style.save(fig, "01_china_monthly_trend", FIGURES); plt.show()

fy = (china[china.fiscal_year.isin(full_fy)].groupby("fiscal_year")["value_usd_mn"].sum() / 1000).to_frame("china_usd_bn")
fy["growth_%"] = (fy["china_usd_bn"].pct_change() * 100).round(1)
cagr = (fy["china_usd_bn"].iloc[-1] / fy["china_usd_bn"].iloc[0]) ** (1 / 5) - 1
print(f"FY 2020-21 -> FY 2025-26: {fy['china_usd_bn'].iloc[0]:.1f} -> {fy['china_usd_bn'].iloc[-1]:.1f} US$ bn, CAGR {cagr:.1%}")
fy.round(2)

sec = (china[china.fiscal_year.isin(full_fy)].pivot_table(index="fiscal_year", columns="sector",
       values="value_usd_mn", aggfunc="sum") / 1000)
order = sec.iloc[-1].sort_values(ascending=False).index
top = list(order[:4]); sec_plot = sec[top].assign(Other=sec[order[4:]].sum(axis=1))
fig, ax = plt.subplots(figsize=(10, 4.2))
bottom = np.zeros(len(sec_plot))
colors = style.SERIES[:4] + [style.GREY]
for col, c in zip(sec_plot.columns, colors):
    ax.bar(sec_plot.index, sec_plot[col], bottom=bottom, color=c, edgecolor="white", linewidth=2, width=0.6, label=col)
    bottom += sec_plot[col].values
for x, v in zip(sec_plot.index, bottom):
    ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=style.TEXT)
ax.set_title("Imports from China by sector, per financial year (US$ bn)")
ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.08)); ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
style.save(fig, "02_sector_by_fy", FIGURES); plt.show()
(sec.loc[["2020-21", "2025-26"]].T.assign(growth_x=lambda d: d["2025-26"] / d["2020-21"])
   .sort_values("2025-26", ascending=False).round(2))

# ## 2. Dependence on China, by commodity

fy_share = (df[df.fiscal_year.isin(full_fy)]
            .groupby(["commodity_label", "fiscal_year", "is_china"])["value_usd_mn"].sum()
            .unstack("is_china"))
fy_share = (fy_share[1] / fy_share.sum(axis=1)).unstack("fiscal_year")
fy_share = fy_share.sort_values("2025-26", ascending=False)

fig, ax = plt.subplots(figsize=(9, 9))
im = ax.imshow(fy_share.values * 100, cmap=style.SEQ, vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(fy_share.columns)), fy_share.columns)
ax.set_yticks(range(len(fy_share)), fy_share.index)
for i in range(fy_share.shape[0]):
    for j in range(fy_share.shape[1]):
        v = fy_share.values[i, j] * 100
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 60 else style.TEXT)
ax.grid(False); ax.set_title("China's share of imports from the 9 suppliers (%)")
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
style.save(fig, "03_china_share_heatmap", FIGURES); plt.show()

chg = ((fy_share["2025-26"] - fy_share["2020-21"]) * 100).sort_values()
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(chg.index, chg.values, color=[style.SERIES[7] if v > 0 else style.SERIES[0] for v in chg.values], height=0.65)
ax.axvline(0, color=style.GREY, lw=1)
ax.set_title("Change in China's share, FY 2020-21 to FY 2025-26 (percentage points)")
ax.text(0.99, 0.02, "red = more dependent on China\nblue = less dependent", transform=ax.transAxes,
        ha="right", fontsize=9, color=style.TEXT2)
ax.grid(axis="y", visible=False)
style.save(fig, "04_china_share_change", FIGURES); plt.show()
print(f"Share rose for {(chg > 0).sum()} of 25 commodities and fell for {(chg < 0).sum()}.")

# ## 3. Are alternative suppliers gaining ground?

grp = df.pivot_table(index="month_start", columns="supplier_group", values="value_usd_mn", aggfunc="sum")
grp_share = grp.rolling(12).sum().div(grp.rolling(12).sum().sum(axis=1), axis=0).dropna() * 100
fig, ax = plt.subplots(figsize=(10, 4))
for g in ["China", "Advanced economy", "Transshipment hub", "China+1 alternative"]:
    ax.plot(grp_share.index, grp_share[g], color=style.GROUP_COLOR[g], label=g)
    ax.text(grp_share.index[-1] + pd.Timedelta(days=20), grp_share[g].iloc[-1], f"{g} {grp_share[g].iloc[-1]:.0f}%",
            va="center", fontsize=9, color=style.TEXT)
ax.set_title("Share of imports by supplier group (rolling 12 months, %)")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0)); ax.set_ylim(0, 60)
ax.set_xlim(None, grp_share.index[-1] + pd.Timedelta(days=420))
style.save(fig, "05_supplier_group_share", FIGURES); plt.show()
grp_share.iloc[[0, -1]].round(1)

elec = df[df.sector == "Electronics"].pivot_table(index="month_start", columns="country_name",
                                                   values="value_usd_mn", aggfunc="sum")
elec12 = elec.rolling(12).sum().dropna() / 1000
show = ["China", "Hong Kong", "Singapore", "Vietnam", "Taiwan"]
fig, ax = plt.subplots(figsize=(10, 4.2))
ends = elec12[show].iloc[-1].sort_values()
label_y, last = {}, -1e9
for c, v in ends.items():          # spread end labels at least 2.8 bn apart so they never overlap
    label_y[c] = max(v, last + 2.8); last = label_y[c]
for i, c in enumerate(show):
    ax.plot(elec12.index, elec12[c], color=style.SERIES[i], label=c)
    ax.text(elec12.index[-1] + pd.Timedelta(days=20), label_y[c], c, va="center", fontsize=9)
ax.set_title("Electronics imports, rolling 12 months (US$ bn)")
ax.set_xlim(None, elec12.index[-1] + pd.Timedelta(days=300))
style.save(fig, "06_electronics_suppliers", FIGURES); plt.show()
growth = (elec12.iloc[-1] / elec12.loc["2021-10-01"] - 1).sort_values(ascending=False) * 100
print("Growth in rolling-12m electronics imports, Oct 2021 -> Oct 2026 (%):"); growth.round(0)

# ## 4. Seasonality and volatility
# Seasonality matters for the forecasting models. Each month's value is shown as a share of its financial-year total.

cm = china[china.fiscal_year.isin(full_fy)].groupby(["fiscal_year", "fy_month_no", "month_name"])["value_usd_mn"].sum().reset_index()
cm["share"] = cm["value_usd_mn"] / cm.groupby("fiscal_year")["value_usd_mn"].transform("sum") * 100
months_fy = ["Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec","Jan","Feb","Mar"]
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.boxplot([cm[cm.month_name == m]["share"] for m in months_fy], tick_labels=months_fy, widths=0.5,
           medianprops=dict(color=style.SERIES[0], lw=2), boxprops=dict(color=style.GREY),
           whiskerprops=dict(color=style.GREY), capprops=dict(color=style.GREY))
ax.axhline(100 / 12, color=style.SERIES[1], lw=1, ls="--")
ax.text(12.4, 100 / 12, "even split\n(8.3%)", fontsize=8, color=style.TEXT2, va="center")
ax.set_title("Seasonality: share of the year's imports from China in each month (FY 2020-21 to 2025-26)")
style.save(fig, "07_seasonality", FIGURES); plt.show()

vol = (china.sort_values("month_start").groupby("commodity_label")["value_usd_mn"]
       .apply(lambda s: s.pct_change().replace([np.inf, -np.inf], np.nan).std() * 100)
       .sort_values(ascending=False).round(1).to_frame("std of monthly % change"))
vol.head(8)

# ## 5. Key findings
# The numbers below are computed from the data above (run the notebook to refresh them).

last12 = china[china.month_start > "2025-10-01"].groupby("commodity_label")["value_usd_mn"].sum()
prev12 = china[(china.month_start > "2024-10-01") & (china.month_start <= "2025-10-01")].groupby("commodity_label")["value_usd_mn"].sum()
mom = (last12 / prev12 - 1).sort_values(ascending=False) * 100
avg_share = cm.groupby("month_name")["share"].mean().sort_values()
lowest, highest = list(avg_share.index[:3]), list(avg_share.index[-2:][::-1])
low_avg, high_avg = avg_share.iloc[:3].mean(), avg_share.iloc[-2:].mean()
findings = [
    f"Imports of the top 25 commodities from China grew from US$ {fy['china_usd_bn'].iloc[0]:.1f} bn (FY 2020-21) "
    f"to US$ {fy['china_usd_bn'].iloc[-1]:.1f} bn (FY 2025-26), a CAGR of {cagr:.1%}.",
    f"Electronics is the largest sector: US$ {sec.loc['2025-26','Electronics']:.1f} bn in FY 2025-26.",
    f"China's share among the 9 suppliers rose for {(chg > 0).sum()} of 25 commodities; biggest rise: "
    f"{chg.idxmax()} (+{chg.max():.1f} pp); biggest fall: {chg.idxmin()} ({chg.min():.1f} pp).",
    f"Most China-dependent in FY 2025-26: {fy_share.index[0]} ({fy_share['2025-26'].iloc[0]:.0%}), "
    f"{fy_share.index[1]} ({fy_share['2025-26'].iloc[1]:.0%}), {fy_share.index[2]} ({fy_share['2025-26'].iloc[2]:.0%}).",
    f"China's share of the 9-supplier total (rolling 12 months) moved from {grp_share['China'].iloc[0]:.1f}% "
    f"(Dec 2020) to {grp_share['China'].iloc[-1]:.1f}% (Oct 2026): no broad shift away from China yet.",
    f"Fastest growth in the last 12 months (Nov 2025-Oct 2026 vs a year earlier): {mom.index[0]} (+{mom.iloc[0]:.0f}%), "
    f"{mom.index[1]} (+{mom.iloc[1]:.0f}%), {mom.index[2]} (+{mom.iloc[2]:.0f}%).",
    f"Imports are seasonal: {', '.join(lowest)} are the weakest months (about {low_avg:.1f}% of the year each), "
    f"{' and '.join(highest)} the strongest (about {high_avg:.1f}%).",
]
for i, f in enumerate(findings, 1):
    print(f"{i}. {f}")
