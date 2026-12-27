# # 03 · Forecasting imports from China
# **Goal:** forecast monthly imports from China for each of the 25 commodities, 12 months ahead
# (Nov 2026 – Oct 2027), and find out **which model works best for which kind of product**.
# 
# | Model | Type | Idea |
# |---|---|---|
# | Seasonal Naive | baseline | next year's month = this year's same month |
# | SARIMA | statistical | ARIMA with yearly seasonality, order chosen by AIC per commodity |
# | Prophet | additive trend + seasonality | Meta's forecasting library |
# | LightGBM | machine learning | one gradient-boosting model across all 25 series, using 12- and 24-month lags |
# 
# **Back-test:** train on Jan 2020 – Oct 2025, predict Nov 2025 – Oct 2026 (12 months the models never saw),
# compare with the actual values. Every model forecasts all 12 months at once (no peeking at actuals).
# All models work on `log(1 + value)` so that big and small commodities are treated alike.

import sys, warnings, logging, itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, str(Path.cwd().parent / "src"))
from db import load_monthly, PROCESSED, FIGURES, get_engine
import style
style.apply()
import statsmodels.api  # noqa: F401  (statsmodels sets its own warning filters on import, so silence after it)
warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("prophet.plot").disabled = True

df = load_monthly()
china = (df[df.is_china == 1].pivot_table(index="month_start", columns="commodity_id", values="value_usd_mn")
         .asfreq("MS"))
labels = df.drop_duplicates("commodity_id").set_index("commodity_id")["commodity_label"]
sectors = df.drop_duplicates("commodity_id").set_index("commodity_id")["sector"]
print(china.shape, china.index.min().date(), "->", china.index.max().date())

TEST_START, H = pd.Timestamp("2025-11-01"), 12
train_all, test_all = china[china.index < TEST_START], china[china.index >= TEST_START]
future_idx = pd.date_range(china.index.max() + pd.offsets.MonthBegin(), periods=H, freq="MS")
print("train:", len(train_all), "months | test:", len(test_all), "months | future:", future_idx[0].date(), "->", future_idx[-1].date())

# ## 1. Model functions
# Each function takes a training series (US$ mn) and returns a forecast for `H` months, with an 80% interval.

def seasonal_naive(y, h=H):
    """Same month last year. Interval from the spread of past year-on-year ratios."""
    base = y.iloc[-12:].values
    point = np.tile(base, int(np.ceil(h / 12)))[:h]
    ratio = (y / y.shift(12)).replace([np.inf, -np.inf], np.nan).dropna()
    lo, hi = ratio.quantile([0.1, 0.9]).values
    return point, point * lo, point * hi


SARIMA_GRID = list(itertools.product([0, 1], [0, 1], [0, 1], [0, 1]))   # p, q, P, Q   (d = D = 1)

def sarima(y, h=H):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    ly = np.log1p(y.values)
    best = None
    for p, q, P, Q in SARIMA_GRID:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = SARIMAX(ly, order=(p, 1, q), seasonal_order=(P, 1, Q, 12),
                            enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            if best is None or m.aic < best[0]:
                best = (m.aic, m, (p, 1, q, P, 1, Q))
        except Exception:
            continue
    fc = best[1].get_forecast(h)
    ci = fc.conf_int(alpha=0.2)
    sarima.last_order = best[2]
    return np.expm1(fc.predicted_mean), np.expm1(ci[:, 0]), np.expm1(ci[:, 1])


def prophet(y, h=H):
    from prophet import Prophet
    d = pd.DataFrame({"ds": y.index, "y": np.log1p(y.values)})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, interval_width=0.8)
    m.fit(d)
    fut = m.make_future_dataframe(periods=h, freq="MS").iloc[-h:]
    p = m.predict(fut)
    return np.expm1(p["yhat"].values), np.expm1(p["yhat_lower"].values), np.expm1(p["yhat_upper"].values)

# **LightGBM (global model).** Features only use values at least 12 months old, so the model can forecast all
# 12 future months directly: lag 12, lag 13, lag 24, the average of lags 12–23, the calendar month, a time
# index and the commodity. Three models are trained: the median (point forecast) and the 10th / 90th percentiles
# (80% interval).

import lightgbm as lgb

def lgb_features(panel_log, idx):
    rows = []
    for cid in panel_log.columns:
        s = panel_log[cid]
        for t in idx:
            lag = lambda k: s.get(t - pd.DateOffset(months=k), np.nan)
            past = [lag(k) for k in range(12, 24)]
            rows.append({"commodity_id": cid, "month_start": t, "lag12": lag(12), "lag13": lag(13),
                         "lag24": lag(24), "mean_12_23": np.nanmean(past) if not np.all(np.isnan(past)) else np.nan,
                         "month": t.month, "t": (t.year - 2020) * 12 + t.month, "y": s.get(t, np.nan)})
    X = pd.DataFrame(rows)
    X["commodity_id"] = X["commodity_id"].astype("category")
    return X

FEATS = ["commodity_id", "lag12", "lag13", "lag24", "mean_12_23", "month", "t"]

def lightgbm_panel(train_panel, pred_idx):
    """Fit on train_panel (all commodities), predict every commodity for pred_idx."""
    logp = np.log1p(train_panel)
    full_log = logp.reindex(logp.index.union(pred_idx))
    tr = lgb_features(full_log, logp.index[24:]).dropna(subset=["lag24", "y"])
    te = lgb_features(full_log, pred_idx)
    out = {}
    for name, alpha in [("mid", 0.5), ("lo", 0.1), ("hi", 0.9)]:
        m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=400, learning_rate=0.03,
                              num_leaves=15, min_child_samples=10, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.9, random_state=42, verbose=-1)
        m.fit(tr[FEATS], tr["y"])
        out[name] = np.expm1(m.predict(te[FEATS]))
        if name == "mid":
            lightgbm_panel.model = m
    res = te[["commodity_id", "month_start"]].assign(point=out["mid"], lower=np.minimum(out["lo"], out["mid"]),
                                                     upper=np.maximum(out["hi"], out["mid"]))
    res["commodity_id"] = res["commodity_id"].astype(int)
    return res

# ## 2. Back-test: train to Oct 2025, predict Nov 2025 – Oct 2026

bt = []          # back-test predictions
orders = {}
for cid in china.columns:
    y = train_all[cid]
    for name, fn in [("SeasonalNaive", seasonal_naive), ("SARIMA", sarima), ("Prophet", prophet)]:
        p, lo, hi = fn(y)
        bt.append(pd.DataFrame({"commodity_id": cid, "month_start": test_all.index, "model": name,
                                "forecast": p, "lower": lo, "upper": hi}))
    orders[cid] = sarima.last_order
lg = lightgbm_panel(train_all, test_all.index).rename(columns={"point": "forecast"}).assign(model="LightGBM")
bt = pd.concat(bt + [lg], ignore_index=True)
actual = test_all.stack().rename("actual").reset_index().rename(columns={"level_1": "commodity_id"})
bt = bt.merge(actual, on=["commodity_id", "month_start"])
print(bt.shape)
bt.head()

def metrics(g):
    e = g["forecast"] - g["actual"]
    return pd.Series({
        "mape": np.mean(np.abs(e) / g["actual"].where(g["actual"] > 0)) ,
        "smape": np.mean(2 * np.abs(e) / (np.abs(g["actual"]) + np.abs(g["forecast"]))),
        "rmse_usd_mn": np.sqrt(np.mean(e ** 2)),
    })

mm = bt.groupby(["commodity_id", "model"]).apply(metrics).reset_index()
mm["is_best_model"] = (mm.groupby("commodity_id")["smape"].transform("min") == mm["smape"]).astype(int)
# guard against exact ties: keep one best model per commodity
mm.loc[mm.duplicated(["commodity_id", "is_best_model"], keep="first") & (mm.is_best_model == 1), "is_best_model"] = 0
assert mm.groupby("commodity_id")["is_best_model"].sum().eq(1).all()

overall = bt.groupby("model").apply(lambda g: pd.Series({
    "WAPE %": 100 * np.abs(g.forecast - g.actual).sum() / g.actual.sum(),
    "median sMAPE %": 100 * mm[mm.model == g.name]["smape"].median(),
    "best for (commodities)": int(mm[(mm.model == g.name)]["is_best_model"].sum()),
})).sort_values("WAPE %")
overall.round(1)

# **WAPE** (weighted absolute % error) = total absolute error ÷ total actual imports — big commodities count more.
# **sMAPE** treats each commodity equally. A model is only useful if it beats the seasonal-naive baseline.

best = mm[mm.is_best_model == 1].set_index("commodity_id")
table = (best[["model", "smape"]].assign(commodity=labels, sector=sectors,
         naive_smape=mm[mm.model == "SeasonalNaive"].set_index("commodity_id")["smape"])
         [["commodity", "sector", "model", "smape", "naive_smape"]])
table["improvement_vs_naive_pp"] = 100 * (table["naive_smape"] - table["smape"])
table[["smape", "naive_smape"]] *= 100
table.sort_values("smape").round(1)

by_sector = table.groupby("sector").agg(commodities=("model", "size"),
                                        winning_models=("model", lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items())),
                                        avg_best_smape=("smape", "mean")).sort_values("avg_best_smape")
by_sector.round(1)

order = ["SeasonalNaive", "SARIMA", "Prophet", "LightGBM"]
piv = mm.pivot(index="commodity_id", columns="model", values="smape")[order] * 100
piv.index = labels[piv.index]
piv = piv.loc[table.sort_values("smape")["commodity"]]
fig, ax = plt.subplots(figsize=(8, 9))
im = ax.imshow(piv.values, cmap=style.SEQ + "_r", vmin=0, vmax=40, aspect="auto")
ax.set_xticks(range(4), order); ax.set_yticks(range(len(piv)), piv.index)
for i in range(piv.shape[0]):
    j_best = np.nanargmin(piv.values[i])
    for j in range(4):
        v = piv.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                fontweight="bold" if j == j_best else "normal", color="white" if v < 12 else style.TEXT)
ax.grid(False); ax.set_title("Back-test error by model (sMAPE %, lower is better; bold = best)")
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
style.save(fig, "08_model_error_heatmap", FIGURES); plt.show()

# ### Back-test for the largest commodities

show = list(china.columns[:6])
fig, axes = plt.subplots(3, 2, figsize=(11, 8.5), sharex=True)
for ax, cid in zip(axes.flat, show):
    hist = china[cid][china.index >= "2023-01-01"]
    ax.plot(hist.index, hist.values, color=style.TEXT2, lw=1.6, label="Actual")
    b = bt[(bt.commodity_id == cid) & (bt.model == best.loc[cid, "model"])]
    ax.fill_between(b.month_start, b.lower, b.upper, color=style.SERIES[0], alpha=0.15, lw=0)
    ax.plot(b.month_start, b.forecast, color=style.SERIES[0], lw=2, label=f"Forecast ({best.loc[cid, 'model']})")
    ax.axvline(TEST_START, color=style.GREY, lw=1, ls="--")
    ax.set_title(f"{labels[cid]}  ·  sMAPE {100 * best.loc[cid, 'smape']:.0f}%", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.suptitle("Back-test: best model vs actual (US$ mn per month; shaded = 80% interval)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
style.save(fig, "09_backtest_top6", FIGURES); plt.show()

# ## 3. Final forecast: Nov 2026 – Oct 2027
# Every model is re-trained on all data (Jan 2020 – Oct 2026). All four forecasts are kept (so the dashboard can
# compare them), and each commodity's **best back-test model** is flagged as its official forecast.

fut = []
for cid in china.columns:
    y = china[cid]
    for name, fn in [("SeasonalNaive", seasonal_naive), ("SARIMA", sarima), ("Prophet", prophet)]:
        p, lo, hi = fn(y)
        fut.append(pd.DataFrame({"commodity_id": cid, "month_start": future_idx, "model": name,
                                 "forecast": p, "lower": lo, "upper": hi}))
lgf = lightgbm_panel(china, future_idx).rename(columns={"point": "forecast"}).assign(model="LightGBM")
fut = pd.concat(fut + [lgf], ignore_index=True)
fut = fut.merge(mm[["commodity_id", "model", "is_best_model"]], on=["commodity_id", "model"])
official = fut[fut.is_best_model == 1]
print(fut.shape, "| official forecast rows:", len(official))

hist_total = china.sum(axis=1) / 1000
fc_total = official.groupby("month_start")[["forecast", "lower", "upper"]].sum() / 1000
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(hist_total.index, hist_total.values, color=style.TEXT2, lw=1.8, label="Actual")
ax.plot(fc_total.index, fc_total["forecast"], color=style.SERIES[0], lw=2.2, label="Forecast (best model per commodity)")
ax.fill_between(fc_total.index, fc_total["lower"], fc_total["upper"], color=style.SERIES[0], alpha=0.15, lw=0,
                label="Sum of 80% intervals (indicative)")
ax.set_title("Imports of the top 25 commodities from China: actual and forecast (US$ bn per month)")
ax.set_ylim(0, None); ax.legend(loc="upper left")
style.save(fig, "10_total_forecast", FIGURES); plt.show()

fy27_actual = china.loc["2026-04-01":"2026-10-01"].sum().sum() / 1000
fy27_fc = official[official.month_start <= "2027-03-01"]["forecast"].sum() / 1000
fy26 = china.loc["2025-04-01":"2026-03-01"].sum().sum() / 1000
print(f"FY 2025-26 actual: US$ {fy26:.1f} bn")
print(f"FY 2026-27 estimate: US$ {fy27_actual + fy27_fc:.1f} bn  (actual Apr-Oct {fy27_actual:.1f} + forecast Nov-Mar {fy27_fc:.1f}),"
      f" {100 * ((fy27_actual + fy27_fc) / fy26 - 1):+.1f}% vs FY 2025-26")
next12 = official.groupby("commodity_id")["forecast"].sum()
last12 = china.loc["2025-11-01":"2026-10-01"].sum()
growth = pd.DataFrame({"commodity": labels, "last_12m_usd_mn": last12, "next_12m_forecast_usd_mn": next12,
                       "model": best["model"]})
growth["expected_growth_%"] = 100 * (growth["next_12m_forecast_usd_mn"] / growth["last_12m_usd_mn"] - 1)
growth.sort_values("next_12m_forecast_usd_mn", ascending=False).round(1)

# ## 4. What drives the LightGBM model?

imp = pd.Series(lightgbm_panel.model.booster_.feature_importance("gain"), index=FEATS)
(imp / imp.sum() * 100).sort_values(ascending=False).round(1).to_frame("gain %")

# ## 5. Save forecasts and metrics (CSV + MySQL)

def to_rows(d, run_type):
    return pd.DataFrame({
        "date_key": d["month_start"].dt.strftime("%Y%m%d").astype(int),
        "commodity_id": d["commodity_id"].astype(int), "model": d["model"], "run_type": run_type,
        "forecast_usd_mn": d["forecast"].clip(lower=0).round(2),
        "lower_usd_mn": d["lower"].clip(lower=0).round(2), "upper_usd_mn": d["upper"].round(2),
    })

bt_rows = to_rows(bt, "backtest").merge(mm[["commodity_id", "model", "is_best_model"]], on=["commodity_id", "model"])
fc_rows = to_rows(fut, "future").merge(mm[["commodity_id", "model", "is_best_model"]], on=["commodity_id", "model"])
fact_forecast = pd.concat([bt_rows, fc_rows], ignore_index=True)
model_metrics = mm.assign(mape=mm.mape.round(4), smape=mm.smape.round(4), rmse_usd_mn=mm.rmse_usd_mn.round(2))
fact_forecast.to_csv(PROCESSED / "fact_forecast.csv", index=False)
model_metrics.to_csv(PROCESSED / "model_metrics.csv", index=False)
print("fact_forecast", fact_forecast.shape, "| model_metrics", model_metrics.shape)

WRITE_TO_MYSQL = True
if WRITE_TO_MYSQL:
    from sqlalchemy import text
    try:
        eng = get_engine()
        with eng.begin() as con:
            con.execute(text("DELETE FROM fact_forecast")); con.execute(text("DELETE FROM model_metrics"))
        fact_forecast.to_sql("fact_forecast", eng, if_exists="append", index=False, chunksize=5000)
        model_metrics.to_sql("model_metrics", eng, if_exists="append", index=False)
        print("Written to MySQL:", pd.read_sql("SELECT run_type, COUNT(*) n FROM fact_forecast GROUP BY run_type", eng).to_dict("records"))
    except Exception as e:
        print("MySQL not updated:", e)
