"""Compare the submitted calculation with a past-only backtest."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
import json
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


class Ensemble:
    """Average of a regularised linear model and a gradient-booster, trained to
    predict the monthly PRICE CHANGE (delta). Forecasting the change rather than
    the level is what lets external drivers add value over a naive carry-forward."""
    def __init__(self):
        self.ridge = make_pipeline(StandardScaler(), Ridge(alpha=4.0))
        self.gbm = LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=15,
                                 min_child_samples=6, subsample=0.9,
                                 colsample_bytree=0.8, reg_lambda=1.0,
                                 n_jobs=1, random_state=42, verbose=-1)

    def fit(self, X, y):
        self.ridge.fit(X, y); self.gbm.fit(X, y); return self

    def predict(self, X):
        return 0.6 * self.ridge.predict(X) + 0.4 * self.gbm.predict(X)

    @property
    def gbm_importance(self):
        return self.gbm.feature_importances_

DF = pd.read_csv(HERE / "dataset_monthly.csv", parse_dates=["date"])
DRIVERS = ["brent_usd_bbl", "gas_energy_idx", "usd_inr", "ethylene_usd_t",
           "freight_idx", "china_pmi", "alumina_idx", "us_tariff_prem_usd_t"]
TARGETS = {"alu_lme_usd_t": "Aluminium (LME cash)",
           "pvc_cfr_india_usd_t": "PVC resin (India CFR)"}
H = 3           # forecast horizon (months)
MIN_TRAIN = 36  # start backtesting after 3 yrs of history


def make_features(df, target, submitted):
    x = df.copy()
    s = x[target]
    for L in (1, 2, 3, 6, 12):
        x[f"{target}_lag{L}"] = s.shift(L)
    x[f"{target}_roll3"] = s.shift(1).rolling(3).mean()
    x[f"{target}_roll6"] = s.shift(1).rolling(6).mean()
    x[f"{target}_std3"] = s.shift(1).rolling(3).std()
    x[f"{target}_mom1"] = s.shift(1) - s.shift(2)          # last month change
    x[f"{target}_yoy"] = s.shift(1) - s.shift(13)          # year-on-year change
    for d in DRIVERS:                                       # lagged driver features
        x[f"{d}_lag1"] = x[d].shift(1)
        x[f"{d}_lag2"] = x[d].shift(2)
        x[f"{d}_chg1"] = x[d].shift(1) - x[d].shift(2)      # 1-month-ago change
        x[f"{d}_chg2"] = x[d].shift(2) - x[d].shift(3)      # 2-month-ago change
    x["month"] = x["date"].dt.month
    x[f"{target}_delta"] = s - s.shift(1)          # <-- learning target (change)
    x[f"{target}_prev"] = s.shift(1)               # level to add the delta back onto
    feat = [c for c in x.columns
            if c not in ["date", f"{target}_delta", f"{target}_prev"] + list(TARGETS)]
    # The submitted version retained raw driver values for the target month.
    if not submitted:
        feat = [c for c in feat if c not in DRIVERS]
    return x, feat


def model():
    return Ensemble()


def mape(a, p):
    a, p = np.asarray(a), np.asarray(p)
    return float(np.mean(np.abs((a - p) / a)) * 100)


def diracc(prev, act, pred):
    """Directional accuracy: did we call the up/down move vs last actual correctly?"""
    prev, act, pred = map(np.asarray, (prev, act, pred))
    return float(np.mean(np.sign(act - prev) == np.sign(pred - prev)) * 100)


def backtest(df, target, submitted):
    x, feat = make_features(df, target, submitted)
    dcol, pcol = f"{target}_delta", f"{target}_prev"
    x = x.dropna().reset_index(drop=True)
    rows = []
    for i in range(MIN_TRAIN, len(x)):
        tr, te = x.iloc[:i], x.iloc[i:i + 1]
        m = model().fit(tr[feat], tr[dcol])           # learn the change
        prev = float(te[pcol].iloc[0])
        pred = prev + float(m.predict(te[feat])[0])    # reconstruct the level
        naive = prev                                   # baseline: next = this month
        rows.append({"date": te["date"].iloc[0], "actual": float(te[target].iloc[0]),
                     "pred": pred, "naive": naive})
    bt = pd.DataFrame(rows)
    res = {
        "model_mape": round(mape(bt.actual, bt.pred), 2),
        "naive_mape": round(mape(bt.actual, bt.naive), 2),
        "model_mae": round(float(np.mean(np.abs(bt.actual - bt.pred))), 1),
        "naive_mae": round(float(np.mean(np.abs(bt.actual - bt.naive))), 1),
        "model_diracc": round(diracc(bt.naive, bt.actual, bt.pred), 1),
        "correct": int((np.sign(bt.actual-bt.naive) == np.sign(bt.pred-bt.naive)).sum()),
        "n_test": len(bt),
    }
    # The deck compares MAPEs after rounding each to two decimals.
    res["mape_improve_pct"] = round((res["naive_mape"] - res["model_mape"]) /
                                    res["naive_mape"] * 100, 1)
    bt["date"] = bt["date"].dt.strftime("%Y-%m")
    return res, bt, feat


def recursive_forecast(df, target, feat, submitted):
    """Refit on all data, roll forward H months feeding predictions back as lags.
    Drivers held at last known value (a documented, conservative assumption)."""
    work = df.copy()
    m = model()
    dcol, pcol = f"{target}_delta", f"{target}_prev"
    xall, _ = make_features(work, target, submitted)
    xall = xall.dropna()
    m.fit(xall[feat], xall[dcol])
    last = work["date"].iloc[-1]
    preds = []
    resid = float(np.std((xall[pcol] + m.predict(xall[feat])) - xall[target]))
    for step in range(1, H + 1):
        nxt = last + pd.DateOffset(months=step)
        row = work.iloc[[-1]].copy()
        row["date"] = nxt
        for d in DRIVERS:                       # freeze drivers at last actual
            row[d] = work[d].iloc[-1]
        work = pd.concat([work, row], ignore_index=True)
        xx, _ = make_features(work, target, submitted)
        prev = float(work[target].iloc[-2])
        yhat = prev + float(m.predict(xx.iloc[[-1]][feat])[0])
        work.loc[work.index[-1], target] = yhat  # feed back for next lag
        band = 1.28 * resid * np.sqrt(step)      # illustrative range based on training residuals
        preds.append({"date": nxt.strftime("%Y-%m"), "forecast": round(yhat, 1),
                      "lo": round(yhat - band, 1), "hi": round(yhat + band, 1)})
    imp = pd.Series(m.gbm_importance, index=feat).sort_values(ascending=False)
    imp = imp.head(10)
    importance = [{"feature": _pretty(k), "importance": int(v)} for k, v in imp.items()]
    return preds, importance


def _pretty(f):
    nice = {"brent_usd_bbl": "Brent crude", "gas_energy_idx": "Energy/Gas index",
            "usd_inr": "USD/INR", "ethylene_usd_t": "Ethylene", "freight_idx": "Freight",
            "china_pmi": "China PMI", "alumina_idx": "Alumina index",
            "us_tariff_prem_usd_t": "US tariff premium", "month": "Seasonality (month)"}
    for k, v in nice.items():
        f = f.replace(k, v)
    return (f.replace("alu_lme_usd_t", "Aluminium").replace("pvc_cfr_india_usd_t", "PVC")
             .replace("_lag", " • lag ").replace("_roll", " • roll ")
             .replace("_std", " • volatility ").replace("_mom1", " • momentum")
             .replace("_yoy", " • YoY"))


def signal(last_actual, preds):
    """Translate the 3-month path into a procurement action."""
    f3 = preds[-1]["forecast"]
    chg = (f3 - last_actual) / last_actual * 100
    if chg >= 2.5:
        act, why = "BUY NOW / FORWARD-COVER", "Prices projected to rise materially — cover forward demand and lock contracts."
    elif chg <= -2.5:
        act, why = "WAIT / BUY HAND-TO-MOUTH", "Prices projected to fall — defer, buy minimum, capture the dip."
    else:
        act, why = "STAGGER / AVERAGE-IN", "Range-bound outlook — stagger buys to average cost and avoid timing risk."
    return {"action": act, "expected_3m_change_pct": round(chg, 1), "rationale": why}


def run(submitted):
    out = {"generated": "demo", "horizon_months": H, "materials": {}}
    for tgt, label in TARGETS.items():
        res, bt, feat = backtest(DF, tgt, submitted)
        preds, importance = recursive_forecast(DF, tgt, feat, submitted)
        last_actual = float(DF[tgt].iloc[-1])
        hist = [{"date": d.strftime("%Y-%m"), "price": round(float(p), 1)}
                for d, p in zip(DF["date"], DF[tgt])]
        out["materials"][tgt] = {
            "label": label, "last_actual": round(last_actual, 1),
            "last_date": DF["date"].iloc[-1].strftime("%Y-%m"),
            "metrics": res, "backtest": bt.to_dict(orient="records"),
            "forecast": preds, "importance": importance,
            "signal": signal(last_actual, preds), "history": hist,
        }
        print(f"\n=== {label} ===")
        print(f"  Backtest ({res['n_test']} months, walk-forward):")
        print(f"    Model MAPE {res['model_mape']}%  vs  Naive {res['naive_mape']}%"
              f"   ->  {res['mape_improve_pct']}% better")
        print(f"    Directional accuracy {res['model_diracc']}% ")
        print(f"  3-month forecast: {[p['forecast'] for p in preds]}")
        print(f"  Signal: {out['materials'][tgt]['signal']['action']} "
              f"({out['materials'][tgt]['signal']['expected_3m_change_pct']}%)")

    return out


if __name__ == "__main__":
    results = {}
    tables = []
    for mode in ("past", "submitted"):
        print(mode.upper())
        results[mode] = run(submitted=(mode == "submitted"))
        for material, values in results[mode]["materials"].items():
            rows = pd.DataFrame(values["backtest"])
            rows["error_pct"] = 100 * abs(rows.pred - rows.actual) / rows.actual
            rows["naive_error_pct"] = 100 * abs(rows.naive - rows.actual) / rows.actual
            rows["correct"] = np.sign(rows.pred - rows.naive) == np.sign(rows.actual - rows.naive)
            tables.append(rows.assign(version=mode, material=material))
    cols = ["version", "material", "date", "actual", "naive", "pred",
            "error_pct", "naive_error_pct", "correct"]
    pd.concat(tables)[cols].to_csv(HERE / "backtest.csv", index=False, float_format="%.8f")
    page = HERE / "dashboard.html"
    start, rest = page.read_text(encoding="utf-8").split("/*START*/")
    _, end = rest.split("/*END*/")
    page.write_text(start + "/*START*/" + json.dumps(results) + "/*END*/" + end, encoding="utf-8")
