"""Section 4.4  Few-Shot Calibration  ->  Table 3 and Figure 3

Design: LOSAO + future.  For each held-out area g the model is trained on the other
16 areas' transactions before the split date (2023-05-26); the probe P_g is the k most
recent pre-split transactions of g (k = 10, 30, 100, 300); evaluation E_g = all
post-split transactions of g.  Six calibration methods (S13.1, step A3):
  LS   level shift            ŷ + mean_P(y − ŷ)
  EB   empirical-Bayes shrink ŷ + B_k·mean_P(y − ŷ),  B_k = s_α²/(s_α² + σ²/k), with s_α²
                              and σ² from pre-split LOGO residuals of the *other* areas
  WR   weighted retraining    P added to the training set with weight w = 10, refit
  GPB  GPBoost (untuned)      LightGBM hyper-parameters, standardized target, station-area
                              random intercept (k = 30 only; ≈ 1–2 min per fit)
  MULT multiplicative         F3 model (F2 features, log target) × exp(mean_P(log y − log ŷ))
  LM   local mean             mean_P(y)
Outputs: Table 3 (per-area MAPE at k = 30 + mean with bootstrap CI and paired
differences), Figure 3 ((a) mean MAPE vs k, (b) per-area MAPE before/after WR k = 30),
Figure3_data.csv, and cached WR predictions for Section 5.
"""
import gpboost as gpb
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (AREAS, AREA_ORDER, C_ACC, C_FAIL, C_GREY, C_OK, CACHE, CAT_ID, F0, F2,
                    LGB_TW, N_JOBS, TARGET, W_RETRAIN, bootstrap_ci, load_taiwan, mape,
                    save_fig, save_table, setup_mpl)
from logo_runs import tw_logo

KS = [10, 30, 100, 300]
METHODS = ["Uncalibrated", "Level shift", "EB shrinkage", "Weighted retraining", "GPBoost",
           "Multiplicative", "Local mean"]
SEED = 0


def gpboost_fit_predict(tr, w_te, te, g):
    X = tr[F0].copy()
    Xt = te[F0].copy()
    for c in CAT_ID:
        X[c] = X[c].cat.codes
        Xt[c] = Xt[c].cat.codes
    mu, sd = tr[TARGET].mean(), tr[TARGET].std()
    ys = ((tr[TARGET] - mu) / sd).to_numpy()
    gp = gpb.GPModel(group_data=tr["Station"].cat.codes.to_numpy(), likelihood="gaussian")
    ds = gpb.Dataset(X.to_numpy(float), ys, feature_name=list(X.columns),
                     categorical_feature=[0, 1, 2])
    b = gpb.train(params=dict(learning_rate=0.1, num_leaves=31, min_data_in_leaf=20,
                              verbose=-1, num_threads=N_JOBS),
                  train_set=ds, gp_model=gp, num_boost_round=300)
    p = b.predict(data=Xt.to_numpy(float), group_data_pred=te["Station"].cat.codes.to_numpy(),
                  predict_var=False, pred_latent=False)["response_mean"]
    return p * sd + mu


def main(run_gpboost=True):
    setup_mpl()
    tw = load_taiwan()
    split = tw.attrs["split_date"]
    pre = (tw["date"] < split).values
    base = tw_logo(SEED, future=True).set_index("idx")
    tw["base"] = base["pred"].reindex(tw.index).values  # held-out prediction for each row

    # EB components from pre-split LOGO residuals (each area predicted by its own model)
    resid = (tw[TARGET] - tw["base"])[pre]
    grp = tw.loc[pre, "area"]
    gm = resid.groupby(grp).mean()
    gv = resid.groupby(grp).var()

    cache_f = CACHE / "tw_calibration_results.pkl"
    done = pd.read_pickle(cache_f) if cache_f.exists() else pd.DataFrame()
    rows = [] if done.empty else done.to_dict("records")
    have = {(r["area"], r["k"], r["method"]) for r in rows}
    wr_pred_store = pd.read_pickle(CACHE / "tw_wr_k30_pred.pkl") if (
        CACHE / "tw_wr_k30_pred.pkl").exists() else {}

    for g in AREAS:
        others = [a for a in AREAS if a != g]
        s2a, s2 = gm[others].var(ddof=1), gv[others].mean()
        trmask = (tw["area"] != g).values & pre
        d = tw[tw["area"] == g].sort_values(["date"], kind="mergesort")
        dpre, E = d[d["date"] < split], d[d["date"] >= split]
        yE = E[TARGET].values
        # F3 model (log target, object-level features) for the multiplicative correction
        need_mult = any((g, k, "Multiplicative") not in have for k in KS)
        if need_mult:
            m3 = lgb.LGBMRegressor(**LGB_TW, random_state=SEED)
            m3.fit(tw.loc[trmask, F2], np.log(tw.loc[trmask, TARGET]))
        if (g, 0, "Uncalibrated") not in have:
            rows.append(dict(area=g, k=0, method="Uncalibrated", MAPE=mape(yE, E["base"]),
                             bias=np.mean((E["base"] - yE) / yE) * 100))
        for k in KS:
            P = dpre.tail(k)
            c = (P[TARGET] - P["base"]).mean()
            B = s2a / (s2a + s2 / len(P))
            preds = {}
            if (g, k, "Level shift") not in have:
                preds["Level shift"] = E["base"].values + c
                preds["EB shrinkage"] = E["base"].values + B * c
                preds["Local mean"] = np.full(len(E), P[TARGET].mean())
            if (g, k, "Multiplicative") not in have:
                lp = m3.predict(P[F2])
                preds["Multiplicative"] = (np.exp(m3.predict(E[F2]))
                                           * np.exp(np.mean(np.log(P[TARGET]) - lp)))
            if (g, k, "Weighted retraining") not in have:
                tr = pd.concat([tw[trmask], P])
                w = np.r_[np.ones(trmask.sum()), np.full(len(P), W_RETRAIN)]
                m = lgb.LGBMRegressor(**LGB_TW, random_state=SEED)
                m.fit(tr[F0], tr[TARGET], sample_weight=w)
                preds["Weighted retraining"] = m.predict(E[F0])
                if k == 30:
                    wr_pred_store[g] = pd.Series(preds["Weighted retraining"], index=E.index)
            if run_gpboost and k == 30 and (g, k, "GPBoost") not in have:
                tr = pd.concat([tw[trmask], P])
                preds["GPBoost"] = gpboost_fit_predict(tr, None, E, g)
            for meth, p in preds.items():
                rows.append(dict(area=g, k=k, method=meth, MAPE=mape(yE, p),
                                 bias=np.mean((p - yE) / yE) * 100,
                                 B_k=B if meth == "EB shrinkage" else np.nan))
            pd.DataFrame(rows).to_pickle(cache_f)
            pd.to_pickle(wr_pred_store, CACHE / "tw_wr_k30_pred.pkl")
        print(f"  {g:<10} done")
    res = pd.DataFrame(rows)
    res.to_pickle(cache_f)
    build_outputs(res)


def build_outputs(res):
    t2 = pd.read_pickle(CACHE / "table2_raw.pkl")[["area", "Failure"]]
    t2["area"] = t2["area"].astype(str)
    fail = dict(zip(t2.area, t2.Failure))

    # ---------------- Table 3 (k = 30)
    k30 = res[(res.k == 30) | (res.method == "Uncalibrated")]
    wide = k30.pivot_table(index="area", columns="method", values="MAPE").reindex(AREA_ORDER)
    wide = wide[[m for m in METHODS if m in wide.columns]]
    out = wide.round(1).reset_index().rename(columns={"area": "Station area"})
    out.insert(1, "Failure (Table 2)", out["Station area"].map(fail).map({True: "Yes",
                                                                           False: "No"}))
    mean_row, ci_row = {"Station area": "Mean (17 areas)", "Failure (Table 2)": ""}, {
        "Station area": "95% CI (area bootstrap)", "Failure (Table 2)": ""}
    for mth in wide.columns:
        mean_row[mth] = round(wide[mth].mean(), 1)
        lo, hi = bootstrap_ci(wide[mth].values)
        ci_row[mth] = f"[{lo:.1f}, {hi:.1f}]"
    out = pd.concat([out, pd.DataFrame([mean_row, ci_row])], ignore_index=True)

    def paired(a, b):
        dlt = wide[a] - wide[b]
        lo, hi = bootstrap_ci(dlt.values)
        return f"{dlt.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]; better in {(dlt < 0).sum()}/17"

    comps = {"WR − Uncalibrated": paired("Weighted retraining", "Uncalibrated"),
             "WR − Level shift": paired("Weighted retraining", "Level shift"),
             "WR − EB shrinkage": paired("Weighted retraining", "EB shrinkage")}
    if "GPBoost" in wide:
        comps["WR − GPBoost"] = paired("Weighted retraining", "GPBoost")
    B = res[res.method == "EB shrinkage"].groupby("k")["B_k"].mean().round(3).to_dict()
    note = ("MAPE (%) on post-split transactions (from 2023-05-26) of each held-out station "
            "area; models trained on pre-split transactions of the other 16 areas (LightGBM "
            "F0, seed 0); probe/calibration sample = the 30 most recent pre-split transactions "
            "of the area. WR = weighted retraining (w = 10). GPBoost untuned (LightGBM "
            "hyper-parameters, standardized target, station-area random intercept). "
            "Multiplicative = F3 (log-target, object-level features) model × exp(mean log "
            "residual of the probe). Paired differences in percentage points with 95% area-"
            "bootstrap CIs (10,000 resamples): " + "; ".join(f"{k}: {v}" for k, v in comps.items())
            + f". Mean EB shrinkage factor B_k by k: {B}.")
    save_table(out, "Table3_few_shot_calibration", note)

    # ---------------- Figure 3 data
    summ = []
    for (k, mth), d in res[res.method != "Uncalibrated"].groupby(["k", "method"]):
        lo, hi = bootstrap_ci(d.MAPE.values)
        summ.append(dict(k=k, method=mth, mean_MAPE=d.MAPE.mean(), lo=lo, hi=hi,
                         mean_abs_bias=d.bias.abs().mean()))
    unc = res[res.method == "Uncalibrated"]
    lo, hi = bootstrap_ci(unc.MAPE.values)
    summ.append(dict(k=0, method="Uncalibrated", mean_MAPE=unc.MAPE.mean(), lo=lo, hi=hi,
                     mean_abs_bias=unc.bias.abs().mean()))
    summ = pd.DataFrame(summ)
    save_table(summ.round(2), "Figure3_data_mape_by_k")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    styles = {"Weighted retraining": (C_FAIL, "o", "-"), "Level shift": (C_OK, "s", "-"),
              "EB shrinkage": ("#5DA5DA", "^", "--"), "Multiplicative": (C_ACC, "D", "-"),
              "Local mean": (C_GREY, "v", ":"), "GPBoost": ("#7B3294", "P", "")}
    dodge = dict(zip(styles, [1.0, 0.96, 1.04, 0.92, 1.08, 1.0]))
    for mth, (c, mk, ls) in styles.items():
        s = summ[summ.method == mth].sort_values("k")
        if s.empty:
            continue
        ax.errorbar(s.k * dodge[mth], s.mean_MAPE, yerr=[s.mean_MAPE - s.lo, s.hi - s.mean_MAPE], c=c,
                    marker=mk, ls=ls if len(s) > 1 else "none", ms=5, lw=1.3, capsize=2.5,
                    label=mth + (" (k = 30)" if len(s) == 1 else ""))
    u = summ[summ.method == "Uncalibrated"].iloc[0]
    ax.axhline(u.mean_MAPE, c="k", lw=1, ls="--")
    ax.text(9.2, u.mean_MAPE + .5, f"uncalibrated (k = 0): {u.mean_MAPE:.1f}% "
            f"[{u.lo:.1f}, {u.hi:.1f}]", ha="left", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set(xlabel="Local labels in the probe, k (log scale)",
           ylabel="Mean MAPE across 17 areas (%)",
           title="(a) Calibration error by number of local labels")
    ax.set_xlim(8.5, 360)
    ax.set_ylim(15, 43)
    ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1, .77), ncol=2)

    ax = axes[1]
    w = res[(res.method.isin(["Uncalibrated", "Weighted retraining", "Level shift"]))
            & ((res.k == 30) | (res.k == 0))].pivot_table(index="area", columns="method",
                                                            values="MAPE")
    w = w.sort_values("Uncalibrated")
    yy = np.arange(len(w))
    for i, (a, r) in enumerate(w.iterrows()):
        col = C_FAIL if fail.get(a) else C_OK
        ax.plot([r["Weighted retraining"], r["Uncalibrated"]], [i, i], c=col, lw=1.3, alpha=.6)
    ax.scatter(w["Uncalibrated"], yy, c="white", edgecolor="k", s=26, zorder=3,
               label="Uncalibrated")
    ax.scatter(w["Level shift"], yy, marker="|", c=C_OK, s=60, zorder=3,
               label="Level shift (k = 30)")
    ax.scatter(w["Weighted retraining"], yy, c=[C_FAIL if fail.get(a) else C_OK
                                                for a in w.index], s=30, zorder=4,
               label="Weighted retraining (k = 30)")
    ax.set_yticks(yy, [f"{a}{' (F)' if fail.get(a) else ''}" for a in w.index], fontsize=7.5)
    ax.axvline(20, c=C_GREY, lw=.6, ls=":")
    ax.set(xlabel="MAPE on post-split transactions (%)",
           title="(b) Per-area MAPE before and after calibration (k = 30)")
    ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Figure 3. Few-shot calibration with local labels (LOSAO + future, Taiwan)",
                 fontsize=11, y=1.01)
    fig.tight_layout()
    save_fig(fig, "Figure3_few_shot_calibration")


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        setup_mpl()
        build_outputs(pd.read_pickle(CACHE / "tw_calibration_results.pkl"))
    else:
        main(run_gpboost="--no-gpboost" not in sys.argv)
