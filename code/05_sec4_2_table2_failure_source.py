"""Section 4.2  Source of Failure: Anchoring to the Price Level  ->  Table 2

Per held-out station area (LightGBM F0; full-period LOSAO; mean of seeds 0 and 1):
  R², MAPE, overall-mean benchmark MAPE⁰, level bias b_g, share of unit prices above the
  99th percentile of training prices, MAE reduction after a post-hoc level correction,
  within-area Spearman ρ, AOA share (object-level features F2; Meyer & Pebesma 2021),
  adversarial-validation AUC (F2), probe bias (30 most recent pre-split transactions,
  LOSAO + future model) and post-split bias, failure status and gate flag (|probe| > τ).
Also caches per-area probe statistics (σ_w, ρ̄, k_eff, beyond-range share) used by
Sections 4.4 and 5.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import (A_MIN, AREA_ORDER, AREAS, CACHE, F2, HUBS, K_MIN, N_JOBS, R_MAX, TARGET,
                    TAU, bootstrap_ci, is_fail, keff, load_taiwan, probe_rho, save_table,
                    unit_diag)
from logo_runs import tw_logo

RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ AOA
def aoa_share(df, g, n_train=20_000):
    tr_all = df[df["area"] != g]
    tr = tr_all.sample(min(n_train, len(tr_all)), random_state=0)
    te = df[df["area"] == g]
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.1, num_leaves=31,
                          importance_type="gain", verbose=-1, n_jobs=N_JOBS, random_state=0)
    m.fit(tr_all[F2], tr_all[TARGET])
    w = m.feature_importances_ / m.feature_importances_.sum()
    mu, sd = tr[F2].mean(), tr[F2].std().replace(0, 1)
    Xtr = ((tr[F2] - mu) / sd).values * w
    Xte = ((te[F2] - mu) / sd).values * w
    # mean pairwise distance in the (weighted) training space
    i, j = RNG.integers(0, len(Xtr), 200_000), RNG.integers(0, len(Xtr), 200_000)
    dbar = np.linalg.norm(Xtr[i] - Xtr[j], axis=1).mean()
    # training DI with folds grouped by station area
    di_tr = np.empty(len(Xtr))
    folds = tr["area"].values
    for f in np.unique(folds):
        inn = folds == f
        di_tr[inn] = cKDTree(Xtr[~inn]).query(Xtr[inn], k=1)[0] / dbar
    q1, q3 = np.percentile(di_tr, [25, 75])
    thr = di_tr[di_tr <= q3 + 1.5 * (q3 - q1)].max()
    di_te = cKDTree(Xtr).query(Xte, k=1)[0] / dbar
    return float((di_te <= thr).mean() * 100), di_te / thr


# ------------------------------------------------------------------ adversarial validation
def adversarial_auc(df, g):
    te = df[df["area"] == g]
    pool = df[df["area"] != g]
    tr = pool.sample(min(max(5 * len(te), 5000), len(pool)), random_state=0)
    X = pd.concat([te[F2], tr[F2]])
    yb = np.r_[np.ones(len(te)), np.zeros(len(tr))]
    pred = np.zeros(len(yb))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, yb):
        c = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31,
                               verbose=-1, n_jobs=N_JOBS, random_state=0)
        c.fit(X.iloc[a], yb[a])
        pred[b] = c.predict_proba(X.iloc[b])[:, 1]
    return roc_auc_score(yb, pred)


def auroc(score, label):
    return roc_auc_score(label, score) if 0 < sum(label) < len(label) else np.nan


def main():
    tw = load_taiwan()
    split = tw.attrs["split_date"]
    y = tw[TARGET]

    full = pd.concat([tw_logo(s) for s in (0, 1)])
    full = full.groupby(["idx", "group"], as_index=False)[["pred", "ytr_mean", "ytr_q99"]].mean()
    fut = pd.concat([tw_logo(s, future=True) for s in (0, 1)])
    fut = fut.groupby(["idx", "group"], as_index=False)[["pred", "ytr_mean", "ytr_q99"]].mean()

    rows, probe_rows, di_store = [], [], {}
    for g in AREAS:
        d = full[full.group == g]
        yy = y.loc[d["idx"]].values
        u = unit_diag(yy, d["pred"].values, d["ytr_mean"].iloc[0])
        beyond = (yy > d["ytr_q99"].iloc[0]).mean() * 100
        aoa, di = aoa_share(tw, g)
        di_store[g] = di
        adv = adversarial_auc(tw, g)

        f = fut[fut.group == g].copy()
        f["date"] = tw.loc[f["idx"], "date"].values
        f["y"] = y.loc[f["idx"]].values
        f["loc_id"] = tw.loc[f["idx"], "loc_id"].values
        f = f.sort_values(["date", "idx"])
        pre, post = f[f["date"] < split], f[f["date"] >= split]
        pr = pre.tail(K_MIN)
        e_pr = (pr["pred"] - pr["y"]) / pr["y"]
        rho_bar = probe_rho(e_pr.values, pr["loc_id"].values)
        probe_bias = e_pr.mean() * 100
        post_bias = ((post["pred"] - post["y"]) / post["y"]).mean() * 100
        probe_beyond = (pr["y"] > f["ytr_q99"].iloc[0]).mean() * 100
        rows.append(dict(area=g, n=len(d), **u, beyond99=beyond, AOA=aoa, adv_AUC=adv,
                         probe_bias=probe_bias, post_bias=post_bias))
        probe_rows.append(dict(area=g, k=len(pr), probe_bias=probe_bias, post_bias=post_bias,
                               sigma_w=e_pr.std(ddof=1), rho_bar=rho_bar,
                               k_eff=keff(len(pr), rho_bar),
                               se=e_pr.std(ddof=1) / np.sqrt(keff(len(pr), rho_bar)),
                               probe_beyond=probe_beyond, AOA=aoa,
                               n_pre=len(pre), n_post=len(post)))
        print(f"  {g:<10} R2={u['R2']:.2f} bias={u['bias']:+.1f} AOA={aoa:.1f} "
              f"adv={adv:.3f} probe={probe_bias:+.1f} post={post_bias:+.1f}")

    t = pd.DataFrame(rows)
    t["Failure"] = [is_fail(a, b, c) for a, b, c in zip(t.R2, t.MAPE, t.MAPE_bench)]
    t["Gate flag (|probe| > τ)"] = t["probe_bias"].abs() > TAU * 100
    t = HUBS[["area", "hub_type"]].merge(t, on="area")
    t["area"] = pd.Categorical(t["area"], AREA_ORDER, ordered=True)
    t = t.sort_values("area")
    pd.DataFrame(probe_rows).to_pickle(CACHE / "tw_probe_stats.pkl")
    pd.to_pickle(di_store, CACHE / "tw_aoa_di.pkl")
    t.to_pickle(CACHE / "table2_raw.pkl")

    # ---- summary statistics reported in Section 4.2 / 4.3
    fail = t["Failure"].values.astype(int)
    lp = np.log(t["n"] * 0 + tw.groupby("area")[TARGET].mean().reindex(t["area"]).values)
    stats = {
        "mean R2": t.R2.mean(), "median R2": t.R2.median(), "mean MAPE": t.MAPE.mean(),
        "failing": fail.sum(), "mean MAE": t.MAE.mean(), "mean MAE cal": t.MAE_cal.mean(),
        "pooled MAE reduction %": (1 - t.MAE_cal.mean() / t.MAE.mean()) * 100,
        "mean per-area MAE reduction %": t.MAE_red.mean(), "mean rho": t.rho.mean(),
        "r(probe, post)": pearsonr(t.probe_bias, t.post_bias)[0],
        "AUROC |probe|": auroc(t.probe_bias.abs(), fail),
        "AUROC 100-AOA": auroc(100 - t.AOA, fail), "AUROC adv AUC": auroc(t.adv_AUC, fail),
        "mean drift (post - probe), pp": (t.post_bias - t.probe_bias).mean(),
        "Pearson r(bias, log mean price)": pearsonr(t.bias, lp)[0],
        "Spearman rho(bias, log mean price)": spearmanr(t.bias, lp)[0],
    }
    lo, hi = bootstrap_ci(t.MAE_red)
    stats["MAE reduction 95% CI"] = f"[{lo:.1f}, {hi:.1f}]"
    for k, v in stats.items():
        print(f"  {k:<36} {v if isinstance(v, str) else round(float(v), 3)}")
    pd.Series({k: (v if isinstance(v, str) else round(float(v), 3)) for k, v in stats.items()}
              ).rename("value").reset_index().rename(columns={"index": "statistic"}).to_csv(
        "../output/tables/Table2_summary_statistics.csv", index=False, encoding="utf-8-sig")

    mean_row = t.drop(columns=["area", "hub_type", "Failure", "Gate flag (|probe| > τ)"]).mean()
    out = pd.DataFrame({
        "Station area": t["area"].astype(str), "Hub type": t["hub_type"], "n": t["n"],
        "LOSAO R2": t.R2.round(2), "MAPE (%)": t.MAPE.round(1),
        "Benchmark MAPE0 (%)": t.MAPE_bench.round(1), "Bias b_g (%)": t.bias.round(1),
        "> train P99 (%)": t.beyond99.round(1), "MAE reduction (%)": t.MAE_red.round(1),
        "Spearman rho": t.rho.round(2), "AOA (%)": t.AOA.round(1),
        "Adv. AUC": t.adv_AUC.round(3), "Probe bias k=30 (%)": t.probe_bias.round(1),
        "Post-split bias (%)": t.post_bias.round(1),
        "Failure": t["Failure"].map({True: "Yes", False: "No"}),
        "Gate flag": t["Gate flag (|probe| > τ)"].map({True: "Calibrate", False: "—"}),
    })
    mr = {"Station area": "Mean (17 areas)", "Hub type": "", "n": int(t.n.sum()),
          "LOSAO R2": round(mean_row.R2, 2), "MAPE (%)": round(mean_row.MAPE, 1),
          "Benchmark MAPE0 (%)": round(mean_row.MAPE_bench, 1),
          "Bias b_g (%)": round(mean_row.bias, 1), "> train P99 (%)": round(mean_row.beyond99, 1),
          "MAE reduction (%)": round(mean_row.MAE_red, 1), "Spearman rho": round(mean_row.rho, 2),
          "AOA (%)": round(mean_row.AOA, 1), "Adv. AUC": round(mean_row.adv_AUC, 3),
          "Probe bias k=30 (%)": round(mean_row.probe_bias, 1),
          "Post-split bias (%)": round(mean_row.post_bias, 1),
          "Failure": f"{fail.sum()}/17", "Gate flag": f"{int(t['Gate flag (|probe| > τ)'].sum())}/17"}
    out = pd.concat([out, pd.DataFrame([mr])], ignore_index=True)
    note = ("Leave-one-station-area-out (LOSAO), LightGBM F0, each area predicted by a model "
            "trained on the other 16 areas (full period; mean of seeds 0 and 1). Failure: "
            "R2 <= 0 or MAPE >= MAPE0 (overall training-mean benchmark). Bias b_g = mean of "
            "(ŷ − y)/y. > train P99 = share of unit prices above the 99th percentile of "
            "training unit prices. MAE reduction = MAE reduction after subtracting the area's "
            "mean residual (post-hoc level correction). AOA = share of transactions inside "
            "the area of applicability (F2 features, gain-importance weights, 20,000 training "
            "draws, threshold from station-area-grouped CV). Adv. AUC = five-fold AUC of a "
            "LightGBM classifier separating the area from max(5n, 5,000) training draws (F2). "
            "Probe bias = mean relative error of the 30 most recent pre-split transactions; "
            "post-split bias = all transactions from 2023-05-26 (LOSAO + future model trained "
            "on pre-split data of the other areas). Gate flag: |probe bias| > τ = 20%. "
            f"Summary: r(probe, post-split) = {stats['r(probe, post)']:.2f}; AUROC for failure "
            f"|probe| {stats['AUROC |probe|']:.2f}, low AOA {stats['AUROC 100-AOA']:.2f}, "
            f"adversarial AUC {stats['AUROC adv AUC']:.2f}; Spearman(bias, log mean price) = "
            f"{stats['Spearman rho(bias, log mean price)']:.2f}.")
    save_table(out, "Table2_failure_source_by_station_area", note)


if __name__ == "__main__":
    main()
