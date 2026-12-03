"""Section 4.1  Validation Design: The Held-Out Unit Determined the Performance Estimate
->  Table 1

LightGBM F0 (Taiwan) under nine validation designs (Table S1a) and LightGBM (California)
under random, spatial-block (0.1°) and leave-one-county-out designs.
Taiwan metrics are pooled over the final-20% test transactions (n = 44,344; from
2023-05-26); exceptions: the May-2024 holdout (n = 22,616) and LOSAO + future (all
post-split transactions, n = 44,349).  Cross-validated designs produce out-of-fold
predictions for every transaction, which are then scored on the same test rows.
For the group designs the unit-level mean R² and the number of failing units are added.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from common import (AREAS, CA_FEATS, CA_TARGET, F0, LGB_CA, LGB_TW, TARGET, is_fail,
                    load_california, load_taiwan, mape, r2, save_table, unit_diag)
from logo_runs import ca_loco, tw_logo

SEED = 0


def fit_pred(df, tr, te, feats, target, params):
    m = lgb.LGBMRegressor(**params, random_state=SEED)
    m.fit(df.loc[tr, feats], df.loc[tr, target])
    return m.predict(df.loc[te, feats])


def oof(df, splitter, groups, feats, target, params):
    pred = np.full(len(df), np.nan)
    for tr, te in splitter.split(df, groups=groups):
        m = lgb.LGBMRegressor(**params, random_state=SEED)
        m.fit(df.iloc[tr][feats], df.iloc[tr][target])
        pred[te] = m.predict(df.iloc[te][feats])
    return pred


def unit_summary(df, pred, unit_col, mask, train_mean_by_unit):
    rows = []
    for g, d in df[mask].groupby(unit_col, observed=True):
        u = unit_diag(d[TARGET if TARGET in d else CA_TARGET], pred[d.index],
                      train_mean_by_unit[g])
        rows.append(u)
    t = pd.DataFrame(rows)
    return t["R2"].mean(), sum(is_fail(a, b, c) for a, b, c in zip(t.R2, t.MAPE,
                                                                   t.MAPE_bench))


def main():
    tw = load_taiwan()
    split = tw.attrs["split_date"]
    test = tw["test80"].values
    y = tw[TARGET].values
    rows = []

    def add(design, unit, scale, pred, mask, extra=None):
        r = dict(Design=design, **{"Held-out unit": unit, "Validation scale vs deployment":
                                   scale}, n=int(mask.sum()), R2=r2(y[mask], pred[mask]),
                 MAPE=mape(y[mask], pred[mask]))
        r.update(extra or {})
        rows.append(r)
        print(f"  {design:<38} R2={r['R2']:.3f} MAPE={r['MAPE']:.1f}")

    # 1-3: k-fold designs
    p = oof(tw, KFold(5, shuffle=True, random_state=SEED), None, F0, TARGET, LGB_TW)
    add("Random five-fold", "transaction", "finer", p, test)
    p = oof(tw, GroupKFold(5, shuffle=True, random_state=SEED), tw["loc_id"], F0, TARGET,
            LGB_TW)
    add("Location-grouped five-fold", "location (building/address)", "finer", p, test)
    cell = (np.floor(tw["lat_obj"] / 0.01).astype(int).astype(str) + "_"
            + np.floor(tw["lon_obj"] / 0.01).astype(int).astype(str))
    p = oof(tw, GroupKFold(5, shuffle=True, random_state=SEED), cell, F0, TARGET, LGB_TW)
    add("Spatial-block five-fold (0.01° ≈ 1 km)", "≈1-km block", "finer", p, test)

    # 4-6: temporal
    p = np.full(len(tw), np.nan)
    p[test] = fit_pred(tw, ~test, test, F0, TARGET, LGB_TW)
    add("Temporal holdout (final 20%)", "future period", "finer (space)", p, test)
    m24 = (tw["date"] >= "2024-05-01").values
    p = np.full(len(tw), np.nan)
    p[m24] = fit_pred(tw, ~m24, m24, F0, TARGET, LGB_TW)
    add("Temporal holdout (from May 2024)", "future period", "finer (space)", p, m24)
    p = np.full(len(tw), np.nan)
    yr = tw["date"].dt.year.values
    for Y in range(2018, 2027):
        te = yr == Y
        p[te] = fit_pred(tw, yr < Y, te, F0, TARGET, LGB_TW)
    add("Rolling origin (yearly 2018–2026)", "future year", "finer (space)", p, test)

    # 7: leave-one-city-out
    p = oof(tw, GroupKFold(tw["City"].nunique()), tw["City"].astype(str), F0, TARGET,
            LGB_TW)
    add("Leave-one-city-out (11 folds)", "city / county", "coarser", p, test)

    # 8-9: LOSAO (cached, mean of seeds 0 and 1)
    for future, name in [(False, "Leave-one-station-area-out (LOSAO)"),
                         (True, "LOSAO + future period")]:
        r = pd.concat([tw_logo(s, future=future) for s in (0, 1)])
        r = r.groupby(["idx", "group"], as_index=False)[["pred", "ytr_mean"]].mean()
        p = np.full(len(tw), np.nan)
        p[r["idx"].values] = r["pred"].values
        mask = test if not future else (tw["date"] >= split).values
        um = []
        for g, d in r.groupby("group"):
            dd = d[mask[d["idx"].values]] if future else d
            yy = y[dd["idx"].values]
            um.append(unit_diag(yy, dd["pred"].values, d["ytr_mean"].iloc[0]))
        um = pd.DataFrame(um)
        add(name, "station area", "matched", p, mask,
            {"Unit-mean R2": um["R2"].mean(),
             "Failing units": f"{sum(is_fail(a, b, c) for a, b, c in zip(um.R2, um.MAPE, um.MAPE_bench))}/17"})

    t = pd.DataFrame(rows)

    # ---------------- California
    ca = load_california()
    yc = ca[CA_TARGET].values
    allm = np.ones(len(ca), bool)
    cres = {}
    p = oof(ca, KFold(5, shuffle=True, random_state=SEED), None, CA_FEATS, CA_TARGET, LGB_CA)
    cres["Random five-fold"] = (r2(yc, p), mape(yc, p))
    cell = (np.floor(ca["latitude"] / 0.1).astype(int).astype(str) + "_"
            + np.floor(ca["longitude"] / 0.1).astype(int).astype(str))
    p = oof(ca, GroupKFold(5, shuffle=True, random_state=SEED), cell, CA_FEATS, CA_TARGET,
            LGB_CA)
    cres["Spatial-block five-fold (0.01° ≈ 1 km)"] = (r2(yc, p), mape(yc, p))
    lo = ca_loco()
    yl = yc[lo["idx"].values]
    cres["Leave-one-station-area-out (LOSAO)"] = (r2(yl, lo["pred"]), mape(yl, lo["pred"]))
    um = pd.DataFrame([unit_diag(yc[d["idx"].values], d["pred"].values, d["ytr_mean"].iloc[0])
                       for _, d in lo.groupby("group")])
    t["California R2"] = t["Design"].map(lambda d: cres.get(d, (np.nan,))[0])
    t["California MAPE"] = t["Design"].map(lambda d: cres.get(d, (np.nan, np.nan))[1])
    i = t.index[t["Design"].str.startswith("Leave-one-station")][0]
    t.loc[i, "California unit-mean R2"] = um["R2"].mean()
    t.loc[i, "California failing"] = (
        f"{sum(is_fail(a, b, c) for a, b, c in zip(um.R2, um.MAPE, um.MAPE_bench))}/29")
    t = t.rename(columns={"R2": "Taiwan R2", "MAPE": "Taiwan MAPE (%)", "n": "Taiwan test n",
                          "California MAPE": "California MAPE (%)"})
    for c in t.columns:
        if t[c].dtype.kind == "f":
            t[c] = t[c].round(3 if "R2" in c else 1)
    note = ("LightGBM; Taiwan F0 features (300 trees, lr 0.1, 31 leaves), California default "
            "hyper-parameters with county identifier and ocean proximity as categoricals. "
            "Taiwan R2/MAPE pooled over the final-20% test transactions (n = 44,344, from "
            "2023-05-26) except the May-2024 holdout (n = 22,616) and LOSAO + future (post-"
            "split transactions of each held-out area, n = 44,349). California: random and "
            "0.1° (≈10 km) spatial-block five-fold over 19,448 block groups; the LOSAO row "
            "holds California's leave-one-county-out (29 counties). Unit-mean R2 and failing "
            "units: per held-out unit, failure = R2 <= 0 or MAPE >= overall-mean benchmark. "
            "LOSAO rows average seeds 0 and 1; other rows seed 0. 'Validation scale vs "
            "deployment' compares the held-out unit with the deployment unit (an unseen "
            "station area).")
    save_table(t, "Table1_validation_designs", note)


if __name__ == "__main__":
    main()
