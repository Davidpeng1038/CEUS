"""Leave-one-group-out runs shared by Sections 3.3, 4.2, 4.4, 4.6 and 5.

Cached outputs (output/cache):
  tw_logo_full_s{seed}.pkl    full-period LOSAO: held-out predictions for every row
  tw_logo_future_s{seed}.pkl  LOSAO + future: trained on the other 16 areas *before* the
                              split date; predictions for every row of the held-out area
                              (pre-split rows -> probe, post-split rows -> evaluation)
  ca_loco.pkl                 leave-one-county-out (29 held-out counties)
Each cache is a DataFrame with columns: idx (row index), group, pred, seed, plus the
training-set mean and 99th percentile of the target for that fold.
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import (AREAS, CA_FEATS, CA_TARGET, CACHE, F0, LGB_CA, LGB_TW, TARGET,
                    load_california, load_taiwan)


def _fit_predict(Xtr, ytr, Xte, params, seed, w=None):
    m = lgb.LGBMRegressor(**params, random_state=seed)
    m.fit(Xtr, ytr, sample_weight=w)
    return m.predict(Xte), m


def tw_logo(seed=0, future=False, force=False):
    tag = "future" if future else "full"
    f = CACHE / f"tw_logo_{tag}_s{seed}.pkl"
    if f.exists() and not force:
        return pd.read_pickle(f)
    df = load_taiwan()
    split = df.attrs.get("split_date", df.loc[df["test80"], "date"].min())
    pre = df["date"] < split
    out = []
    for g in AREAS:
        t0 = time.time()
        tr = (df["area"] != g) & (pre if future else True)
        te = df["area"] == g
        p, _ = _fit_predict(df.loc[tr, F0], df.loc[tr, TARGET], df.loc[te, F0], LGB_TW, seed)
        ytr = df.loc[tr, TARGET]
        out.append(pd.DataFrame({"idx": df.index[te], "group": g, "pred": p, "seed": seed,
                                 "ytr_mean": ytr.mean(), "ytr_q99": ytr.quantile(0.99)}))
        print(f"  TW LOSAO-{tag} s{seed} {g:<10} {time.time()-t0:5.1f}s")
    res = pd.concat(out, ignore_index=True)
    res.to_pickle(f)
    return res


def ca_loco(force=False, seed=0):
    f = CACHE / "ca_loco.pkl"
    if f.exists() and not force:
        return pd.read_pickle(f)
    df = load_california()
    out = []
    for g in sorted(df.loc[df["heldout"], "county"].unique()):
        tr, te = df["county"] != g, df["county"] == g
        p, _ = _fit_predict(df.loc[tr, CA_FEATS], df.loc[tr, CA_TARGET],
                            df.loc[te, CA_FEATS], LGB_CA, seed)
        ytr = df.loc[tr, CA_TARGET]
        out.append(pd.DataFrame({"idx": df.index[te], "group": g, "pred": p, "seed": seed,
                                 "ytr_mean": ytr.mean(), "ytr_q99": ytr.quantile(0.99)}))
    res = pd.concat(out, ignore_index=True)
    res.to_pickle(f)
    print(f"  CA LOCO done ({res['group'].nunique()} counties)")
    return res


def run_all():
    for s in (0, 1):
        tw_logo(s, future=False)
        tw_logo(s, future=True)
    ca_loco()


if __name__ == "__main__":
    run_all()
