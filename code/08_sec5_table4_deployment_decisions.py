"""Section 5  Discussion  ->  Table 4

Why the failing Taiwanese station areas failed and whether they can be deployed
safely, using the evidence of Table 2, Section 3.3 (Eq. 1) and Appendix C (Eqs. 4-5).

Causes of failure (Section 5):
  (i)   anchoring to the price baseline     |b_g| >= tau (20%) - level shift
  (ii)  targets beyond the training range   share of unit prices > training P99 > r_max (20%)
  (iii) within-group structural shift       within-area Spearman rho < 0.55
  (iv)  sparse local data / unstable probe  pre-split n < 1,000 and |post - probe| > 10 pp,
                                            or probe sigma_w >= 0.5, or 1/rho_bar < required k_eff
Phase B is replayed for every area (B2-B6): probe = 30 most recent pre-split sales,
calibration = weighted retraining (w = 10) with C = P, validation V = the first m = 10
post-split sales (disjoint from P); a second round recalibrates with P ∪ V and validates
on the next 10.  Evaluation E = remaining post-split sales.
Deployment class (failing areas):
  A release after calibration  - B6 passed, no (ii)/(iii), calibrated MAPE <= 25%
  B conditional deployment     - B6 passed but (ii) or (iii) or calibrated MAPE > 25%
                                 (only for uses tolerating that error; watch; R3 applies
                                 if the use needs the out-of-range segment)
  C defer                      - cause (iv) on a sparse unit: spread / extend the probe first
  Reject                       - B6 failed in two rounds (R1) or R2 holds after spreading
Outputs: Table4_failing_area_deployment_decisions (+ Table4b_gate_replay_all_areas).
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

from common import (A_MIN, AREA_ORDER, AREAS, C_WATCH, CACHE, F0, HUBS, K_MIN, LGB_TW, M_VAL,
                    R_MAX, TARGET, TAU, W_RETRAIN, load_taiwan, mape, save_table)
from logo_runs import tw_logo

DELTA, BETA = 0.10, 0.05
RHO_STRUCT, MAPE_TOL = 0.55, 25.0


def wr_predict(tw, trmask, cal, te):
    tr = pd.concat([tw[trmask], cal])
    w = np.r_[np.ones(trmask.sum()), np.full(len(cal), W_RETRAIN)]
    m = lgb.LGBMRegressor(**LGB_TW, random_state=0)
    m.fit(tr[F0], tr[TARGET], sample_weight=w)
    return m.predict(te[F0])


def main():
    tw = load_taiwan()
    split = tw.attrs["split_date"]
    pre = (tw["date"] < split).values
    t2 = pd.read_pickle(CACHE / "table2_raw.pkl")
    t2["area"] = t2["area"].astype(str)
    ps = pd.read_pickle(CACHE / "tw_probe_stats.pkl").set_index("area")
    cal = pd.read_pickle(CACHE / "tw_calibration_results.pkl")
    base = tw_logo(0, future=True).set_index("idx")["pred"]
    z = norm.ppf(1 - BETA)

    rows = []
    for g in AREAS:
        r2 = t2.set_index("area").loc[g]
        p = ps.loc[g]
        d = tw[tw["area"] == g].sort_values("date", kind="mergesort")
        dpre, post = d[d["date"] < split], d[d["date"] >= split]
        P = dpre.tail(K_MIN)
        V1, V2, E = post.iloc[:M_VAL], post.iloc[M_VAL:2 * M_VAL], post.iloc[M_VAL:]
        trmask = (tw["area"] != g).values & pre
        # ---- B2 flags / B4 decision
        flag_aoa = r2["AOA"] < A_MIN * 100
        flag_rng = p["probe_beyond"] > R_MAX * 100
        b = p["probe_bias"]
        if abs(b) > TAU * 100 or flag_aoa or flag_rng:
            b4 = "Calibrate"
        elif abs(b) > C_WATCH * TAU * 100:
            b4 = "Release + watch"
        else:
            b4 = "Release"
        # ---- B5-B6 (computed for every area so that false alarms can be inspected)
        pv = wr_predict(tw, trmask, P, pd.concat([V1, E]))
        bV1 = np.mean((pv[:M_VAL] - V1[TARGET].values) / V1[TARGET].values) * 100
        mE_cal = mape(E[TARGET], pv[M_VAL:])
        bE_cal = np.mean((pv[M_VAL:] - E[TARGET].values) / E[TARGET].values) * 100
        rounds, bV2 = 1, np.nan
        if abs(bV1) > TAU * 100:
            pv2 = wr_predict(tw, trmask, pd.concat([P, V1]), V2)
            bV2 = np.mean((pv2 - V2[TARGET].values) / V2[TARGET].values) * 100
            rounds = 2
        b6_pass = abs(bV1) <= TAU * 100 or (rounds == 2 and abs(bV2) <= TAU * 100)
        mE_unc = mape(E[TARGET], base.reindex(E.index))
        # ---- Appendix C: required k_eff and its ceiling
        req_keff = (z * p["sigma_w"] / DELTA) ** 2
        ceiling = np.inf if p["rho_bar"] <= 0 else 1 / p["rho_bar"]
        # ---- causes
        causes = []
        if abs(r2["bias"]) >= TAU * 100:
            causes.append("(i) anchoring to price level")
        if r2["beyond99"] > R_MAX * 100:
            causes.append("(ii) targets beyond training range")
        if r2["rho"] < RHO_STRUCT:
            causes.append("(iii) within-area structural shift")
        unstable = ((p["n_pre"] < 1000 and abs(p["post_bias"] - p["probe_bias"]) > 10)
                    or p["sigma_w"] >= 0.5 or ceiling < req_keff)
        if unstable:
            causes.append("(iv) sparse data / unstable probe")
        r_conds = []
        if not b6_pass:
            r_conds.append("R1")
        if ceiling < req_keff:
            r_conds.append("R2 (spread probe first)")
        if r2["beyond99"] > R_MAX * 100:
            r_conds.append("R3 if use needs high-price segment")
        # ---- class
        sparse_unstable = p["n_pre"] < 1000 and abs(p["post_bias"] - p["probe_bias"]) > 10
        if not b6_pass:
            cls = "Reject (R1)"
        elif sparse_unstable or ceiling < req_keff:
            cls = "C  Defer: spread/extend probe"
        elif (r2["beyond99"] > R_MAX * 100 or r2["rho"] < RHO_STRUCT or mE_cal > MAPE_TOL):
            cls = "B  Conditional deployment + watch"
        else:
            cls = "A  Release after calibration"
        rows.append(dict(
            area=g, hub_type=HUBS.set_index("area").loc[g, "hub_type"], fail=r2["Failure"],
            n=int(r2["n"]), n_pre=int(p["n_pre"]), bias=r2["bias"], beyond99=r2["beyond99"],
            rho=r2["rho"], AOA=r2["AOA"], probe_bias=b, post_bias=p["post_bias"],
            sigma_w=p["sigma_w"], rho_bar=p["rho_bar"], k_eff=p["k_eff"],
            req_keff=req_keff, ceiling=ceiling, flags=", ".join(
                [f for f, on in [("AOA<90%", flag_aoa), ("probe>P99 >20%", flag_rng)] if on])
            or "—", B4=b4, bV1=bV1, bV2=bV2, rounds=rounds, b6_pass=b6_pass,
            MAPE_unc=mE_unc, MAPE_cal=mE_cal, bias_cal=bE_cal, causes="; ".join(causes) or "—",
            rejection=", ".join(r_conds) or "—", cls=cls))
        print(f"  {g:<10} B4={b4:<16} bV={bV1:+6.1f} MAPE {mE_unc:5.1f}->{mE_cal:5.1f}  {cls}")
    res = pd.DataFrame(rows)
    res["area"] = pd.Categorical(res["area"], AREA_ORDER, ordered=True)
    res = res.sort_values("area")
    res.to_pickle(CACHE / "table4_raw.pkl")

    def fmt(x, nd=1, sign=False):
        if pd.isna(x) or np.isinf(x):
            return "—" if pd.isna(x) else "∞"
        return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"

    f = res[res.fail].copy()
    t4 = pd.DataFrame({
        "Station area": f["area"].astype(str), "Hub type": f["hub_type"],
        "LOSAO bias b_g (%)": f["bias"].map(lambda v: fmt(v, 1, True)),
        "> train P99 (%)": f["beyond99"].map(fmt), "Within-area ρ": f["rho"].map(
            lambda v: fmt(v, 2)),
        "Probe / post-split bias (%)": [f"{fmt(a, 1, True)} / {fmt(b, 1, True)}"
                                        for a, b in zip(f.probe_bias, f.post_bias)],
        "Probe σ_w": f["sigma_w"].map(lambda v: fmt(v, 2)),
        "Probe ρ̄": f["rho_bar"].map(lambda v: fmt(v, 3)),
        "k_eff (k=30) / required / 1/ρ̄": [f"{fmt(a)} / {fmt(b)} / {fmt(c)}" for a, b, c in
                                           zip(f.k_eff, f.req_keff, f.ceiling)],
        "Cause(s) of failure": f["causes"],
        "MAPE uncal. → WR k=30 (%)": [f"{a:.1f} → {b:.1f}" for a, b in
                                      zip(f.MAPE_unc, f.MAPE_cal)],
        "B6 |b_V| (m=10, %)": [fmt(a, 1, True) + (f"; round 2 {fmt(b, 1, True)}"
                                                  if r == 2 else "")
                               for a, b, r in zip(f.bV1, f.bV2, f.rounds)],
        "Rejection conditions": f["rejection"], "Deployment decision": f["cls"],
    })
    note = ("Failing areas from Table 2 (LOSAO R2 <= 0 or MAPE >= benchmark). Probe = 30 most "
            "recent pre-split transactions; σ_w = SD of probe relative errors; ρ̄ = mean "
            "intra-cluster correlation from a cluster-robust variance with identical "
            "coordinates as clusters; k_eff = k/[1+(k−1)ρ̄]; required k_eff = [z_0.95 σ_w/δ]² "
            "with δ = 0.10 (Appendix C, no drift); 1/ρ̄ = ceiling of k_eff. MAPE on post-split "
            "transactions excluding the 10 validation sales; WR = weighted retraining (w = 10) "
            "with the probe as calibration sample. B6: relative bias on the first m = 10 "
            "post-split sales after calibration (pass if |b_V| <= τ = 20%); round 2 "
            "recalibrates with P ∪ V and validates on the next 10. Causes: (i) |b_g| >= 20%; "
            "(ii) > 20% of unit prices above the training P99 (r_max); (iii) within-area "
            "Spearman ρ < 0.55; (iv) pre-split n < 1,000 with |post − probe| > 10 pp, σ_w >= "
            "0.5, or 1/ρ̄ below the required k_eff. Classes: A = release after calibration "
            "(calibrated MAPE <= 25%, no (ii)/(iii)); B = conditional deployment under watch "
            "(only for uses tolerating the error; R3 if the use needs the out-of-range "
            "segment); C = defer until the probe is spread or extended (sparse unit with "
            "unstable probe); Reject = R1 (two failed rounds) or R2. Rules and cut-offs are "
            "explicit so every decision can be recomputed from the cached evidence.")
    save_table(t4, "Table4_failing_area_deployment_decisions", note)

    # ---- gate replay for all 17 areas (Section 4.5 / S8.6 demonstration)
    allr = pd.DataFrame({
        "Station area": res["area"].astype(str), "Failure (Table 2)": res["fail"].map(
            {True: "Yes", False: "No"}),
        "Probe bias (%)": res["probe_bias"].round(1), "Post-split bias (%)": res[
            "post_bias"].round(1), "AOA (%)": res["AOA"].round(1), "B2 flags": res["flags"],
        "B4 decision": res["B4"], "B6 |b_V| (%)": res["bV1"].round(1),
        "MAPE uncal. (%)": res["MAPE_unc"].round(1),
        "MAPE after WR (%) [if calibrated]": np.where(res["B4"] == "Calibrate",
                                                      res["MAPE_cal"].round(1), np.nan),
        "Outcome": np.where(res["B4"] != "Calibrate", res["B4"],
                            np.where(res["b6_pass"], "Release after calibration",
                                     "Reject / back to Phase A")),
        "Miss (failing but released uncalibrated)": np.where(
            res["fail"] & (res["B4"] != "Calibrate"), "MISS", ""),
    })
    save_table(allr, "Table4b_gate_replay_all_areas",
               "Phase B replayed on all 17 held-out areas with τ = 20%, c = 0.75, k = 30, "
               "a_min = 90%, r_max = 20%, weighted retraining w = 10, m = 10.")


if __name__ == "__main__":
    main()
