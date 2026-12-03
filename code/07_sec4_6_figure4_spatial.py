"""Section 4.6  Spatial Distribution of Transfer Error  ->  Figure 4

Unit-level geographic bias b_g (full-period leave-one-group-out mean signed relative
error; Tables 2 and S6) mapped for the 17 Taiwanese station areas (hub coordinates,
TWD97 / EPSG:3826) and the 29 California counties (county polygons, EPSG:3310).
Global Moran's I and local Moran's I (LISA) with row-standardised k-nearest-neighbour
weights (k = 3, 4, 5; k = 4 shown) and 9,999 conditional permutations (exploratory; no
multiple-comparison correction).  Panels (c, d) relate b_g to the unit's price level.
Statistics: output/tables/Figure4_spatial_statistics.csv and Figure4_LISA_units.csv
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

from common import (C_FAIL, C_GREY, C_OK, CA_TARGET, COASTAL_CA, DATA, HUBS, TARGET,
                    load_california, load_taiwan, save_fig, save_table, setup_mpl)

PERM = 9999
QUAD = {1: "High–High", 2: "Low–High", 3: "Low–Low", 4: "High–Low"}
QCOL = {"High–High": "#B2182B", "Low–Low": "#2166AC", "Low–High": "#92C5DE",
        "High–Low": "#F4A582"}


def moran_block(gdf, col, label):
    stats, lisa = [], None
    for k in (3, 4, 5):
        w = KNN.from_dataframe(gdf, k=k)
        w.transform = "r"
        mi = Moran(gdf[col].values, w, permutations=PERM)
        stats.append(dict(case=label, k=k, I=mi.I, EI=mi.EI, z=mi.z_sim, p_sim=mi.p_sim))
        if k == 4:
            ml = Moran_Local(gdf[col].values, w, permutations=PERM, seed=0)
            lisa = pd.DataFrame({"unit": gdf["unit"].values, "bias": gdf[col].values,
                                 "Ii": ml.Is, "p_sim": ml.p_sim,
                                 "quadrant": [QUAD[q] for q in ml.q]})
            lisa["significant (p<.05)"] = lisa["p_sim"] < 0.05
            lisa.insert(0, "case", label)
    return pd.DataFrame(stats), lisa


def main():
    setup_mpl()
    f1 = pd.read_csv("../output/tables/Figure1_data.csv")

    # ---------------- Taiwan
    tw = load_taiwan()
    t = f1[f1.case == "Taiwan"].rename(columns={"unit": "area"})
    t = HUBS.merge(t, on="area")
    t["mean_price"] = t["area"].map(tw.groupby("area")[TARGET].mean())
    gt = gpd.GeoDataFrame(t.rename(columns={"area": "unit"}),
                          geometry=gpd.points_from_xy(t.lon, t.lat), crs=4326).to_crs(3826)
    st_tw, li_tw = moran_block(gt, "bias", "Taiwan")

    # ---------------- California
    ca = load_california()
    c = f1[f1.case == "California"].copy()
    cty = gpd.read_file(DATA / "ca_counties.geojson")[["name", "geometry"]].to_crs(3310)
    cty["geometry"] = cty.geometry.make_valid()
    cty = cty.dissolve("name").reset_index()
    gc = cty.merge(c, left_on="name", right_on="unit", how="inner")
    gc["geometry"] = gc.geometry.centroid
    gc["mean_value"] = gc["unit"].map(ca.groupby("county", observed=True)[CA_TARGET].mean())
    st_ca, li_ca = moran_block(gc, "bias", "California")

    coast = gc["unit"].isin(COASTAL_CA)
    mw = mannwhitneyu(gc.loc[coast, "bias"], gc.loc[~coast, "bias"])
    lp_tw, lp_ca = np.log(t["mean_price"]), np.log(gc["mean_value"])
    extra = pd.DataFrame([
        dict(case="Taiwan", statistic="Pearson r(b_g, log mean unit price)",
             value=pearsonr(t.bias, lp_tw)[0], p=pearsonr(t.bias, lp_tw)[1]),
        dict(case="Taiwan", statistic="Spearman rho(b_g, log mean unit price)",
             value=spearmanr(t.bias, lp_tw)[0], p=spearmanr(t.bias, lp_tw)[1]),
        dict(case="Taiwan", statistic="slope: pp change in b_g per doubling of price",
             value=np.polyfit(lp_tw, t.bias, 1)[0] * np.log(2), p=np.nan),
        *[dict(case="Taiwan", statistic=f"mean b_g, {r} region",
               value=t.loc[t.region == r, "bias"].mean(), p=np.nan)
          for r in ("North", "Central", "South")],
        dict(case="California", statistic="Spearman rho(b_g, log mean house value)",
             value=spearmanr(gc.bias, lp_ca)[0], p=spearmanr(gc.bias, lp_ca)[1]),
        dict(case="California", statistic="mean b_g coastal/Bay Area (n=%d)" % coast.sum(),
             value=gc.loc[coast, "bias"].mean(), p=np.nan),
        dict(case="California", statistic="mean b_g inland (n=%d)" % (~coast).sum(),
             value=gc.loc[~coast, "bias"].mean(), p=np.nan),
        dict(case="California", statistic="Mann–Whitney U coastal vs inland",
             value=mw.statistic, p=mw.pvalue),
    ])
    stats = pd.concat([st_tw.assign(statistic="Global Moran's I (kNN)"),
                       st_ca.assign(statistic="Global Moran's I (kNN)")], ignore_index=True)
    save_table(pd.concat([stats, extra], ignore_index=True).round(4),
               "Figure4_spatial_statistics",
               "Global Moran's I of the unit-level bias b_g with row-standardised kNN weights "
               "and 9,999 permutations (p_sim = pseudo p-value); Taiwan hubs in EPSG:3826, "
               "California county centroids in EPSG:3310.")
    save_table(pd.concat([li_tw, li_ca]).round(4), "Figure4_LISA_units",
               "Local Moran's I (k = 4). Quadrant refers to b_g: Low = negative bias "
               "(under-estimation).")
    print(stats[["case", "k", "I", "p_sim"]].round(3))
    print(extra.round(3))

    # ---------------- figure
    fig = plt.figure(figsize=(12, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.22, wspace=0.18, top=0.90)
    lim = 75
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    cmap = plt.get_cmap("RdBu_r")

    # (a) Taiwan map
    ax = fig.add_subplot(gs[0, 0])
    outline = gpd.read_file(DATA / "taiwan_outline.geojson").to_crs(3826)
    outline.plot(ax=ax, color="#F2F2F2", edgecolor="#9A9A9A", lw=.6)
    gt = gt.merge(li_tw[["unit", "quadrant", "significant (p<.05)"]], on="unit")
    NORTH = {"Taipei", "Nangang", "Songshan", "Banqiao", "Taoyuan", "Yingge"}

    def draw_points(axx, d, scale=1.0):
        for _, r in d.iterrows():
            x, y = r.geometry.x, r.geometry.y
            if r["significant (p<.05)"]:
                axx.scatter(x, y, s=330 * scale, facecolor="none",
                            edgecolor=QCOL[r.quadrant], lw=2.2, zorder=3)
            axx.scatter(x, y, s=(40 + 3.2 * abs(r.bias)) * scale, c=[cmap(norm(r.bias))],
                        edgecolor="k" if r.fail else "#777777", lw=1.4 if r.fail else .5,
                        marker="o" if r.fail else "s", zorder=4)

    draw_points(ax, gt)
    south = gt[~gt.unit.isin(NORTH)]
    txt = [ax.text(r.geometry.x + 6000, r.geometry.y, f"{r.unit} {r.bias:+.0f}",
                   fontsize=6.8, zorder=5, va="center") for _, r in south.iterrows()]
    ax.set_xlim(140_000, 400_000)
    ax.set_ylim(2_480_000, 2_800_000)
    adjust_text(txt, ax=ax, only_move={"text": "y"},
                arrowprops=dict(arrowstyle="-", lw=.4, color="#666666"))
    # inset: Taipei-Taoyuan cluster
    x0, x1, y0, y1 = 262_000, 318_000, 2_750_000, 2_782_000
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#555555",
                               lw=.8, ls="--", zorder=6))
    ins = ax.inset_axes([0.50, 0.38, 0.49, 0.30])
    outline.plot(ax=ins, color="#F2F2F2", edgecolor="#9A9A9A", lw=.6)
    draw_points(ins, gt[gt.unit.isin(NORTH)], scale=.8)
    for _, r in gt[gt.unit.isin(NORTH)].iterrows():
        off = {"Taipei": (-34, 10), "Nangang": (8, 16), "Songshan": (26, -20),
               "Banqiao": (-30, -22), "Taoyuan": (0, 16), "Yingge": (14, -22)}[r.unit]
        ins.annotate(f"{r.unit} {r.bias:+.0f}", (r.geometry.x, r.geometry.y), xytext=off,
                     textcoords="offset points", fontsize=6.4, ha="center", zorder=7,
                     arrowprops=dict(arrowstyle="-", lw=.5, color="#444444"))
    ins.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[], yticks=[], xlabel="", ylabel="")
    ins.set_title("Taipei–Taoyuan (zoom)", fontsize=7, pad=2)
    for sp in ins.spines.values():
        sp.set_visible(True), sp.set_color("#555555")
    ax.set_xlabel(""), ax.set_ylabel("")
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True), sp.set_color("#BBBBBB")
    i4 = st_tw[st_tw.k == 4].iloc[0]
    ax.set_title(f"(a) Taiwan: bias $b_g$ of 17 station areas\n"
                 f"Moran's I = {i4.I:.2f} (k = 4, p = {i4.p_sim:.3f})")

    # (b) California map
    ax = fig.add_subplot(gs[0, 1])
    base = cty.copy()
    base.plot(ax=ax, color="#F2F2F2", edgecolor="#BBBBBB", lw=.3)
    poly = cty.merge(c, left_on="name", right_on="unit").merge(
        li_ca[["unit", "quadrant", "significant (p<.05)"]], on="unit")
    poly.plot(ax=ax, column="bias", cmap=cmap, norm=norm, edgecolor="#555555", lw=.35)
    poly[poly.fail].boundary.plot(ax=ax, color="k", lw=1.1)
    sig = poly[poly["significant (p<.05)"]]
    for q, d in sig.groupby("quadrant"):
        d.boundary.plot(ax=ax, color=QCOL[q], lw=2.4)
    for _, r in poly[poly["significant (p<.05)"] | (poly.bias.abs() > 50)].iterrows():
        p = r.geometry.representative_point()
        ax.annotate(r.unit, (p.x, p.y), xytext=(14, 0), textcoords="offset points",
                    fontsize=6.4, va="center",
                    arrowprops=dict(arrowstyle="-", lw=.4, color="#666666"))
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel(""), ax.set_ylabel("")
    i4 = st_ca[st_ca.k == 4].iloc[0]
    ax.set_title(f"(b) California: bias $b_g$ of 29 held-out counties\n"
                 f"Moran's I = {i4.I:.2f} (k = 4, p = {i4.p_sim:.3f})")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.93, 0.47, 0.012, 0.32])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Level bias $b_g$ (%)  (− under-, + over-estimation)", fontsize=8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec="k", mew=1.4,
                      label="Failing unit (black edge)"),
               Line2D([], [], marker="s", ls="", mfc="white", mec="#777777",
                      label="Non-failing station area")]
    handles += [Line2D([], [], marker="o", ls="", mfc="none", mec=QCOL[q], mew=2.2, ms=10,
                       label=f"LISA {q} (p < .05)") for q in ("Low–Low", "High–High",
                                                               "Low–High", "High–Low")]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=7.4,
               bbox_to_anchor=(.5, .955))

    # (c, d) anchoring to price level
    for pos, (d, xcol, ttl, xl) in zip(
            [gs[1, 0], gs[1, 1]],
            [(t.assign(unit=t.area), "mean_price", "(c) Taiwan: bias vs price level",
              "Mean unit price of the area (NT$/m², log scale)"),
             (gc, "mean_value", "(d) California: bias vs price level",
              "Mean house value of the county (US$, log scale)")]):
        ax = fig.add_subplot(pos)
        lx = np.log(d[xcol])
        b1, b0 = np.polyfit(lx, d["bias"], 1)
        xs = np.linspace(lx.min(), lx.max(), 50)
        ax.plot(np.exp(xs), b0 + b1 * xs, c=C_GREY, lw=1, ls="--")
        for fl, col in [(False, C_OK), (True, C_FAIL)]:
            s = d[d.fail == fl]
            ax.scatter(s[xcol], s["bias"], c=col, s=30, edgecolor="white", lw=.5,
                       label="Failing" if fl else "Non-failing", zorder=3)
        lab = d if "Taiwan" in ttl else d[(d.bias.abs() > 45) | (d.bias > 12)]
        tx = [ax.text(r[xcol], r["bias"], r["unit"], fontsize=6.4) for _, r in lab.iterrows()]
        ax.set_xscale("log")
        ax.axhline(0, c="k", lw=.5)
        rho, p = spearmanr(d["bias"], lx)
        ax.set(xlabel=xl, ylabel="Level bias $b_g$ (%)",
               title=f"{ttl}   Spearman ρ = {rho:.2f} (p {'< .001' if p < .001 else f'= {p:.3f}'})")
        ax.text(.02, .04, f"fitted slope: {b1 * np.log(2):+.0f} pp per doubling of price",
                transform=ax.transAxes, ha="left", fontsize=7.5, color="#555555")
        adjust_text(tx, ax=ax, arrowprops=dict(arrowstyle="-", lw=.4, color="#888888"))
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Figure 4. Spatial distribution of transfer error (leave-one-group-out "
                 "level bias)", fontsize=11.5, y=.99)
    save_fig(fig, "Figure4_spatial_distribution_transfer_error")


if __name__ == "__main__":
    main()
