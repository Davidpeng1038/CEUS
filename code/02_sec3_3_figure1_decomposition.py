"""Section 3.3  Decomposition of Transfer Error and Failure Mechanisms  ->  Figure 1

Eq. (1):  e_ig = (ŷ_ig - y_ig)/y_ig = b_g + u_ig,   b_g = mean_i e_ig  (level bias),
          u_ig = within-group (structural) error.
          mean(e^2) = b_g^2 + Var(u)   ->  share of squared error due to level shift.
Panels
  (a) schematic: a level shift alpha_g moves the held-out group's targets while its
      inputs stay inside the training feature space (AOA / adversarial checks are blind);
  (b) Taiwan, 17 station areas (full-period LOSAO, LightGBM F0, mean of seeds 0/1);
  (c) California, 29 counties (LOCO);
      x = level bias b_g, y = SD of within-group error u, colour = failure;
  (d) MAE removed by a post-hoc level correction, failing vs non-failing units.
Data behind the figure: output/tables/Figure1_data.csv
"""
import matplotlib.pyplot as plt
from adjustText import adjust_text
import numpy as np
import pandas as pd

from common import (C_FAIL, C_GREY, C_OK, CA_TARGET, is_fail, load_california,
                    load_taiwan, save_fig, save_table, setup_mpl, unit_diag)
from logo_runs import ca_loco, tw_logo


def decompose(res, y, label):
    rows = []
    for g, d in res.groupby("group"):
        yy = y.loc[d["idx"]].values
        e = (d["pred"].values - yy) / yy
        u = unit_diag(yy, d["pred"].values, d["ytr_mean"].iloc[0])
        msq = np.mean(e ** 2)
        rows.append(dict(case=label, unit=g, n=len(d), bias=e.mean() * 100,
                         sd_within=e.std() * 100, level_share=e.mean() ** 2 / msq * 100,
                         **{k: u[k] for k in ("R2", "MAPE", "MAPE_bench", "MAE", "MAE_cal",
                                              "MAE_red", "rho")}))
    t = pd.DataFrame(rows)
    t["fail"] = [is_fail(a, b, c) for a, b, c in zip(t.R2, t.MAPE, t.MAPE_bench)]
    return t


def main():
    setup_mpl()
    tw = load_taiwan()
    r = pd.concat([tw_logo(s) for s in (0, 1)])
    r = r.groupby(["idx", "group"], as_index=False)[["pred", "ytr_mean"]].mean()
    dtw = decompose(r, tw["price"], "Taiwan")
    ca = load_california()
    dca = decompose(ca_loco(), ca[CA_TARGET], "California")
    data = pd.concat([dtw, dca], ignore_index=True)
    save_table(data.round(3), "Figure1_data",
               "Per-unit decomposition of leave-one-group-out relative error, Eq. (1). "
               "bias = b_g (%), sd_within = SD of u_ig (%), level_share = b_g^2 / mean(e^2) "
               "(%), MAE_red = MAE reduction after subtracting the unit mean residual (%), "
               "rho = within-unit Spearman correlation. Failure: R2 <= 0 or MAPE >= "
               "overall-mean benchmark.")

    fig = plt.figure(figsize=(11, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28)

    # (a) schematic -------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, 120)
    f = lambda z: 1.0 + 1.6 * z - 0.8 * z ** 2
    for k, a in enumerate([-0.15, 0.0, 0.15]):
        ax.scatter(x[k::3], f(x[k::3]) + a + rng.normal(0, .07, 40), s=8, c=C_GREY,
                   alpha=.55, lw=0, label="Training groups" if k == 0 else None)
    xh = rng.uniform(0.1, 0.9, 40)
    yh = f(xh) + 0.9 + rng.normal(0, .07, 40)
    ax.scatter(xh, yh, s=12, c=C_FAIL, lw=0, label="Held-out group g (α_g = +0.9)")
    xs = np.linspace(0, 1, 50)
    ax.plot(xs, f(xs), c="k", lw=1.4, label="Model learnt on training groups")
    ax.plot(xs, f(xs) + 0.9, c=C_FAIL, lw=1, ls="--")
    xi = 0.62
    ax.annotate("", xy=(xi, f(xi)), xytext=(xi, f(xi) + .9),
                arrowprops=dict(arrowstyle="<->", color=C_FAIL, lw=1.2))
    ax.text(xi + .02, f(xi) + .45, "level bias $b_g$\n(shared by all i in g)",
            color=C_FAIL, fontsize=8, va="center")
    i0 = np.argmin(np.abs(xh - 0.3))
    ax.annotate("$u_{ig}$", xy=(xh[i0], yh[i0]), xytext=(xh[i0] + .08, yh[i0] - .3),
                fontsize=8, arrowprops=dict(arrowstyle="-", lw=.6))
    ax.axvspan(0, 1, ymin=0, ymax=.03, color=C_OK, alpha=.4)
    ax.text(0.5, 0.06, "inputs of g lie inside the training feature space (AOA ≈ 100%)",
            transform=ax.transAxes, ha="center", fontsize=7.5, color=C_OK)
    ax.set(xlabel="Input x (e.g. building attributes)", ylabel="Target y (unit price)",
           title="(a) Eq. (1): $e_{ig} = b_g + u_{ig}$ — level shift is invisible in x")
    ax.set_ylim(0.85, 3.05)
    ax.legend(fontsize=7, loc="upper left", ncol=1)

    # (b, c) scatter --------------------------------------------------------------
    for pos, (d, ttl, lab) in zip([gs[0, 1], gs[1, 0]],
                                  [(dtw, "(b) Taiwan: 17 station areas (LOSAO)", True),
                                   (dca, "(c) California: 29 counties (LOCO)", False)]):
        ax = fig.add_subplot(pos)
        lim = max(80, np.ceil(d["bias"].abs().max() / 10) * 10 + 5)
        ymax = np.ceil(d["sd_within"].max() / 10) * 10 + 5
        bb = np.linspace(-lim, lim, 200)
        ax.fill_between(bb, 0, np.abs(bb), color=C_FAIL, alpha=.06, lw=0)
        ax.plot(bb, np.abs(bb), c=C_GREY, lw=.7, ls=":")
        ax.text(lim * .97, ymax * .02, "shaded: level component\n> within component",
                ha="right", va="bottom", fontsize=7, color=C_FAIL)
        for fl, c, lb in [(False, C_OK, "Non-failing"), (True, C_FAIL, "Failing")]:
            s = d[d.fail == fl]
            ax.scatter(s.bias, s.sd_within, s=12 + 60 * np.sqrt(s.n / d.n.max()), c=c,
                       alpha=.85, edgecolor="white", lw=.5, label=lb)
        lab_set = d if lab else d[(d.fail & (d.bias.abs() > 44)) | (d.bias > 12)]
        txt = [ax.text(rw.bias, rw.sd_within, rw.unit, fontsize=6.5)
               for _, rw in lab_set.iterrows()]
        adjust_text(txt, ax=ax, expand=(1.3, 1.5),
                    arrowprops=dict(arrowstyle="-", lw=.4, color="#666666"))
        ax.axvline(0, c="k", lw=.5)
        ax.set(xlim=(-lim, lim), ylim=(0, ymax), title=ttl,
               xlabel="Level bias $b_g$ = mean relative error (%)",
               ylabel="SD of within-group error $u_{ig}$ (%)")
        ax.legend(fontsize=7, loc="upper left")

    # (d) MAE reduction ------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    pos = 0
    ticks, labels = [], []
    for case in ("Taiwan", "California"):
        for fl, c in [(True, C_FAIL), (False, C_OK)]:
            v = data[(data.case == case) & (data.fail == fl)]["MAE_red"].values
            ax.boxplot(v, positions=[pos], widths=.55, patch_artist=True,
                       boxprops=dict(facecolor=c, alpha=.25, edgecolor=c),
                       medianprops=dict(color=c, lw=1.6), whiskerprops=dict(color=c),
                       capprops=dict(color=c), showfliers=False)
            ax.scatter(np.full(len(v), pos) + rng.uniform(-.15, .15, len(v)), v, s=10,
                       c=c, alpha=.8, lw=0)
            ticks.append(pos)
            labels.append(f"{case}\n{'failing' if fl else 'non-failing'}\n(n={len(v)})")
            pos += 1
        pos += .5
    ax.set_xticks(ticks, labels, fontsize=7.5)
    ax.axhline(0, c="k", lw=.5)
    ax.set_ylim(-8, 98)
    ax.set(ylabel="MAE removed by level correction (%)",
           title="(d) Share of error removable by one constant per unit")
    for case, x0 in (("Taiwan", .5), ("California", 3)):
        s = data[data.case == case]
        ax.text(x0, 92,
                f"mean ρ within unit = {s.rho.mean():.2f}", ha="center", va="top", fontsize=7)
    fig.suptitle("Figure 1. Decomposition of transfer error into level bias and "
                 "within-group structural error", fontsize=11, y=.995)
    save_fig(fig, "Figure1_error_decomposition")
    s = data.groupby(["case", "fail"])[["bias", "sd_within", "level_share", "MAE_red",
                                        "rho"]].mean().round(2)
    print(s)


if __name__ == "__main__":
    main()
