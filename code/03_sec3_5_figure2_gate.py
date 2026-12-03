"""Section 3.5  Two-Phase Deployment Gate  ->  Figure 2

Flowchart of Phase A (development audit, once per model version) and Phase B
(deployment gate, once per unseen unit h), following S13.1 and Table E1:
  tau = 20%, c = 0.75, k_min = 30 (provisional >= 10), a_min = 90%, r_max = 20%,
  weighted retraining w = 10, m = 10 independent validation labels,
  n_mon = 30 transactions or one quarter; rejection conditions R1-R4 (Section 5).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from common import (A_MIN, C_ACC, C_FAIL, C_OK, C_WATCH, K_MIN, M_VAL, R_MAX, TAU,
                    W_RETRAIN, save_fig, setup_mpl)

BLUE_BG, ORANGE_BG = "#EAF1F8", "#FDF3E3"


def box(ax, x, y, w, h, title, body="", fc="white", ec="#333333", tc="#111111", fs=7.4):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.2,rounding_size=0.8",
                                fc=fc, ec=ec, lw=0.9, zorder=3))
    if body:
        ax.text(x, y + h / 2 - 1.3, title, ha="center", va="top", fontsize=fs + .6,
                weight="bold", color=tc, zorder=4)
        ax.text(x, y + h / 2 - 4.0, body, ha="center", va="top", fontsize=fs,
                color="#222222", zorder=4, linespacing=1.35)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=fs + .6, weight="bold",
                color=tc, zorder=4)


def diamond(ax, x, y, w, h, text, fc="white", ec="#333333"):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)],
                         closed=True, fc=fc, ec=ec, lw=0.9, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=7.6, zorder=4, linespacing=1.25)


def arrow(ax, p0, p1, text="", color="#333333", rad=0.0, tx=None, ls="-", fs=7):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                 color=color, connectionstyle=f"arc3,rad={rad}",
                                 linestyle=ls, zorder=2))
    if text:
        x, y = tx if tx else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
        ax.text(x, y, text, fontsize=fs, color=color, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.5, alpha=.9), zorder=5,
                linespacing=1.2)


def path(ax, pts, color="#333333", ls="-", text="", tx=None, fs=7):
    """Orthogonal poly-line with an arrow head on the last segment."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=0.9, ls=ls, zorder=2)
    arrow(ax, pts[-2], pts[-1], color=color, ls=ls)
    if text:
        ax.text(*tx, text, fontsize=fs, color=color, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.5, alpha=.9), zorder=5)


def main():
    setup_mpl()
    fig, ax = plt.subplots(figsize=(13, 9))
    ax.set(xlim=(0, 130), ylim=(0, 90))
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((1, 1.5), 32, 81, boxstyle="round,pad=0.3,rounding_size=1.5",
                                fc=BLUE_BG, ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((38, 1.5), 91, 81, boxstyle="round,pad=0.3,rounding_size=1.5",
                                fc=ORANGE_BG, ec="none", zorder=0))
    ax.text(17, 80, "PHASE A  Development audit", ha="center", fontsize=10.5,
            weight="bold", color=C_OK)
    ax.text(17, 77.4, "once per model version · labelled source groups", ha="center",
            fontsize=7.4)
    ax.text(83.5, 80, "PHASE B  Deployment gate", ha="center", fontsize=10.5,
            weight="bold", color="#A0620A")
    ax.text(83.5, 77.4, "once per unseen unit h, before go-live", ha="center", fontsize=7.4)

    # ---------------- Phase A
    xa, wa, ha = 17, 30, 11
    box(ax, xa, 69, wa, ha, "A1  Leave-one-group-out audit",
        "train on pre-split data of G−1 groups;\nevaluate held-out group after split;\n"
        "fail if $R^2_g$ ≤ 0 or MAPE ≥ benchmark")
    box(ax, xa, 56, wa, ha, "A2  Decompose error (Eq. 1)",
        "level bias $b_g$ + within-group error $u_{ig}$;\nrecord AOA share, adversarial AUC,"
        "\nshare of targets beyond range")
    box(ax, xa, 43, wa, ha, "A3  Choose calibration method and τ",
        "compare six methods (LOGO + future);\nnested LOGO for τ and method\n"
        "(loss = 2 × misses + false alarms)")
    box(ax, xa, 30, wa, ha, "A4  Size the probe (Eqs. 4–5)",
        "estimate $σ_w$, $\\bar ρ$, drift d → $k_{min}$, τ\n"
        "$k_{eff} = k/[1+(k−1)\\bar ρ]$")
    box(ax, xa, 13, wa, 15, "Frozen deployment rule card",
        f"τ = {TAU:.0%},  c = {C_WATCH},  $k_{{min}}$ = {K_MIN}\n"
        f"$a_{{min}}$ = {A_MIN:.0%},  $r_{{max}}$ = {R_MAX:.0%}\n"
        f"weighted retraining, w = {W_RETRAIN}\n"
        f"m = {M_VAL},  $n_{{mon}}$ = 30 sales or 1 quarter\nversioned; reproduced by validator",
        fc="#DCE8F5", ec=C_OK, tc=C_OK)
    for y0, y1 in [(63.3, 61.7), (50.3, 48.7), (37.3, 35.7), (24.3, 20.7)]:
        arrow(ax, (xa, y0), (xa, y1))
    path(ax, [(xa + wa / 2 + .3, 13), (35.5, 13), (35.5, 69), (38.6, 69)], color=C_OK,
         ls="--", text="rule card\napplied to\nevery unit h", tx=(35.5, 45), fs=6.6)

    # ---------------- Phase B spine
    xb, wb, hb = 54, 30, 11
    box(ax, xb, 69, wb, hb, "B1  Enough local labels?",
        f"≥ $k_{{min}}$ = {K_MIN}: enter the gate\n10 ≤ k < {K_MIN}: provisional use only\n"
        "(labelled \"level not verified\")")
    box(ax, xb, 56, wb, hb, "B2  Feature-space flags",
        f"flag if AOA share < {A_MIN:.0%} or probe\ntargets beyond training range > {R_MAX:.0%}"
        "\n(a flag forces calibration, never release)")
    box(ax, xb, 43, wb, hb, "B3  Local probe $P_h$",
        "most recent k labels, spread over\nprojects, buildings and dates;\n"
        "probe bias $\\hat b_h$; check $k_{eff}$ (Eq. 4)")
    diamond(ax, xb, 27, 26, 13, "B4  Decision:\n|$\\hat b_h$| vs cτ and τ,\nflags")
    for y0, y1 in [(63.3, 61.7), (50.3, 48.7), (37.3, 33.6)]:
        arrow(ax, (xb, y0), (xb, y1))

    box(ax, xb, 8.5, 26, 8, "RELEASE", f"|$\\hat b_h$| ≤ cτ = {C_WATCH*TAU:.0%} and no flag",
        fc="#E3F1E3", ec="#2E7D32", tc="#2E7D32")
    box(ax, 86, 8.5, 28, 8, "RELEASE + WATCH", f"cτ < |$\\hat b_h$| ≤ τ = {TAU:.0%} and no flag",
        fc="#FFF5D6", ec=C_ACC, tc="#9A6700")
    arrow(ax, (xb, 20.4), (xb, 12.8), "release", color="#2E7D32", tx=(xb, 16.5))
    arrow(ax, (xb + 6.5, 23.8), (80, 12.8), "watch band", color="#9A6700", rad=0.2,
          tx=(72, 19))

    # ---------------- calibration loop
    xc, wc, hc = 89, 28, 11
    box(ax, xc, 43, wc, hc, "B5  Calibrate",
        f"method chosen in A3 (weighted\nretraining, w = {W_RETRAIN}); calibration\n"
        "set $C_h$ = $P_h$ (no extra labels)", fc="#FBE9E7", ec=C_FAIL, tc=C_FAIL)
    box(ax, xc, 63, wc, hc, "B6  Independent validation",
        f"m = {M_VAL} new labels $V_h$, disjoint from $P_h$;\nrelease only if |$\\hat b_V$| ≤ τ",
        fc="#FBE9E7", ec=C_FAIL, tc=C_FAIL)
    arrow(ax, (xb + 13, 27), (xc - 6, 37.3), "|$\\hat b_h$| > τ\nor any flag", color=C_FAIL,
          rad=0.25, tx=(77, 28.5))
    arrow(ax, (xc - 5, 48.7), (xc - 5, 57.3), "calibrated", tx=(xc - 5, 53), fs=6.6)
    arrow(ax, (xc + 5, 57.3), (xc + 5, 48.7), "fail →\nround 2", color=C_FAIL,
          tx=(xc + 5, 53), fs=6.6)

    box(ax, 118, 74, 18, 7, "RELEASE", "after calibration", fc="#E3F1E3", ec="#2E7D32",
        tc="#2E7D32")
    box(ax, 118, 52, 19, 17, "REJECT", "R1 tolerance unattainable\nR2 level not identifiable\n"
        "R3 targets beyond support\nR4 structure/context change\n→ keep manual valuation;\n"
        "   return to Phase A", fc="#F5E1E1", ec="#8E1B1B", tc="#8E1B1B", fs=6.7)
    arrow(ax, (xc + wc / 2 + .3, 66), (108.7, 73), "pass", color="#2E7D32", tx=(105, 70.6))
    arrow(ax, (xc + wc / 2 + .3, 60), (108.2, 55), "2 rounds failed\nor R1–R4",
          color="#8E1B1B", tx=(100.8, 57.2), fs=6.6)

    # ---------------- B7 monitoring
    box(ax, 113, 24, 28, 12, "B7  Post-release monitoring",
        "rolling bias every $n_{mon}$ = 30 sales or a\nquarter; recalibrate if "
        "|$\\hat b_{roll}$| > τ;\nstructural error → new model version")
    path(ax, [(127.2, 74), (128, 74), (128, 24), (127.3, 24)], color="#555555")
    arrow(ax, (100.2, 8.5), (106, 17.7), color="#555555", rad=0.2)
    arrow(ax, (67.2, 8.5), (71.8, 8.5), color="#555555")
    ax.text(104.5, 14.2, "all released\nunits", fontsize=6.4, color="#555555", ha="right")
    arrow(ax, (103, 30.2), (xc + 3, 37.3), "drift alarm", color=C_FAIL, rad=0.25, ls="--",
          tx=(100.5, 34.5), fs=6.6)
    path(ax, [(113, 17.8), (113, 3.3), (xa, 3.3), (xa, 5.2)], color=C_OK, ls="--",
         text="re-audit triggers: change in training-unit composition, new unit type, "
              "persistent or neighbouring alarms", tx=(66, 3.3), fs=6.8)

    ax.text(65, 87.5, "Figure 2. Two-phase deployment gate of deployment-matched validation",
            ha="center", fontsize=12)
    save_fig(fig, "Figure2_two_phase_deployment_gate")


if __name__ == "__main__":
    main()
