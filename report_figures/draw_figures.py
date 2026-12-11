"""Figures of the report (two-column layout with 1.25 in margins, 10 December 2026), drawn from the stored results; no
fitting, training or re-evaluation. Figures are drawn for the page: 6.0 in for the full width and 2.875 in for one column,
with 7-8 pt text, so they are printed at their drawn size. Colour always comes with a marker or line style (palette validated:
README_CODE.md).
  python report_figures/draw_figures.py      ->  report_figures/out/<name>.png
Sources (read-only): results_ext6/eval/eval_interp.npz (Stage 5) or, without it, its extract
report_figures/data/fig3_stage5_power.npz (extract_fig3_data.py); results_ext7/summary.json (PPO v REINFORCE),
results_ext8/summary.json (learning curves), mount/plant.py and mount/config.py (model)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from common import CFG                                              # noqa: E402
from mount.plant import passive_transmissibility                    # noqa: E402
from dataclasses import replace                                     # noqa: E402

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
W, WC = 6.0, 2.875                                                 # full text width and column width [in]
COL = {"F0": "#D55E00", "FR": "#0072B2", "H0": "#E69F00", "HR": "#009E73", "RE0": "#6A51A3", "RER": "#CC79A7",
       "fixed": "#343434", "imcmem": "#7B5E39", "passive": "#000000"}
STY = {"F0": ("-", "o"), "FR": ("-", "s"), "H0": ("--", "^"), "HR": ("--", "D"), "RE0": (":", "v"), "RER": ("--", "^"),
       "fixed": (":", "x"), "imcmem": ("-.", "+"), "passive": ("-", None)}
NAME = {"F0": "F0: nominal PPO", "FR": "FR: randomised PPO", "H0": "H0: nominal PPO + history",
        "HR": "HR: randomised PPO + history", "RE0": "RE0: nominal REINFORCE", "RER": "RER: randomised REINFORCE",
        "fixed": "fixed-step FxLMS", "imcmem": "IMC + memory", "passive": "passive mount"}
INK, MUTED, SHADE = "#1f1f1f", "#5f5f5f", "#e9edf2"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#4a4a4a", "legend.frameon": False, "pdf.fonttype": 42})
DL = (0, 1, 2, 3, 4, 5, 6, 8)                                       # extra delay [samples]; ms = samples / 2
CK = (102_000, 252_000, 504_000, 1_002_000, 2_004_000, 3_000_000)   # stored checkpoints [interactions]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)


def line(ax, x, y, arm, label=True, **kw):
    ls, mk = STY[arm]
    return ax.plot(x, y, color=COL[arm], ls=ls, marker=mk, ms=3.4, lw=1.2, mew=0.9,
                   label=NAME[arm] if label is True else (label or None), **kw)


def log_axis(ax, ticks=(3, 10, 30, 100, 300)):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())


def delay_axis(ax, xmax=4, every=0.5):
    ax.axvspan(0, 2, color=SHADE, lw=0, zorder=0)
    t = np.arange(0, xmax + 0.01, every)
    ax.set_xticks(t); ax.set_xticklabels([f"{v:g}" for v in t])
    ax.set_xlim(-0.2, xmax + 0.2)
    ax.set_xlabel("extra actuator delay [ms]")


def box(ax, xy, w, h, text, fc="#eaf1f7", fs=7):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.008", fc=fc, ec="#374151", lw=0.8))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)


def arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=0.9, color="#374151"))


# ---------------------------------------------------------------- Figure 1: the decision loop and its two clocks
def fig_loop():
    fig, ax = plt.subplots(figsize=(W, 1.4))
    fig.subplots_adjust(0.005, 0.01, 0.995, 0.99)
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    box(ax, (0.01, 0.42), 0.215, 0.38, "observation $I_t$\n39 features\n(615 with history)", fs=6.8)
    box(ax, (0.265, 0.42), 0.19, 0.38, "policy\nPPO or REINFORCE\n12 actions $U_t$", fs=6.8)
    box(ax, (0.495, 0.42), 0.22, 0.38, "coefficient update\nof the harmonic law\n+ projection to 500 N", fs=6.8)
    box(ax, (0.755, 0.42), 0.235, 0.38, "hidden extra delay\n+ actuator\n+ two-mass plant", fc="#f6eee3", fs=6.8)
    for a, b in (((0.225, 0.61), (0.265, 0.61)), ((0.455, 0.61), (0.495, 0.61)), ((0.715, 0.61), (0.755, 0.61))):
        arrow(ax, a, b)
    ax.text(0.36, 0.89, "one decision every 20 ms (50 Hz)", ha="center", fontsize=7, color=MUTED)
    ax.text(0.8725, 0.89, "plant every 0.5 ms (2 kHz)", ha="center", fontsize=7, color=MUTED)
    ax.plot([0.8725, 0.8725, 0.1175, 0.1175], [0.42, 0.26, 0.26, 0.42], color="#374151", lw=0.8)
    arrow(ax, (0.1175, 0.33), (0.1175, 0.42))
    ax.text(0.495, 0.215, "measured force (with sensor noise) → harmonic estimator → next observation\n"
            "reward $R_t = -c_t$ (capped cost)", ha="center", va="top", fontsize=7, color=INK, linespacing=1.3)
    save(fig, "fig_loop")


# ---------------------------------------------------------------- Figure 2: Stage 5 robustness
def stage5_power():
    """Figure 3's data: the Stage 5 evaluation file if present, else its extract (identical arrays, same keys;
    report_figures/extract_fig3_data.py)."""
    f = os.path.join(ROOT, "results_ext6", "eval", "eval_interp.npz")
    if not os.path.exists(f):
        f = os.path.join(HERE, "data", "fig3_stage5_power.npz")
    print(f"Figure 3 data: {os.path.relpath(f, ROOT)}")
    return np.load(f)


def fig_robustness():
    Z = stage5_power()
    g = lambda d, n: Z[f"interp|d{d}|{n}|P"]
    x = np.array(DL) / 2
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.91, bottom=0.33, wspace=0.25)
    for a in ax:
        delay_axis(a, every=0.5)
    for n in ("F0", "FR", "H0", "HR", "fixed", "imcmem", "passive"):
        line(ax[0], x, [np.sqrt(g(d, n).mean()) for d in DL], n)
    log_axis(ax[0]); ax[0].set_ylim(2.6, 400)
    ax[0].set_ylabel("pooled RMS transmitted force [N]")
    ax[0].set_title("(a) Seeds and profiles pooled", loc="left")
    ax[0].text(1.0, 330, "FR/HR training\nrange", ha="center", va="top", fontsize=6.5, color=MUTED)
    off = dict(F0=-0.16, FR=-0.055, H0=0.055, HR=0.16)
    for n in ("F0", "FR", "H0", "HR"):
        ls, mk = STY[n]
        for d in DL:
            r = 10 * np.log10(g(d, n).mean(1) / g(d, "passive").mean())
            ax[1].scatter(np.full(len(r), d / 2 + off[n]), r, s=7, marker=mk, color=COL[n], linewidths=0.3, alpha=0.85, zorder=3)
    ax[1].axhline(0, color=INK, lw=1.0)
    ax[1].text(-0.15, 0.8, "passive", ha="left", va="bottom", fontsize=6.5, color=INK)
    ax[1].set_ylabel("power relative to passive [dB]")
    ax[1].set_title("(b) Each trained policy (one marker per seed)", loc="left")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, columnspacing=1.0, handlelength=2.4,
               fontsize=6.6)
    save(fig, "fig_robustness")


# ---------------------------------------------------------------- Figure 3: final PPO v REINFORCE policies
def fig_reinforce():
    S = json.load(open(os.path.join(ROOT, "results_ext7", "summary.json")))
    x = np.array(DL) / 2
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.28, wspace=0.25)
    for a in ax:
        delay_axis(a, every=1)
        a.axhline(0, color=INK, lw=0.9)
        a.text(-0.15, 0.8, "passive", ha="left", va="bottom", fontsize=6.5, color=INK)
        a.set_ylabel("power relative to passive [dB]")
    off = dict(F0=-0.16, FR=-0.055, RE0=0.055, RER=0.16)
    for arm in ("F0", "FR", "RE0", "RER"):
        line(ax[0], x, [S[f"arm|{arm}|{d}"]["pooled_power_db"] for d in DL], arm)
        for d in DL:
            y = S[f"arm|{arm}|{d}"]["seed_ratios_db"]
            ax[1].scatter(np.full(len(y), d / 2 + off[arm]), y, color=COL[arm], marker=STY[arm][1], s=7,
                          alpha=0.85, linewidths=0.3, zorder=3)
    ax[0].set_title("(a) Seeds and profiles pooled", loc="left")
    ax[1].set_title("(b) Each final policy (one per seed)", loc="left")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, columnspacing=1.0, handlelength=2.4,
               fontsize=6.6)
    save(fig, "fig_reinforce")


# ---------------------------------------------------------------- Figure 4: learning curves (fixed 3M schedule)
def fig_learning():
    S = json.load(open(os.path.join(ROOT, "results_ext8", "summary.json")))
    x = np.array(CK) / 1e6
    fig, ax = plt.subplots(2, 3, figsize=(W, 2.85), sharex=True, gridspec_kw=dict(height_ratios=(1.7, 0.8)))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.93, bottom=0.27, wspace=0.1, hspace=0.12)
    vals = [v for a in ("FR", "RER") for n in CK for d in (0, 4, 6) for v in S[f"arm|{a}|{n}|{d}"]["seed_ratios_db"]]
    lim = (min(vals) - 2, max(vals) + 2)
    for j, d in enumerate((0, 4, 6)):
        top, bot = ax[:, j]
        top.axhline(0, color=INK, lw=0.8)
        for arm, jit in (("FR", 0.95), ("RER", 1.05)):
            for n in CK:
                yy = S[f"arm|{arm}|{n}|{d}"]["seed_ratios_db"]
                top.scatter(np.full(len(yy), n / 1e6 * jit), yy, color=COL[arm], marker=STY[arm][1], s=8, alpha=0.8,
                            linewidths=0.4, zorder=2)
            line(top, x, [S[f"arm|{arm}|{n}|{d}"]["pooled_power_db"] for n in CK], arm, zorder=3)
            line(bot, x, [S[f"arm|{arm}|{n}|{d}"]["worse"] for n in CK], arm, label=False)
        top.set_ylim(lim)
        bot.set_ylim(-0.6, 10.6); bot.set_yticks([0, 5, 10])
        bot.set_xscale("log"); bot.set_xticks([0.1, 0.25, 0.5, 1, 2, 3])
        bot.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "3"]); bot.xaxis.set_minor_locator(NullLocator())
        bot.set_xlabel("interactions [millions]")
        top.set_title(f"{d / 2:g} ms extra delay" + (" (outside)" if d == 6 else " (inside)"), loc="left")
        if j == 0:
            top.set_ylabel("power relative to\npassive [dB]"); bot.set_ylabel("policies above\npassive (of 10)")
        else:
            top.set_yticklabels([]); bot.set_yticklabels([])
    fig.text(0.5, 0.0, "lines: pooled over seeds and profiles; small markers: each seed. Training range: 0–2 ms.",
             ha="center", va="bottom", fontsize=6.5, color=MUTED)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, ["FR: PPO, randomised delay", "RER: REINFORCE, randomised delay"], loc="lower center",
               bbox_to_anchor=(0.5, 0.04), ncol=2, handlelength=2.6)
    save(fig, "fig_learning")


# ---------------------------------------------------------------- Appendix A: the mechanical model
def fig_mechanics():
    """One column: the two-mass model, its four force signals and where the delay acts."""
    fig, ax = plt.subplots(figsize=(WC, 2.35))
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    ax.axis("off"); ax.set_xlim(0, 1.0); ax.set_ylim(0, 1)
    ec = "#374151"
    ax.add_patch(Rectangle((0.03, 0.70), 0.54, 0.14, fc="#eaf1f7", ec=ec, lw=0.8))
    ax.add_patch(Rectangle((0.03, 0.33), 0.54, 0.14, fc="#edf5ef", ec=ec, lw=0.8))
    ax.text(0.30, 0.77, "engine mass $m_e$ = 50 kg", ha="center", va="center", fontsize=6.8)
    ax.text(0.30, 0.40, "body mass $m_b$ = 300 kg", ha="center", va="center", fontsize=6.8)
    for xx, t in ((0.10, "spring\n$k_m$"), (0.30, "damper\n$b_m$"), (0.50, "actuator\n$f_a$")):
        ax.plot([xx, xx], [0.47, 0.52], color=ec, lw=0.9); ax.plot([xx, xx], [0.65, 0.70], color=ec, lw=0.9)
        ax.text(xx, 0.585, t, ha="center", va="center", fontsize=6.4, linespacing=1.1)
    ax.plot([0.16, 0.16], [0.10, 0.33], color=ec, lw=0.8); ax.plot([0.44, 0.44], [0.10, 0.33], color=ec, lw=0.8)
    ax.text(0.30, 0.20, "suspension\n$k_s$, $b_s$", ha="center", va="center", fontsize=6.4, linespacing=1.1)
    ax.plot([0.01, 0.60], [0.095, 0.095], color=INK, lw=1.0); ax.text(0.30, 0.03, "ground", ha="center", fontsize=6.4)
    arrow(ax, (0.30, 0.845), (0.30, 0.95)); ax.text(0.315, 0.89, "engine force $F_e$", fontsize=6.8)
    arrow(ax, (0.605, 0.72), (0.605, 0.82)); ax.text(0.615, 0.765, "$x_e$", fontsize=6.8)
    arrow(ax, (0.605, 0.35), (0.605, 0.45)); ax.text(0.615, 0.395, "$x_b$", fontsize=6.8)
    ax.annotate("", xy=(0.56, 0.585), xytext=(0.74, 0.585), arrowprops=dict(arrowstyle="->", lw=0.9, color="#D55E00"))
    ax.text(0.75, 0.60, "command $u$,\n$|u| \\leq 500$ N,\nafter $T_s + D$", fontsize=6.4, va="bottom",
            color="#D55E00", linespacing=1.15)
    ax.annotate("", xy=(0.74, 0.49), xytext=(0.57, 0.49), arrowprops=dict(arrowstyle="->", lw=0.9, color="#0072B2"))
    ax.text(0.75, 0.47, "sensor:\n$F_T$ + noise", fontsize=6.4, va="top", color="#0072B2", linespacing=1.15)
    save(fig, "fig_mount")


def fig_physics():
    f = np.geomspace(0.5, 200, 600)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.0))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.89, bottom=0.21, wspace=0.25)
    for bm, c, ls in ((50.0, "#D55E00", "--"), (600.0, "#0072B2", "-")):
        H = passive_transmissibility(replace(CFG, bm=bm), f)
        ax[0].plot(f, 20 * np.log10(np.abs(H)), color=c, ls=ls, lw=1.2, label=f"$b_m$ = {bm:g} N s/m")
    ax[0].set_xscale("log"); ax[0].xaxis.set_major_locator(FixedLocator([1, 10, 100]))
    ax[0].xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}")); ax[0].xaxis.set_minor_locator(NullLocator())
    ax[0].set(xlabel="excitation frequency [Hz]", ylabel="$20\\log_{10}|F_T/F_e|$ [dB]")
    ax[0].set_title("(a) Passive transmissibility", loc="left"); ax[0].legend(loc="lower left")
    ff = np.linspace(0, 160, 161)
    for d, c, ls in ((1, "#E69F00", "--"), (2, "#0072B2", "-")):
        ax[1].plot(ff, 360 * ff * d / 1000, color=c, ls=ls, lw=1.2, label=f"{d} ms extra delay")
    ax[1].scatter([100], [72], color="#0072B2", s=12, zorder=3)
    ax[1].annotate("72° at 100 Hz", (100, 72), xytext=(112, 14), fontsize=6.8, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax[1].set(xlabel="harmonic frequency [Hz]", ylabel="extra phase lag [degrees]")
    ax[1].set_title("(b) Phase lag of a pure delay", loc="left"); ax[1].legend(loc="upper left")
    save(fig, "figA_physics")


if __name__ == "__main__":
    fig_loop(); fig_robustness(); fig_reinforce(); fig_learning(); fig_mechanics(); fig_physics()
    print("six figures written to", OUT)
