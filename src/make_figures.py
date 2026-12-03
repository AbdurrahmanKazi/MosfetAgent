"""Figures for the notebook, README and slides. Reads data/ and results/, writes results/figures/*.png."""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import core

RES = os.path.join(core.HERE, "results"); FIG = os.path.join(RES, "figures")
GOOD, WEAK, INK, MUTE, GRID = "#1F5FA8", "#C77F00", "#1A1A1A", "#6B6B6B", "#E4E4E4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": MUTE, "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
LABELS = [("fixed", "Fixed 180 min test"), ("threshold", "Threshold rule"), ("classifier", "Classifier with cutoffs"),
          ("agent_control", "Agent, classifier tool only"), ("agent", "LLM agent"), ("agent_v2", "LLM agent v2, with rule tool")]
SHORT = {"Fixed 180 min test": "Fixed test", "Classifier with cutoffs": "Classifier", "Agent, classifier tool only": "Agent (control)"}

def available():
    return [(k, n, pd.read_csv(os.path.join(RES, f"decisions_{k}.csv"))) for k, n in LABELS if os.path.exists(os.path.join(RES, f"decisions_{k}.csv"))]

def fig_drift(A, cohort):
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for c in cohort.sort_values("weak").itertuples():
        g = core.device_series(A, c.device); s = g[(g.stress == 1) & (g.t >= 5) & (g.t <= min(c.t_fail, 240))]
        y = s.dR.rolling(5, min_periods=1).median() * 1000
        ax.plot(s.t, y, color=WEAK if c.weak else GOOD, lw=2, alpha=0.9)
        if c.t_fail <= 240:
            ax.plot([s.t.iloc[-1]], [min(y.iloc[-1], 68)], marker="X" if c.fail_kind == "thermal event" else "o", ms=9,
                    color=WEAK if c.weak else GOOD, markeredgecolor="white", markeredgewidth=2, zorder=5)
    ax.axhline(1000 * core.FAIL_DELTA_OHM, color=INK, lw=1, ls="--"); ax.text(7, 51.5, "failure limit, 50 mΩ", color=INK, fontsize=12)
    ax.axvline(core.TEST_MINUTES, color=INK, lw=1, ls=":"); ax.text(core.TEST_MINUTES + 2, 62, "end of\nfixed test", color=INK, fontsize=12, va="bottom")
    ax.set_xlim(5, 240); ax.set_ylim(-30, 82); ax.set_yticks(range(-20, 71, 10)); ax.set_xlabel("Stress time (minutes)"); ax.set_ylabel("Rise in on-resistance, ΔR (mΩ)")
    h = [plt.Line2D([], [], color=WEAK, lw=2, label=f"Weak: fails before 180 min ({int(cohort.weak.sum())})"),
         plt.Line2D([], [], color=GOOD, lw=2, label=f"Good: survives 180 min ({int((1 - cohort.weak).sum())})"),
         plt.Line2D([], [], color=MUTE, marker="o", ls="", ms=8, label="Crossed the limit"),
         plt.Line2D([], [], color=MUTE, marker="X", ls="", ms=8, label="Sudden thermal event")]
    ax.legend(handles=h, frameon=False, loc="upper left", ncol=2, fontsize=12, columnspacing=1.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "drift_all_devices.png"), dpi=200); plt.close(fig)

def fig_summary(pols):
    rows = [core.summarize(r, n) for _, n, r in pols]; S = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 0.9 + 0.95 * len(S)))
    y = np.arange(len(S))[::-1]
    ax.barh(y, S.mean_test_min, height=0.55, color=GOOD)
    for yi, r in zip(y, S.itertuples()):
        ax.text(r.mean_test_min + 3, yi, f"{r.mean_test_min:.0f} min   escapes {r.escapes}, overkill {r.overkill}", va="center", color=INK, fontsize=12.5)
    ax.set_yticks(y); ax.set_yticklabels(S.policy, color=INK); ax.set_xlim(0, 262); ax.set_xlabel("Mean time on test per device (minutes)")
    ax.grid(axis="y", visible=False); fig.tight_layout(); fig.savefig(os.path.join(FIG, "summary_test_time.png"), dpi=200); plt.close(fig)
    return S

def fig_per_device(pols, cohort):
    pols = [p for p in pols if p[0] != "agent_v2"]
    order = cohort.sort_values(["weak", "t_fail"], ascending=[False, True]).device.tolist()
    fig, axes = plt.subplots(1, len(pols), figsize=(3.4 * len(pols) + 1.2, 6.2 if len(pols) <= 3 else 6.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (_, name, r) in zip(axes, pols):
        r = r.set_index("device").loc[order]
        for i, (dev, x) in enumerate(r.iterrows()):
            yi = len(order) - 1 - i
            ax.barh(yi, x.stop_min, height=0.6, color=WEAK if x.weak else GOOD)
            tag = "ESCAPE" if x.escape else ("OVERKILL" if x.overkill else "")
            if tag: ax.text(x.stop_min + 4, yi, tag, va="center", fontsize=10.5 if len(pols) <= 3 else 12, color=INK, fontweight="bold")
        ax.set_title(SHORT.get(name, name) if len(pols) > 3 else name, fontsize=12.5 if len(pols) <= 3 else 14, color=INK); ax.set_xlim(0, 235); ax.set_xticks([0, 60, 120, 180]); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Minutes on test")
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([f"dev {d}" for d in order[::-1]], color=INK, fontsize=11)
    h = [plt.Rectangle((0, 0), 1, 1, color=WEAK, label="Weak device"), plt.Rectangle((0, 0), 1, 1, color=GOOD, label="Good device")]
    fig.legend(handles=h, frameon=False, loc="upper right", ncol=2, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(FIG, "per_device_stop_time.png"), dpi=200); plt.close(fig)

def fig_replay(A, cohort, device, policy_key, name):
    f = os.path.join(RES, f"decisions_{policy_key}.csv")
    if not os.path.exists(f): return
    r = pd.read_csv(f).set_index("device").loc[device]; c = cohort.set_index("device").loc[device]
    g = core.device_series(A, device); s = g[(g.stress == 1) & (g.t <= min(c.t_fail + 5, 200))]
    fig, ax = plt.subplots(figsize=(6.6, 4.7))
    seen = s[s.t <= r.stop_min]; later = s[s.t > r.stop_min]
    ax.plot(later.t, later.dR * 1000, ".", color="#C9C9C9", ms=6, label="Not seen by the policy")
    ax.plot(seen.t, seen.dR * 1000, ".", color=WEAK if c.weak else GOOD, ms=7, label="Measured up to the stop")
    ax.axhline(50, color=INK, lw=1, ls="--"); ax.axvline(r.stop_min, color=INK, lw=1.5)
    ax.text(r.stop_min - 3, 62, f"{r.verdict} at {r.stop_min:.0f} min", color=INK, fontsize=13, ha="right")
    ax.set_xlim(0, 200); ax.set_ylim(-10, 70); ax.set_xlabel("Stress time (minutes)"); ax.set_ylabel("ΔR (mΩ)")
    ax.legend(frameon=False, loc="lower right", fontsize=11.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"replay_dev{device}_{policy_key}.png"), dpi=200); plt.close(fig)

def main():
    os.makedirs(FIG, exist_ok=True)
    A = core.load_minutes(); cohort = pd.read_csv(os.path.join(RES, "cohort.csv")); pols = available()
    fig_drift(A, cohort); S = fig_summary(pols); fig_per_device(pols, cohort)
    best = "agent" if any(k == "agent" for k, _, _ in pols) else "threshold"
    for dev in (35, 24, 33): fig_replay(A, cohort, dev, best, dict(LABELS)[best])
    S.to_csv(os.path.join(RES, "summary.csv"), index=False)
    print(S.to_string(index=False))

if __name__ == "__main__":
    main()
