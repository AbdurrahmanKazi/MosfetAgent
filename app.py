"""Gradio demo: replay a device's stress test checkpoint by checkpoint and show each policy's decision.

Decisions are read from results/ (they were logged during evaluation), so the demo needs no API key.
Run:  python app.py
"""
# Hugging Face free Spaces run on ZeroGPU, which requires one @spaces.GPU function. The demo itself needs no GPU.
try:
    import spaces

    @spaces.GPU
    def _zero_gpu_placeholder():
        return None
except ImportError:
    pass

import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src"))
import core, policies

RES = os.path.join(HERE, "results")
A = core.load_minutes(); COHORT = pd.read_csv(os.path.join(RES, "cohort.csv")); CK = pd.read_csv(os.path.join(RES, "checkpoints.csv"))
FOLDS = json.load(open(os.path.join(RES, "fold_models.json")))
POLICY_FILES = {"Threshold rule": "threshold", "Classifier with cutoffs": "classifier", "LLM agent": "agent", "LLM agent, classifier tool only": "agent_control", "LLM agent v2, with rule tool": "agent_v2"}
POLICIES = [n for n, k in POLICY_FILES.items() if os.path.exists(os.path.join(RES, f"decisions_{k}.csv"))]
AGENT_LOG = {}
for tag in ("agent", "agent_control", "agent_v2"):
    f = os.path.join(RES, f"{tag}_log.jsonl")
    if os.path.exists(f):
        for line in open(f):
            r = json.loads(line); AGENT_LOG[(tag, r["device"], r["t"])] = r

def decision_at(policy, device, t):
    """(decision, reason) the policy logged or would make at this checkpoint, from held-out fold settings."""
    key = POLICY_FILES[policy]; row = CK[(CK.device == device) & (CK.t == t)]
    if row.empty: return None, ""
    row = row.iloc[0]; f = FOLDS[str(int(device))]
    if key == "threshold":
        p = f["rule"]
        if row.dR >= p["x_flag"]: return "flag", f"ΔR {1000*row.dR:.1f} mΩ is at or above the flag level {1000*p['x_flag']:.0f} mΩ"
        if t >= p["t_pass"] and row.dR <= p["y_pass"]: return "pass", f"minute {t} ≥ {p['t_pass']} and ΔR {1000*row.dR:.1f} mΩ ≤ {1000*p['y_pass']:.0f} mΩ"
        return "continue", f"ΔR {1000*row.dR:.1f} mΩ is between the pass and flag levels"
    if key == "classifier":
        c = f["cutoffs"]
        if row.p_weak >= c["hi"]: return "flag", f"P(weak) {row.p_weak:.2f} ≥ {c['hi']}"
        if row.p_weak <= c["lo"] and t >= c["t_min"]: return "pass", f"P(weak) {row.p_weak:.2f} ≤ {c['lo']}"
        return "continue", f"P(weak) {row.p_weak:.2f} is between the cutoffs {c['lo']} and {c['hi']}"
    r = AGENT_LOG.get((key, int(device), int(t)))
    return (r["decision"], r["reason"]) if r else (None, "")

def replay(device_label, policy, minute):
    device = int(str(device_label).split()[1]); c = COHORT.set_index("device").loc[device]
    g = core.device_series(A, device); s = g[g.stress == 1]
    rows, stop, verdict = [], None, None
    for t in core.CHECKPOINTS:
        if t > minute or t >= c.t_fail: break
        d, why = decision_at(policy, device, t)
        if d is None: break
        rows.append([t, d, why])
        if d in ("pass", "flag"): stop, verdict = t, d; break
    shown = s[s.t <= (stop if stop else minute)]
    shown = shown[shown.t <= c.t_fail]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(shown.t, shown.dR * 1000, ".", color="#1F5FA8", ms=6)
    ax.axhline(1000 * core.FAIL_DELTA_OHM, color="#1A1A1A", lw=1, ls="--"); ax.text(2, 52, "failure limit 50 mΩ", fontsize=10)
    for t, d, _ in rows: ax.axvline(t, color="#C77F00" if d != "continue" else "#D0D0D0", lw=1.5 if d != "continue" else 0.8)
    ax.set_xlim(0, core.TEST_MINUTES + 5); ax.set_ylim(-15, 70); ax.set_xlabel("Stress time (minutes)"); ax.set_ylabel("ΔR (mΩ)")
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    truth = "WEAK" if c.weak else "GOOD"
    if stop:
        status = f"**{policy} stopped the test at minute {stop}: {verdict.upper()}.**"
        if minute >= stop:
            ok = (verdict == "flag") == bool(c.weak)
            fail = "no failure observed" if not np.isfinite(c.t_fail) else f"failed at minute {c.t_fail:.0f} ({c.fail_kind})"
            status += f"\n\nGround truth from the full record: {truth} ({fail}). The early decision was {'correct' if ok else ('an ESCAPE' if c.weak else 'an OVERKILL')}. Test time saved against the fixed test: {min(c.t_fail, core.TEST_MINUTES) - stop:.0f} minutes."
    elif minute >= c.t_fail:
        status = f"**The device failed on test at minute {c.t_fail:.0f} ({c.fail_kind}) before {policy} stopped it.** It is rejected, as in the fixed test."
    else:
        status = f"Test running. Setpoint {c.setpoint:.0f} °C, baseline R_DS(on) {c.base_R:.3f} Ω. Move the slider to advance."
    table = pd.DataFrame(rows, columns=["Checkpoint (min)", "Decision", "Reason"])
    plt.close(fig)
    return fig, status, table

with gr.Blocks(title="Early stopping of power MOSFET stress tests") as demo:
    gr.Markdown("# Early stopping of power MOSFET reliability tests\nReplay of NASA thermal-overstress runs (IRF520N). Pick a device and a policy, then advance the stress clock. "
                "The policy sees only data to the left of the clock. Valid range: constant case-temperature setpoints of 200 to 250 °C, 180-minute reference test, ΔR limit 50 mΩ.")
    with gr.Row():
        dev = gr.Dropdown([f"Device {d} ({s:.0f} °C)" for d, s in zip(COHORT.device, COHORT.setpoint)], value=f"Device {COHORT.device.iloc[0]} ({COHORT.setpoint.iloc[0]:.0f} °C)", label="Device")
        pol = gr.Dropdown(POLICIES, value=POLICIES[-1] if "LLM agent" not in POLICIES else "LLM agent", label="Policy")
        minute = gr.Slider(30, core.TEST_MINUTES, value=30, step=15, label="Stress clock (minutes)")
    plot = gr.Plot(label="Rise in on-resistance"); status = gr.Markdown(); table = gr.Dataframe(label="Decisions so far", wrap=True)
    for w in (dev, pol, minute): w.change(replay, [dev, pol, minute], [plot, status, table])
    demo.load(replay, [dev, pol, minute], [plot, status, table])

if __name__ == "__main__":
    demo.launch()
