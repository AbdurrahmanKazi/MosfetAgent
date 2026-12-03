"""Shared definitions: cohort, drift signal, failure time, checkpoint features, and the test-outcome simulator.

Everything a policy sees at a checkpoint is computed from stress minutes at or before that checkpoint.
"""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(HERE, "data", "device_minutes.csv")

FAIL_DELTA_OHM = 0.05      # parametric failure limit on the temperature-corrected rise in R_DS(on) (Celaya et al., 2011)
TEST_MINUTES = 180         # D: length of the fixed-duration reference test, in stress minutes
FIRST_CHECK, CHECK_STEP = 30, 15
CHECKPOINTS = list(range(FIRST_CHECK, TEST_MINUTES, CHECK_STEP))   # 30, 45, ..., 165
BASE_WINDOW = (5, 20)      # stress minutes used for each device's own baseline resistance
MIN_OBSERVED = TEST_MINUTES  # a device with no failure must have been observed for at least D to be labelled
COST_OVERKILL = 2.0        # a good device rejected costs as much as two full tests
COST_ESCAPE = 10.0         # a weak device passed costs as much as ten full tests

FEATURES = ["t", "setpoint", "dR", "dR_max", "slope30", "slope15", "accel", "noise", "self_heat_d", "grad_d"]

def load_minutes(path=DATA_CSV):
    return pd.read_csv(path)

def device_series(A, device):
    """Stress-minute series for one device with the drift signal dR (ohm) added."""
    g = A[(A.device == device)].sort_values("t").reset_index(drop=True)
    s = g[g.stress == 1]
    base_rows = s[(s.t >= BASE_WINDOW[0]) & (s.t < BASE_WINDOW[1])]
    if len(base_rows) < 5:
        return None
    base = base_rows.R_ref.median()
    g = g.assign(dR=g.R_ref - base, base=base,
                 grad=g.t_flange - g.t_package)
    g["self_heat0"] = base_rows.self_heat_v.median()
    g["grad0"] = (base_rows.t_flange - base_rows.t_package).median()
    return g

def failure_time(g):
    """Return (t_fail, kind). kind is 'parametric', 'thermal event' or None (no failure observed).

    parametric    first stress minute from which the 5-minute median of dR stays at or above FAIL_DELTA_OHM
                  for 5 consecutive stress minutes.
    thermal event first loss of thermal regulation inside a run: 3 or more consecutive non-stress minutes
                  that are followed by further stress minutes in the same run (a planned end of run is not).
    """
    s = g[g.stress == 1]
    med = s.dR.rolling(5, min_periods=3).median()
    above = (med >= FAIL_DELTA_OHM).astype(int)
    sustained = above.rolling(5).sum().shift(-4) == 5
    t_par = float(s.t[sustained.fillna(False).values].iloc[0]) if sustained.fillna(False).any() else np.inf
    t_evt = np.inf
    for _, r in g.groupby("run"):
        st = r.stress.values; tt = r.t.values
        last = np.flatnonzero(st == 1)[-1]
        i = 0
        while i < last:
            if st[i] == 0:
                j = i
                while j < len(st) and st[j] == 0: j += 1
                if j - i >= 3 and j <= last and tt[i] > BASE_WINDOW[1]:
                    t_evt = min(t_evt, float(tt[i])); break
                i = j
            else:
                i += 1
        if np.isfinite(t_evt): break
    if not np.isfinite(min(t_par, t_evt)):
        return np.inf, None
    return (t_par, "parametric") if t_par <= t_evt else (t_evt, "thermal event")

def build_cohort(A):
    """One row per usable device: failure time, label and why other devices are left out."""
    rows, excluded = [], []
    for dev in sorted(A.device.unique()):
        g = device_series(A, dev)
        if g is None:
            excluded.append((dev, "fewer than 5 baseline stress minutes")); continue
        s = g[g.stress == 1]
        observed = float(s.t.max())
        t_fail, kind = failure_time(g)
        sp = float(s.setpoint.round().mode().iloc[0])
        if sp > 255:
            excluded.append((dev, "setpoint above 255 C (early range-finding run)")); continue
        if (s.setpoint.round() == s.setpoint.round().mode().iloc[0]).mean() < 0.95:
            excluded.append((dev, "setpoint not constant during stress (stepped runs are used to calibrate the temperature coefficient)")); continue
        if min(t_fail, observed) < FIRST_CHECK:
            excluded.append((dev, "under 30 stress minutes before failure or end of data")); continue
        if not np.isfinite(t_fail) and observed < MIN_OBSERVED:
            excluded.append((dev, f"stopped at {observed:.0f} min with no failure, outcome at {TEST_MINUTES} min unknown")); continue
        rows.append(dict(device=dev, setpoint=sp, runs=int(g.run.nunique()), observed_min=observed,
                         t_fail=t_fail, fail_kind=kind or "none observed", base_R=float(g.base.iloc[0]),
                         weak=int(t_fail < TEST_MINUTES)))
    return pd.DataFrame(rows), pd.DataFrame(excluded, columns=["device", "reason"])

def _slope(t, y):
    if len(t) < 5: return 0.0
    return float(np.polyfit(t, y, 1)[0] * 60.0)      # ohm per hour

def features_at(g, t_now):
    """Features from stress minutes with t <= t_now. Returns None if the device is no longer on test."""
    s = g[(g.stress == 1) & (g.t <= t_now)]
    if len(s) < 15: return None
    w5 = s[s.t > t_now - 5]; w15 = s[s.t > t_now - 15]; w30 = s[s.t > t_now - 30]
    p15 = s[(s.t > t_now - 30) & (s.t <= t_now - 15)]
    if len(w5) == 0: return None
    resid = w30.dR - np.polyval(np.polyfit(w30.t, w30.dR, 1), w30.t) if len(w30) >= 5 else pd.Series([0.0])
    return dict(t=float(t_now), setpoint=float(w5.setpoint.median()), dR=float(w5.dR.median()), dR_max=float(s.dR.rolling(5, min_periods=3).median().max()),
                slope30=_slope(w30.t.values, w30.dR.values), slope15=_slope(w15.t.values, w15.dR.values),
                accel=_slope(w15.t.values, w15.dR.values) - _slope(p15.t.values, p15.dR.values),
                noise=float(np.median(np.abs(resid - np.median(resid))) * 1.4826),
                self_heat_d=float(w5.self_heat_v.median() - s.self_heat0.iloc[0]),
                grad_d=float(w5.grad.median() - s.grad0.iloc[0]))

def checkpoint_table(A, cohort):
    """All (device, checkpoint) rows at which the device is still on test."""
    rows = []
    for c in cohort.itertuples():
        g = device_series(A, c.device)
        for t in CHECKPOINTS:
            if t >= c.t_fail: break
            f = features_at(g, t)
            if f is None: continue
            f.update(device=c.device, weak=c.weak, t_fail=c.t_fail)
            rows.append(f)
    return pd.DataFrame(rows)

def project_crossing(g, t_now, window=45):
    """Exponential-trend extrapolation of dR to the failure limit (the empirical model form used by NASA).

    Fits dR(t) = a + b*exp(c*t) is ill-posed on short windows, so this uses the simpler log-linear growth of the
    positive drift: ln(dR - floor) linear in t over the last `window` minutes. Returns minutes until dR reaches
    FAIL_DELTA_OHM (0 if already there, inf if the drift is flat or falling) and a linear-extrapolation figure.
    """
    s = g[(g.stress == 1) & (g.t <= t_now) & (g.t > t_now - window)]
    if len(s) < 10: return dict(exp_minutes_to_limit=float("inf"), linear_minutes_to_limit=float("inf"))
    now = float(s.dR.tail(5).median())
    if now >= FAIL_DELTA_OHM: return dict(exp_minutes_to_limit=0.0, linear_minutes_to_limit=0.0)
    m = np.polyfit(s.t, s.dR, 1)[0]
    lin = (FAIL_DELTA_OHM - now) / m if m > 1e-6 else float("inf")
    y = s.dR - min(0.0, s.dR.min()) + 0.002
    c = np.polyfit(s.t, np.log(y), 1)[0]
    if c > 1e-4:
        y_now = max(now - min(0.0, s.dR.min()) + 0.002, 1e-4); y_lim = FAIL_DELTA_OHM - min(0.0, s.dR.min()) + 0.002
        ex = float(np.log(y_lim / y_now) / c)
    else:
        ex = float("inf")
    return dict(exp_minutes_to_limit=round(ex, 1), linear_minutes_to_limit=round(float(lin), 1))

def simulate(decide, cohort, A=None, series=None):
    """Run a policy over every device. decide(device, t) -> 'pass' | 'flag' | 'continue' (optionally with a reason).

    The test ends at the first of: the policy stops it, the device fails (it is then rejected, as in the
    fixed-duration test), or TEST_MINUTES is reached (the device passes).
    """
    out = []
    for c in cohort.itertuples():
        stop, verdict, how = None, None, None
        for t in CHECKPOINTS:
            if t >= c.t_fail: break
            d = decide(c.device, t)
            d = d[0] if isinstance(d, tuple) else d
            if d in ("pass", "flag"):
                stop, verdict, how = float(t), d, "early stop"; break
        if stop is None:
            if c.t_fail < TEST_MINUTES: stop, verdict, how = float(c.t_fail), "flag", "failed on test"
            else: stop, verdict, how = float(TEST_MINUTES), "pass", "ran full test"
        out.append(dict(device=c.device, weak=c.weak, t_fail=c.t_fail, stop_min=stop, verdict=verdict, how=how,
                        escape=int(c.weak == 1 and verdict == "pass"), overkill=int(c.weak == 0 and verdict == "flag")))
    return pd.DataFrame(out)

def cost(res):
    """Mean cost per device in units of one full test: time on test + overkill and escape penalties."""
    return float((res.stop_min / TEST_MINUTES + COST_OVERKILL * res.overkill + COST_ESCAPE * res.escape).mean())

def summarize(res, name):
    ref = np.minimum(res.t_fail, TEST_MINUTES)
    return dict(policy=name, devices=len(res), mean_test_min=round(res.stop_min.mean(), 1),
                saved_pct=round(100 * (1 - res.stop_min.sum() / ref.sum()), 1),
                escapes=int(res.escape.sum()), overkill=int(res.overkill.sum()), cost=round(cost(res), 3),
                weak=int(res.weak.sum()), good=int((1 - res.weak).sum()))
