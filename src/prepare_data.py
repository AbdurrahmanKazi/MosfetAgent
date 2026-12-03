"""Stage 2 of data preparation: per-waveform summaries (reduced/*.npz) -> one row per device per stress minute.

Input  : reduced/Test_<device>_run_<run>.npz written by src/reduce_raw.py from the raw NASA .mat files.
Output : data/device_minutes.csv  (the only data file the rest of the project needs)

Definitions
  on-state      a captured waveform counts as conducting when the on-window drain current exceeds the
                off-window reading by more than 1.5 A (the temperature controller gates the PWM on and off).
  R             R_DS(on) = median on-window V_DS / median on-window I_D, per waveform, then median per minute.
  stress minute a minute in which the device conducts and the flange (case) temperature is within 6 C of a
                controller setpoint of at least 200 C. Warm-up ramps and cool-downs are not stress minutes.
  R_ref         R corrected to a 230 C case temperature with one linear coefficient K_TEMP (ohm per C).
  t             stress clock in minutes: wall-clock minutes since the first stress minute of a run, with the
                runs of one device joined end to end.
"""
import glob, os, re, sys
import numpy as np, pandas as pd

T_REF = 230.0          # reference case temperature, C
MIN_SETPOINT = 200.0   # only setpoints at or above this are thermal-overstress conditions
SETTLE_BAND = 6.0      # C, |T_flange - setpoint| allowed in a stress minute
COND_DELTA_A = 1.5     # A, on-window minus off-window current for a conducting waveform
STAIRCASE = [8, 9, 11, 12, 14]   # devices with 250/240/230/220 C calibration steps before aging at 210 C

def run_minutes(path):
    d = np.load(path); T, S, P = d["T"], d["S"], d["P"]
    if len(T) < 50 or len(S) < 50 or len(P) < 5:
        return None
    t0 = np.nanmin(S[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = (T[:, 4] - T[:, 7]) > COND_DELTA_A
        w = pd.DataFrame({
            "minute": np.floor((T[:, 0] - t0) * 1440.0),
            "R": np.where(cond, T[:, 3] / T[:, 4], np.nan),
            "vds_on": np.where(cond, T[:, 3], np.nan),
            "id_on": np.where(cond, T[:, 4], np.nan),
            "self_heat_v": np.where(cond, T[:, 9] - T[:, 8], np.nan),
            "cond": cond.astype(float)})
    g = w.groupby("minute").agg(R=("R", "median"), vds_on=("vds_on", "median"), id_on=("id_on", "median"),
                                self_heat_v=("self_heat_v", "median"), duty=("cond", "mean"), n_wave=("cond", "size"))
    s = pd.DataFrame({"minute": np.floor((S[:, 0] - t0) * 1440.0), "t_flange": S[:, 5], "t_package": S[:, 2]}).groupby("minute").median()
    p = pd.DataFrame({"minute": np.floor((P[:, 0] - t0) * 1440.0), "setpoint": P[:, 2]}).groupby("minute").median()
    out = g.join(s, how="outer").join(p, how="left").reset_index()
    out["setpoint"] = out["setpoint"].ffill()
    out["epoch0"] = t0
    return out

def temperature_coefficient(runs):
    """Linear dR/dT from the calibration steps (runs 1-4) of the staircase devices, device mean removed."""
    rows = []
    for dev in STAIRCASE:
        for run in (1, 2, 3, 4):
            g = runs.get((dev, run))
            if g is None: continue
            g = g.dropna(subset=["R", "t_flange"]).tail(12).head(10)
            rows.append((dev, g.R.median(), g.t_flange.median()))
    c = pd.DataFrame(rows, columns=["dev", "R", "T"])
    rc = c.R - c.groupby("dev").R.transform("mean"); tc = c["T"] - c.groupby("dev")["T"].transform("mean")
    return float((rc * tc).sum() / (tc ** 2).sum())

def build(reduced_dir, out_csv):
    runs = {}
    for f in glob.glob(os.path.join(reduced_dir, "Test_*.npz")):
        m = re.match(r"Test_(\d+)_run_(\d+)\.npz$", os.path.basename(f))
        if not m: continue          # skips the run flagged "error setting up this run" and test_rampup
        g = run_minutes(f)
        if g is not None: runs[(int(m.group(1)), int(m.group(2)))] = g
    k = temperature_coefficient(runs)
    frames = []
    for dev in sorted({d for d, _ in runs}):
        offset = 0.0
        for run in sorted(r for d, r in runs if d == dev):
            g = runs[(dev, run)].copy()
            ok = g.R.notna() & (g.setpoint >= MIN_SETPOINT) & ((g.t_flange - g.setpoint).abs() <= SETTLE_BAND)
            if ok.sum() < 10: continue
            first = g.minute[ok].iloc[0]
            g = g[g.minute >= first].copy()
            g["stress"] = ok[g.index].astype(int)
            g["t"] = offset + (g.minute - first)
            g["R_ref"] = g.R - k * (g.t_flange - T_REF)
            g["device"] = dev; g["run"] = run
            offset = g.t.max() + 1
            frames.append(g)
    A = pd.concat(frames, ignore_index=True)
    cols = ["device", "run", "t", "stress", "R", "R_ref", "vds_on", "id_on", "self_heat_v", "duty", "n_wave", "t_flange", "t_package", "setpoint"]
    A = A[cols].round({"R": 5, "R_ref": 5, "vds_on": 4, "id_on": 4, "self_heat_v": 4, "duty": 3, "t_flange": 2, "t_package": 2})
    A.to_csv(out_csv, index=False)
    with open(os.path.join(os.path.dirname(out_csv), "temperature_coefficient.txt"), "w") as fh:
        fh.write(f"{k:.6f}\n")
    return A, k

if __name__ == "__main__":
    red = sys.argv[1] if len(sys.argv) > 1 else "reduced"
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("data", "device_minutes.csv")
    A, k = build(red, out)
    print(f"temperature coefficient {k:.5f} ohm/C; {A.device.nunique()} devices, {len(A)} rows -> {out}")
    print(A.groupby("device").agg(runs=("run", "nunique"), minutes=("t", "max"), stress_minutes=("stress", "sum"),
                                  setpoint=("setpoint", "median")).to_string())
