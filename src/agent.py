"""LLM agent that acts as the reliability test engineer.

At every checkpoint the agent is given the test specification and a set of tools. It calls the tools it wants,
then must call submit_decision with pass, flag or continue and a one-line reason. Every tool answers from data
at or before the checkpoint; the classifier and the reference devices come from the training fold that excludes
the device on test (leave-one-device-out).

Run (needs ANTHROPIC_API_KEY):
    python src/agent.py                 # full agent, all devices
    python src/agent.py --variant control   # control: same agent, classifier tool only
    python src/agent.py --variant v2        # same prompt, plus the threshold rule and a track-record tool
    python src/agent.py --mock          # offline plumbing test with a scripted stand-in for the model
Results: results/agent_log[_control].jsonl (every checkpoint, tool call and reason) and
         results/decisions_agent[_control].csv. The run resumes from the log if interrupted.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
import core

RES = os.path.join(core.HERE, "results")
MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
MAX_TURNS = 8

SYSTEM = f"""You are a reliability test engineer running a thermal-overstress screen on power MOSFETs (IRF520N, TO-220).
Each device is power-cycled at a fixed case-temperature setpoint. You watch dR: the rise of the on-state resistance
R_DS(on) above the device's own early baseline, corrected to a common case temperature, in ohms.

Specification
- The reference test lasts {core.TEST_MINUTES} stress minutes. A device is WEAK if it fails before {core.TEST_MINUTES} minutes, otherwise GOOD.
- A device fails when dR stays at or above {core.FAIL_DELTA_OHM} ohm, or when it loses thermal regulation (thermal runaway, latch-up).
  Some devices fail suddenly with little or no drift beforehand.
- You are called at a checkpoint every {core.CHECK_STEP} minutes from minute {core.FIRST_CHECK}. Choose one:
    pass      stop the test now and ship the device as good
    flag      stop the test now and reject the device as weak
    continue  keep testing until the next checkpoint
- Costs, in units of one full test: time on test counts as minutes/{core.TEST_MINUTES}; rejecting a GOOD device costs {core.COST_OVERKILL:g};
  passing a WEAK device costs {core.COST_ESCAPE:g}. Minimise the expected total cost.

Use the tools to look at the evidence before you decide. Everything you can see was measured at or before the
current checkpoint. Finish by calling submit_decision exactly once, with a reason of one sentence that names
the evidence you relied on."""

TOOLS_FULL = [
    dict(name="get_drift_history", description="dR in milliohms sampled every 5 stress minutes from the start of the test to now, plus the current drift features (slopes in milliohm per hour, noise, change in in-pulse self-heating and in the flange-to-package temperature gradient).",
         input_schema=dict(type="object", properties={}, required=[])),
    dict(name="classifier_probability", description="P(weak) from a logistic-regression classifier trained on other devices (this device was held out), with the stop cutoffs that worked best on those devices.",
         input_schema=dict(type="object", properties={}, required=[])),
    dict(name="project_time_to_limit", description="Extrapolates the recent drift to the 0.05 ohm failure limit with an exponential and a linear trend. Returns minutes from now until the limit, or 'none' if the drift is flat or falling.",
         input_schema=dict(type="object", properties=dict(window_minutes=dict(type="integer", description="How many recent minutes to fit, 20 to 90.")), required=[])),
    dict(name="compare_to_reference_devices", description="For every other device in the training set: its setpoint, its dR and 30-minute slope at this same elapsed time, and what eventually happened to it (failure minute and kind, weak or good).",
         input_schema=dict(type="object", properties={}, required=[])),
]
SUBMIT = dict(name="submit_decision", description="Record the decision for this checkpoint. Call exactly once, last.",
              input_schema=dict(type="object", properties=dict(
                  decision=dict(type="string", enum=["pass", "flag", "continue"]),
                  confidence=dict(type="number", description="0 to 1"),
                  reason=dict(type="string", description="One sentence naming the evidence.")), required=["decision", "confidence", "reason"]))

TOOLS_V2 = TOOLS_FULL + [
    dict(name="threshold_rule", description="The engineering threshold rule with levels tuned on other devices (this device was held out): flag when dR reaches the flag level, pass once the minute and dR meet the pass condition. Returns the levels and what the rule says at this checkpoint.",
         input_schema=dict(type="object", properties={}, required=[])),
    dict(name="policy_track_record", description="How the fixed test, the threshold rule and the classifier each performed on the other devices (this device was held out): mean minutes on test, escapes, overkill and cost.",
         input_schema=dict(type="object", properties={}, required=[])),
]
TAGS = dict(full="agent", control="agent_control", v2="agent_v2")

def tools_for(variant):
    if variant == "control":
        return [TOOLS_FULL[1], SUBMIT]
    if variant == "v2":
        return TOOLS_V2 + [SUBMIT]
    return TOOLS_FULL + [SUBMIT]

class Bench:
    """Everything the tools can answer, restricted to data at or before the checkpoint."""
    def __init__(self):
        self.A = core.load_minutes()
        self.cohort = pd.read_csv(os.path.join(RES, "cohort.csv"))
        self.ck = pd.read_csv(os.path.join(RES, "checkpoints.csv"))
        self.folds = json.load(open(os.path.join(RES, "fold_models.json")))
        self.series = {d: core.device_series(self.A, d) for d in self.cohort.device}

    def call(self, name, args, device, t):
        g = self.series[device]
        if name == "get_drift_history":
            s = g[(g.stress == 1) & (g.t <= t)]
            hist = [[int(m), round(1000 * float(s[(s.t > m - 5) & (s.t <= m)].dR.median()), 1)] for m in range(5, int(t) + 1, 5) if len(s[(s.t > m - 5) & (s.t <= m)])]
            f = core.features_at(g, t)
            feat = dict(dR_now_mohm=round(1000 * f["dR"], 1), dR_max_mohm=round(1000 * f["dR_max"], 1),
                        slope_last30_mohm_per_h=round(1000 * f["slope30"], 1), slope_last15_mohm_per_h=round(1000 * f["slope15"], 1),
                        slope_change_mohm_per_h=round(1000 * f["accel"], 1), noise_mohm=round(1000 * f["noise"], 2),
                        self_heating_change_V=round(f["self_heat_d"], 4), flange_minus_package_change_C=round(f["grad_d"], 2))
            return dict(minute_and_dR_mohm=hist, features=feat)
        if name == "classifier_probability":
            r = self.ck[(self.ck.device == device) & (self.ck.t == t)]
            c = self.folds[str(int(device))]["cutoffs"]
            return dict(p_weak=round(float(r.p_weak.iloc[0]), 3), tuned_cutoffs=dict(flag_at_or_above=c["hi"], pass_at_or_below=c["lo"], earliest_pass_minute=c["t_min"]))
        if name == "threshold_rule":
            r = self.ck[(self.ck.device == device) & (self.ck.t == t)]; p = self.folds[str(int(device))]["rule"]; d = float(r.dR.iloc[0])
            says = "flag" if d >= p["x_flag"] else "pass" if (t >= p["t_pass"] and d <= p["y_pass"]) else "continue"
            return dict(flag_when_dR_mohm_at_or_above=1000 * p["x_flag"], pass_when_minute_at_least=p["t_pass"], and_dR_mohm_at_or_below=1000 * p["y_pass"],
                        dR_now_mohm=round(1000 * d, 1), rule_says=says)
        if name == "policy_track_record":
            return dict(on_training_devices=self.folds[str(int(device))]["track"],
                        note="The rule's levels were tuned on these same devices, so its record is optimistic. The classifier's record uses probabilities from models that did not see each device.")
        if name == "project_time_to_limit":
            w = int(min(90, max(20, args.get("window_minutes", 45) or 45)))
            p = core.project_crossing(g, t, w)
            fmt = lambda v: "none" if not np.isfinite(v) else v
            return dict(window_minutes=w, exponential_minutes_to_limit=fmt(p["exp_minutes_to_limit"]), linear_minutes_to_limit=fmt(p["linear_minutes_to_limit"]),
                        minutes_left_in_reference_test=core.TEST_MINUTES - int(t))
        if name == "compare_to_reference_devices":
            out = []
            for c in self.cohort.itertuples():
                if c.device == device: continue
                r = self.ck[(self.ck.device == c.device) & (self.ck.t == t)]
                at = dict(dR_mohm=round(1000 * float(r.dR.iloc[0]), 1), slope_last30_mohm_per_h=round(1000 * float(r.slope30.iloc[0]), 1)) if len(r) else "already failed by this minute"
                out.append(dict(setpoint_C=c.setpoint, at_this_minute=at, outcome="weak" if c.weak else "good",
                                failure_minute=None if not np.isfinite(c.t_fail) else c.t_fail, failure_kind=c.fail_kind))
            return dict(reference_devices=out)
        return dict(error=f"unknown tool {name}")

def checkpoint_message(device, t, setpoint, history):
    msg = f"Device on test at a {setpoint:.0f} C case-temperature setpoint. Checkpoint at stress minute {int(t)} of {core.TEST_MINUTES}."
    if history:
        msg += "\nYour earlier checkpoints for this device:\n" + "\n".join(f"- minute {h['t']}: {h['decision']} ({h['reason']})" for h in history)
    return msg + "\nDecide: pass, flag or continue."

# ------------------------------------------------------------------ model backends
class ClaudeBackend:
    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()
    def turn(self, messages, tools):
        for attempt in range(6):
            try:
                r = self.client.messages.create(model=MODEL, max_tokens=1024, system=SYSTEM, tools=tools, messages=messages)
                return [b.model_dump() for b in r.content], dict(input=r.usage.input_tokens, output=r.usage.output_tokens)
            except Exception as e:      # rate limits and transient errors: back off and retry
                if attempt == 5 or type(e).__name__ in ("AuthenticationError", "NotFoundError", "BadRequestError", "PermissionDeniedError"): raise
                time.sleep(2 ** attempt * 2)

class MockBackend:
    """Scripted stand-in used only to test the tool loop offline. It is not a model and its output is not a result."""
    def turn(self, messages, tools):
        names = [t["name"] for t in tools]
        seen = [b for m in messages if m["role"] == "user" and isinstance(m["content"], list) for b in m["content"] if b.get("type") == "tool_result"]
        order = [n for n in ("classifier_probability", "project_time_to_limit") if n in names]
        if len(seen) < len(order):
            return [dict(type="tool_use", id=f"mock_{len(seen)}", name=order[len(seen)], input={})], dict(input=0, output=0)
        p = json.loads(seen[0]["content"])
        d = "flag" if p["p_weak"] >= p["tuned_cutoffs"]["flag_at_or_above"] else "continue"
        return [dict(type="tool_use", id="mock_submit", name="submit_decision", input=dict(decision=d, confidence=0.5, reason="mock backend, plumbing test only"))], dict(input=0, output=0)

def decide_checkpoint(backend, bench, device, t, setpoint, history, variant):
    tools = tools_for(variant)
    messages = [dict(role="user", content=checkpoint_message(device, t, setpoint, history))]
    calls, usage = [], dict(input=0, output=0)
    for _ in range(MAX_TURNS):
        content, u = backend.turn(messages, tools)
        usage = {k: usage[k] + u[k] for k in usage}
        uses = [b for b in content if b.get("type") == "tool_use"]
        if not uses:
            messages += [dict(role="assistant", content=content), dict(role="user", content="Call submit_decision to record your decision.")]
            continue
        results = []
        for b in uses:
            if b["name"] == "submit_decision":
                d = b["input"]
                if d.get("decision") in ("pass", "flag", "continue"):
                    return dict(decision=d["decision"], confidence=float(d.get("confidence", 0.5)), reason=str(d.get("reason", ""))[:400], tool_calls=calls, usage=usage)
                results.append(dict(type="tool_result", tool_use_id=b["id"], content="decision must be pass, flag or continue", is_error=True)); continue
            out = bench.call(b["name"], b.get("input") or {}, device, t)
            calls.append(dict(tool=b["name"], input=b.get("input") or {}, output=out))
            results.append(dict(type="tool_result", tool_use_id=b["id"], content=json.dumps(out)))
        messages += [dict(role="assistant", content=content), dict(role="user", content=results)]
    return dict(decision="continue", confidence=0.0, reason="no decision within the turn limit, test continues", tool_calls=calls, usage=usage)

def run(variant="full", mock=False, devices=None):
    bench = Bench()
    tag = TAGS[variant]
    out_dir = os.path.join(RES, "mock") if mock else RES
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"{tag}_log.jsonl")
    done = {}
    if os.path.exists(log_path):
        for line in open(log_path):
            r = json.loads(line); done[(r["device"], r["t"])] = r
    backend = MockBackend() if mock else ClaudeBackend()
    cohort = bench.cohort if devices is None else bench.cohort[bench.cohort.device.isin(devices)]
    tokens = dict(input=0, output=0)
    with open(log_path, "a") as log:
        for c in cohort.itertuples():
            history = []
            for t in core.CHECKPOINTS:
                if t >= c.t_fail: break
                rec = done.get((int(c.device), int(t)))
                if rec is None:
                    r = decide_checkpoint(backend, bench, c.device, float(t), c.setpoint, history, variant)
                    rec = dict(device=int(c.device), t=int(t), variant=variant, model="mock" if mock else MODEL, **r)
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    tokens = {k: tokens[k] + r["usage"][k] for k in tokens}
                print(f"device {c.device:>2} minute {t:>3}: {rec['decision']:<8} {rec['reason'][:110]}", flush=True)
                history.append(dict(t=int(t), decision=rec["decision"], reason=rec["reason"]))
                if rec["decision"] in ("pass", "flag"): break
    logged = {}
    for line in open(log_path):
        r = json.loads(line); logged[(r["device"], r["t"])] = r["decision"]
    res = core.simulate(lambda d, t: logged.get((int(d), int(t)), "continue"), cohort)
    res.to_csv(os.path.join(out_dir, f"decisions_{tag}.csv"), index=False)
    print(json.dumps(core.summarize(res, tag)), "\ntokens this run:", tokens)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["full", "control", "v2"], default="full")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--devices", type=int, nargs="*")
    a = ap.parse_args()
    if not a.mock and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY first (see README), or use --mock for an offline plumbing test.")
    run(a.variant, a.mock, a.devices)
