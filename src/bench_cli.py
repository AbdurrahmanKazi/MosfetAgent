"""Command-line gate that lets any LLM agent run the stress test one checkpoint at a time without an API key.

A session is one device under one agent variant. The gate only answers for the current checkpoint, and the next
checkpoint opens only after a decision is submitted, so an agent using it cannot look ahead.

    python src/bench_cli.py create --variant full        # prints one session token per device (operator only)
    python src/bench_cli.py <token> brief                # full instructions for the agent
    python src/bench_cli.py <token> status               # the checkpoint briefing
    python src/bench_cli.py <token> tool <tool_name> [window_minutes]
    python src/bench_cli.py <token> submit <pass|flag|continue> <confidence 0-1> "<one-sentence reason>"
    python src/bench_cli.py finalize --variant full --model "<model name>"   # sessions -> agent_log.jsonl + decisions csv
"""
import json, os, secrets, sys
import numpy as np, pandas as pd
import core, agent

SES = os.path.join(agent.RES, "sessions")

def _load(tok):
    return json.load(open(os.path.join(SES, tok + ".json")))
def _save(tok, s):
    json.dump(s, open(os.path.join(SES, tok + ".json"), "w"))

def _briefing(s):
    t = s["checkpoints"][s["i"]]
    return agent.checkpoint_message(s["device"], t, s["setpoint"], s["history"]).replace("Device on test", "Device on test (identity hidden)")

def create(variant):
    os.makedirs(SES, exist_ok=True)
    cohort = pd.read_csv(os.path.join(agent.RES, "cohort.csv")); out = []
    for c in cohort.itertuples():
        cps = [t for t in core.CHECKPOINTS if t < c.t_fail]
        tok = secrets.token_hex(4)
        _save(tok, dict(device=int(c.device), variant=variant, setpoint=float(c.setpoint), checkpoints=cps, i=0, history=[], calls=[], records=[], done=False,
                        fails_before_end=bool(c.t_fail < core.TEST_MINUTES)))
        out.append(tok)
    print(" ".join(out))

def main(argv):
    if argv[0] == "create": return create(argv[argv.index("--variant") + 1])
    if argv[0] == "finalize": return finalize(argv[argv.index("--variant") + 1], argv[argv.index("--model") + 1])
    tok, cmd = argv[0], argv[1]; s = _load(tok)
    if cmd == "brief":
        me = f"python3 {os.path.abspath(__file__)} {tok}"
        print(agent.SYSTEM.replace("Finish by calling submit_decision exactly once", "At each checkpoint submit exactly one decision") + f"""

HOW TO WORK. You interact with the test ONLY through this one shell command:
  {me} status
  {me} tool <tool_name> [window_minutes]
  {me} submit <pass|flag|continue> <confidence 0-1> "<one-sentence reason>"
Start with status, which lists the tools available. At each checkpoint call the tools you want, then submit once.
After a continue, the command prints the next checkpoint; repeat until it prints TEST ENDED.

STRICT RULES. Run no other shell command. Do not read, list, search or open any file or directory (including this
script, data or results). Do not use any other tool. The evaluation is invalid if you look at anything other than
this command's output. Do not put double quotes inside the reason.

When TEST ENDED appears, stop and reply with one line listing your decision at each minute."""); return
    if s["done"]: print("TEST ENDED. No further action is possible for this device."); return
    t = float(s["checkpoints"][s["i"]]); allowed = [x["name"] for x in agent.tools_for(s["variant"]) if x["name"] != "submit_decision"]
    if cmd == "status":
        print(_briefing(s)); print("Tools available:", ", ".join(allowed))
    elif cmd == "tool":
        name = argv[2]
        if name not in allowed: print("Tool not available. Available:", ", ".join(allowed)); return
        args = dict(window_minutes=int(argv[3])) if len(argv) > 3 else {}
        out = agent.Bench().call(name, args, s["device"], t)
        s["calls"].append(dict(tool=name, input=args, output=out)); _save(tok, s); print(json.dumps(out))
    elif cmd == "submit":
        d = argv[2]
        if d not in ("pass", "flag", "continue"): print("decision must be pass, flag or continue"); return
        rec = dict(device=s["device"], t=int(t), variant=s["variant"], decision=d, confidence=float(argv[3]), reason=" ".join(argv[4:])[:400], tool_calls=s["calls"])
        s["records"].append(rec); s["history"].append(dict(t=int(t), decision=d, reason=rec["reason"])); s["calls"] = []; s["i"] += 1
        if d in ("pass", "flag"):
            s["done"] = True; print(f"Recorded: {d}. TEST ENDED.")
        elif s["i"] >= len(s["checkpoints"]):
            s["done"] = True
            print("Recorded: continue. TEST ENDED. " + ("The device failed on test before the next checkpoint." if s["fails_before_end"] else "The device reached the end of the 180-minute test without failing."))
        else:
            print("Recorded: continue.\n\nNEXT CHECKPOINT\n" + _briefing(s))
        _save(tok, s)

def finalize(variant, model):
    tag = agent.TAGS[variant]; recs = []
    for f in sorted(os.listdir(SES)):
        s = json.load(open(os.path.join(SES, f)))
        if s["variant"] != variant: continue
        if not s["done"]: print("NOT FINISHED:", f, "device", s["device"], "at checkpoint", s["i"], "of", len(s["checkpoints"]))
        recs += [dict(r, model=model, usage=dict(input=0, output=0)) for r in s["records"]]
    with open(os.path.join(agent.RES, ("agent_control_log.jsonl" if tag == "agent_control" else f"{tag}_log.jsonl")), "w") as fh:
        for r in sorted(recs, key=lambda r: (r["device"], r["t"])): fh.write(json.dumps(r) + "\n")
    logged = {(r["device"], r["t"]): r["decision"] for r in recs}
    cohort = pd.read_csv(os.path.join(agent.RES, "cohort.csv"))
    res = core.simulate(lambda d, t: logged.get((int(d), int(t)), "continue"), cohort)
    res.to_csv(os.path.join(agent.RES, f"decisions_{tag}.csv"), index=False)
    print(len(recs), "checkpoint decisions;", json.dumps(core.summarize(res, tag)))

if __name__ == "__main__":
    main(sys.argv[1:])
