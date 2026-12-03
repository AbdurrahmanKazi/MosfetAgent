"""Leave-one-device-out evaluation of the fixed test, the threshold rule and the classifier.

Writes results/cohort.csv, results/checkpoints.csv (with out-of-fold P(weak)), results/fold_models.json,
results/decisions_<policy>.csv and results/summary.csv. The agent (src/agent.py) reads checkpoints.csv and
fold_models.json so that it sees exactly the same held-out information.
"""
import json, os
import numpy as np, pandas as pd
import core, policies

RES = os.path.join(core.HERE, "results")

def main():
    os.makedirs(RES, exist_ok=True)
    A = core.load_minutes()
    cohort, excluded = core.build_cohort(A)
    ck = core.checkpoint_table(A, cohort)
    cohort.to_csv(os.path.join(RES, "cohort.csv"), index=False); excluded.to_csv(os.path.join(RES, "excluded.csv"), index=False)

    ck["p_weak"] = np.nan
    folds, dec_rule, dec_clf = {}, [], []
    for dev in cohort.device:
        tr_c, te_c = cohort[cohort.device != dev], cohort[cohort.device == dev]
        tr, te = ck[ck.device != dev], ck[ck.device == dev]
        # threshold rule
        rp = policies.tune_rule(tr, tr_c)
        dec_rule.append(core.simulate(policies.rule_decider(te, **rp), te_c))
        # classifier: cutoffs tuned on out-of-fold probabilities of the training devices
        cp = policies.tune_cutoffs(tr, policies.oof_probabilities(tr), tr_c)
        model, p = policies.fit_predict(tr, te) if len(te) else (None, [])
        ck.loc[te.index, "p_weak"] = p
        prob = {(dev, t): q for t, q in zip(te.t, p)}
        dec_clf.append(core.simulate(policies.prob_decider(prob, **cp), te_c))
        # how each tuned policy did on the training devices of this fold (shown to the v2 agent as a track record)
        p_oof = policies.oof_probabilities(tr); prob_tr = {(d, t): q for d, t, q in zip(tr.device, tr.t, p_oof)}
        rec = lambda r: dict(devices=len(r), mean_test_min=round(float(r.stop_min.mean()), 1), escapes=int(r.escape.sum()), overkill=int(r.overkill.sum()), cost=round(core.cost(r), 3))
        track = dict(threshold_rule=rec(core.simulate(policies.rule_decider(tr, **rp), tr_c)), classifier=rec(core.simulate(policies.prob_decider(prob_tr, **cp), tr_c)),
                     fixed_test=rec(core.simulate(policies.fixed_policy(), tr_c)))
        folds[int(dev)] = dict(rule=rp, cutoffs=cp, track=track)
    fixed = core.simulate(policies.fixed_policy(), cohort)
    rule = pd.concat(dec_rule, ignore_index=True); clf = pd.concat(dec_clf, ignore_index=True)

    ck.to_csv(os.path.join(RES, "checkpoints.csv"), index=False)
    json.dump(folds, open(os.path.join(RES, "fold_models.json"), "w"), indent=1)
    for name, r in (("fixed", fixed), ("threshold", rule), ("classifier", clf)):
        r.to_csv(os.path.join(RES, f"decisions_{name}.csv"), index=False)
    rows = [core.summarize(fixed, "Fixed 180 min test"), core.summarize(rule, "Threshold rule"), core.summarize(clf, "Classifier with cutoffs")]
    for extra, label in (("agent", "LLM agent"), ("agent_control", "LLM agent, classifier only (control)"), ("agent_v2", "LLM agent v2, with rule tool")):
        f = os.path.join(RES, f"decisions_{extra}.csv")
        if os.path.exists(f): rows.append(core.summarize(pd.read_csv(f), label))
    S = pd.DataFrame(rows); S.to_csv(os.path.join(RES, "summary.csv"), index=False)
    print(S.to_string(index=False))
    return S

if __name__ == "__main__":
    main()
