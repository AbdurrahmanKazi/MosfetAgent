"""Non-agent policies and their leave-one-device-out tuning.

fixed      run every device for the full TEST_MINUTES (current practice, the reference).
threshold  engineering rule: flag when dR >= x_flag; pass once t >= t_pass and dR <= y_pass.
classifier logistic regression P(weak) on checkpoint features; flag when P >= hi, pass when P <= lo.

All cutoffs are chosen on the training devices of each fold only, by minimising core.cost(): test time in units
of one full test, plus COST_OVERKILL per good device rejected, plus COST_ESCAPE per weak device passed.
"""
import itertools
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import core

def _score(res):
    return core.cost(res)

def fixed_policy():
    return lambda device, t: "continue"

# ---------------------------------------------------------------- threshold rule
RULE_GRID = dict(x_flag=[0.010, 0.015, 0.020, 0.025, 0.030, 0.040],
                 t_pass=[45, 60, 75, 90, 105, 120, 135, 150, 165],
                 y_pass=[0.000, 0.003, 0.006, 0.010, 0.015])

def rule_decider(ck, x_flag, t_pass, y_pass):
    look = {(r.device, r.t): r.dR for r in ck.itertuples()}
    def decide(device, t):
        d = look.get((device, float(t)))
        if d is None: return "continue"
        if d >= x_flag: return "flag"
        if t >= t_pass and d <= y_pass: return "pass"
        return "continue"
    return decide

def tune_rule(ck, cohort_train):
    best = None
    for x, tp, y in itertools.product(RULE_GRID["x_flag"], RULE_GRID["t_pass"], RULE_GRID["y_pass"]):
        if y >= x: continue
        sc = _score(core.simulate(rule_decider(ck, x, tp, y), cohort_train))
        if best is None or sc < best[0]: best = (sc, dict(x_flag=x, t_pass=tp, y_pass=y))
    return best[1]

# ---------------------------------------------------------------- classifier
def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))

def fit_predict(ck_train, ck_test):
    m = make_model().fit(ck_train[core.FEATURES].values, ck_train.weak.values)
    return m, m.predict_proba(ck_test[core.FEATURES].values)[:, 1]

def oof_probabilities(ck_train):
    """Probability for every training row from a model that did not see that row's device."""
    p = pd.Series(index=ck_train.index, dtype=float)
    for dev in ck_train.device.unique():
        te = ck_train.device == dev
        if ck_train[~te].weak.nunique() < 2: p[te] = 0.5; continue
        _, p[te] = fit_predict(ck_train[~te], ck_train[te])
    return p

CUT_GRID = dict(lo=[0.02, 0.05, 0.10, 0.15, 0.20, 0.30], hi=[0.50, 0.60, 0.70, 0.80, 0.90, 0.95], t_min=[30, 45, 60, 75, 90])

def prob_decider(prob, lo, hi, t_min):
    def decide(device, t):
        p = prob.get((device, float(t)))
        if p is None: return "continue"
        if p >= hi: return "flag"
        if p <= lo and t >= t_min: return "pass"
        return "continue"
    return decide

def tune_cutoffs(ck_train, p_oof, cohort_train):
    prob = {(d, t): p for d, t, p in zip(ck_train.device, ck_train.t, p_oof)}
    best = None
    for lo, hi, tm in itertools.product(CUT_GRID["lo"], CUT_GRID["hi"], CUT_GRID["t_min"]):
        sc = _score(core.simulate(prob_decider(prob, lo, hi, tm), cohort_train))
        if best is None or sc < best[0]: best = (sc, dict(lo=lo, hi=hi, t_min=tm))
    return best[1]
