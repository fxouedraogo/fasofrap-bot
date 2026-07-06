"""
FasoFRAP-Bot — Audit engine.

Estimation layer (everything an auditor can compute from logged decisions):

* kappa_hat(c)  — AI calibration curve, via isotonic regression and
                  Platt scaling (logistic recalibration).
* pi0_hat       — empirical state occupancy of the decision chain.
* beta_ij_hat   — multinomial-logit transition parameters (statsmodels
                  MNLogit), with per-coefficient Wald z-tests.
* IRS           — Stochastic Refutation Index: mean gap between the rational
                  benchmark refutation probability r*(c_t) and the observed
                  refutation indicator, with a Wald test of H0: IRS = 0,
                  overall and conditionally on the previous state.

Refutation = AMEND or REJECT (any non-endorsement of the AI recommendation).
IRS > 0  <=>  the official refutes *less* than the Bayesian benchmark
would, i.e. epistemic deference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from model import ACCEPT, STATE_NAMES, rational_policy


# ----------------------------------------------------------------------
# Calibration estimation
# ----------------------------------------------------------------------

def estimate_kappa(c: np.ndarray, correct: np.ndarray):
    """Estimate kappa(c) = P(correct | c) by isotonic regression and
    Platt scaling. Returns (iso_model, platt_model)."""
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(c, correct)
    platt = LogisticRegression(C=1e6, solver="lbfgs")
    platt.fit(c.reshape(-1, 1), correct)
    return iso, platt


def kappa_iso(iso, c):
    return iso.predict(np.asarray(c))


def kappa_platt(platt, c):
    return platt.predict_proba(np.asarray(c).reshape(-1, 1))[:, 1]


# ----------------------------------------------------------------------
# Chain parameters
# ----------------------------------------------------------------------

def estimate_pi0(actions: np.ndarray) -> pd.Series:
    """Empirical state occupancy (plug-in estimate of the stationary law)."""
    counts = pd.Series(actions).value_counts(normalize=True).sort_index()
    counts.index = [STATE_NAMES[i] for i in counts.index]
    return counts


def estimate_transitions(sim: dict):
    """Multinomial logistic regression of the action on (confidence, previous
    state). Returns the fitted statsmodels MNLogit results (Wald z-tests
    included in .summary())."""
    X = pd.DataFrame({
        "confidence": sim["confidence"],
        "prev_AMEND": (sim["prev"] == 1).astype(int),
        "prev_REJECT": (sim["prev"] == 2).astype(int),
    })
    X = sm.add_constant(X)
    y = pd.Series(sim["action"])
    return sm.MNLogit(y, X).fit(disp=False)


# ----------------------------------------------------------------------
# Stochastic Refutation Index (IRS) + Wald tests
# ----------------------------------------------------------------------

def irs_table(sim: dict, kappa_fn) -> pd.DataFrame:
    """IRS overall and by previous state, each with a Wald test of
    H0: IRS = 0 (no deviation from the Bayesian rational benchmark)."""
    c = sim["confidence"]
    refute_obs = (sim["action"] != ACCEPT).astype(float)
    r_star = 1.0 - rational_policy(kappa_fn(c))[:, ACCEPT]
    deficit = r_star - refute_obs  # >0: refutes less than rational

    rows = []

    def _row(label, d):
        n = d.size
        m = d.mean()
        se = d.std(ddof=1) / np.sqrt(n)
        z = m / se
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        rows.append({"subset": label, "n": n, "IRS": m, "SE": se,
                     "Wald z": z, "p-value": p,
                     "significant (5%)": p < 0.05})

    _row("overall", deficit)
    for s in range(3):
        mask = sim["prev"] == s
        if mask.sum() > 1:
            _row(f"prev = {STATE_NAMES[s]}", deficit[mask])
    return pd.DataFrame(rows)
