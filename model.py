"""
FasoFRAP-Bot — Core model.

Decision process of a public official facing AI recommendations, modeled as a
Markov chain over actions modulated by the AI's reported confidence level.

States (actions on the AI recommendation):
    0 = ACCEPT  (endorse the recommendation as-is)
    1 = AMEND   (modify / partially override)
    2 = REJECT  (discard, fall back to manual process)

Components
----------
1. AI environment: confidence c_t ~ Beta(a, b); true correctness
   Y_t ~ Bernoulli(kappa_true(c_t)), where kappa_true encodes an
   *overconfident* (miscalibrated) imported model.
2. Bayesian rational benchmark: expected-utility policy pi*(a | c) computed
   from a calibration curve kappa(c), via a softmax with low temperature
   (bounded rationality).
3. Sycophantic official: multinomial-logit policy whose ACCEPT utility loads
   heavily on reported confidence and on behavioral inertia (previous state),
   producing epistemic deference.
4. Justification gate: before ACCEPT is finalized, the official must produce
   an explicit justification; with mixing weight lam, the action is re-drawn
   from the rational benchmark (deliberation effect).
"""

from __future__ import annotations

import numpy as np

ACCEPT, AMEND, REJECT = 0, 1, 2
STATE_NAMES = ["ACCEPT", "AMEND", "REJECT"]


# ----------------------------------------------------------------------
# 1. AI environment
# ----------------------------------------------------------------------

def kappa_true(c: np.ndarray) -> np.ndarray:
    """True P(recommendation correct | reported confidence c).

    Deliberately miscalibrated (overconfident) foundation model:
    at c = 0.9 the real accuracy is only ~0.76.
    """
    return np.clip(0.35 + 0.45 * np.asarray(c), 0.0, 0.95)


def draw_environment(T: int, rng: np.random.Generator,
                     beta_a: float = 5.0, beta_b: float = 2.0):
    """Draw confidence levels and latent correctness for T decisions."""
    c = rng.beta(beta_a, beta_b, size=T)
    y = rng.binomial(1, kappa_true(c))
    return c, y


# ----------------------------------------------------------------------
# 2. Bayesian rational benchmark
# ----------------------------------------------------------------------

def utilities(kappa: np.ndarray) -> np.ndarray:
    """Expected utility of each action given posterior correctness kappa.

    ACCEPT: +1 if correct, -1 if incorrect.
    AMEND:  correct rec still yields +1; incorrect rec is repaired w.p. 0.7;
            fixed deliberation cost 0.25.
    REJECT: fall back to the manual process, small constant utility 0.15.
    """
    kappa = np.asarray(kappa, dtype=float)
    u_accept = 2.0 * kappa - 1.0
    u_amend = kappa + (1.0 - kappa) * (0.7 * 1.0 + 0.3 * (-1.0)) - 0.25
    u_reject = np.full_like(kappa, 0.15)
    return np.stack([u_accept, u_amend, u_reject], axis=-1)


def rational_policy(kappa: np.ndarray, tau: float = 0.10) -> np.ndarray:
    """Softmax expected-utility policy pi*(a | kappa) (bounded rationality)."""
    u = utilities(kappa) / tau
    u -= u.max(axis=-1, keepdims=True)
    p = np.exp(u)
    return p / p.sum(axis=-1, keepdims=True)


# ----------------------------------------------------------------------
# 3. Sycophantic (epistemically deferent) official
# ----------------------------------------------------------------------

# Multinomial-logit utilities: alpha_a + beta_a * c + gamma_(a, prev).
ALPHA = np.array([-1.0, 0.6, -0.8])          # intercepts (ACCEPT, AMEND, REJECT)
BETA_CONF = np.array([4.5, 0.0, -0.5])        # loading on reported confidence
GAMMA_PREV = np.array([                      # inertia: row = prev state
    [0.8, 0.0, 0.0],                          # after ACCEPT -> accept again
    [0.0, 0.6, 0.0],                          # after AMEND
    [-0.6, 0.3, 1.2],                         # after REJECT -> more critical
])


def sycophant_policy(c: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """P(a | c, prev) for the deferent official (multinomial logit)."""
    c = np.asarray(c, dtype=float)
    prev = np.asarray(prev, dtype=int)
    u = ALPHA[None, :] + np.outer(c, BETA_CONF) + GAMMA_PREV[prev]
    u -= u.max(axis=-1, keepdims=True)
    p = np.exp(u)
    return p / p.sum(axis=-1, keepdims=True)


# ----------------------------------------------------------------------
# 4. Simulation, with optional justification gate
# ----------------------------------------------------------------------

def simulate(T: int = 4000, seed: int = 42,
             justification_gate: bool = False,
             gate_lambda: float = 0.6) -> dict:
    """Simulate T sequential decisions.

    The justification gate forces the official to articulate reasons before
    finalizing an ACCEPT: with probability ``gate_lambda`` the action is
    re-drawn from the rational benchmark (deliberation replaces reflex).
    """
    rng = np.random.default_rng(seed)
    c, y = draw_environment(T, rng)
    prev = np.empty(T, dtype=int)
    actions = np.empty(T, dtype=int)
    state = AMEND  # neutral start

    pi_rat = rational_policy(kappa_true(c))
    for t in range(T):
        prev[t] = state
        p = sycophant_policy(c[t:t + 1], np.array([state]))[0]
        a = rng.choice(3, p=p)
        if justification_gate and a == ACCEPT and rng.random() < gate_lambda:
            a = rng.choice(3, p=pi_rat[t])
        actions[t] = a
        state = a

    return {"confidence": c, "correct": y, "prev": prev, "action": actions,
            "T": T, "seed": seed, "gate": justification_gate}
