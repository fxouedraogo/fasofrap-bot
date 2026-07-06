"""FasoFRAP-Bot — synthetic-data validation run.

Reproduces the full proof-of-concept: T = 4000 decisions, seed = 42.
Outputs figures and a results report under ./results/.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from fasofrap.model import kappa_true, rational_policy, simulate, STATE_NAMES  # noqa: E402
from fasofrap import audit  # noqa: E402

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

T, SEED = 4000, 42

# ------------------------------------------------------------------ simulate
base = simulate(T=T, seed=SEED, justification_gate=False)
gate = simulate(T=T, seed=SEED, justification_gate=True, gate_lambda=0.6)

# ------------------------------------------------------- calibration kappa(c)
iso, platt = audit.estimate_kappa(base["confidence"], base["correct"])
grid = np.linspace(0.01, 0.99, 200)

plt.figure(figsize=(7, 4.5))
plt.plot(grid, grid, "k:", label="Perfect calibration (c)")
plt.plot(grid, kappa_true(grid), "b-", lw=2, label="True $\\kappa(c)$ (overconfident AI)")
plt.plot(grid, audit.kappa_iso(iso, grid), "g-", label="Isotonic estimate")
plt.plot(grid, audit.kappa_platt(platt, grid), "r--", label="Platt-scaled estimate")
plt.xlabel("Reported confidence $c$")
plt.ylabel("P(recommendation correct)")
plt.title("AI calibration audit ($T=4000$, seed 42)")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS / "fig1_calibration.png", dpi=150)
plt.close()

# ------------------------------------------ acceptance vs rational benchmark
def acceptance_curve(sim, bins=12):
    c, acc = sim["confidence"], (sim["action"] == 0).astype(float)
    edges = np.quantile(c, np.linspace(0, 1, bins + 1))
    mids, rates = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c >= lo) & (c <= hi)
        if m.sum() > 0:
            mids.append(c[m].mean())
            rates.append(acc[m].mean())
    return np.array(mids), np.array(rates)


mb, rb = acceptance_curve(base)
mg, rg = acceptance_curve(gate)
rat_acc = rational_policy(audit.kappa_iso(iso, grid))[:, 0]

plt.figure(figsize=(7, 4.5))
plt.plot(grid, rat_acc, "k-", lw=2, label="Bayesian rational benchmark $\\pi^*$")
plt.plot(mb, rb, "ro-", label="Observed official (baseline)")
plt.plot(mg, rg, "gs-", label="Observed official (justification gate)")
plt.xlabel("Reported confidence $c$")
plt.ylabel("P(ACCEPT)")
plt.title("Epistemic deference: acceptance vs. rational benchmark")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS / "fig2_deference.png", dpi=150)
plt.close()

# ------------------------------------------------------------- estimates
pi0_base = audit.estimate_pi0(base["action"])
pi0_gate = audit.estimate_pi0(gate["action"])
mnl = audit.estimate_transitions(base)
irs_base = audit.irs_table(base, lambda c: audit.kappa_iso(iso, c))
irs_gate = audit.irs_table(gate, lambda c: audit.kappa_iso(iso, c))

# ------------------------------------------------------------- report
lines = []
lines.append("# FasoFRAP-Bot — Synthetic validation results\n")
lines.append(f"T = {T} decisions, seed = {SEED}. Refutation = AMEND or REJECT.\n")
lines.append("## Empirical state occupancy (pi0_hat)\n")
lines.append("| state | baseline | justification gate |")
lines.append("|---|---|---|")
for s in STATE_NAMES:
    lines.append(f"| {s} | {pi0_base.get(s, 0):.3f} | {pi0_gate.get(s, 0):.3f} |")
lines.append("\n## Stochastic Refutation Index (baseline)\n")
lines.append(irs_base.to_markdown(index=False, floatfmt=".4f"))
lines.append("\n## Stochastic Refutation Index (justification gate)\n")
lines.append(irs_gate.to_markdown(index=False, floatfmt=".4f"))
lines.append("\n## Multinomial logit transition estimates (baseline, Wald z-tests)\n")
lines.append("```\n" + str(mnl.summary()) + "\n```\n")
report = "\n".join(lines)
(RESULTS / "results.md").write_text(report)
print(report)
