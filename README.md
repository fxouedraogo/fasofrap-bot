# FasoFRAP-Bot

**An open-source stochastic audit framework for detecting and quantifying
*epistemic deference* (algorithmic sycophancy) in AI-assisted public
administration decision-making.**

Developed in Ouagadougou, Burkina Faso, as Sahelian states operationalize
their first national AI roadmaps. Proof-of-concept status: mathematical
framework + synthetic-data validation. Contributions welcome.

## The problem

When imported AI systems enter public administration, the deepest risk is not
a single bad output but a *drift*: officials progressively rubber-stamping
algorithmic recommendations until human judgment quietly disappears.
FasoFRAP-Bot makes that drift **measurable**.
The tool is named after the FRAP (Feuille de Révélation et d'Analyse de Problème), the standard working paper of francophone public-sector audit: its statistical findings are designed to feed a FRAP and support formal audit recommendations.

## The framework

| Component | Formalization |
|---|---|
| Decision process | Markov chain over actions {ACCEPT, AMEND, REJECT}, modulated by the AI's reported confidence `c` |
| Normative benchmark | Bayesian expected-utility policy π*(a·c) under bounded rationality (softmax) |
| Calibration audit | κ(c) = P(correct·c) estimated by **isotonic regression** and **Platt scaling** |
| Chain estimation | Empirical state occupancy π̂₀; transition parameters β̂ᵢⱼ via **multinomial logistic regression** with per-coefficient Wald z-tests |
| Deference metric | **Stochastic Refutation Index (IRS)**: mean gap between the benchmark refutation probability r*(cₜ) and observed refutation, with a **Wald test** of H₀: IRS = 0, overall and per previous state |
| Intervention | **Justification gate**: an explicit-reasons requirement before ACCEPT, modeled as partial re-draw from the rational benchmark |

IRS > 0 ⟺ the official refutes *less* than a Bayesian rational agent would
⟺ epistemic deference.

## Synthetic validation (T = 4000, seed = 42)

- Baseline deferent agent: **IRS = 0.72** (Wald z ≈ 132, p < 0.001);
  ACCEPT occupancy 85.4% against a benchmark that mostly amends.
- With the justification gate (λ = 0.6): **IRS falls to 0.24**;
  ACCEPT occupancy drops to 37.2%.
- Honest reporting: the REJECT state is rarely visited (n = 75), and two
  Wald tests in its multinomial-logit equation are **not significant**
  (const: p = 0.28; prev_AMEND: p = 0.14) — a deliberate illustration of the
  low-sample limits any real-world audit will face.

Full tables: [`results.md`](results.md).
Figures: calibration audit (`fig1_calibration.png`) and deference
curves vs. the rational benchmark (`fig2_deference.png`).

## Reproduce

```bash
pip install -r requirements.txt
python run_simulation.py
```

Everything is synthetic: no administrative data, no institutional
authorization required. The framework is designed so that a real-world
deployment only needs decision logs (recommendation, confidence, action,
ex-post outcome).

## Status and roadmap

- [x] Mathematical engine (Markov chain × Bayesian benchmark × IRS/Wald)
- [x] Synthetic-data validation
- [ ] Data-shift audit module (distributional misalignment of imported models)
- [ ] Field pilot on anonymized public-sector decision logs (subject to
      institutional authorization)

## Author and disclosure

Built by François-Xavier Ouédraogo, Technical Inspector of Services (ITS) and Economic Affairs Advisor within the public administration of Burkina Faso. He holds a Master's degree in statistical and numerical engineering and is a doctoral candidate in applied mathematics, studying the sensitivity of risk measures in cyber loss models. Developed with AI-assisted coding under the author's direction and critical review. This dual practitioner-researcher role entails a conflict of
interest that is disclosed and discussed as part of the research itself.

## License

MIT — see [LICENSE](LICENSE).
