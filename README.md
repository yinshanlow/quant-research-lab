# Quant Research Lab — Does an ML Signal Beat a Hand-Crafted Momentum Rule?

**[▶ Live dashboard](https://yinshanlow-quant-research-lab.streamlit.app)** — the
pre-registration, both phase reports, and the figures, presented as a
browsable research report.

## In one minute

- **The question.** Can a machine-learning model (XGBoost) that blends five
  common stock signals rank stocks better than one simple rule: "favour the
  stocks that rose most over the last 3 months"?
- **What was done.** The full test plan, including the pass/fail rules, was
  written down and committed to git *before* any price data was downloaded.
  The model was tuned only on older data. The most recent 5.5 years
  (2021-2026) were held back and opened exactly once, then scored against
  four pre-set gates.
- **The answer: no.** The ML model failed all three performance gates. Over
  2021-2026 its risk-adjusted return (Sharpe ratio) was **−0.09**, versus
  **+0.03** for the simple rule. **Verdict: not promoted.**
- **Why you can trust the "no".**
  - The rules were fixed in advance, so they could not be bent after seeing results.
  - A built-in sanity check (gate G4) retrained the model on shuffled data and
    confirmed it learned nothing, so the pipeline is not leaking future information.
  - Automated tests prove that no signal uses data from the future.
  - Nothing in the design changed after freezing (the deviations log is empty).

### Verdict table

Out-of-sample, 2021-01 → 2026-06, 66 months, opened once:

| Gate | What it asks | Result | Pass? |
|---|---|---|---|
| G1 — IC significance | Does the ML ranking predict returns at all? | mean IC 0.0218, 95% CI **[−0.031, 0.077]** | FAIL |
| G2 — beats baseline | Does it earn more per unit of risk than the simple rule? | ML Sharpe **−0.089** vs. baseline Sharpe **+0.029** | FAIL |
| G3 — paired significance | Is the month-by-month gap over the simple rule real? | mean Δreturn −0.0016, 95% CI **[−0.019, 0.017]** | FAIL |
| G4 — permutation validity | Does a model trained on shuffled labels show no skill? | permuted IC 95% CI **[−0.047, 0.073]** (includes 0, as required) | PASS |

Promotion needed G1 **and** G2 **and** G3 to pass, with G4 as a validity
precondition. Full numbers: [`reports/PRIMARY_REPORT.md`](reports/PRIMARY_REPORT.md),
[`reports/primary_report.json`](reports/primary_report.json).

### Jargon in 30 seconds

| Term | Plain meaning |
|---|---|
| **IC** (Information Coefficient) | Each month, the rank correlation between how a signal orders the 30 stocks and how they actually performed next month. 0 means no skill. |
| **Sharpe ratio** | Annualised return divided by its volatility: return per unit of risk. Measured here on the long-short portfolio, net of costs. |
| **IS / OOS** | In-sample (2008-2020): data used to build and tune. Out-of-sample (2021-2026): data held back for the single final test. |
| **95% CI** | The range of plausible values for a result. If it includes 0, the effect cannot be told apart from zero. |
| **Block bootstrap** | Builds the CI by resampling whole months (10,000 times), not single stock-months, because stocks in the same month move together. |
| **BH-FDR** | Benjamini-Hochberg false discovery rate: a correction for testing several model settings at once, so one does not look good by luck. Used at q = 0.10. |
| **Permutation test** | Shuffle the answers (next-month returns) within each month and retrain. A sound pipeline should then show no skill. |

## The study at a glance

**A pre-registered, falsification-first test.** Does a gradient-boosted
(XGBoost) model combining five standard cross-sectional equity factors
produce genuine out-of-sample edge over a single, unfit, hand-crafted
3-month momentum rule?

- **Design frozen first.** Universe, factor definitions, hyperparameter
  grid and promotion gates were frozen and committed to git before any real
  price data entered this repository.
- **Universe.** 30 large-cap US equities, 6 sectors.
- **Window.** 2008–2026 (18.5y): IS 2008–2020, OOS 2021–2026 (66 OOS months).
- **Rigour.** Causal factors, block-bootstrap CIs, BH-FDR at the selection
  stage, paired significance test, label-permutation validity check.
- **Headline.** **OOS ML Sharpe −0.09 vs. baseline Sharpe +0.03.** None of
  the four gates the ML signal needed to clear were cleared.
- **Tests.** 18 passing tests, synthetic fixtures only.

### The hypothesis (H1)

An XGBoost model combining 1/3/6-month momentum, 21-day realized
volatility, and 5-day reversal predicts next-month returns better than the
cross-sectional z-score of 3-month momentum alone. This is judged net of a
10bps round-trip cost, on 30 large-cap US equities across 6 sectors,
2008–2026. See [`preregistration/PREREGISTRATION.md`](preregistration/PREREGISTRATION.md).

### Why G4 passing matters

**G4 passing is what makes the null trustworthy.** A model trained on
randomly shuffled labels shows no more skill than chance — the pipeline
isn't leaking information, so "not promoted" is a real result, not an
artifact of a broken backtest.

### A proper retest of an earlier result

**This retests, properly, a finding from the sibling
[`quant-finance-toolkit`](https://github.com/yinshanlow/quant-finance-toolkit) repo.**

- There, the same kind of ML-vs-baseline comparison was run on 4 tickers
  over 5 years — too small a sample to trust either direction.
- This study reruns the same question on a real cross-sectional universe
  with pre-registration, bootstrap CIs, multiple-testing correction, and a
  locked OOS window.
- The answer came out the same way, now with real statistical weight behind it.

![OOS equity curves — ML signal vs. baseline](reports/figures/oos_equity_curves.png)

*Figure 1 — Growth of $1, OOS only, net of costs. The dashed line at 1.0 is
break-even: above it the strategy made money, below it lost money. The
baseline (orange) is choppy but round-trips back near 1.0 across most of
the window; the ML signal (blue) drifts and stays below 1.0 for most of
2022–2026.*

## How the study ran

Every step below happened in this order, and the git history is the audit
trail. Red gates failed, green passed.

```mermaid
flowchart TD
    A["1. Pre-register H1<br/>hypothesis, universe, factors,<br/>4-config grid, gates G1-G4"]
    B["2. Freeze the design<br/>committed in e15e200, before any price data<br/>DEVIATIONS.md: no entries"]
    C["3. Phase 0: fetch 30-ticker universe,<br/>build causal monthly panel"]
    D["4. Phase 1: in-sample selection<br/>(IS-only, 2017-2020, BH-FDR q = 0.10)"]
    E["No config survives BH-FDR<br/>pre-registered fallback picks config B<br/>(highest IC, disclosed)"]
    F["5. Phase 2: open OOS once<br/>(2021-01 to 2026-06, 66 months)"]
    G1["G1: IC significance<br/>CI [-0.031, 0.077] includes 0<br/>FAIL"]
    G2["G2: beats baseline<br/>Sharpe -0.089 vs +0.029<br/>FAIL"]
    G3["G3: paired significance<br/>CI [-0.019, 0.017] includes 0<br/>FAIL"]
    G4["G4: permutation validity<br/>CI [-0.047, 0.073] includes 0<br/>PASS"]
    V["Verdict: NOT PROMOTED"]

    A --> B --> C --> D --> E --> F
    F --> G1
    F --> G2
    F --> G3
    F --> G4
    G1 --> V
    G2 --> V
    G3 --> V
    G4 -. "validity precondition, satisfied" .-> V

    classDef fail fill:#fde2e2,stroke:#c62828,color:#000
    classDef pass fill:#e3f4e1,stroke:#2e7d32,color:#000
    classDef verdict fill:#eeeeee,stroke:#333,stroke-width:2px,color:#000
    class G1,G2,G3 fail
    class G4 pass
    class V verdict
```

## An honest nuance worth surfacing, not smoothing over

**The ML signal's raw IC is higher, yet it still loses.**

- The raw OOS mean IC is actually *higher* for the ML signal (0.022) than
  for the baseline (0.006) — see Figure 2.
- But **neither CI excludes zero**, and the ML signal's realized long-short
  portfolio Sharpe is *worse* than the baseline's despite the nominally
  higher IC.
- Why: IC measures rank correlation across the whole cross-section; the
  tercile long-short book only cares about getting the extremes right.

A signal can look marginally better by one measure and worse by the one
that actually pays — which is exactly why this study pre-registered
**three** different gates (IC, Sharpe, paired difference) rather than
picking whichever single metric told the nicer story after the fact.

![OOS Information Coefficient comparison](reports/figures/oos_ic_comparison.png)

*Figure 2 — mean OOS monthly IC with 95% bootstrap CI. Bar height is the
average IC; the black whisker is its 95% CI. Both bars' whiskers span zero
— neither signal shows a statistically real cross-sectional ranking edge in
this sample.*

## Why the hyperparameter selection stage already hinted at this

- **Weak in-sample.** None of the four pre-registered XGBoost
  configurations produced a significant (or even positive-and-robust) IC on
  the 2017–2020 in-sample validation window — full table in
  [`reports/SELECTION_REPORT.md`](reports/SELECTION_REPORT.md).
- **Carried forward anyway.** Per the pre-registered fallback rule, the
  least-bad config (B) was still carried forward into the locked OOS test,
  honoring the process even though the in-sample signal already looked weak.

That's the discipline the whole study is built around: the OOS test runs
regardless of how discouraging the IS selection stage looks, and the
verdict is whatever the locked window says, not whatever the researcher
expected going in.

## Methodology spine

- **Pre-registration before data.** Hypothesis, universe, factor
  definitions, the full hyperparameter grid, and all four promotion gates
  were committed to git (`e15e200`) before `runners/run_00_fetch_data.py`
  ever ran — [`preregistration/PREREGISTRATION.md`](preregistration/PREREGISTRATION.md).
- **No look-ahead, proven by tests, not asserted.**
  `tests/test_features_no_lookahead.py` and
  `tests/test_ml_signal_no_lookahead.py` are truncation-invariance tests:
  - recomputing a factor or a walk-forward prediction on a history
    truncated at date t must reproduce the exact value at t;
  - corrupting data strictly after t must change nothing at or before t.
- **Walk-forward only.** The model is refit annually on an expanding window
  using only `date < cutoff` rows, both during IS-only hyperparameter
  selection and during the real OOS test (`src/ml_signal.py::walk_forward_predict`).
- **Block bootstrap, not naive resampling.** Every confidence interval
  resamples whole months, not individual (date, ticker) rows — cross-
  sectional observations within a month aren't independent of each other
  (`src/stats.py`).
- **Multiple-testing correction at the selection stage.** Benjamini-Hochberg
  FDR at q=0.10 across the 4 hyperparameter configs, before any of them ever
  saw OOS data.
- **A dedicated leakage sanity check (G4).** Shuffling the label within each
  month's cross-section before training and confirming the resulting IC is
  statistically indistinguishable from zero is what makes the "not
  promoted" verdict trustworthy rather than a possible symptom of a bug.

## What this means, and what it doesn't

**What it does mean:** on this specific 30-stock, large-cap, US-only
universe, over this specific 2021–2026 OOS window, a standard XGBoost
combination of five off-the-shelf factors does not produce a statistically
or economically real edge over simply ranking by 3-month momentum, net of
realistic costs.

That's a complete, honestly-reported, negative result — and the same
conclusion the smaller `quant-finance-toolkit` test reached, now confirmed
with real statistical weight rather than a single small-sample comparison.

**What it doesn't mean:**

- that ML signals never work in equities;
- that this exact factor set is the best available;
- or that a larger/different universe, a different label horizon, or a
  different model class would fail the same way.

See §8 of the pre-registration for the full, explicit scope limitations.

## Repository layout

- `preregistration/` — the frozen design ([`PREREGISTRATION.md`](preregistration/PREREGISTRATION.md)) and its deviations log ([`DEVIATIONS.md`](preregistration/DEVIATIONS.md) — empty; nothing about the research design changed after freezing).
- `src/` — the engine: `data.py` (fetch + provenance manifest), `universe.py` (the fixed ticker list), `features.py` (causal factors), `baseline.py`, `ml_signal.py` (walk-forward XGBoost), `backtest.py` (long/short portfolio construction), `stats.py` (bootstrap, BH-FDR, IC, Sharpe).
- `tests/` — 18 tests, synthetic fixtures only, including the truncation-invariance no-look-ahead suite and the statistical-toolbox self-checks (pure noise → null, planted effect → detected).
- `runners/` — the four phase scripts, run in order: `run_00_fetch_data.py` → `run_01_select_hyperparams.py` (IS-only) → `run_02_oos_promotion.py` (the locked OOS test, run once) → `run_03_figures.py`.
- `reports/` — runner-generated, immutable: `SELECTION_REPORT.md`, `PRIMARY_REPORT.md`, `primary_report.json`, `figures/`.
- `data/` — gitignored except `MANIFEST.json` (per-ticker provenance: row count, date range, fetch timestamp, SHA-256 of the cached file).
- `app/`: the Streamlit dashboard behind the live link above.

## Reproduce

```bash
git clone <this-repo-url> && cd quant-research-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest tests/ -v                      # 18 tests, synthetic fixtures, a few seconds

python -m runners.run_00_fetch_data             # pulls real Yahoo Finance data (~10s)
python -m runners.run_01_select_hyperparams     # IS-only, 2017-2020
python -m runners.run_02_oos_promotion          # THE locked OOS test — opens 2021+ once
python -m runners.run_03_figures
```

## Related research

Sibling project: [`quant-finance-toolkit`](https://github.com/yinshanlow/quant-finance-toolkit) — the
original 4-ticker version of this comparison lives in its
`ai_augmented/signal_model.py`, alongside options pricing, portfolio risk
(VaR/CVaR with a Kupiec backtest), and a C++ performance module.

That project covers breadth across classical and AI-augmented quant finance
topics; this one goes deep on a single hypothesis with the falsification
discipline a breadth-first toolkit can't fit into any one module.

## Disclaimer

All price data is real (Yahoo Finance, adjusted close). This is a research
and educational project, not investment advice. The signal studied here was
found to have no confirmable edge over the baseline and must not be traded.
