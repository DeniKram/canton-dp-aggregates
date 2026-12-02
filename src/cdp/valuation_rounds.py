"""E13: the CADF valuation sum against public round announcements.

The CADF `equity` profile publishes `equity/valuation_usd`: the sum over companies in scope of the
valuation at each company's most recent priced round. A new priced round moves the sum by

    delta = post_money_new - post_money_old        (post_money_old = 0 if the company is new to scope)

A suppression rule with threshold m releases the updated sum only after m valuation changes have
accumulated, so a reader sees the sum of m deltas per release.

Side information (public in practice): which companies raised, when, and how much. In the US a
Reg D offering is reported on SEC Form D (date of first sale, amount sold), and rounds are announced
in the press. Valuations are usually not public. Whether the company already had a priced round is
assumed known (press, databases).

Attack on one release: pick the target as the company with the largest announced round in the batch,
estimate every other delta from its round size with a typical dilution, subtract, and read the
target's delta. Baseline (no CADF): estimate the target's delta from its own round size the same way.
The published sum helps the attacker exactly when the attack beats the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoundConfig:
    amount_median: float = 5e6     # round size, USD (log-normal)
    amount_sigma: float = 1.0
    dil_median: float = 0.20       # share sold in the round: post_money = amount / dilution
    dil_sigma: float = 0.30
    dil_lo: float = 0.05
    dil_hi: float = 0.40
    stepup_median: float = 2.5     # post_new / post_old for a company with an earlier priced round
    stepup_sigma: float = 0.5
    p_new: float = 0.4             # share of rounds where the company enters scope (post_old = 0)
    dil_guess: float = 0.20        # attacker's typical dilution
    stepup_guess: float = 2.5      # attacker's typical step-up


def sample_batch(cfg: RoundConfig, m: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One release: m rounds. Every array has shape (m,)."""
    amount = cfg.amount_median * np.exp(cfg.amount_sigma * rng.standard_normal(m))
    dil = np.clip(cfg.dil_median * np.exp(cfg.dil_sigma * rng.standard_normal(m)), cfg.dil_lo, cfg.dil_hi)
    post = amount / dil
    new = rng.random(m) < cfg.p_new
    stepup = cfg.stepup_median * np.exp(cfg.stepup_sigma * rng.standard_normal(m))
    delta = np.where(new, post, post * (1 - 1 / stepup))
    return {"amount": amount, "new": new, "delta": delta}


def guess_delta(cfg: RoundConfig, amount: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Attacker's estimate of each delta from public data only, shape like amount."""
    post = amount / cfg.dil_guess
    return np.where(new, post, post * (1 - 1 / cfg.stepup_guess))


def attack(cfg: RoundConfig, m: int, trials: int, rng: np.random.Generator, tol: float = 0.2) -> dict:
    """Share of releases where the target's delta is recovered within +-tol, attack vs baseline."""
    hit_attack = hit_base = 0
    err_attack, err_base = [], []
    for _ in range(trials):
        b = sample_batch(cfg, m, rng)
        t = int(np.argmax(b["amount"]))
        g = guess_delta(cfg, b["amount"], b["new"])
        released = b["delta"].sum()
        est_attack = released - (g.sum() - g[t])
        est_base = g[t]
        true = b["delta"][t]
        ea, eb = abs(est_attack / true - 1), abs(est_base / true - 1)
        err_attack.append(ea)
        err_base.append(eb)
        hit_attack += ea <= tol
        hit_base += eb <= tol
    return {"m": m, "attack_hit": hit_attack / trials, "base_hit": hit_base / trials,
            "attack_median_err": float(np.median(err_attack)), "base_median_err": float(np.median(err_base))}


def main() -> None:
    cfg = RoundConfig()
    rng = np.random.default_rng(13)
    print("E13  valuation_usd released every m rounds; target = largest announced round in the batch")
    print(f"{'m':>4} {'CADF attack within 20%':>24} {'baseline within 20%':>21} {'median err attack':>19} {'median err base':>17}")
    for m in (1, 2, 3, 5, 10, 20):
        r = attack(cfg, m, 20000, rng)
        print(f"{m:>4} {r['attack_hit']:>24.0%} {r['base_hit']:>21.0%} {r['attack_median_err']:>19.0%} {r['base_median_err']:>17.0%}")



# ---- E13b: calibrated to public 2026 market benchmarks -------------------------------------------
# Stage medians from Carta's benchmark of ~1000 rounds (post July 2026): round size, post-money, dilution.
# Step-up = post-money of this stage / post-money of the previous stage. Within-stage spread (sigma) and
# the stage mix are assumptions, not data.
STAGES = {
    #          share  amount   post-money  step-up
    "seed":   (0.45,  4.1e6,   24.3e6,     None),
    "A":      (0.30,  14.4e6,  80e6,       80 / 24.3),
    "B":      (0.15,  25e6,    191e6,      191 / 80),
    "C":      (0.10,  40e6,    391e6,      391 / 191),
}
AMOUNT_SIGMA = 0.7   # assumption
DIL_SIGMA = 0.3      # assumption
STEPUP_SIGMA = 0.5   # assumption
P_NEW = 0.4          # assumption: share of rounds where the company enters scope


def sample_batch_staged(m: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    names = list(STAGES)
    stage = rng.choice(len(names), size=m, p=[STAGES[s][0] for s in names])
    amt_med = np.array([STAGES[names[s]][1] for s in stage])
    dil_med = np.array([STAGES[names[s]][1] / STAGES[names[s]][2] for s in stage])
    step_med = np.array([STAGES[names[s]][3] or 1.0 for s in stage])
    amount = amt_med * np.exp(AMOUNT_SIGMA * rng.standard_normal(m))
    dil = np.clip(dil_med * np.exp(DIL_SIGMA * rng.standard_normal(m)), 0.03, 0.45)
    post = amount / dil
    new = (rng.random(m) < P_NEW) | (stage == 0)          # a seed round is the first priced round
    stepup = step_med * np.exp(STEPUP_SIGMA * rng.standard_normal(m))
    delta = np.where(new, post, post * (1 - 1 / stepup))
    guess_post = amount / dil_med                           # attacker knows stage and amount
    guess = np.where(new, guess_post, guess_post * (1 - 1 / step_med))
    return {"amount": amount, "delta": delta, "guess": guess}


def attack_staged(m: int, trials: int, rng: np.random.Generator, tol: float = 0.2) -> dict:
    ha = hb = 0
    ea_all, eb_all = [], []
    for _ in range(trials):
        b = sample_batch_staged(m, rng)
        t = int(np.argmax(b["amount"]))
        g = b["guess"]
        est = b["delta"].sum() - (g.sum() - g[t])
        true = b["delta"][t]
        ea, eb = abs(est / true - 1), abs(g[t] / true - 1)
        ea_all.append(ea); eb_all.append(eb)
        ha += ea <= tol; hb += eb <= tol
    return {"m": m, "attack_hit": ha / trials, "base_hit": hb / trials,
            "attack_median_err": float(np.median(ea_all)), "base_median_err": float(np.median(eb_all))}


def main_staged() -> None:
    rng = np.random.default_rng(1313)
    print("E13b calibrated to 2026 stage benchmarks; attacker knows stage and round size")
    print(f"{'m':>4} {'CADF attack within 20%':>24} {'baseline within 20%':>21} {'median err attack':>19} {'median err base':>17}")
    for m in (1, 2, 3, 5, 10, 20, 50):
        r = attack_staged(m, 20000, rng)
        print(f"{m:>4} {r['attack_hit']:>24.0%} {r['base_hit']:>21.0%} {r['attack_median_err']:>19.0%} {r['base_median_err']:>17.0%}")


if __name__ == "__main__":
    main()
    print()
    main_staged()
