# Continuous-Action Reinforcement Learning for Resilient Campus Microgrid Load Shedding

Code, data and results for the paper of the same name, accepted at **IEEE NIGERCON 2026**
([preprint](./Preprint.pdf)).

**Salim Oyinlola, Peter Oluseyi, Oluleke Babayomi** · University of Lagos

## Summary

When a campus microgrid's supply falls short of its demand, a controller must decide which loads to
shed. This repository benchmarks **14 reinforcement learning (RL) algorithms** against **5 non-learning
controllers** on real data from the University of Lagos campus microgrid (55 buildings, Jan–May 2024),
and isolates the effect of action representation across three Gymnasium environments:

| Environment | Action space |
|---|---|
| `CampusEnvDiscrete` | 216 joint curtailment actions (6 levels × 3 load clusters) |
| `CampusEnvMasked` | the same 216 actions, with invalid ones masked |
| `CampusEnvContinuous` | continuous `Box` curtailment per cluster |

The reward trades off energy served, protection of critical loads, curtailment, repeated shedding and
fairness across clusters (Jain's index). Every RL variant trains under the same 60,000-step budget, and
the strongest are retrained across five seeds.

## Main results

Mean episode reward over 60 paired evaluation episodes (higher is better; full table in
[`experiment/results/summary.csv`](experiment/results/summary.csv)):

| Controller | Type | Reward |
|---|---|---|
| Lowest-Priority-First | heuristic | 143.55 ± 5.91 |
| **SAC** | RL, continuous | **141.44 ± 4.96** |
| Greedy (exact one-step lookahead) | heuristic | 138.90 ± 5.64 |
| PPO | RL, discrete | 121.37 ± 4.04 |
| Static Priority | heuristic | 104.17 ± 4.32 |

- SAC beats the operator-grade Greedy controller (Holm-corrected *p* < 0.001, Cohen's *d* = 1.46).
- Averaged over five seeds, **TD3 (145.0 ± 6.0)** is the strongest continuous-control method, which
  reverses the single-seed ranking and shows why multi-seed evaluation matters.
- Continuous action representation is the decisive factor: continuous-action agents clearly outperform
  their discrete counterparts.

### Auditing a misleading baseline

An earlier version of this benchmark found that a *random* controller beat Greedy. Tracing this showed
that the original Greedy rounded curtailment levels, and because the environment clamps oversubscribed
requests to the available supply, under-shedding was accidentally free while over-shedding wasted
energy. The original controller is kept as `GreedyFormulaCtrl` for comparison, and
[`experiment/diagnose.py`](experiment/diagnose.py) reproduces the anomaly in minutes. With an exact
lookahead Greedy, the anomaly disappears and Greedy leads SAC in four of five deficit regimes.
[`paper/CHANGES.md`](paper/CHANGES.md) documents the full diagnosis.

![Reward by supply-deficit regime](paper/figures/fig2_regime_reward.png)

## Repository layout

```
experiment/
  campus_env.py      # data loading, the three Gymnasium environments, heuristic controllers, evaluation harness
  train.py           # algorithm factories and training driver (equalised budgets, checkpointing, seeds)
  controllers_rl.py  # wraps trained Stable-Baselines3 models for the shared evaluation harness
  evaluate.py        # 60 paired episodes, Holm-corrected paired tests, regime and reward-weight sensitivity
  diagnose.py        # fast, training-free reproduction of the Random-vs-Greedy audit
  smoke_test.py      # end-to-end run with tiny budgets to catch bugs before a full run
  make_figures.py    # regenerates the paper's figures from results/*.csv
  run_all.py         # full pipeline: train everything, then evaluate
  results/           # result CSVs behind every number in the paper
  final.csv          # hourly campus load data (Jan–May 2024)
paper/               # LaTeX source, figures and camera-ready change log
rl_zoo_campus_load_shedding.ipynb   # original exploratory notebook
```

## Reproducing

```bash
pip install -r requirements.txt
cd experiment
python diagnose.py      # heuristic-only audit, a few minutes on CPU
python smoke_test.py    # whole pipeline with tiny budgets
python run_all.py       # full camera-ready run (about 10–13 hours on a 4-core CPU)
python make_figures.py  # rebuild the figures from results/
```

## Citation

```bibtex
@inproceedings{oyinlola2026loadshedding,
  title     = {Continuous-Action Reinforcement Learning for Resilient Campus Microgrid Load Shedding},
  author    = {Oyinlola, Salim and Oluseyi, Peter and Babayomi, Oluleke},
  booktitle = {IEEE Nigeria International Conference on Digital Transformation (NIGERCON)},
  year      = {2026}
}
```

## License

MIT (see [LICENSE](LICENSE)).
