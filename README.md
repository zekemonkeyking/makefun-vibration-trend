# Vibration Trend Classification and Onset Estimation

[![bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zekemonkeyking/makefun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zekemonkeyking/makefun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).
Given a vibration sensor series (elapsed days + readings), it classifies the
trend as `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data`, and estimates the onset time of a change.

## How to run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 -P -s main.py
```

`main.py` reads every `*.in` file in `MAKEFUN_INPUT_DIR` (default `/input`),
each a single JSON line `{"timestamps": [...], "values": [...]}`, and writes
one `*.out` file with the same stem in `MAKEFUN_OUTPUT_DIR` (default
`/output`), each a single JSON line `{"label": ..., "onset_time": ...}`.
Python 3.13, standard library only, no network. Deterministic: two runs
produce byte-identical output. A 30,000-reading case takes ~0.3 s (limit 1.2 s).

## How it works

Everything happens in `log10(value)` space, where multiplicative sensor
behaviour becomes additive.

1. **Floor split.** Inactive periods log low floor readings (~0.02–0.1)
   far below the active baseline. The largest gap in the lower 60% of
   sorted log-values (≥ 0.12 dex, with a median difference ≥ 0.45 dex)
   separates them — unless the split looks like a step (both sides could
   be a confirmed change) or the two sides interleave in time, in which
   case it is a real floor block.
2. **Rules A / B.** Fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data` regardless of shape.
3. **De-glitch.** A rolling median (±7 readings) and a robust noise
   estimate (1.4826 × MAD of residuals). A reading is a glitch only when
   it deviates by more than `max(0.18, 5σ)` **and** both immediate
   neighbours are normal — so a spike's readings (which have an elevated
   neighbour) and a step's start are never removed.
4. **Spike detector.** A dedicated search for an elevated stretch
   (short-window ±3 median, so a 4-reading spike survives) with a peak
   above baseline, a decay test that rejects restart transients, a
   recovery of ≥ 5 readings spanning ≥ 5 days back near baseline, a
   recurrence guard against operating levels, and a check that the series
   ends back near baseline (so a slow rise's noisy threshold crossing is
   not mistaken for a spike).
5. **Changepoint scan.** Two O(n) prefix-sum scans over the smoothed
   series: a two-constant model first (it localises steps well), a
   two-line model as a fallback for small gradual rises. A candidate must
   have ≥ 6 pre readings spanning ≥ 10 days, ≥ 7 post readings spanning
   ≥ 7 days, a departure of at least `max(0.07, 3σ)` dex, and the
   departure must already be visible in the first half of the post
   segment (a fit that only rises at the very end is a tail departure,
   not a change). The post level must not have been an earlier regime
   (recurring operating levels / return to an earlier high level).
6. **Rise vs step vs spike.** After a changepoint, a post segment that
   peaks and ends back near the pre level is a spike; one that keeps
   climbing (post-line rise ≥ half the departure, or more than 10 days
   from the rise onset to 90% of the departure) is a rise; otherwise it
   is a step. Rise onset is the first sustained exceedance of the pre
   level (medians of the next 3 and 5 readings above threshold);
   step/spike onset is the sustained half-level crossing, which is the
   midpoint of the bracketing readings for a step across a gap.
7. **Rule C.** If no change is confirmed and the only departure is at the
   very end with too little time behind it (last reading minus the
   midpoint between the last pre-departure reading and the first elevated
   tail reading < 7 days), and it is not a decaying transient or a return
   to an earlier high regime, the case is `insufficient_data`. Otherwise
   it is `no_change`.

## Verification

- Official checker on the 8 public dev examples: **8/8 pass**.
- 20 self-built synthetic edge cases (rules A/B/C, step across a gap,
  finite ramp, full and partial spike recovery, linear / two-stage /
  decelerating rises, restart transient, lone glitch, return to an
  earlier high regime, recurring operating levels, overshoot, a 0.10 dex
  step, negligible drift, rise after a floor gap): **20/20**.
- Determinism: two runs from a clean state produce byte-identical
  outputs. Per-case runtime 40–50 ms (dev examples).

## License

MIT — see [LICENSE](LICENSE).
