# Senja Roblox Radar

Rank the next Roblox breakout among undervisited games: given a snapshot of
games (total visits, favorites, session length, age, 14 daily visit counts),
output the at most 10 eligible games (under 25,000 total visits) most likely
to pass 100,000 visits within the next 30 days — likeliest first. Output an
empty list when nothing plausibly breaks out.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible game
with a **logistic regression** fitted on the 12 labelled practice snapshots
(2,325 eligible games, 68 breakouts). The weights are embedded in `main.py`;
no data files, no network, no randomness — two runs on the same input are
byte-identical, and each case runs in well under a second.

### Features (per game)

Daily counts are analysed over the game's **active window** (from its first
non-zero day), because young launches start with zeros that would otherwise
fake a steep slope:

- `logMreq` — log of the growth multiplier the game still needs:
  `(100,000 − visits) / recent level`. Breakouts need a median ~123x vs ~821x
  for other games.
- `logL` / `logmed5` — robust recent level (median of the last 3 non-zero
  days / median of the last 5 days).
- `slope_act`, `slope7`, `slope5` — Theil–Sen (median pairwise) slopes of
  log daily visits over the active window and its last 7 / 5 days. Theil–Sen
  is robust to one-day spikes that poison naive OLS slopes.
- `grow` — log of (median of last 3 active days) / (median of first 3).
- `decay` — last day / max of last 7 active days (fading launch bursts
  score low).
- `spike` — max / second-max active day (one-day spikes are penalised).
- `favr` — favorites / visits; `sess` — average session length. Both are
  staying-power signals, and they are what separate young launches that
  sustain from ones that fade.
- `age`, `hist` (days of history in the window), `logvis`.
- Young-game interactions (`young` = 1 when history ≤ 4 days): slope
  estimates on 2–4 days are noise, so the established-game slope features
  are zeroed for young games and level/favorites/session carry the signal
  instead; the young games' own slope/growth/decay enter as separate
  features (`slope5_y`, `grow_y`, `decay_y`) so the model can use them
  without letting them contaminate the established-game signal.

### Week context and the pick rule

Two week-level features — the median recent slope and median log-growth of
the snapshot's established games — are computed from the input itself:

- They separate week types cleanly in the practice data: median log-growth
  is 0.59–0.60 in no-breakout weeks, 0.64–0.67 in quiet weeks, 0.69–0.80 in
  normal weeks, 0.86–0.92 in viral weeks.
- **Gate:** if week median log-growth < 0.62, output `[]` (no-breakout
  week). This is what wins the no-breakout tests — any pick there scores 0.
- **Caps:** keep games with predicted probability ≥ 0.05 (0.08 for young
  launches, whose thin history needs a somewhat stronger signal), at most
  10 in viral weeks (growth ≥ 0.85), 6 in normal weeks (≥ 0.68), 4 in
  quiet weeks. Fewer, higher-precision picks beat a full list of 10 in
  quiet weeks because the score's denominator grows with the list length.

### Validation (leave-one-snapshot-out, honest estimate)

Fitting on 11 snapshots and testing on the held-out 12th, with the exact
rule above (logistic regression, L2 = 100, young-game slope features kept
separate, young threshold 0.08):

| case | type | score | | case | type | score |
| ---- | ---- | ----- | | ---- | ---- | ----- |
| p01 | quiet | 0.17 | | p07 | viral | 0.54 |
| p02 | quiet | 0.36 | | p08 | viral | 0.86 |
| p03 | quiet | 0.77 | | p09 | viral | 0.65 |
| p04 | normal | 0.58 | | p10 | no-breakout | 1.00 |
| p05 | normal | 0.43 | | p11 | no-breakout | 1.00 |
| p06 | normal | 0.38 | | p12 | no-breakout | 1.00 |

Mean 0.65, 9 of 12 at or above the 0.4 bar, all 3 no-breakout weeks correct
with an empty list. Flat games that only start rising after the snapshot
are unpredictable by design and are not chased.

### Kit checker scores (final weights, fitted on all 12 snapshots)

| case | score | | case | score | | case | score |
| ---- | ----- | | ---- | ----- | | ---- | ----- |
| ex1 | 1.0000 | | p05 | 0.5710 | | p09 | 0.8415 |
| p01 | 0.1681 | | p06 | 0.5546 | | p10 | 1.0000 |
| p02 | 0.4144 | | p07 | 0.6118 | | p11 | 1.0000 |
| p03 | 0.6367 | | p08 | 0.9216 | | p12 | 1.0000 |
| p04 | 0.5710 | | | | | | |

11 of 12 practice snapshots pass the 0.4 bar (only p01, a 2-breakout quiet
week, misses); ex1 scores 1; all 3 no-breakout weeks score 1 with an empty
list. Each case runs in ~0.05 s; two runs are byte-identical.

## Running it

```sh
# one case: input dir holds <id>.in, output dir receives <id>.out
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output \
  python3 main.py
```

The grader runs `python3 -P -s main.py` with the defaults (`/input`,
`/output`). The answer file is `{"ranked": ["g123", ...]}`.

## Files

- `main.py` — the whole entry (model + decision rule).
- `tests/snapshot.json` — a synthetic snapshot generated for the test suite
  (not kit data); `tests/test_main.py` — format, eligibility, determinism
  and runtime checks.
- `.github/workflows/test.yml` — CI: syntax check, run on the example and
  the synthetic snapshot, verify format, determinism and runtime < 2 s.
