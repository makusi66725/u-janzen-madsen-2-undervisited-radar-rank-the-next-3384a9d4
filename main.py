#!/usr/bin/env python3
"""Senja Roblox Radar — Undervisited Radar entry.

Reads one snapshot JSON (games with 14 daily visit counts) from the input
directory and writes a ranked list of at most 10 eligible games
(visits < 25,000) most likely to pass 100,000 visits within 30 days.

Model: logistic regression fitted on the 12 labelled practice snapshots
(2,325 eligible games, 68 breakouts). Features are robust, zero-aware
statistics of each game's daily series — Theil-Sen slopes over the active
(non-zero) window, recent level, required growth multiplier, staying-power
signals (favorites ratio, session length) — plus two week-level context
features (median growth of established games), which separate quiet/normal/
viral weeks from weeks where nothing breaks out.

Decision rule (fitted, validated leave-one-snapshot-out):
  * week gate: if the week's median log-growth of established games is
    below 0.62, output an empty list (no-breakout week);
  * otherwise rank by predicted breakout probability and keep games above
    a probability floor — 0.05 for established games, 0.08 for young
    launches (history <= 4 days), whose 2-4 days of data make them
    lottery tickets that need a somewhat stronger signal to earn a pick;
  * caps by week type: 10 in viral weeks, 6 in normal weeks, 2 in quiet
    weeks.
  * quiet-week re-rank: in quiet weeks only 2-4 games break out, and the
    logistic top ranks are crowded by young lottery tickets (1 day of
    data, slope 0 / decay 1.0 by construction, yet a high probability).
    So in quiet weeks the top 10 by probability are re-ranked by a capped
    30-day projection — visits + level * sum_{t=1..30} (1+r)^t with the
    daily rate r clamped to [-0.02, +0.08] — and only the top 2 are kept.
    The projection rewards physical plausibility of reaching 100k visits
    (a sustained level times a capped growth rate) instead of a noisy
    fitted slope, and a shorter list wins because the score's denominator
    grows with list length.

Stdlib only. Deterministic: no randomness, no clock, no network, no I/O
beyond reading the snapshot and writing the answer.
"""

import json
import math
import os
import statistics

# --- fitted parameters (logistic regression, L2=100, trained on the 12
# --- practice snapshots; see README.md for the fitting procedure) ---
FEATURES = [
    "logMreq", "logL", "logmed5", "slope_act", "slope7", "slope5",
    "slope5_ny", "slope_act_ny", "grow", "grow_ny", "decay", "decay_ny",
    "spike", "favr", "sess", "age", "hist", "young", "favr_y", "sess_y",
    "logL_y", "logvis", "wk_slope", "wk_grow",
    "slope5_y", "grow_y", "decay_y",
]
MU = [
    6.778465, 4.699264, 4.351115, 0.0081, 0.000801, -0.003493, -0.005114,
    0.006479, 0.841982, 0.753208, 0.738581, 0.626769, 0.808941, 0.052467,
    13.89871, 3.651685, 2.46681, 0.127312, 0.006615, 1.700387, 0.740133,
    8.060291, -0.004459, 0.72097, 0.00162, 0.088774, 0.111813,
]
SD = [
    1.604905, 1.531144, 1.809445, 0.093, 0.139711, 0.179002, 0.166779,
    0.066782, 0.50341, 0.576936, 0.243095, 0.332529, 0.324269, 0.029847,
    7.748136, 1.480906, 0.510765, 0.333322, 0.020598, 5.228282, 1.972597,
    1.31499, 0.022026, 0.118357, 0.064885, 0.233019, 0.297794,
]
# Last entry is the bias term.
WEIGHTS = [
    0.084905, 1.886192, -0.031007, 0.660812, 0.025276, -0.117889, -0.133442,
    0.902971, -0.129333, -0.096067, 0.054274, 1.028143, -1.347888,
    0.574204, 0.194811, -0.156525, 0.845364, 3.832505, -0.033353, 0.230085,
    -0.954958, 0.621822, 0.67359, 0.275133, 0.017769, -0.041554, -1.103759,
    -7.147805,
]

TAU = 0.05            # minimum breakout probability for established games
TAU_YOUNG = 0.08      # ... and for young launches (history <= 4 days)
GATE_WK_GROW = 0.62   # below this, the week is treated as no-breakout
THR_VIRAL = 0.85      # week median log-growth at/above -> cap 10
THR_NORMAL = 0.68     # week median log-growth at/above -> cap 6
CAP_VIRAL = 10
CAP_NORMAL = 6
CAP_QUIET = 2
# Projection-rate clamp for the quiet-week re-rank: 8%/day sustained for
# 30 days is ~10x, so higher fitted slopes on 2-4 days of young data are
# noise, not signal; the floor keeps a fading game from projecting below
# its current level.
PROJ_RCAP = 0.08
PROJ_RFLOOR = -0.02
BREAKOUT_VISITS = 100000
ELIGIBLE_VISITS = 25000


def theil_sen(ys):
    """Median pairwise slope of a log series; robust to one-day spikes."""
    n = len(ys)
    if n < 2:
        return 0.0
    slopes = []
    for i in range(n):
        yi = ys[i]
        for j in range(i + 1, n):
            slopes.append((ys[j] - yi) / (j - i))
    return statistics.median(slopes)


def game_features(game):
    """Zero-aware robust features of one game's daily series."""
    d = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    favorites = game.get("favorites") or 0
    sess = game.get("avg_session_min") or 0.0
    age = game.get("days_since_release") or 1
    n = len(d)

    nz = [i for i, v in enumerate(d) if v > 0]
    hist = (n - nz[0]) if nz else 0
    active = d[nz[0]:] if nz else []
    ys_act = [math.log(v + 1) for v in active]
    slope_act = theil_sen(ys_act)
    slope7 = theil_sen(ys_act[-7:])
    slope5 = theil_sen(ys_act[-5:])

    nz_vals = [v for v in d if v > 0]
    level = statistics.median(nz_vals[-3:]) if nz_vals else 0.0
    med5 = statistics.median(d[-5:]) if d else 0.0
    first3_act = statistics.median(active[:3]) if active else 0.0
    last3_act = statistics.median(active[-3:]) if active else 0.0
    grow = math.log1p(last3_act / max(1.0, first3_act))
    mx7 = max(active[-7:]) if active else 0
    decay = (d[-1] / mx7) if mx7 > 0 else 0.0
    srt = sorted(active)
    spike = (srt[-1] / srt[-2]) if len(srt) >= 2 and srt[-2] > 0 else 0.0

    favr = favorites / max(1, visits)
    young = 1.0 if hist <= 4 else 0.0
    not_young = 1.0 - young
    log_level = math.log1p(level)

    return {
        "logMreq": math.log(max(1.0, (BREAKOUT_VISITS - visits) / max(1.0, level))),
        "logL": log_level,
        "logmed5": math.log1p(med5),
        "slope_act": slope_act,
        "slope7": slope7,
        "slope5": slope5,
        "slope5_ny": slope5 * not_young,
        "slope_act_ny": slope_act * not_young,
        "grow": grow,
        "grow_ny": grow * not_young,
        "decay": decay,
        "decay_ny": decay * not_young,
        "spike": math.log1p(spike),
        "favr": favr,
        "sess": sess,
        "age": math.log1p(age),
        "hist": math.log1p(hist),
        "young": young,
        "favr_y": favr * young,
        "sess_y": sess * young,
        "logL_y": log_level * young,
        "logvis": math.log1p(visits),
        # young-game slope/growth/decay, kept separate: on 2-4 days of
        # data these are noisy, so the model treats them apart from the
        # established-game versions above.
        "slope5_y": slope5 * young,
        "grow_y": grow * young,
        "decay_y": decay * young,
        # week-level context, filled in by rank_snapshot()
        "wk_slope": 0.0,
        "wk_grow": 0.0,
        # raw values for the quiet-week projection re-rank below (not
        # model features — FEATURES, MU, SD, WEIGHTS stay byte-identical).
        "level": level,
        "visits": visits,
    }


def breakout_probability(feat):
    z = WEIGHTS[-1]
    for i, name in enumerate(FEATURES):
        sd = SD[i]
        z += WEIGHTS[i] * (feat[name] - MU[i]) / sd if sd else 0.0
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def projected_visits(feat):
    """30-day visit projection from the game's recent level and slope.

    proj = visits + level * sum_{t=1..30} (1 + r)^t, with the daily growth
    rate r clamped to [-0.02, +0.08]. An 8%/day rate sustained for 30 days
    is already ~10x, so a higher fitted slope on 2-4 days of young data is
    noise, not signal; the cap keeps the projection physical, and the
    floor keeps a fading game from projecting below its current level.
    """
    r = min(max(feat["slope_act"], PROJ_RFLOOR), PROJ_RCAP)
    growth = sum((1.0 + r) ** t for t in range(1, 31))
    return feat["visits"] + feat["level"] * growth


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    eligible = []
    for g in games:
        if not isinstance(g, dict):
            continue
        if (g.get("visits") or 0) >= ELIGIBLE_VISITS:
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        eligible.append((gid, game_features(g)))
    if not eligible:
        return []

    # Week context: median recent slope / growth among established games
    # (7+ days of history). Falls back to all eligible games if none.
    established = [f for _, f in eligible if math.expm1(f["hist"]) >= 7]
    pool = established if established else [f for _, f in eligible]
    wk_slope = statistics.median([f["slope5"] for f in pool]) if pool else 0.0
    wk_grow = statistics.median([f["grow"] for f in pool]) if pool else 0.0

    if wk_grow < GATE_WK_GROW:
        return []  # no-breakout week: nothing plausibly breaks out

    if wk_grow >= THR_VIRAL:
        cap = CAP_VIRAL
    elif wk_grow >= THR_NORMAL:
        cap = CAP_NORMAL
    else:
        cap = CAP_QUIET

    scored = []
    for gid, feat in eligible:
        feat["wk_slope"] = wk_slope
        feat["wk_grow"] = wk_grow
        scored.append((breakout_probability(feat), gid, feat["young"], feat))
    # Highest probability first; game id breaks ties deterministically.
    scored.sort(key=lambda t: (-t[0], t[1]))
    kept = [t for t in scored
            if t[0] >= (TAU_YOUNG if t[2] > 0 else TAU)]

    if cap == CAP_QUIET:
        # Quiet week: only 2-4 games break out, and the logistic top ranks
        # are crowded by young lottery tickets (1 day of data, slope 0 /
        # decay 1.0 by construction, yet a high probability). Re-rank the
        # top 10 by the physical plausibility of reaching 100k visits —
        # the capped 30-day projection — and keep only the top 2: the
        # score's denominator grows with list length, so two strong picks
        # beat four crowded ones.
        top10 = kept[:10]
        top10.sort(key=lambda t: (-projected_visits(t[3]), -t[0], t[1]))
        return [gid for _, gid, _, _ in top10[:CAP_QUIET]]

    return [gid for p, gid, yg, _ in kept][:cap]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        case_id = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
