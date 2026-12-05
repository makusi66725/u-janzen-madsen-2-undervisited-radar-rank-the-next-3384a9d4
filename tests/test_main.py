"""Tests for main.py: format, eligibility, determinism, runtime.

Runs the entry on synthetic snapshots generated for this repo (not kit
data): tests/snapshot.json plus two inline cases (a two-game example and a
dead week). No kit files are needed.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.join(REPO, "main.py")

# Two-game example in the shape of the brief's example: one eligible
# steady grower and one ineligible giant. Values are invented here.
EXAMPLE = {
    "snapshot_date": "2026-12-05",
    "games": [
        {"id": "g11", "name": "Tiny Bakery", "creator": "oven",
         "visits": 8400, "favorites": 610, "avg_session_min": 9.2,
         "days_since_release": 12,
         "daily_visits": [210, 260, 300, 420, 610, 900, 1300]},
        {"id": "g22", "name": "Giant Rush", "creator": "big",
         "visits": 52100, "favorites": 2900, "avg_session_min": 7.1,
         "days_since_release": 40,
         "daily_visits": [1400, 1350, 1500, 1420, 1380, 1500, 1470]},
    ],
}

# Dead week: every game flat or declining, so nothing plausibly breaks out.
DEAD_WEEK = {
    "snapshot_date": "2026-12-05",
    "games": [
        {"id": f"g{i}", "name": f"Flat {i}", "creator": "c",
         "visits": 3000 + i * 100, "favorites": 100,
         "avg_session_min": 10.0, "days_since_release": 60,
         "daily_visits": [200 - j * 2 for j in range(14)]}
        for i in range(30)
    ],
}


# Quiet week: two strong established growers plus young lottery tickets
# (one huge day, no history). The week median log-growth of the gently
# declining filler games lands at ~0.64, i.e. a quiet week, so the
# projection re-rank fires: the ticket has the 2nd-highest probability
# yet must lose to the growers' sustained level x capped growth.
def _grower(start, rate, visits, fav, sess, age):
    return {"daily_visits": [round(start * (1 + rate) ** t) for t in range(14)],
            "visits": visits, "favorites": fav,
            "avg_session_min": sess, "days_since_release": age}


QUIET_WEEK = {
    "snapshot_date": "2026-12-05",
    "games": [
        dict({"id": "g201", "name": "Steady A", "creator": "a"},
             **_grower(300, 0.12, 8500, 680, 18.0, 25)),
        dict({"id": "g202", "name": "Steady B", "creator": "b"},
             **_grower(250, 0.10, 6500, 520, 17.0, 30)),
        {"id": "g203", "name": "Ticket One", "creator": "c", "visits": 1800,
         "favorites": 180, "avg_session_min": 12.0, "days_since_release": 1,
         "daily_visits": [0] * 13 + [1800]},
        {"id": "g204", "name": "Ticket Two", "creator": "d", "visits": 2800,
         "favorites": 280, "avg_session_min": 13.0, "days_since_release": 2,
         "daily_visits": [0] * 12 + [1400, 1400]},
    ] + [
        {"id": f"g2{i + 10:02d}", "name": f"Flat {i}", "creator": "f",
         "visits": sum(d := [round((300 + (i % 3) * 100) * 0.99 ** t)
                             for t in range(14)]),
         "favorites": 200, "avg_session_min": 10.0,
         "days_since_release": 60, "daily_visits": d}
        for i in range(30)
    ],
}


def run_main(input_files):
    """Run main.py on {case_id: snapshot dict}; return {case_id: (out, secs)}."""
    in_dir = tempfile.mkdtemp(prefix="radar-in-")
    out_dir = tempfile.mkdtemp(prefix="radar-out-")
    try:
        for case_id, snap in input_files.items():
            with open(os.path.join(in_dir, case_id + ".in"), "w") as fh:
                json.dump(snap, fh)
                fh.write("\n")
        env = dict(os.environ, MAKEFUN_INPUT_DIR=in_dir,
                   MAKEFUN_OUTPUT_DIR=out_dir)
        t0 = time.time()
        proc = subprocess.run([sys.executable, MAIN], env=env,
                              capture_output=True, text=True, timeout=30)
        secs = time.time() - t0
        assert proc.returncode == 0, f"main.py failed: {proc.stderr}"
        result = {}
        for case_id in input_files:
            with open(os.path.join(out_dir, case_id + ".out")) as fh:
                result[case_id] = (fh.read(), secs)
        return result
    finally:
        shutil.rmtree(in_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)


def check_answer(raw, snapshot):
    data = json.loads(raw)
    assert isinstance(data, dict) and "ranked" in data, "answer must be {\"ranked\": [...]}"
    ranked = data["ranked"]
    assert isinstance(ranked, list), "ranked must be a list"
    assert len(ranked) <= 10, "at most 10 picks"
    assert len(ranked) == len(set(ranked)), "picks must be unique"
    by_id = {g["id"]: g for g in snapshot["games"]}
    for gid in ranked:
        assert isinstance(gid, str), "pick must be a string id"
        assert gid in by_id, f"pick {gid} not in snapshot"
        assert by_id[gid]["visits"] < 25000, f"pick {gid} is ineligible"


class TestMain(unittest.TestCase):
    def test_snapshot_format_and_picks(self):
        with open(os.path.join(REPO, "tests", "snapshot.json")) as fh:
            snap = json.load(fh)
        out, secs = run_main({"syn1": snap})["syn1"]
        check_answer(out, snap)
        ranked = json.loads(out)["ranked"]
        # The snapshot is a quiet week (median log-growth ~0.67), so the
        # projection re-rank fires and only the top 2 are kept: the young
        # strong launch g103 (highest capped projection) and the second
        # established grower g161. The lottery ticket g162 has the
        # 3rd-highest probability yet loses the re-rank (one day of data,
        # projection only ~50k), and the spike, fading and weak-launch
        # games are rejected.
        self.assertEqual(ranked, ["g103", "g161"])
        self.assertNotIn("g162", ranked)  # young lottery ticket
        self.assertNotIn("g105", ranked)  # one-day spike
        self.assertNotIn("g106", ranked)  # fading launch burst
        self.assertNotIn("g107", ranked)  # ineligible (52,100 visits)
        self.assertLess(secs, 2.0, "must run in under 2 s per case")

    def test_quiet_week_projection_rerank(self):
        out, _ = run_main({"quiet": QUIET_WEEK})["quiet"]
        check_answer(out, QUIET_WEEK)
        ranked = json.loads(out)["ranked"]
        # The two established growers win the projection re-rank, in
        # projection order, and only they are kept (quiet-week cap 2).
        # The one-day lottery ticket g203 has the 2nd-highest probability
        # but a ~56k projection, so it must not be picked.
        self.assertEqual(ranked, ["g201", "g202"])
        self.assertNotIn("g203", ranked)
        self.assertNotIn("g204", ranked)

    def test_example_shape(self):
        out, _ = run_main({"ex": EXAMPLE})["ex"]
        check_answer(out, EXAMPLE)
        self.assertEqual(json.loads(out)["ranked"], ["g11"])

    def test_dead_week_is_empty(self):
        out, _ = run_main({"dead": DEAD_WEEK})["dead"]
        check_answer(out, DEAD_WEEK)
        self.assertEqual(json.loads(out)["ranked"], [])

    def test_determinism(self):
        with open(os.path.join(REPO, "tests", "snapshot.json")) as fh:
            snap = json.load(fh)
        first = run_main({"syn1": snap})["syn1"][0]
        second = run_main({"syn1": snap})["syn1"][0]
        self.assertEqual(first, second, "two runs must be byte-identical")

    def test_empty_snapshot(self):
        out, _ = run_main({"empty": {"snapshot_date": "2026-12-05", "games": []}})["empty"]
        self.assertEqual(json.loads(out)["ranked"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
