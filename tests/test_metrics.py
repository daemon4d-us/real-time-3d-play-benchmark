from rt3d_bench.metrics import latency_penalty, summarize, wilson


def rows(task, inst, ctrl, track="sync"):
    out = []
    for cond, vals in (("instructed", inst), ("control", ctrl)):
        for seed, ok in enumerate(vals):
            out.append(dict(task=task, family="navigation", agent="a", track=track,
                            condition=cond, seed=seed, success=bool(ok), time_s=3.0))  # fmt: skip
    return out


def test_wilson_interval_contains_the_rate_and_stays_in_range():
    lo, hi = wilson(5, 10)
    assert 0 < lo < 0.5 < hi < 1
    assert wilson(0, 10)[0] == 0 and wilson(10, 10)[1] == 1


def test_steerability_is_instructed_minus_control():
    s = summarize(rows("t1", [1] * 8 + [0] * 2, [1] * 2 + [0] * 8))
    t = s["tasks"]["t1"]
    assert t["success"] == 0.8 and t["control"] == 0.2
    assert abs(t["steerability"] - 0.6) < 1e-9
    lo, hi = t["steerability_ci"]
    assert lo <= 0.6 <= hi


def test_an_agent_that_ignores_text_has_zero_steerability():
    s = summarize(rows("t1", [1, 0, 1, 0], [1, 0, 1, 0]) + rows("t2", [1] * 4, [1] * 4))
    assert s["overall"]["steerability"] == 0
    assert s["overall"]["success"] == 0.75


def test_latency_penalty_is_realtime_over_sync():
    sync = summarize(rows("t1", [1, 1, 1, 1], [0] * 4))
    rt = summarize(rows("t1", [1, 0, 0, 0], [0] * 4, track="realtime"))
    assert latency_penalty(sync, rt) == 0.25
