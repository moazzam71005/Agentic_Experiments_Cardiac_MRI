import json

from board.v2 import RANKED, by_rank, pair_text, pairwise, ranking
from score_v2 import leave_one_out
from test_board import make


def v2(even=5, clean=8, **kw):
    case = make(even, clean, **kw)
    for n, m in case.images.items():
        m.update(fit_hz=150.0 - 10 * abs(n - clean), largest_dark_pct=0.1 * abs(n - clean), neighbour_homogeneity=m["homogeneity"])
    return case


class Judge:
    def __init__(self, answer):
        self.answer, self.seen = answer, []

    def ask(self, tag, system, user):
        self.seen.append(tag)
        a, b = map(int, tag.rsplit("/", 1)[1].split("-"))
        return {"reply": json.dumps(self.answer(a, b))}


def test_ranking_follows_the_direction_of_each_measurement_and_the_limit():
    case = v2(banded=lambda n: 20.0 if n == 8 else 3.0)
    assert 8 not in ranking(case)
    assert by_rank(v2(), ("homogeneity",)) == 5 and by_rank(v2(), ("largest_dark_pct",)) == by_rank(v2(), ("fit_hz",)) == 8


def test_clear_case_is_left_alone():
    assert by_rank(v2(even=8)) == 8 and pairwise(v2(even=8), None)["image"] == 8


def test_pairwise_counts_wins_and_asks_three_times():
    case, judge = v2(), Judge(lambda a, b: {"image": max(a, b), "reason": "x"})
    out = pairwise(case, judge)
    assert len(judge.seen) == 3 and out["image"] == max(out["top"])


def test_bad_answers_and_circles_go_to_the_ranking():
    case = v2()
    first = ranking(case)[0]
    assert pairwise(case, Judge(lambda a, b: {"image": 99}))["image"] == first
    assert pairwise(case, Judge(lambda a, b: {}))["image"] == first
    x, y, z = sorted(ranking(case)[:3])
    circle = {(x, y): x, (y, z): y, (x, z): z}
    assert pairwise(case, Judge(lambda a, b: {"image": circle[a, b]}))["image"] == first


def test_pair_text_names_the_better_image_for_both_directions():
    t = pair_text(v2(), 5, 8)
    assert "image 5 = 0.9, image 8 = 0.84; image 5 is better" in t and "percent of the muscle that is dark: image 5 = 3.3, image 8 = 3; image 8 is better" in t
    assert t.count("\n- ") == len(RANKED)


def test_left_out_patient_does_not_choose_its_own_measurements():
    cases = {"a": v2(), "b": v2(), "c": v2()}
    picks, _ = leave_one_out(cases, {"a": 5, "b": 8, "c": 8})   # only patient a favours homogeneity
    assert picks["a"] == 8
