"""Synthetic series only; no request leaves the machine."""
import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from board.check import check_reason  # noqa: E402
from board.evidence import Case, run_tool, tool_choices  # noqa: E402
from board.llm import Client, QuotaExhausted, parse  # noqa: E402
from board.protocol import run_board, run_single, screened, vote  # noqa: E402


def make(even=5, clean=8, banded=lambda n: 3.0) -> Case:
    """Most even signal at `even`; least banding, best physics and the learned favourite at `clean`."""
    return Case("T", {n: {"offset_hz": -150 + 25.0 * (n - 1), "homogeneity": round(0.9 - 0.02 * abs(n - even), 3),
                          "segment_cov": 0.2, "banded_pct": round(banded(n) + 0.1 * abs(n - clean), 1), "band_depth": 0.3,
                          "septal_pct": None, "null_hz": 100.0 - abs(n - clean), "null_wrapped_hz": 100.0 - abs(n - clean),
                          "signal": 0.9, "neural": round(0.5 - 0.03 * abs(n - clean), 3), "mask_dice": 0.9}
                      for n in range(1, 14)}, even, even, 500, 350)


class Script:
    """Replies by tag; records what each agent was shown."""
    def __init__(self, **by):
        self.by, self.seen = by, {}

    def ask(self, tag, system, user):
        self.seen[tag] = user
        return {"reply": json.dumps(self.by[tag.split("/", 1)[1].replace("/", "_")])}


def say(image, *reasons, **kw):
    return {"image": image, "confidence": 0.8, "reasons": list(reasons), **kw}


def full(**kw):
    return Script(**{**dict(
        r0_uniformity=say(5, "Image 5 has the highest homogeneity, 0.9 [H5].", "Image 5 has homogeneity 0.99 [H5].",
                          request={"tool": "compare", "images": [5, 8]}),
        r0_banding=say(8, "Image 8 has 3% banding [B8]."), r0_physics=say(8, "Image 8 is 100 Hz from the bands [N8]."),
        critic={"holds_up": False, "better_image": 5, "reasons": ["Image 8 has lower homogeneity than image 5 [H8, H5]."]},
        r1_uniformity=say(8, "Image 8 has depth 0.3 [D8]."), r1_banding=say(8), r1_physics=say(8),
        moderator={"image": 8, "confidence": "medium", "refer": True, "reasons": ["Image 8 has 3% banding [B8]."]}), **kw})


def test_clear_case_asks_no_llm():
    case = make(even=8)
    assert screened(case) == "clear"
    assert run_board(case, None)["m4"] == run_single(case, None)["image"] == 8


def test_single_candidate_asks_no_llm():
    case = make(banded=lambda n: 1.0 if n == 5 else 20.0)
    assert case.candidates == [5] and screened(case) == "fewer than two candidates" and run_board(case, None)["m4"] == 5


def test_round0_agreement_stops_the_board():
    out = run_board(make(), Script(r0_uniformity=say(8), r0_banding=say(8), r0_physics=say(7)))
    assert out["stage"] == "round0" and out["m4"] == 8


def test_full_debate_passes_only_checked_reasons_and_tool_answers():
    s = full()
    out = run_board(make(), s)
    assert (out["stage"], out["m1"], out["m2"], out["m4"], out["refer"]) == ("moderator", 8, 8, 8, True)
    assert "0.99" not in s.seen["T/r1/banding"] and "highest homogeneity" in s.seen["T/r1/banding"]
    assert "D8=0.3" in s.seen["T/r1/uniformity"] and "tool request" not in s.seen["T/r1/banding"]
    assert "uniformity" not in s.seen["T/r1/banding"].lower()   # the other agents stay unnamed
    assert out["round1"][0]["reasons"] and not out["round1"][0]["removed"]   # it may cite what the tool showed it


@pytest.mark.parametrize("reply", [{"image": 13}, {"image": "none"}, {}])
def test_moderator_cannot_pass_the_gate_with_a_bad_choice(reply):
    case = make(banded=lambda n: 20.0 if n == 13 else 3.0)
    assert run_board(case, full(moderator=reply))["m4"] == 8


def test_void_first_turn_does_not_stop_the_board():
    out = run_board(make(), full(r0_physics={}))
    assert out["round0"][2]["image"] is None and out["stage"] == "moderator"


def test_agents_see_only_their_own_measurements_and_never_the_expert_choice():
    s = full()
    run_board(make(), s)
    assert "B8" not in s.seen["T/r0/uniformity"] and "H8" not in s.seen["T/r0/banding"]
    for f in [*(ROOT / "board").glob("*.py"), ROOT / "run.py"]:
        assert "expert.json" not in f.read_text(encoding="utf-8")


def test_vote_prefers_support_then_exact_then_homogeneity():
    case = make()
    assert vote(case, [5, 8, 8, 9]) == 8
    assert vote(case, [5, 8, None, None]) == 5      # a tie: image 5 is more homogeneous
    assert vote(case, [None] * 4) == case.stage_a


@pytest.mark.parametrize("text, ok", [
    ("Image 5 has the highest homogeneity [H5].", True), ("Image 8 has the highest homogeneity [H8].", False),
    ("Image 5 has homogeneity 0.90 [H5].", True), ("Image 5 has homogeneity 0.91 [H5].", False),
    ("Image 5 is even.", False), ("Images 5 and 6 are even [H5].", False), ("Image 5 has 3.3% banding [B5].", False),
    ("Image 8 has lower homogeneity than image 5 [H8, H5].", True),
    ("Image 8 has higher homogeneity than image 5 [H8, H5].", False), ("Image 44 is even [H44].", False), (None, False)])
def test_reason_check(text, ok):
    assert (check_reason(make(), text, "HS") is None) is ok


def test_tools():
    case = make()
    assert tool_choices(case) == {"uniformity": 5, "banding": 8, "physics": 8, "prior": 8}
    assert run_tool(case, {"tool": "compare", "images": [5, 8]})[1] == [5, 8]
    for bad in (None, {"tool": "compare", "images": [5]}, {"tool": "rm", "images": [5]}, {"tool": "detail", "images": ["x"]},
                {"tool": "detail", "images": [40]}):
        assert run_tool(case, bad) is None


def client(tmp_path, replies, **kw):
    calls, slept = [], []

    def post(url, **k):
        status, headers = replies[len(calls)]
        calls.append(k["json"])
        return httpx.Response(status, headers=headers, request=httpx.Request("POST", url),
                              json={"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}})
    return Client(tmp_path / "calls.jsonl", "secret-key", post=post, sleep=slept.append, **kw), calls, slept


def test_replies_are_stored_and_not_paid_for_twice(tmp_path):
    c, calls, _ = client(tmp_path, [(200, {})])
    c.ask("a", "s", "u")
    c.ask("a", "s", "u")
    again, more, _ = client(tmp_path, [])
    assert again.ask("a", "s", "u")["tokens_in"] == 5 and len(calls) == 1 and not more
    assert "secret-key" not in (tmp_path / "calls.jsonl").read_text()


def test_minute_limit_is_waited_out_but_the_daily_limit_stops_the_run(tmp_path):
    c, _, slept = client(tmp_path, [(429, {"retry-after": "7"}), (200, {}), (429, {"retry-after": "860"})])
    c.ask("a", "s", "u")
    assert slept == [8.0]
    with pytest.raises(QuotaExhausted):
        c.ask("b", "s", "u")
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 1


def test_reserve_is_respected(tmp_path):
    c, _, _ = client(tmp_path, [(200, {"x-ratelimit-remaining-requests": "5"})], reserve=5)
    c.ask("a", "s", "u")
    with pytest.raises(QuotaExhausted):
        c.ask("b", "s", "u")


def test_parse_survives_broken_json():
    assert parse("") == parse("{oops}") == {} and parse('x {"image": 3} y') == {"image": 3}


def test_a_used_up_quota_does_not_hide_cases_that_need_no_request(tmp_path, monkeypatch):
    import run
    for d in ("data", "runs"):
        (tmp_path / d).mkdir()
    raw = {k: {"images": c.images, "myocardium_px": 500, "band_spacing_hz": 350, "stage_a": c.stage_a, "product": c.product}
           for k, c in {"P01": make(), "P02": make(even=8)}.items()}
    (tmp_path / "data" / "cases.json").write_text(json.dumps(raw))
    monkeypatch.setattr(run, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py"])
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(SystemExit) as e:
        run.main()
    d = json.loads((tmp_path / "runs" / "decisions.json").read_text())
    assert e.value.code == 3 and d["stopped"] and list(d["board"]) == ["P02"]
