"""Run the single agent and the board on every case. Resumes from runs/calls.jsonl; stops when the quota is used up.

Order: the single agent and round 0 on all cases first, because they complete arms S1 and M1. Debates follow, case by case.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from board.evidence import Case
from board.llm import Client, QuotaExhausted
from board.protocol import run_board, run_round0, run_single, screened, vote

HERE = Path(__file__).resolve().parent


def read_env(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        k, sep, v = line.partition("=")
        if sep and not k.strip().startswith("#"):
            os.environ.setdefault(k.strip(), v.split(" #")[0].strip().strip("'\""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", type=Path, help="file with LLM_API_KEY; without a key only stored replies are used")
    ap.add_argument("--reserve", type=int, default=0, help="requests to leave for other uses of the same account")
    a = ap.parse_args()
    if a.env:
        read_env(a.env)
    (HERE / "runs").mkdir(exist_ok=True)
    client = Client(HERE / "runs" / "calls.jsonl", os.environ.get("LLM_API_KEY"), reserve=a.reserve)
    cases = [Case.load(k, v) for k, v in json.loads((HERE / "data" / "cases.json").read_text()).items()]
    open_cases = [c for c in cases if not screened(c)]
    print(f"{len(cases)} cases, {len(open_cases)} reach the agents", flush=True)
    done = {"single": {}, "round0": {}, "board": {}}
    stopped = None
    steps = [("single", run_single), ("round0", run_round0), ("board", run_board)]
    for name, step in steps:
        for c in cases if name != "round0" else open_cases:
            try:
                r = step(c, client)
            except QuotaExhausted as e:   # later cases may need no request, or have stored replies
                stopped = str(e)
                continue
            done[name][c.code] = r if name != "round0" else vote(c, [p.image for p in r])
            if not screened(c):
                pick = r["image"] if name == "single" else r["m4"] if name == "board" else [p.image for p in r]
                print(f"{name:7} {c.code} -> {pick}  (requests left: {client.left})", flush=True)
    out = {"stopped": stopped, **done}
    (HERE / "runs" / "decisions.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"sent {client.sent} requests; {'STOPPED: ' + stopped if stopped else 'all arms complete'}")
    sys.exit(3 if stopped else 0)


if __name__ == "__main__":
    main()
