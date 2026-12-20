"""Run the pairwise agent on the unclear cases. Resumes from runs/calls_v2.jsonl; stops when the quota is used up."""
import argparse
import json
import os
import sys
from pathlib import Path

from board.evidence import Case
from board.llm import Client, QuotaExhausted
from board.v2 import join, pairwise
from run import read_env

HERE = Path(__file__).resolve().parent


def load_cases():
    extra = json.loads((HERE / "data" / "cases_v2.json").read_text())
    return {k: join(Case.load(k, v), extra[k]) for k, v in json.loads((HERE / "data" / "cases.json").read_text()).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", type=Path, help="file with LLM_API_KEY; without a key only stored replies are used")
    ap.add_argument("--reserve", type=int, default=0, help="requests to leave for other uses of the same account")
    a = ap.parse_args()
    if a.env:
        read_env(a.env)
    client = Client(HERE / "runs" / "calls_v2.jsonl", os.environ.get("LLM_API_KEY"), reserve=a.reserve)
    done, stopped = {}, None
    for code, case in load_cases().items():
        try:
            done[code] = pairwise(case, client)
        except QuotaExhausted as e:
            stopped = str(e)
            continue
        if not done[code]["screen"]:
            print(code, done[code]["top"], "->", done[code]["image"], f"(requests left: {client.left})", flush=True)
    (HERE / "runs" / "decisions_v2.json").write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"sent {client.sent} requests; {'STOPPED: ' + stopped if stopped else 'complete'}")
    sys.exit(3 if stopped else 0)


if __name__ == "__main__":
    main()
