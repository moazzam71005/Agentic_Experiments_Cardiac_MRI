"""Screen -> independent proposals -> critic -> debate -> moderator. The safety rules are code, not prompts."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import agents as A
from .check import check_reason, facts_in
from .evidence import Case, run_tool, table, tool_choices, legend
from .llm import parse


@dataclass
class Proposal:
    agent: str
    image: int | None            # None: the turn was void (unreadable, or not a candidate)
    confidence: float = 0.0
    reasons: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    request: dict | None = None
    note: str = ""


def spread(images) -> int:
    return max(images) - min(images)


def vote(case: Case, images: list[int | None]) -> int:
    """Most proposals within one image; ties go to more exact proposals, then to higher homogeneity."""
    got = [n for n in images if n is not None]
    if not got:
        return case.stage_a
    return max(sorted(set(got)),
               key=lambda n: (sum(abs(n - m) <= 1 for m in got), got.count(n), case.images[n]["homogeneity"]))


def checked(case: Case, reasons, letters: str, seen=frozenset(), limit: int = 3) -> tuple[list[str], list[str]]:
    reasons = [reasons] if isinstance(reasons, str) else reasons if isinstance(reasons, list) else []
    kept, removed = [], []
    for r in reasons[:limit]:
        why = check_reason(case, r, letters, frozenset(seen))
        if why:
            removed.append(f"{r} -> {why}")
        else:
            kept.append(r.strip())
    return kept, removed


def chosen(case: Case, d: dict) -> tuple[int | None, str]:
    """The gate: an existing image within the banding limit, or nothing."""
    try:
        n = int(d["image"])
    except (KeyError, TypeError, ValueError):
        return None, "no readable image"
    return (n, "") if n in case.candidates else (None, f"image {n} is not a candidate")


def read_proposal(case: Case, name: str, d: dict, letters: str, seen=frozenset()) -> Proposal:
    n, note = chosen(case, d)
    try:
        conf = min(1.0, max(0.0, float(d.get("confidence", 0))))
    except (TypeError, ValueError):
        conf = 0.0
    kept, removed = checked(case, d.get("reasons"), letters, seen)
    return Proposal(name, n, conf, kept, removed, d.get("request") if isinstance(d.get("request"), dict) else None, note)


def prior(case: Case) -> Proposal:
    """The learned ranker has one thing to say: its favourite among the candidates."""
    s = {n: case.images[n]["neural"] for n in case.candidates}
    n = max(s, key=s.get)
    return Proposal("prior", n, s[n], [f"The learned ranker scores image {n} highest of the candidates."])


def quality(case: Case) -> str:
    dice = sorted(m["mask_dice"] for m in case.images.values())[len(case.images) // 2]
    low = case.myocardium_px < 200 or dice < 0.7
    return (f"Anatomy check: {case.myocardium_px} heart muscle pixels, median mask agreement {dice:.2f}. "
            + ("Treat all measurements with caution." if low else "The measurements can be used."))


def screened(case: Case) -> str | None:
    if len(case.candidates) < 2:
        return "fewer than two candidates"
    return "clear" if spread(tool_choices(case).values()) <= 1 else None


def lines(props: list[Proposal]) -> str:
    return "\n".join(f"Agent {i}: image {p.image}, confidence {p.confidence:.2f}. " + (" ".join(p.reasons) or "(no checked reason)")
                     for i, p in enumerate(props, 1) if p.image is not None)


def run_single(case: Case, client) -> dict:
    """S1: one agent with all the evidence, under the same screen and gate."""
    why = screened(case)
    if why:
        return {"image": case.stage_a, "screen": why}
    d = parse(client.ask(f"{case.code}/single", A.TASK + A.SINGLE + A.RULES + A.REVISE, A.evidence_block(case, A.ALL))["reply"])
    p = read_proposal(case, "single", d, A.ALL)
    return {"image": case.stage_a if p.image is None else p.image, "screen": None, "proposal": asdict(p)}


def run_round0(case: Case, client) -> list[Proposal]:
    props = []
    for name, (letters, role) in A.SPECIALISTS.items():
        d = parse(client.ask(f"{case.code}/r0/{name}", A.TASK + role + A.RULES + A.PROPOSE,
                             A.evidence_block(case, letters))["reply"])
        props.append(read_proposal(case, name, d, letters))
    return props + [prior(case)]


def run_board(case: Case, client) -> dict:
    """The whole board. `stage` tells where it ended; m1 and m2 are the votes after round 0 and round 1."""
    why = screened(case)
    if why:
        return {"stage": "screen", "screen": why, "m1": case.stage_a, "m2": case.stage_a, "m4": case.stage_a, "refer": False}
    r0 = run_round0(case, client)
    m1 = vote(case, [p.image for p in r0])
    out = {"stage": "round0", "screen": None, "tools": tool_choices(case), "round0": [asdict(p) for p in r0], "m1": m1}
    got = [p.image for p in r0 if p.image is not None]
    if len(got) == len(r0) and spread(got) <= 1:
        return {**out, "m2": m1, "m4": m1, "refer": False}

    shown = {f for p in r0 for r in p.reasons for f in facts_in(r)}
    d = parse(client.ask(f"{case.code}/critic", A.TASK + A.CRITIC + A.RULES + A.CRITIC_FORMAT,
                         f"{A.evidence_block(case, A.ALL)}\n\nProposals:\n{lines(r0)}\nLeading proposal: image {m1}")["reply"])
    kept, removed = checked(case, d.get("reasons"), A.ALL, limit=2)
    better = d["better_image"] if d.get("better_image") in case.candidates else None
    objection = ("The critic found that the leading proposal holds up. " if d.get("holds_up") is True else
                 f"The critic prefers image {better}. " if better else "") + " ".join(kept)
    out["critic"] = {"holds_up": d.get("holds_up"), "better_image": better, "reasons": kept, "removed": removed}
    shown |= {f for r in kept for f in facts_in(r)}

    r1 = []
    for p in r0[:3]:
        letters, role = A.SPECIALISTS[p.agent]
        tool = run_tool(case, p.request)
        seen = shown | (facts_in(tool[0]) if tool else set())
        first = f"image {p.image}. {' '.join(p.reasons)}" if p.image else "none (it was not valid)."
        user = (f"{A.evidence_block(case, letters)}\n\nYour first answer: {first}\n"
                f"The other agents, unnamed:\n{lines([q for q in r0 if q is not p])}\n"
                f"Leading proposal: image {m1}. {objection or 'No objection passed the check.'}\n"
                f"Other measures they cite:\n{legend(''.join(x for x in A.ALL if x not in letters))}\n"
                + (f"Your tool request returned:\n{tool[0]}\n" if tool else "")
                + "Keep your answer or change it. Change only for evidence, not to agree with the others.")
        reply = client.ask(f"{case.code}/r1/{p.agent}", A.TASK + role + A.RULES + A.REVISE, user)["reply"]
        r1.append(read_proposal(case, p.agent, parse(reply), letters, seen))
    r1.append(r0[3])
    m2 = vote(case, [p.image for p in r1])
    out |= {"round1": [asdict(p) for p in r1], "m2": m2}

    named = sorted({p.image for p in r0 + r1 if p.image is not None} | ({better} if better else set()))
    user = (f"Candidate images: {case.candidates}\nComparison of every image someone proposed:\n{legend(A.ALL)}\n"
            f"{table(case, A.ALL, named)}\n\nProposals after the debate:\n{lines(r1)}\n{objection}\n{quality(case)}")
    d = parse(client.ask(f"{case.code}/moderator", A.TASK + A.MODERATOR + A.RULES + A.MODERATOR_FORMAT, user)["reply"])
    n, note = chosen(case, d)
    kept, removed = checked(case, d.get("reasons"), A.ALL)
    out["moderator"] = {"image": n, "confidence": d.get("confidence"), "reasons": kept, "removed": removed, "note": note}
    return {**out, "stage": "moderator", "m4": m2 if n is None else n, "refer": d.get("refer") is True}
