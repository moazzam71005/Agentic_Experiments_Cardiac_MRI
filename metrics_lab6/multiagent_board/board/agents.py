"""Roles and prompts. Written before the first run and not changed in response to accuracy."""
from __future__ import annotations

from .evidence import Case, legend, table

TASK = ("A bSSFP cardiac MRI frequency scout repeats one short-axis slice at several frequency offsets. Dark bands move "
        "with the offset. The team must choose the one image whose offset gives the cleanest heart muscle. ")
RULES = ("Only candidate images may be chosen. You see measurements, never pictures. Each reason is one short sentence about "
         "the measurements. It cites the IDs it uses in brackets, like [H7] or [B6, B7]; cite a fact about every image you "
         "name, write 'image N', copy numbers exactly and calculate nothing. A program removes reasons that break these "
         "rules. ")
PROPOSE = ('Reply with JSON only: {"image": <int>, "confidence": <0 to 1>, "reasons": [1 to 3 sentences], '
           '"request": {"tool": "compare", "images": [a, b]} or {"tool": "detail", "images": [a]} or null}. '
           "The request shows you all measurements of those images in the next round.")
REVISE = 'Reply with JSON only: {"image": <int>, "confidence": <0 to 1>, "reasons": [1 to 3 sentences]}.'

SPECIALISTS = {   # name: (measures it sees for every image, role)
    "uniformity": ("HS", "You are the uniformity agent. You argue for the image where the heart muscle signal is most even, "
                         "over the whole muscle and inside its least even segment. "),
    "banding": ("BDW", "You are the banding agent. You argue for the image with the least and shallowest dark banding over the "
                       "heart muscle. A band in the septum matters most. "),
    "physics": ("NQI", "You are the bSSFP physics agent. Dark bands repeat every 1/TR in frequency. You argue for the offset "
                       "that keeps the heart muscle furthest from a dark band, and you judge whether the pattern over "
                       "neighbouring offsets is consistent. "),
}
ALL = "HSBDWNQI"
SINGLE = ("You decide alone, with all the evidence. Weigh evenness of the signal, banding and distance from the dark bands "
          "against each other, and look for an image that is good on all of them. ")
CRITIC = ("You are the critic. You do not vote. Find the strongest measurement that speaks against the leading proposal and "
          "name the image that does better on it. If the proposal holds up, say so. ")
CRITIC_FORMAT = 'Reply with JSON only: {"holds_up": <true or false>, "better_image": <int or null>, "reasons": [1 to 2 sentences]}.'
MODERATOR = ("You are the moderator. Weigh the agents' proposals, their reasons, the critic's objection and the comparison, and "
             "decide for the team. Prefer an image that is good on all measurements over one that wins a single one. A "
             "majority is evidence, not proof. Set refer to true if the evidence cannot settle the choice, and still name the "
             "better image. ")
MODERATOR_FORMAT = ('Reply with JSON only: {"image": <int>, "confidence": "high|medium|low", "refer": <true or false>, '
                    '"reasons": [1 to 3 sentences]}.')


def evidence_block(case: Case, letters: str) -> str:
    extra = f"\nDark bands repeat about every {case.band_spacing_hz} Hz." if "Q" in letters else ""
    return f"Candidate images: {case.candidates}\nMeasurements:\n{legend(letters)}\n{table(case, letters)}{extra}"
