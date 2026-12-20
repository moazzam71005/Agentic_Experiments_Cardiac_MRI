"""LLM client: every reply is stored, so a run can stop at the daily limit and continue later without paying twice."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import httpx


class QuotaExhausted(Exception):
    """The account has no requests left for now."""


class Client:
    def __init__(self, store: Path, key: str | None, model: str = "qwen/qwen3.8-27b",
                 url: str = "https://api.groq.com/openai/v1", max_tokens: int = 400, reserve: int = 0,
                 post=httpx.post, sleep=time.sleep):
        self.store, self.key, self.model, self.url = store, key, model, url.rstrip("/")
        self.max_tokens, self.reserve, self.post, self.sleep = max_tokens, reserve, post, sleep
        self.left: int | None = None
        self.sent = 0
        self.saved = {}
        if store.exists():
            for line in store.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.saved[r["id"]] = r

    def ask(self, tag: str, system: str, user: str) -> dict:
        """The stored record for this exact request, asking the provider only when there is none."""
        rid = hashlib.sha256(json.dumps([self.model, self.max_tokens, tag, system, user]).encode()).hexdigest()[:16]
        if rid not in self.saved:
            if not self.key:
                raise QuotaExhausted("no API key")
            if self.left is not None and self.left <= self.reserve:
                raise QuotaExhausted(f"{self.left} requests left")
            rec = {"id": rid, "tag": tag, "model": self.model, "user": user, **self._send(system, user)}
            with self.store.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.saved[rid] = rec
        return self.saved[rid]

    def _send(self, system: str, user: str) -> dict:
        failures = 0
        while True:
            t = time.time()
            try:
                r = self.post(f"{self.url}/chat/completions", headers={"Authorization": f"Bearer {self.key}"}, timeout=60,
                              json={"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                                    "response_format": {"type": "json_object"},
                                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            except httpx.TransportError:
                failures += 1
                if failures > 3:
                    raise
                self.sleep(5 * failures)
                continue
            if "x-ratelimit-remaining-requests" in r.headers:
                self.left = int(r.headers["x-ratelimit-remaining-requests"])
            if r.status_code == 429:
                try:
                    wait = float(r.headers.get("retry-after", ""))
                except ValueError:
                    wait = 20.0
                if wait > 180 or self.left == 0:   # per-minute limits clear within a minute; this one is the daily limit
                    raise QuotaExhausted(f"asked to wait {wait:.0f} s")
                self.sleep(wait + 1)
                continue
            if r.status_code >= 500 and failures < 3:
                failures += 1
                self.sleep(5 * failures)
                continue
            if r.status_code == 400 and "json_validate_failed" in r.text:   # the model wrote broken JSON: a void turn
                self.sent += 1
                return {"reply": "", "tokens_in": 0, "tokens_out": 0, "seconds": round(time.time() - t, 2)}
            r.raise_for_status()
            self.sent += 1
            b = r.json()
            u = b.get("usage") or {}
            return {"reply": b["choices"][0]["message"]["content"] or "", "tokens_in": u.get("prompt_tokens", 0),
                    "tokens_out": u.get("completion_tokens", 0), "seconds": round(time.time() - t, 2)}


def parse(reply: str) -> dict:
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        return {}
    return d if isinstance(d, dict) else {}
