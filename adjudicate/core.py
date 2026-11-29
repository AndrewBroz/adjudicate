"""Ask a model to choose between supplied candidates for marked spans.

The contract: each item carries a short list of options (the last usually
KEEP), a rule of thumb, and the sentence with the span marked [[...]].
The model picks one option per item. Anything else is rejected."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .changes import ReviewItem
from .llm import Endpoint, LLMError

SYSTEM_TEMPLATE = """{task}
For each item, choose exactly one option from its numbered list. {keep_rule}
Answer with the option's number (or the word KEEP); never retype or paraphrase the option text.
Respond with JSON only, in this shape:
{{"decisions": [{{"id": 1, "choice": "<option number, or KEEP>", "confidence": 0.0, "reason": "<under 12 words>"}}]}}"""

LOW_CONFIDENCE = "low confidence ({:.2f}): "   # prefix of a withheld decision's reason

DEFAULT_KEEP_RULE = ("Choose KEEP when the marked text is already correct in context, is part of a "
                     "proper name, a title, a quotation, a URL or code, or when no option fits.")


def system_prompt(task: str, keep_rule: str = DEFAULT_KEEP_RULE) -> str:
    return SYSTEM_TEMPLATE.format(task=task, keep_rule=keep_rule)


@dataclass
class Item:
    id: int
    word: str
    options: tuple[str, ...]
    rule: str
    context: str
    line: int
    start: int
    end: int
    source: str = "ambiguous"     # caller-defined tag for reporting
    explain: str = ""             # the rule in plain prose for a person; the model reads it before `rule`


@dataclass
class Decision:
    item: Item
    choice: str | None            # None = could not decide
    confidence: float
    reason: str
    cached: bool = False
    suggestion: str | None = None  # the pick, when it was withheld or offered
    user: bool = False            # a cached answer the user gave; never withheld or offered

    @property
    def replacement(self) -> str | None:
        """The text to substitute, or None to leave the word alone."""
        if self.choice is None or self.choice == "KEEP":
            return None
        if self.choice == self.item.word:
            return None
        # Options are written in lower case, so an option that differs from the word
        # only by dropping its capitals ("Licence" at the start of a sentence) leaves it
        # alone. A change of case that adds capitals ("monday" -> "Monday") applies.
        if self.choice.lower() == self.item.word.lower() and self.choice == self.choice.lower():
            return None
        return self.choice

    def withhold(self, min_confidence: float) -> None:
        """Below `min_confidence`, drop the choice but keep it as the suggestion."""
        if self.choice is not None and self.confidence < min_confidence:
            self.suggestion = self.choice
            self.reason = LOW_CONFIDENCE.format(self.confidence) + self.reason
            self.choice = None

    def offer(self) -> None:
        """Drop the choice at any confidence and keep it as the suggestion, to be asked.
        Only a pick that would replace the word is asked. A pick that keeps the word
        stays, and so does a user's own answer."""
        if self.replacement is not None and not self.user:
            self.suggestion = self.choice
            self.choice = None


def question(d: Decision, scope: str, line: int, start: int, end: int,
             message: str, pass_: str) -> ReviewItem:
    """The review item that asks the reader to decide what the model did not."""
    return ReviewItem(
        line, "undecided", message, check=d.item.source, pass_=pass_, start=start, end=end,
        options=tuple(o for o in d.item.options if o != "KEEP"), suggestion=d.suggestion,
        confidence=d.confidence if d.suggestion is not None else None,
        reason=d.reason.removeprefix(LOW_CONFIDENCE.format(d.confidence)),
        key=Cache.key(scope, d.item), explain=d.item.explain)


class Cache:
    def __init__(self, path: Path | None):
        self.path = path
        self.data: dict[str, dict] = self._read() if path else {}
        self._loaded = copy.deepcopy(self.data)  # to tell what this object changed

    def _read(self) -> dict[str, dict]:
        """The file's entries; a missing, unreadable or non-object file is empty."""
        try:
            data = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def key(scope: str, item: Item) -> str:
        """scope: anything that changes the right answer (target variety, task)."""
        norm = re.sub(r"\s+", " ", item.context).strip().lower()
        h = hashlib.sha256(f"{scope}|{item.word.lower()}|{'|'.join(item.options)}|{norm}".encode()).hexdigest()
        return h[:24]

    @staticmethod
    def rule_hash(item: Item) -> str:
        """A short hash of what the model is told about the item. A model decision made
        under other instructions is stale: the instructions may have been improved."""
        return hashlib.sha256(f"{item.explain}|{item.rule}".encode()).hexdigest()[:12]

    def get(self, k: str) -> dict | None:
        return self.data.get(k)

    def put(self, k: str, d: Decision) -> None:
        """Store a model decision. A user's answer is never overwritten."""
        if (self.data.get(k) or {}).get("decided_by") == "user":
            return
        self.data[k] = {"word": d.item.word, "choice": d.choice,
                        "confidence": d.confidence, "reason": d.reason,
                        "context": d.item.context, "rule": self.rule_hash(d.item)}

    def put_user(self, key: str, choice: str, word: str = "", context: str = "") -> None:
        """Store the user's answer. `choice` may be free text or KEEP."""
        self.data[key] = {"word": word, "choice": choice, "decided_by": "user",
                          "confidence": 1.0, "reason": "your answer", "context": context}

    def save(self) -> None:
        """Merge into the file on disk, so another process's entries survive.
        Only entries this object added, changed or deleted are written. They
        win, except that a user's answer on disk is never replaced by one that
        is not the user's, and an entry is deleted only if it is on disk as
        this object read it."""
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(f"{self.path}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            merged = self._read()
            for k, v in self.data.items():
                if v == self._loaded.get(k):
                    continue
                if (merged.get(k) or {}).get("decided_by") != "user" or v.get("decided_by") == "user":
                    merged[k] = v
            for k in self._loaded.keys() - self.data.keys():
                if merged.get(k) == self._loaded[k]:
                    del merged[k]
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(merged, indent=1, ensure_ascii=False))
            os.replace(tmp, self.path)
        self.data = merged
        self._loaded = copy.deepcopy(merged)


def render_batch(items: list[Item]) -> str:
    parts = []
    for it in items:
        opts = " | ".join(o if o == "KEEP" else f"[{n}] {o}" for n, o in enumerate(it.options, 1))
        parts.append(
            f"Item {it.id} — word: \"{it.word}\" — options: {opts}\n"
            f"Rule: {' '.join(r for r in (it.explain, it.rule) if r)}\n"
            f"Context: {it.context}")
    return "\n\n".join(parts)


def match_choice(choice: str, options: tuple[str, ...]) -> str | None:
    """Resolve the model's answer to one option: by number ("2", "[2]"),
    by the word KEEP, or by the option text (trimmed, case-insensitive)."""
    c = str(choice).strip()
    m = re.fullmatch(r"\[?(\d+)\]?", c)
    if m:
        n = int(m.group(1))
        return options[n - 1] if 1 <= n <= len(options) else None
    if c.upper() == "KEEP" and "KEEP" in options:
        return "KEEP"
    c = re.sub(r"^\[\d+\]\s*", "", c)
    return next((o for o in options if o.strip().lower() == c.lower()), None)


def parse_response(text: str) -> dict[int, dict]:
    """Return {id: {choice, confidence, reason}} from the model's reply."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    m = re.search(r"[\[{]", text)
    if not m:
        return {}
    try:
        data = json.loads(text[m.start():])
    except json.JSONDecodeError:
        # Try to salvage the largest balanced object.
        end = max(text.rfind("}"), text.rfind("]"))
        try:
            data = json.loads(text[m.start():end + 1])
        except json.JSONDecodeError:
            return {}
    if isinstance(data, dict):
        data = data.get("decisions", data.get("items", []))
    out = {}
    for d in data if isinstance(data, list) else []:
        if isinstance(d, dict) and "id" in d:
            try:
                out[int(d["id"])] = d
            except (TypeError, ValueError):
                continue
    return out


def decide_batch(ep: Endpoint, system: str, items: list[Item]) -> list[Decision]:
    try:
        reply = ep.chat(system, render_batch(items))
    except LLMError as e:
        return [Decision(it, None, 0.0, f"model error: {e}") for it in items]
    answers = parse_response(reply)
    out = []
    for it in items:
        a = answers.get(it.id)
        if not a:
            out.append(Decision(it, None, 0.0, "no answer from model"))
            continue
        choice = str(a.get("choice", "")).strip()
        matched = match_choice(choice, it.options)
        try:
            conf = float(a.get("confidence", 0))
        except (TypeError, ValueError):
            conf = 0.0
        reason = str(a.get("reason", ""))[:200]
        if matched is None:
            out.append(Decision(it, None, 0.0, f"invalid choice {choice!r}"))
        else:
            out.append(Decision(it, matched, conf, reason))
    return out


def adjudicate(ep: Endpoint | None, scope: str, items: list[Item], cache: Cache,
               batch_size: int = 20, parallel: int = 4, verbose: bool = False,
               system: str | None = None, log_name: str = "adjudicate") -> list[Decision]:
    """Decide every item: from cache where possible, otherwise from the model
    in parallel batches. `scope` keys the cache; `system` is the task prompt
    (see system_prompt). A cached model decision whose item had another rule or
    explanation is asked again when there is a model."""
    system = system or system_prompt("You are a meticulous copy editor.")
    decisions: dict[int, Decision] = {}
    todo: list[Item] = []
    for it in items:
        k = Cache.key(scope, it)
        hit = cache.get(k)
        user = bool(hit) and hit.get("decided_by") == "user" and isinstance(hit.get("choice"), str)
        # A model decision made under other instructions is asked again when a model is
        # there to ask; without one it still stands. A user's answer always stands.
        stale = not user and ep is not None and bool(hit) and hit.get("rule") != Cache.rule_hash(it)
        if hit and not stale and (user or hit.get("choice") in it.options):
            confidence = 1.0 if user else float(hit.get("confidence", 1.0))
            decisions[it.id] = Decision(it, hit["choice"], confidence,
                                        hit.get("reason", ""), cached=True, user=user)
        else:
            todo.append(it)
    if todo and ep is None:
        for it in todo:
            decisions[it.id] = Decision(it, None, 0.0, "no model configured")
    elif todo:
        batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
        if verbose:
            print(f"{log_name}: asking {ep.name} ({ep.model}) about {len(todo)} items "
                  f"in {len(batches)} batch(es), {parallel} in parallel", file=sys.stderr)
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
            for result in pool.map(lambda b: decide_batch(ep, system, b), batches):
                for d in result:
                    decisions[d.item.id] = d
                    if d.choice is not None:
                        cache.put(Cache.key(scope, d.item), d)
        cache.save()
    return [decisions[it.id] for it in items]
