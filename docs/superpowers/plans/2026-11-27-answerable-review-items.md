# Answerable review items: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every `undecided` review item from stylefix and proofix carries its position, options, the model's pick and its cache key, and a user's answer in the cache is applied on a cached re-run.

**Architecture:** adjudicate owns the shapes: `ReviewItem`'s new fields, `Cache.put_user`, the user-hit rule in `adjudicate()`, and two helpers both passes share: `Decision.withhold()` (too unsure to apply, keep the pick) and `question()` (an undecided decision as a `ReviewItem`). stylefix and proofix call them and supply offsets into their own input.

**Tech Stack:** Python 3.11+, pytest, uv.

**Spec:** `/Users/andrewbroz/Code/prosefix/docs/superpowers/specs/2026-11-27-plugin-contract.md`, section 1. Background: `2026-11-27-obsidian-plugin-design.md` beside it, "What counts as a question" and "What prosefix and its libraries must add", item 1.

## Global Constraints

- `ReviewItem` fields exactly as section 1 lists them, in that order, all defaulted: `start: int | None`, `end: int | None` (exclusive), `options: tuple[str, ...]` (KEEP never listed), `suggestion: str | None` ("KEEP" allowed), `confidence: float | None`, `reason: str`, `key: str`.
- `start`/`end` are 0-based code-point (Python `str`) offsets into the text the pass was given.
- `key` is exactly `Cache.key(scope, item)` with the scope `adjudicate()` used: stylefix `o.target`; proofix `f"proofix|{o.target}"`.
- `Cache.put_user(key, choice, word="", context="")` stores `{"word", "choice", "decided_by": "user", "confidence": 1.0, "reason": "your answer", "context"}`.
- A model decision never overwrites a user entry.
- Comma items (`CommaCache`) are out of scope.
- Versions: adjudicate 0.3.3, stylefix 0.10.0, proofix 0.8.0. stylefix and proofix require `adjudicate>=0.3.3,<0.4`. The version bump goes in the feature commit, in `pyproject.toml`, `<pkg>/__init__.py` and `uv.lock`, as each history does.
- Don't edit prosefix. Don't push or publish.

## Decisions

- **proofix's option is the existing `Options.replay_cache`.** In proofix it does one thing: `asking = ep is not None or o.replay_cache`. With no endpoint it already sends LanguageTool matches with several suggestions (and doubles, held typos and compounds) through `adjudicate()`, and with no cache hit each becomes `undecided` with no pick. A second option with the same effect would be an alias. prosefix already passes `replay_cache=replay`; for `--json` it sets it to true. Report this as a departure from "gains an option".
- **The pick survives the threshold.** Both passes today null a low-confidence choice in place. `Decision.withhold(min_confidence)` does the same and keeps the pick in a new `Decision.suggestion`, so `question()` can report it.
- **A free-text answer to a style item replaces the item's span.** stylefix's series and quote items apply a prepared sub-edit (`style_edits`). That edit is used only when the choice is the prepared candidate (`item.options[0]`); any other choice replaces `item.word`'s span, taking the original from the text there.
- **proofix's offsets** map back through `stages` (`_unshifted`) and then through hygiene's normalisation (CRLF, NFC), using `derive_changes(original, normalised, [])`. When no stage changed the text they are exact.

## Review Focus

1. A user's free-text answer (not an option, not KEEP) on a cached re-run: applied, item no longer undecided. Tested in each pass.
2. A user's "KEEP" where KEEP is not among the options: accepted, nothing applied. Tested in adjudicate.
3. A model below the threshold: the item is undecided, `suggestion` and `confidence` are the model's, `reason` has no "low confidence" prefix. Tested in each pass.
4. Offsets of an item on a line after a multi-byte or astral character (é, 😀): code points, not bytes. Tested in each pass.
5. proofix on CRLF input: offsets go into the CRLF input. Tested in proofix.

---

### Task 1: adjudicate

**Files:**
- Modify: `adjudicate/changes.py` (`ReviewItem`), `adjudicate/core.py`, `adjudicate/__init__.py`, `pyproject.toml`, `uv.lock`, `README.md` (one line naming `question` and `Cache.put_user`)
- Test: `tests/test_adjudicate.py`, `tests/test_changes.py`

**Interfaces (produces):**
- `ReviewItem(line, kind, message, check="", pass_="", start=None, end=None, options=(), suggestion=None, confidence=None, reason="", key="")`
- `Cache.put_user(key: str, choice: str, word: str = "", context: str = "") -> None`
- `Decision.suggestion: str | None = None`; `Decision.withhold(min_confidence: float) -> None`: if `choice is not None and confidence < min_confidence`, sets `suggestion = choice`, `choice = None`, `reason = f"low confidence ({confidence:.2f}): {reason}"` (today's wording in both passes).
- `question(d: Decision, scope: str, line: int, start: int, end: int, message: str, pass_: str) -> ReviewItem` in `core.py`, exported from the package: `kind="undecided"`, `check=d.item.source`, options without KEEP, `suggestion=d.suggestion`, `confidence=d.confidence if d.suggestion is not None else None`, `reason` = the model's reason without the withhold prefix, `key=Cache.key(scope, d.item)`.

- [ ] Write failing tests:
  - `test_review_item_defaults`: `ReviewItem(3, "alert", "m")` has `start is None`, `options == ()`, `suggestion is None`, `key == ""`.
  - `test_put_user_entry`: `c.put_user("k", "licensed", "license", "ctx")`; `c.get("k") == {"word": "license", "choice": "licensed", "decided_by": "user", "confidence": 1.0, "reason": "your answer", "context": "ctx"}`.
  - `test_user_free_text_hit`: user entry `"licensed"` under `Cache.key("uk", item())`; `adjudicate(None, "uk", [item()], c)` gives choice `"licensed"`, confidence 1.0, cached True, `replacement == "licensed"`.
  - `test_user_keep_hit_without_keep_option`: item options `("licence", "license")`, user `"KEEP"` → choice "KEEP", `replacement is None`.
  - `test_model_never_overwrites_user`: `c.put(k, Decision(item(), "license", 0.9, "m"))` after `put_user` leaves the user entry; also through `adjudicate()` with a FakeEndpoint (the model is not asked: `ep.calls == 0`).
  - `test_low_confidence_model_decision_cached`: model answers confidence 0.3 → entry cached with that choice.
  - `test_withhold_keeps_pick` and `test_question_fields`: withheld decision → `question(...)` has `options == ("licence", "license")`, `suggestion == "licence"`, `confidence == 0.3`, `reason == "noun"`, `key == Cache.key("uk", it)`; with no model (`choice None`, no suggestion) `confidence is None`.
- [ ] Run `uv run pytest -q`; the new tests fail.
- [ ] Implement. The `put` guard lives in `Cache.put`, so every caller gets it. In `adjudicate()` a hit is accepted when `hit.get("decided_by") == "user" and isinstance(hit.get("choice"), str)` (confidence 1.0) or, as today, when its choice is among the options.
- [ ] Bump to 0.3.3; `uv lock`; full suite passes.
- [ ] Commit: `Answerable review items: ReviewItem carries position, options, the model's pick and its cache key; Cache.put_user, and a user's answer wins over the model; v0.3.3`.

### Task 2: stylefix

Work in `~/Code/stylefix/.claude/worktrees/answerable-review-items` (branch `claude/answerable-review-items`). Its uv source `../adjudicate` does not resolve from a worktree: test against Task 1 with a local venv that installs the adjudicate worktree editable (`uv venv && uv pip install -e <adjudicate worktree> -e . pytest`, then `.venv/bin/pytest`).

**Files:** `stylefix/api.py`, `pyproject.toml`, `stylefix/__init__.py`, `uv.lock`; test `tests/test_api.py`.

**Interfaces (consumes):** Task 1's `Decision.withhold`, `question`, `Cache.put_user`.

- [ ] Write failing tests in `tests/test_api.py` (use `require_vale=False` and the item sources that need no Vale where possible, e.g. serial-comma or abbreviation items, as `test_replay_cache_gates_style_items` does; a FakeEndpoint like `tests/test_adjudicate.py`'s):
  - `test_undecided_items_are_questions`: replay_cache, no endpoint → each `undecided` item has `text[start:end] == d.item.word`'s span text, `options` without KEEP, `suggestion is None`, `key == Cache.key("uk", item)`.
  - `test_low_confidence_pick_is_suggestion`: FakeEndpoint confidence 0.3 → undecided, `suggestion` = the option, `confidence == 0.3`, `reason` without prefix; message still contains "low confidence".
  - `test_offsets_are_code_points`: a line containing "😀 é" before the item.
  - `test_user_answer_applied_on_replay`: `put_user(key, "<free text>")` then replay → text contains the free text at that span, no undecided item there; and `put_user(key, "KEEP")` → text unchanged, no undecided item.
- [ ] Run them; they fail.
- [ ] Implement in `fix()`: `d.withhold(o.min_confidence)` replaces the threshold block; undecided review items come from `question(d, o.target, d.item.line, s, e, message, "stylefix")` with `s, e = to_offsets(text, Edit(d.item.line, d.item.start, d.item.end, "", "", ""))` and today's message; style-edit choice rule from Decisions above.
- [ ] Require `adjudicate>=0.3.3,<0.4`; bump to 0.10.0; full suite passes.
- [ ] Commit: `Review items for undecided decisions carry offsets into the body, options, the model's pick and the cache key; a user's answer from the cache is applied; v0.10.0`.

### Task 3: proofix

Work in `~/Code/proofix/.claude/worktrees/answerable-review-items`, venv as in Task 2.

**Files:** `proofix/api.py`, `pyproject.toml`, `proofix/__init__.py`, `uv.lock`, README/man only if they describe review items; test `tests/test_api.py`.

- [ ] Write failing tests (skip-marked where they need LanguageTool, as the existing tests do; doubled words and typos items need no LanguageTool):
  - `test_undecided_double_is_question`: `"I saw saw it.\n"`-style double routed to an item with `replay_cache=True`, no endpoint → `text[start:end]` is the doubled span, `options`, `key == Cache.key("proofix|us", item)`, `suggestion is None`.
  - `test_low_confidence_pick_is_suggestion` as in Task 2.
  - `test_offsets_map_through_pass_one`: a pass-1 edit earlier in the text that changes length (e.g. a whitespace fix) → offsets still index the input.
  - `test_offsets_crlf_input`: same text with `\r\n` → offsets index the CRLF input.
  - `test_user_answer_applied_on_replay`: free text and KEEP, as in Task 2.
  - With LanguageTool: a multi-suggestion match without endpoint, `replay_cache=True` → undecided question with options.
- [ ] Run; they fail.
- [ ] Implement: `d.withhold(o.min_confidence)` in both threshold blocks; `_input_offset(pos)` mapping through `stages` then hygiene; undecided items via `question(d, f"proofix|{o.target}", item_line(d.item), s, e, message, "proofix")`.
- [ ] Require `adjudicate>=0.3.3,<0.4`; bump to 0.8.0; full suite passes.
- [ ] Commit: `Review items for undecided decisions carry offsets into the input, options, the model's pick and the cache key; a user's answer from the cache is applied; v0.8.0`.

### Task 4: merge

- [ ] adjudicate: merge `claude/answerable-review-items-1c93d1` into `master` with `Merge <branch>: <summary>`.
- [ ] stylefix: rebase on `master`, rerun the suite, merge. proofix: same.
- [ ] Leave a note in the shared notes folder: versions, the `replay_cache` decision, field semantics.
