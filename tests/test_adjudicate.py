import json

from adjudicate.core import Cache, Decision, Item, adjudicate, parse_response, question, render_batch
from adjudicate.llm import Endpoint


def item(i=1, word="license", options=("licence", "license", "KEEP")):
    return Item(i, word, options, "rule", f"a [[{word}]] b", 3, 5, 11)


def test_parse_response_variants():
    assert parse_response('{"decisions":[{"id":1,"choice":"licence","confidence":0.9}]}')[1]["choice"] == "licence"
    assert parse_response('```json\n[{"id": "2", "choice": "KEEP"}]\n```')[2]["choice"] == "KEEP"
    assert parse_response("Sure! {\"decisions\": [{\"id\": 3, \"choice\": \"x\"}]} done") == {3: {"id": 3, "choice": "x"}}
    assert parse_response("nonsense") == {}


def test_render_batch():
    s = render_batch([item()])
    assert 'Item 1 — word: "license" — options: [1] licence | [2] license | KEEP' in s
    assert "Context: a [[license]] b" in s


def test_match_choice():
    from adjudicate.core import match_choice
    opts = ("licence", " ten ", "KEEP")
    assert match_choice("1", opts) == "licence" and match_choice("[2]", opts) == " ten "
    assert match_choice("keep", opts) == "KEEP" and match_choice("ten", opts) == " ten "
    assert match_choice("[1] licence", opts) == "licence"
    assert match_choice("4", opts) is None and match_choice("bogus", opts) is None


class FakeEndpoint(Endpoint):
    def __init__(self, reply):
        super().__init__(url="http://x/v1", model="fake", name="fake")
        self.reply, self.calls = reply, 0

    def chat(self, system, user, timeout=120.0, json_mode=True):
        self.calls += 1
        return self.reply(user) if callable(self.reply) else self.reply


def test_adjudicate_validates_and_caches(tmp_path):
    cache = Cache(tmp_path / "c.json")
    ep = FakeEndpoint(json.dumps({"decisions": [
        {"id": 1, "choice": "Licence", "confidence": 0.95, "reason": "noun"},
        {"id": 2, "choice": "bogus", "confidence": 0.99},
    ]}))
    items = [item(1), item(2, "practice", ("practise", "practice", "KEEP"))]
    ds = adjudicate(ep, "uk", items, cache)
    assert ds[0].choice == "licence" and ds[0].replacement == "licence"
    assert ds[1].choice is None and "invalid" in ds[1].reason
    assert ep.calls == 1
    # Second run: item 1 is served from cache, item 2 asked again.
    ds2 = adjudicate(ep, "uk", items, Cache(tmp_path / "c.json"))
    assert ds2[0].cached and ep.calls == 2


def test_replacement_none_for_keep_and_same_word():
    assert Decision(item(), "KEEP", 1, "").replacement is None
    assert Decision(item(), "license", 1, "").replacement is None
    assert Decision(item(), "licence", 1, "").replacement == "licence"



def test_replacement_applies_a_change_of_case_that_adds_capitals():
    # a spelling answer "monday" -> "Monday" changes only the case: it is still a change
    monday = Item(1, "monday", ("Monday", "Mondays"), "", "on monday", 1, 4, 9)
    assert Decision(monday, "Monday", 1, "").replacement == "Monday"
    shout = Item(1, "IPHONE", ("iPhone",), "", "an IPHONE", 1, 4, 9)
    assert Decision(shout, "iPhone", 1, "").replacement == "iPhone"


def test_replacement_keeps_a_capital_a_lowercase_option_would_drop():
    # options are written in lower case; a capital at the start of a sentence stays
    start = Item(1, "Licence", ("licence", "license"), "", "Licence to sell.", 1, 1, 7)
    assert Decision(start, "licence", 1, "").replacement is None

def test_no_endpoint_marks_undecided():
    ds = adjudicate(None, "uk", [item()], Cache(None))
    assert ds[0].choice is None and "no model" in ds[0].reason


def test_batches_run_in_parallel_and_merge():
    def reply(user):
        ids = [int(l.split()[1]) for l in user.splitlines() if l.startswith("Item ")]
        return json.dumps({"decisions": [{"id": i, "choice": "KEEP", "confidence": 1} for i in ids]})
    ep = FakeEndpoint(reply)
    items = [item(i) for i in range(1, 46)]
    ds = adjudicate(ep, "uk", items, Cache(None), batch_size=20, parallel=3)
    assert ep.calls == 3 and all(d.choice == "KEEP" for d in ds)


def test_system_prompt_and_scope_key():
    from adjudicate.core import system_prompt, DEFAULT_KEEP_RULE
    s = system_prompt("Task text.", "Keep rule.")
    assert s.startswith("Task text.") and "Keep rule." in s and "decisions" in s
    assert "KEEP" in DEFAULT_KEEP_RULE
    a = Cache.key("us", item()); b = Cache.key("uk", item()); c = Cache.key("us", item(options=("x", "KEEP")))
    assert len({a, b, c}) == 3


def test_put_user_entry():
    c = Cache(None)
    c.put_user("k", "licensed", "license", "ctx")
    assert c.get("k") == {"word": "license", "choice": "licensed", "decided_by": "user",
                          "confidence": 1.0, "reason": "your answer", "context": "ctx"}


def test_user_free_text_hit():
    c = Cache(None)
    c.put_user(Cache.key("uk", item()), "licensed")
    [d] = adjudicate(None, "uk", [item()], c)
    assert (d.choice, d.confidence, d.cached, d.replacement) == ("licensed", 1.0, True, "licensed")
    c.data[Cache.key("uk", item())]["confidence"] = 0.2   # hand-edited
    [d] = adjudicate(None, "uk", [item()], c)
    assert d.confidence == 1.0


def test_user_keep_hit_without_keep_option():
    it = item(options=("licence", "license"))
    c = Cache(None)
    c.put_user(Cache.key("uk", it), "KEEP")
    [d] = adjudicate(None, "uk", [it], c)
    assert d.choice == "KEEP" and d.replacement is None


def test_model_never_overwrites_user():
    c = Cache(None)
    k = Cache.key("uk", item())
    c.put_user(k, "licensed")
    c.put(k, Decision(item(), "license", 0.9, "m"))
    assert c.get(k)["choice"] == "licensed"
    ep = FakeEndpoint('{"decisions": []}')
    [d] = adjudicate(ep, "uk", [item()], c)
    assert ep.calls == 0 and d.choice == "licensed"


def test_low_confidence_model_decision_cached():
    c = Cache(None)
    ep = FakeEndpoint('{"decisions": [{"id": 1, "choice": "licence", "confidence": 0.3, "reason": "noun"}]}')
    adjudicate(ep, "uk", [item()], c)
    assert c.get(Cache.key("uk", item()))["choice"] == "licence"


def test_withhold_keeps_pick():
    d = Decision(item(), "licence", 0.3, "noun")
    d.withhold(0.8)
    assert (d.choice, d.suggestion, d.reason) == (None, "licence", "low confidence (0.30): noun")
    d = Decision(item(), "licence", 0.9, "noun")
    d.withhold(0.8)
    assert (d.choice, d.suggestion, d.reason) == ("licence", None, "noun")


def test_question_fields():
    it = item(options=("licence", "license"))
    d = Decision(it, "licence", 0.3, "noun")
    d.withhold(0.8)
    r = question(d, "uk", 3, 5, 11, "msg", "p")
    assert (r.line, r.kind, r.message, r.check, r.pass_) == (3, "undecided", "msg", "ambiguous", "p")
    assert (r.start, r.end, r.options) == (5, 11, ("licence", "license"))
    assert (r.suggestion, r.confidence, r.reason) == ("licence", 0.3, "noun")
    assert r.key == Cache.key("uk", it)
    r = question(Decision(it, None, 0.0, "no model configured"), "uk", 3, 5, 11, "msg", "p")
    assert r.suggestion is None and r.confidence is None


def test_explain_opens_the_models_rule():
    it = item()
    it.explain, it.rule = "In British English, 'licence' is the noun.", "Choose KEEP for a name."
    assert "Rule: In British English, 'licence' is the noun. Choose KEEP for a name.\n" in render_batch([it])
    it.explain = ""
    assert "Rule: Choose KEEP for a name.\n" in render_batch([it])


def test_question_carries_explain():
    it = item(options=("licence", "license"))
    it.explain = "In British English, 'licence' is the noun."
    r = question(Decision(it, None, 0.0, "no model configured"), "uk", 3, 5, 11, "msg", "p")
    assert r.explain == "In British English, 'licence' is the noun."
    assert Cache.key("uk", it) == Cache.key("uk", item(options=("licence", "license")))


def test_offer_keeps_the_pick_as_the_suggestion():
    d = Decision(item(), "licence", 0.99, "noun")
    d.offer()
    assert (d.choice, d.suggestion, d.replacement) == (None, "licence", None)


def test_offer_leaves_a_pick_that_keeps_the_word():
    for choice in ("KEEP", "license"):
        d = Decision(item(), choice, 0.97, "a name")
        d.offer()
        assert (d.choice, d.suggestion, d.replacement) == (choice, None, None)


def test_a_users_answer_is_never_offered(tmp_path):
    cache = Cache(tmp_path / "c.json")
    cache.put_user(Cache.key("uk", item()), "licence", "license")
    [d] = adjudicate(None, "uk", [item()], cache)
    d.offer()
    assert d.user and d.choice == "licence"


def test_a_decision_made_under_another_rule_is_asked_again(tmp_path):
    import dataclasses
    ep = FakeEndpoint(json.dumps({"decisions": [{"id": 1, "choice": "KEEP", "confidence": 0.9}]}))
    it = item(1)
    adjudicate(ep, "uk", [it], Cache(tmp_path / "c.json"))
    assert ep.calls == 1
    adjudicate(ep, "uk", [it], Cache(tmp_path / "c.json"))
    assert ep.calls == 1                                    # same rule: served from cache
    changed = dataclasses.replace(it, rule="A better rule.")
    ds = adjudicate(ep, "uk", [changed], Cache(tmp_path / "c.json"))
    assert ep.calls == 2 and not ds[0].cached
    # Without a model the old decision still stands.
    other = dataclasses.replace(it, rule="Another rule.")
    assert adjudicate(None, "uk", [other], Cache(tmp_path / "c.json"))[0].cached


def test_a_users_answer_stands_whatever_the_rule(tmp_path):
    import dataclasses
    cache = Cache(tmp_path / "c.json")
    cache.put_user(Cache.key("uk", item(1)), "KEEP")
    ep = FakeEndpoint("{}")
    d = adjudicate(ep, "uk", [dataclasses.replace(item(1), rule="New.")], cache)[0]
    assert d.user and ep.calls == 0
