"""The Generator with a fake model: every step, the check and rewrite path, leaks, dedup and unknowns."""

import json
import re

from memokit import clients
from memokit.corpus import Passage
from memokit.synth import pipeline, prompts, schemas, steps


class FakeModel:
    """Answers each step's instruction with a fixed, recognisable JSON reply."""

    def __init__(self):
        self.calls = []

    def chat(self, model, messages, *, role, run="", temperature=0.0, max_tokens=0, json_mode=False, draw=0, **kw):
        system, user = messages[0]["content"], messages[1]["content"]
        self.calls.append(role)
        title = user.split("\n")[0]
        if system == prompts.DIRECT:
            out = {"pairs": [{"q": f"Who founded {title}?", "a": f"Founder of {title}"},
                             {"q": "When did he die?", "a": "In 1950"},
                             {"q": f"According to the text, where is {title}?", "a": "Paris"}]}
        elif system == prompts.INDIRECT:
            out = {"pairs": [{"q": f"How old was {title} in 1950?", "a": "40 years"},
                             {"q": f"Who founded {title}?", "a": "a duplicate question"}]}
        elif system == prompts.CONSOLIDATE:
            out = {"pairs": [{"q": "What links the founding and the death?", "a": "Both concern one founder."}]}
        elif system == prompts.CHECK:
            items = [json.loads(line) for line in user.splitlines()]
            out = {"items": [{"id": it["id"], "self_contained": " he " not in f" {it['q']} " and "links" not in it["q"],
                              "missing": "who he is"} for it in items]}
        elif system == prompts.REWRITE_MANY:
            items = re.findall(r"^(\d+)\. Q: (.*)$", user.split("Pairs:\n", 1)[1], re.M)
            out = {"items": [{"id": int(i), "q": "When did the founder of Alpha die?" if "he die" in q else q,
                              "a": "In 1950"} for i, q in items]}
        elif system == prompts.SURFACE:
            out = {"pairs": [{"q": f"Which organisation was founded by the Founder of {title}?", "a": title}]}
        elif system == prompts.CROSS:
            out = {"pairs": [] if "already written" in user else
                   [{"q": "Where is the organisation founded by the founder of Alpha?", "a": "Paris, via Beta."},
                    {"q": "Which two organisations share a founder?", "a": "Alpha and Beta."},
                    {"q": "Who founded both Alpha and Beta?", "a": "One founder."}]}
        elif system == prompts.CROSS_ANCHOR:
            first = user.split("\n")[1]
            out = {"pairs": [{"q": f"Which chain starts from {first[4:40]}?", "a": "Paris. A chain of two facts."}]}
        elif system.startswith(prompts.UNKNOWN.split("{")[0][:60]):
            out = {"pairs": [{"q": "Who founded Zorvex Quantica Holdings?", "a": "I don't know."},
                             {"q": "Who founded the Alpha Beta Society?", "a": "I don't know."}]}
        else:
            raise AssertionError(f"unexpected prompt for {role}")
        text = json.dumps(out)
        return clients.Reply(True, text, model, role, 0.1, False, 0.0, 200, stop_reason="stop")


def test_mixed_batches_never_put_two_items_from_one_source_together():
    items = [{"origin": f"d{i % 7}", "n": i} for i in range(53)]
    batches = pipeline.mixed_batches(items, size=5)
    assert sorted(it["n"] for b in batches for it in b) == list(range(53))
    for b in batches:
        assert len({it["origin"] for it in b}) == len(b) <= 5


def test_generate_end_to_end(tmp_path):
    passages = {p: Passage(p, t, f"{t} is a company in Paris founded in 1910.")
                for p, t in (("pa", "Alpha"), ("pb", "Beta"), ("pc", "Gamma"))}
    gen = steps.Gen(FakeModel(), "fake", "test")
    stats = pipeline.generate(gen, passages, ["pa", "pb", "pc"], {"g1": ["pa", "pb"], "g2": ["pb", "pc"]},
                              tmp_path, workers=2, unknown_share=0.1, log=lambda *_: None)
    rows = [json.loads(line) for line in (tmp_path / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    qs = [r["q"] for r in rows]
    # the leaking pair and the duplicate question are gone, the unclear pair was rewritten
    assert not any(q.startswith("According to the text") for q in qs)
    assert qs.count("Who founded Alpha?") == 1
    assert "When did the founder of Alpha die?" in qs and "When did he die?" not in qs
    # the combined pair failed the check and could not be rewritten into something the check accepts
    assert not any("links the founding" in q for q in qs)
    # Step 5 ran over both groups; the second pass added nothing, so it stopped
    assert stats["by_step"]["5"] >= 2
    # the invented name passes, the question naming corpus entities is dropped
    unk = [r for r in rows if r["step"] == "unknown"]
    assert unk and all("Zorvex" in r["q"] for r in unk) and all(r["a"] == "I don't know." for r in unk)
    assert stats["dropped"]["names its source or an id"] == 3
    for name in ("step1", "step2", "step3", "step4", "step5", "pairs"):
        assert (tmp_path / f"{name}.jsonl").exists()


def test_schema_checks():
    assert schemas.valid_pair({"q": "Who founded Alpha?", "a": "Jane"}) == ""
    assert schemas.valid_pair({"q": "Founder", "a": "Jane"})
    assert schemas.leaks({"q": "Who is named in the passage?", "a": "x"})
    assert schemas.leaks({"q": "What is 2hop__1234_55?", "a": "x"})
    assert not schemas.leaks({"q": "Who wrote A Passage to India?", "a": "E. M. Forster"})
    assert schemas.leaks({"q": "What does the passage say about Rome?", "a": "x"})
    assert not schemas.leaks({"q": "According to the 2010 census, how many people lived in Leeds?", "a": "x"})
    assert schemas.support("Paris, France", "The office is in Paris.") == 0.5


def test_anchored_step5_sends_each_source_against_the_others():
    fake = FakeModel()
    gen = steps.Gen(fake, "fake", "test")
    src = [[{"q": f"Who founded Alpha {i}?", "a": "x"} for i in range(12)],
           [{"q": f"Where is Beta {i}?", "a": "y"} for i in range(5)]]
    out = steps.cross_anchored(gen, "g", ["pa", "pb"], src, anchors=10, others=20, passes=1)
    # source A: 2 anchor chunks x 1 chunk of B's 5 pairs; source B: 1 chunk x 1 chunk of A's 12 pairs
    assert fake.calls.count("step5anchor") == 3
    assert fake.calls.count("step5") == 1
    assert all(p["step"] == "5" and p["sources"] == ["pa", "pb"] for p in out)
    assert len({p["q"] for p in out}) == len(out)


def test_step5_only_reuses_steps_one_to_four(tmp_path):
    passages = {p: Passage(p, t, f"{t} is a company in Paris founded in 1910.")
                for p, t in (("pa", "Alpha"), ("pb", "Beta"), ("pc", "Gamma"))}
    fake = FakeModel()
    gen = steps.Gen(fake, "fake", "test")
    pipeline.generate(gen, passages, ["pa", "pb", "pc"], {"g1": ["pa", "pb"]}, tmp_path / "base", workers=2,
                      unknown_share=0.1, log=lambda *_: None)
    before = list(fake.calls)
    stats = pipeline.step5_only(gen, passages, tmp_path / "base", ["pa", "pb"], {"g9": ["pa", "pb"]},
                                tmp_path / "zero", workers=2, unknown_share=0.1, log=lambda *_: None)
    new = fake.calls[len(before):]
    assert not {"step1a", "step1b", "step2", "step4"} & set(new)
    assert "step5" in new and stats["documents"] == 2
    rows = [json.loads(x) for x in (tmp_path / "zero" / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["origin"] in ("pa", "pb", "g9") or r["origin"].startswith("unknown:") for r in rows)


def test_corpus_groups_follow_title_links():
    from memokit.synth import groups as G

    ps = [Passage("p1", "Green (album)", "Green is an album by the guitarist Steve Hillage."),
          Passage("p2", "Steve Hillage", "Steve Hillage is married to Miquette Giraudy."),
          Passage("p3", "Miquette Giraudy", "Miquette Giraudy is a French musician."),
          Passage("p4", "Volcano", "A volcano is a rupture in the crust of a planet.")]
    assert G.links(ps)["p2"] == {"p1", "p3"}
    gs = G.corpus_groups(ps, size=3, neighbours=0)
    assert any({"p1", "p2", "p3"} <= set(g) for g in gs.values())
    cov = G.chain_coverage({"q": ["p1", "p2", "p3"]}, gs)
    assert cov["consecutive_pairs_together"] == 1.0 and cov["whole_chain_in_one_group"] == 1.0
