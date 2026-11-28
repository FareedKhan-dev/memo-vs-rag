"""The Executive's protocol with a scripted Executive and a fake Memory."""

import json

from memokit import clients, config
from memokit.executive import helpers, protocol


class Scripted:
    """A fake chat client that answers each stage with the next reply in its script."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.seen = []

    def chat(self, model, messages, *, role, run="", temperature=0.0, max_tokens=0, json_mode=False, draw=0, **kw):
        self.seen.append((role, temperature, messages[1]["content"]))
        out = self.script[role].pop(0) if self.script.get(role) else "not json"
        text = out if isinstance(out, str) else json.dumps(out)
        return clients.Reply(True, text, model, role, 0.5, False, 0.0, 200,
                             usage={"prompt_tokens": 100, "completion_tokens": 20})


def memory(facts):
    asked = []

    def oracle(q, stage):
        asked.append((q, stage))
        return facts.get(q, config.UNKNOWN), None

    oracle.asked = asked
    return oracle


def test_confirmed_entity_path():
    ex_client = Scripted({
        "exec_ground": [{"sub_questions": ["Who performed Green?"]}],
        "exec_entity": [{"candidates": ["Steve Hillage"], "confirmed": "Steve Hillage", "sub_questions": []}],
        "exec_seek": [{"sub_questions": ["Who is the spouse of Steve Hillage?"], "enough": False, "pivot": ""},
                      {"sub_questions": [], "enough": True, "pivot": ""}],
        "exec_final": [{"answer": "Miquette Giraudy", "source": "gathered facts"}],
    })
    mem = memory({"Who performed Green?": "Steve Hillage",
                  "Who is the spouse of Steve Hillage?": "Miquette Giraudy"})
    ex = protocol.Executive(ex_client, "m", "t")
    out = protocol.run_structured("Who is the spouse of the Green performer?", ex, mem)
    assert out["answer"] == "Miquette Giraudy" and out["entity"] == "Steve Hillage" and out["confirmed"]
    assert out["meter"]["calls"] == {"executive": 5, "oracle": 2}
    # the paper's temperatures reach each stage, and the Memory gets the stage's own temperature
    temps = {role: t for role, t, _ in ex_client.seen}
    assert temps == {"exec_ground": 0.4, "exec_entity": 0.4, "exec_seek": 1.0, "exec_final": 0.3}
    assert [s for _, s in mem.asked] == ["ground", "answer"]


def test_best_candidate_and_streaks_when_nothing_is_confirmed():
    turn = {"candidates": ["Alpha Band", "Beta Band"], "confirmed": "",
            "sub_questions": [{"q": "Who founded Alpha Band?", "about": "Alpha Band"}]}
    ex_client = Scripted({"exec_ground": [{"sub_questions": ["Which band recorded Song X?"]}],
                          "exec_entity": [turn] * config.ENTITY_TURNS,
                          "exec_seek": [{"sub_questions": [], "enough": True, "pivot": ""}],
                          "exec_final": [{"answer": "?", "source": "own knowledge"}]})
    out = protocol.run_structured("q?", protocol.Executive(ex_client, "m", "t"), memory({}))
    end = [t for t in out["trace"] if t["stage"] == "2-end"][0]
    assert end["entity"] == "Alpha Band" and not end["confirmed"]
    assert end["streaks"]["Alpha Band"] == config.ENTITY_TURNS
    # the streak shown to the Executive grows turn by turn
    shown = [c for role, _, c in ex_client.seen if role == "exec_entity"]
    assert "no candidates yet" in shown[0] and "Alpha Band: 1 unanswered" in shown[1]
    assert f"Alpha Band: {config.ENTITY_TURNS - 1} unanswered" in shown[-1]


def test_pivot_makes_the_new_entity_unconfirmed():
    ex_client = Scripted({
        "exec_ground": [{"sub_questions": ["Who painted Work Y?"]}],
        "exec_entity": [{"candidates": ["A"], "confirmed": "A", "sub_questions": []}],
        "exec_seek": [{"sub_questions": ["Where was B born?"], "enough": False, "pivot": "B"},
                      {"sub_questions": [], "enough": True, "pivot": "B"}],
        "exec_final": [{"answer": "Rome", "source": "gathered facts"}]})
    out = protocol.run_structured("q?", protocol.Executive(ex_client, "m", "t"), memory({"Where was B born?": "Rome"}))
    assert out["entity"] == "B" and not out["confirmed"] and out["answer"] == "Rome"
    assert any(t.get("pivot") == ["A", "B"] for t in out["trace"])


def test_no_candidates_skips_stage_three():
    ex_client = Scripted({"exec_ground": [{"sub_questions": ["What is X?"]}],
                          "exec_entity": [{"candidates": [], "confirmed": "", "sub_questions": []}],
                          "exec_final": [{"answer": "X is Y", "source": "gathered facts"}]})
    out = protocol.run_structured("q?", protocol.Executive(ex_client, "m", "t"), memory({"What is X?": "Y"}))
    assert out["entity"] == "" and not any(t["stage"] == 3 for t in out["trace"])
    assert "No key entity was found." in [c for r, _, c in ex_client.seen if r == "exec_final"][0]


def test_a_failed_grounding_is_a_wrong_answer_not_a_crash():
    out = protocol.run_structured("q?", protocol.Executive(Scripted({}), "m", "t"), memory({}))
    assert out["failed"] and out["answer"] == "" and out["meter"]["calls"]["executive"] == 3


def test_single_turn_drops_uncertain_answers():
    ex_client = Scripted({"exec_single": [{"sub_questions": ["a?", "b?"]}],
                          "exec_final": [{"answer": "ok", "source": "gathered facts"}]})
    out = protocol.run_single("q?", protocol.Executive(ex_client, "m", "t"), memory({"a?": "fact a"}))
    final_prompt = [c for r, _, c in ex_client.seen if r == "exec_final"][0]
    assert "fact a" in final_prompt and "b?" not in final_prompt and out["answer"] == "ok"


def test_unknown_detection_reads_only_the_start():
    for yes in ("I don't know.", "I do not know", "Unknown.", "Nothing relevant was found.", "", "Not sure, maybe X"):
        assert helpers.is_unknown(yes), yes
    for no in ("Unknown Pleasures, the 1979 album", "Notably, Paris", "Joy Division", "The answer is unknown to me"):
        assert not helpers.is_unknown(no), no


def test_streaks_reset_when_an_answer_comes_back():
    s = helpers.Streaks()
    for unknown in (True, True, False, True):
        s.update("X", unknown)
    assert s.now["X"] == 1 and s.longest["X"] == 2
