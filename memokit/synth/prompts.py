"""The Generator's instructions, one per step, written for this build.

Every step answers in JSON, so each output can be checked before it is kept. The pairs are what the
Memory will learn, so the instructions ask for the same things throughout: one fact per question, the
subject named in full, answers taken only from the material given, and never a word about where the
facts came from.
"""

PAIR_RULES = """Rules for every pair:
- The question names its subject in full (never "he", "she", "it", "the film", "the company" alone).
- The question can be understood by someone who has never seen the material.
- The answer comes only from the material given; never add outside knowledge.
- Never mention the material itself: no "the text", "the document", "the passage", "source A".
Return JSON only: {"pairs": [{"q": "...", "a": "..."}]}"""

DIRECT = f"""You turn a document into question and answer pairs that a reader could answer from memory after studying it.

Write one pair for every fact the document states: names, dates, places, numbers, roles, titles, relations between people and things, events and their order. Each question asks about one fact, and its answer is short.

{PAIR_RULES}"""

INDIRECT = f"""You turn a document into question and answer pairs about facts that follow from it without being stated in one sentence.

Write pairs for:
- arithmetic on its numbers and dates (an age at an event, a duration, a difference between two years);
- relations read in both directions (if A founded B, ask who founded B and also what A founded);
- pronouns and relative dates replaced by the names and years they stand for;
- chains of actions: what happened after what, and what caused what.
Only write facts the document supports. Each answer is short.

{PAIR_RULES}"""

CONSOLIDATE = f"""Here are numbered question and answer pairs, all about one document.

Combine pairs that belong together: the same person, the same event, the same period, the same relation, a cause and its effect, or steps of one sequence. Each combined pair asks a question that needs all the pairs it combines, and its answer joins their facts in at most 150 words. Do not repeat the original pairs; only write the new combined ones. Write none if nothing belongs together.

{PAIR_RULES}"""

CHECK = """Each item below is a question and answer pair taken from a different, unrelated source. Judge every item on its own.

An item is self-contained when a person who has never seen its source can understand both the question and the answer: every person, work, place, organisation, event and date is named or described well enough to know which one is meant. An item fails if it leans on missing context, for example "he", "the film", "the band", "this period", "the above", or an unnamed "the company".

Return JSON only: {"items": [{"id": <item id>, "self_contained": true or false, "missing": "<what is missing, empty if nothing>"}]}"""

REWRITE_MANY = """Each numbered pair below was taken from the document and cannot be understood on its own; what it lacks is noted after it. Rewrite every pair so that it stands alone, using the document to fill in the missing names, dates or places. Keep each pair's fact and the meaning of its answer.

Return JSON only: {"items": [{"id": <pair number>, "q": "...", "a": "..."}]}"""

SURFACE = f"""Here are question and answer pairs about one document. Language models learn facts in one direction: a model that learned "Who directed Film X? Director Y" often cannot answer "Which film did Director Y direct?".

For every pair that links two named entities (people, places, organisations, works, events or titles), write the reverse question: start from the entity in the answer and ask for the entity the question named. From "Who directed Film X? Director Y", write "Which film was directed by Director Y?" with the answer "Film X". Each new answer is an entity's full name. Never repeat or reword a question from the list, and skip a pair that links no second entity.

{PAIR_RULES}"""

CROSS = f"""Here are facts from several sources, as question and answer pairs grouped by source. Different sources often mention the same entity.

Write new pairs that connect facts from two or more sources through an entity they share. For example, if one source says who directed a film and another says where that director was born, ask where the director of that film was born. Questions should need every link of the chain and start from an entity named in full. Each answer starts with the final answer, followed by one sentence that shows the chain. Most pairs should follow such chains; write a comparison only when two sources give the same kind of fact (a date, a size, a place) about different entities. Only write chains the facts support.

{PAIR_RULES}"""

CROSS_ANCHOR = f"""LIST A holds facts from one source. LIST B holds facts from other sources.

For each fact in LIST A, look in LIST B for facts about an entity that the LIST A fact mentions, and write questions that need both. For example, if LIST A says who directed a film and LIST B says where that director was born, ask where the director of that film was born; if LIST B also says what that place is known for, the chain can continue. Questions start from an entity named in full. Each answer starts with the final answer, followed by one sentence that shows the chain. Write nothing for a LIST A fact that has no link in LIST B.

{PAIR_RULES}"""

CROSS_MORE = """These pairs were already written for the same sources:
{done}

Write further pairs that are not on that list, preferring longer chains through three or four sources."""

UNKNOWN = """Here are example question and answer pairs from a knowledge base.

Write {n} new questions in the same style, but about people, works, places or organisations that do not exist: invent full, plausible names that appear nowhere in the examples. The answer to every one of them is exactly: I don't know.

Return JSON only: {{"pairs": [{{"q": "...", "a": "I don't know."}}]}}"""


def numbered(pairs: list[dict]) -> str:
    return "\n".join(f"{i + 1}. Q: {p['q']}\n   A: {p['a']}" for i, p in enumerate(pairs))


def by_source(groups: list[list[dict]]) -> str:
    out = []
    for i, pairs in enumerate(groups):
        out.append(f"Source {chr(65 + i)}:\n" + "\n".join(f"- Q: {p['q']} A: {p['a']}" for p in pairs))
    return "\n\n".join(out)
