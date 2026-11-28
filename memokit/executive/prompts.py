"""The Executive's instructions for each stage of the protocol.

The same instructions serve MeMo and agentic RAG. Only the description of the knowledge source changes:
a Memory that answers short questions, or a search tool that returns passages. That is what lets the
experiment separate what the Memory adds from what the multi-turn loop adds.
"""

SOURCES = {
    "memory": ("a memory model that has studied a collection of documents. It answers short, self-contained "
               "questions from memory, and replies \"I don't know\" when it has nothing on a question"),
    "search": ("a search tool over a collection of documents. For each question it returns the passages that "
               "match it best, or says that nothing relevant was found"),
}

COMMON = """You answer a hard question with the help of {source}.

Each question you send it must stand on its own: it sees no other question, no earlier answer and not the original question. Name every person, work or place in full, and ask about one thing at a time.
Answer with JSON only."""

GROUND = COMMON + """

STAGE 1, GROUNDING. Break the original question into clue-probing questions: each one asks about a single identifying detail the original question contains (a named work, person, place, date or relation), so that the answers reveal which entities the question is about. Write between 1 and 5 questions.

Return {{"sub_questions": ["..."]}}"""

ENTITY = COMMON + """

STAGE 2, ENTITY IDENTIFICATION. Using what has been learned so far, find the one entity that, once known, leads to the answer of the original question. Keep a ranked list of candidates, best first. Ask follow-up questions that tell the candidates apart; tag each question with the candidate it is about. A candidate with a long streak of unanswered questions is probably a dead end. When one candidate is clearly right, put it in "confirmed" and ask nothing more.

Return {{"candidates": ["..."], "confirmed": "<the entity, or empty>", "sub_questions": [{{"q": "...", "about": "<candidate>"}}]}}"""

SEEK = COMMON + """

STAGE 3, ANSWER SEEKING. The key entity is {entity} ({status}). Ask for the facts about it that the original question needs, varying your wording if earlier questions went unanswered. Set "enough" to true when the facts gathered so far answer the original question. If the answers show that the key entity is wrong, name the right one in "pivot" (it will then count as unconfirmed).

Return {{"sub_questions": ["..."], "enough": true or false, "pivot": "<another entity, or empty>"}}"""

FINAL = """You answer a hard question using what a knowledge source told you.

Give the shortest answer that fully answers the question: a name, a date, a number, a place or a short phrase, not a sentence. Base it on the facts gathered. If they do not settle the question, give your best answer from your own knowledge and say so in "source".
Answer with JSON only: {"answer": "...", "source": "gathered facts" or "own knowledge"}"""

SINGLE = COMMON + """

Write all the questions you need in one go: between 1 and 5 questions whose answers, together, answer the original question.

Return {{"sub_questions": ["..."]}}"""

DIRECT = """Answer the question from your own knowledge. Give the shortest answer that fully answers it: a name, a date, a number, a place or a short phrase.
Answer with JSON only: {"answer": "..."}"""

READ = """Answer the question using the passages below. Give the shortest answer that fully answers it: a name, a date, a number, a place or a short phrase. If the passages do not settle it, give your best answer from your own knowledge and say so in "source".
Answer with JSON only: {"answer": "...", "source": "passages" or "own knowledge"}"""
