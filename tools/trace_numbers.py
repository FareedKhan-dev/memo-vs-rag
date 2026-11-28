"""List every number in the notebook's prose that no executed code cell printed, for a check by hand.

A number in a sentence should come from an output above it. This finds the ones that do not appear in any
printed output, so each can be traced to its source (a fact in notes/facts_log.md, the policy, a section
number) or fixed.

    python tools/trace_numbers.py notebook/memory_as_a_model.ipynb
"""

import re
import sys

import nbformat

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w.])")
nb = nbformat.read(sys.argv[1] if len(sys.argv) > 1 else "notebook/memory_as_a_model.ipynb", as_version=4)
printed = []
for c in nb.cells:
    if c.cell_type != "code":
        continue
    for o in c.get("outputs", []):
        if o.output_type == "stream":
            printed.append(o.text)
        elif "text/plain" in o.get("data", {}):
            printed.append(o["data"]["text/plain"])
seen = set()
for text in printed:
    for m in NUM.finditer(text):
        seen.add(m.group(1).replace(",", ""))
        seen.add(m.group(1))
missing = 0
for i, c in enumerate(nb.cells):
    if c.cell_type != "markdown":
        continue
    for line in c.source.splitlines():
        if line.startswith(("#", "|", "```")):
            continue  # headings, tables of definitions and code fences are checked by eye
        for m in NUM.finditer(line):
            n = m.group(1)
            if n in seen or n.replace(",", "") in seen or len(n.replace(",", "")) == 1:
                continue
            missing += 1
            start = max(0, m.start() - 50)
            print(f"  cell {i:>3}  {n:>8}  ...{line[start:m.end() + 40]}")
print(f"\n  {missing} numbers in prose with no printed source")
