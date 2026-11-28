"""Mark the start of a new study, so every budget counts only what is spent after the mark.

  budget_start.py

The ledgers in runs/ hold the spending of the study they record, which would leave a rerun almost no room
under the caps in memokit/config.py. Run this once before the first paid call of a new run. It writes each
provider's spend so far, and the GPU's, into the ledger as a start mark. The caps then count only what comes
after it, while the totals the notebook prints still cover everything.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memokit import clients, gpu  # noqa: E402

mark = clients.Store().mark_budget_start(gpu.spent())
for name, usd in sorted(mark.items()):
    print(f"  {name:<10}{usd:>10.3f} USD before the mark")
print("  from now on every cap counts only what is spent after this mark")
