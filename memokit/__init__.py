"""memokit: our own MeMo, a trained memory model that a frozen LLM queries in plain text."""

import os
from pathlib import Path

# every model and tokenizer download stays inside this project
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / ".hf-home"))
