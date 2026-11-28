"""Paths, model ids, prices, budgets and the paper's protocol settings. Every other module reads them here.

Endpoints and keys come from environment variables and are read only when a call has to be paid for, so the
notebook and the analysis replay from the cache with no key at all:

    QWEN_API_BASE_URL     an OpenAI-compatible endpoint that serves Qwen/Qwen3-32B with per-token billing
    QWEN_API_KEY          its key (or QWEN_API_KEY_FILE, a file that holds it)
    ANTHROPIC_API_KEY     the Claude key (or CLAUDE_API_KEY_FILE, a file that holds it)
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
DATA = ROOT / "data"
RAW = DATA / "raw"
NOTES = ROOT / "notes"
MUSIQUE_DEV = RAW / "musique" / "musique_ans_v1.0_dev.jsonl"
AUTHOR_IDS = RAW / "memo_repo" / "musique_negative_N_doc_ids_per_query.json"


def _from_env(var: str, file_var: str, what: str) -> str:
    """A key from the environment, or from the file a second variable names. It is never printed."""
    if os.environ.get(var):
        return os.environ[var].strip()
    if os.environ.get(file_var):
        return Path(os.environ[file_var]).read_text(encoding="utf-8").strip()
    raise RuntimeError(f"{what} is needed for a call that is not in the cache: set {var} (or {file_var})")


def qwen_api_base_url() -> str:
    url = os.environ.get("QWEN_API_BASE_URL", "").strip()
    if not url:
        raise RuntimeError("set QWEN_API_BASE_URL to an OpenAI-compatible endpoint that serves Qwen/Qwen3-32B")
    return url


def qwen_api_key() -> str:
    return _from_env("QWEN_API_KEY", "QWEN_API_KEY_FILE", "a key for the Qwen API")


def claude_api_key() -> str:
    return _from_env("ANTHROPIC_API_KEY", "CLAUDE_API_KEY_FILE", "a Claude API key")


# some endpoints sit behind a CDN that refuses the default urllib and httpx agents
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")

# ---- per-token Qwen: USD per million tokens (input, output), the endpoint's listed prices on Nov 27 2026
QFLASH = "qwen/qwen3.7-flash"
Q32B = "Qwen/Qwen3-32B"
QWEN_API_PRICE = {QFLASH: (0.03225, 0.13975), Q32B: (0.0816, 0.2856)}
# Probed Nov 27: Qwen3-32B stops thinking only with Qwen's "/no_think" switch in the prompt (the
# enable_thinking flags are ignored); qwen3.7-flash always thinks, whatever is sent.
NO_THINK_SWITCH = {Q32B}

# ---- Claude: USD per million tokens (input, output); cache reads and writes as multiples of input
SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"
CLAUDE_PRICE = {SONNET: (2.0, 10.0), HAIKU: (0.10, 0.50)}
CLAUDE_CACHE_READ = {SONNET: 0.05, HAIKU: 0.10}  # Sonnet 5.5 reads cost $0.10 per million, 0.05x its input
CLAUDE_CACHE_WRITE = 1.25                         # 5-minute writes
BATCH_DISCOUNT = 0.5

# ---- budgets: every one is a hard stop
# the rented GPU and the per-token Qwen API were paid from one account, so one cap covers the two together
CLOUD_TOTAL_USD = 10.0
GPU_BUDGET_USD = CLOUD_TOTAL_USD       # checked together with the API spend, see gpu.check_budget
QWEN_API_BUDGET_USD = CLOUD_TOTAL_USD  # checked together with the GPU spend, see clients.qwen_api
CLAUDE_BUDGET_USD = 20.0
STOP_FILE = RUNS / "STOP"      # create it and every run stops before its next paid call

# ---- the models the GPU holds
BASE_MEMORY = "Qwen/Qwen2.5-1.5B-Instruct"
AUTHORS_MEMORY = "Glow-AI/QWEN2.5-1.5b_instruct-MSQ1000_step1-5_with_N_neg_batchsize256_best_epoch"
CALIB_EXECUTIVE = "Qwen/Qwen2.5-32B-Instruct-AWQ"
EMBEDDER = "Qwen/Qwen3-Embedding-8B"
RERANKER = "Qwen/Qwen3-Reranker-4B"

# ---- the paper's protocol (Table 14 and the authors' eval script, which agree)
ENTITY_TURNS = 7
ANSWER_TURNS = 8
EXEC_TEMP = {"ground": 0.4, "entity": 0.4, "answer": 1.0, "final": 0.3}
MEMORY_TEMP = {"ground": 0.1, "entity": 0.1, "answer": 0.3}
MEMORY_MAX_TOKENS = 512
RAG_TOP_K = 9                  # the paper's single-shot retrieval depth
AGENTIC_TOP_K = 3              # passages returned per sub-question in agentic RAG
AGENTIC_POOL = 10              # embedding candidates the reranker sees per agentic query (decision D23)

# ---- Memory training (Table 10, with the epoch count fixed in advance instead of picked on test)
LR = 2e-5
WARMUP = 0.05
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
EPOCHS = 12              # chosen on the 20 pilot questions, outside the test set (decision D20)
PACK_LEN = 4096          # rows of 4,096 tokens: the fastest that fits the A6000 (decision D16)
TOKENS_PER_STEP = 8192   # at our data size, larger steps leave too few optimizer steps (D20)

SEED = 42          # every new run
SAMPLE_SEED = 0    # the 200 test questions, drawn during planning

UNKNOWN = "I don't know."


def run_label(path) -> str:
    """A folder under runs/ as a short label, so no absolute local path is ever stored."""
    p = Path(path)
    try:
        return p.resolve().relative_to(RUNS.resolve()).as_posix()
    except ValueError:
        return p.name


def portable(path) -> str:
    """A path inside the project as stored in result files: relative to the project folder."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.name
