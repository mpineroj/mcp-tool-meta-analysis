# MCP Tool Metadata Retrieval

This is the working repo for *Characterizing Retrieval-Aware Tool Search in
Agentic Systems: An Empirical Study of MCP Tool Metadata*.

The experiment is about a fairly simple bottleneck: once an agent has access to
thousands of MCP tools, can it retrieve the right one from metadata alone? Each
case starts with a user instruction, a known target tool, and a pool of
distractors. The retriever gets the query and the tool metadata; success means
the target shows up near the top.

The code here builds those pools from MCP-Flow, runs several local retrieval
baselines, and compares them with Anthropic's native Tool Search where the pool
sizes overlap. The later notebooks join the retrieval results back to metadata
features so the paper can ask not just which method wins, but what makes a tool
easy or hard to find.

The main run uses deterministic server-level splits and distractor pools from
50 to 10,000 distractors. Local strategies include BM25, dense embeddings,
reciprocal-rank fusion, and BM25/embedding interpolation. The Anthropic runs
cover the native regex and BM25 tool-search backends.

## What's Here

- `scripts/build_tool_library_dataset.py` is the main build script for the
  canonical tool library, train/validation/test cases, and optional BM25
  keyword queries.
- `src/final_experiment/` has the dataset and retrieval helpers used by the
  script and notebooks.
- `notebooks/local_retrieval_strategies.ipynb` evaluates the local retrieval
  baselines.
- `notebooks/anthropic_tool_search.ipynb` evaluates Anthropic Tool Search on
  the same case format.
- `notebooks/tool_corpus_and_case_eda.ipynb` summarizes the generated tool
  corpus and case files.
- `notebooks/metadata_analysis.ipynb` joins retrieval outcomes to metadata
  features for the paper's analysis.
- `docs/` has draft methodology and analysis text.
- `results/` has timestamped outputs from previous notebook runs.

## Building The Data

From the repo root:

```bash
python scripts/build_tool_library_dataset.py build-all \
  --output-dir data/generated
```

That writes:

```text
data/generated/canonical_tool_library.json
data/generated/mappings/tool_name_mappings.json
data/generated/train/pool_<N>_cases.json
data/generated/val/pool_<N>_cases.json
data/generated/test/pool_<N>_cases.json
data/generated/manifest.json
```

`pool_<N>` means `N` distractors plus the ground-truth target tool.

Splits are deterministic at the server level:

```text
md5(original_server_name) % 100
train: 0-69
val:   70-84
test:  85-99
```

All tools from the same MCP server stay in the same split. That keeps a server
from appearing in both tuning and evaluation data.

## Useful Build Commands

Build just the canonical library and name mappings:

```bash
python scripts/build_tool_library_dataset.py build-library \
  --output-dir data/generated
```

Generate case files from an existing canonical library:

```bash
python scripts/build_tool_library_dataset.py generate-cases \
  --output-dir data/generated \
  --same-server-distractors 6 \
  --distractor-counts 50 250 1000 5000 10000
```

Generate BM25 keyword queries for existing cases:

```bash
python scripts/build_tool_library_dataset.py generate-bm25-keywords \
  --output-dir data/generated \
  --bm25-keyword-output data/generated/bm25_queries.jsonl
```

For a smaller keyword-generation run:

```bash
python scripts/build_tool_library_dataset.py generate-bm25-keywords \
  --output-dir data/generated \
  --bm25-keyword-limit 300
```

Add `--yes` for non-interactive runs that may overwrite existing case files.

## Running Experiments

The notebooks write outputs to timestamped subdirectories under `results/`.

The local retrieval notebook expects `data/generated/` to contain the generated
cases and canonical library. It evaluates:

- BM25 over the original user instruction;
- BM25 over LLM-generated keyword queries;
- dense embedding retrieval;
- reciprocal-rank fusion over BM25 and embeddings; and
- tuned linear interpolation of normalized BM25 and embedding scores.

The Anthropic notebook uses the same case files, then converts each pool into
Anthropic-compatible deferred tool definitions. It records both retrieval
success and final tool-selection accuracy, which is useful because those are
different failure modes.

## MCP Optimizer Comparison

The local notebook can also call the MCP Optimizer evaluator if the full MCP
Optimizer source is available in `mcp-optimizer/`:

```bash
cd mcp-optimizer
uv run python examples/anthropic_comparison/evaluate_final_experiment_pools.py \
  --tools-file ../data/generated/canonical_tool_library.json \
  --cases-root ../data/generated \
  --output-dir ../results/<run_id> \
  --pool-size 250 \
  --split train \
  --split val \
  --split test \
  --reset-db
```

Outputs are written under:

```text
results/<run_id>/mcp_optimizer/<split>/retrieval_<N>_results.json
results/<run_id>/mcp_optimizer/manifest.json
```

## Notes

Large pool files are expensive to load. A split with thousands of distractors
per case can be multiple gigabytes on disk and much larger once parsed as
Python objects. The notebooks keep limits conservative by default; increase
pool size and case limits gradually.

