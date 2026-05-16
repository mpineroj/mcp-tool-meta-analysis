# Final Tool Retrieval Experiment

This directory separates the production notebook into:

- `notebooks/local_retrieval_strategies.ipynb`: local BM25, embedding, RRF, and interpolation retrieval only.
- `notebooks/anthropic_tool_search_eval.ipynb`: Anthropic native tool-search evaluation only.
- `scripts/build_tool_library_dataset.py`: builds the canonical tool library and train/val/test retrieval cases from MCP-Flow.

Each notebook creates a timestamped subdirectory under `results/` for its outputs.

## Build Data Artifacts

From this directory:

```bash
python scripts/build_tool_library_dataset.py build-all \
  --output-dir data/generated
```

The script writes:

- `data/generated/canonical_tool_library.json`
- `data/generated/mappings/tool_name_mappings.json`
- `data/generated/train/pool_<N>_cases.json`
- `data/generated/val/pool_<N>_cases.json`
- `data/generated/test/pool_<N>_cases.json`
- `data/generated/manifest.json`

The split is deterministic and server-level:

```text
md5(original_server_name) % 100
train: 0-69, val: 70-84, test: 85-99
```

All tools from the same MCP server are assigned to the same split.

## Decoupled Build Steps

Build only the canonical tool library and mappings:

```bash
python scripts/build_tool_library_dataset.py build-library \
  --output-dir data/generated
```

Generate only the train/val/test case files from the existing canonical
library:

```bash
python scripts/build_tool_library_dataset.py generate-cases \
  --output-dir data/generated \
  --same-server-distractors 2 \
  --distractor-counts 9 49 249
```

`--same-server-distractors` requests that many distractor tools from the target
tool's MCP server. If fewer are available, the generator uses the maximum
available and fills the remaining distractor slots from other servers in the
same split.

`--distractor-counts` controls the requested pool sizes as number of
distractors. Each split and pool size is written independently. For example,
`--distractor-counts 10 25` writes:

```text
data/generated/train/pool_10_cases.json
data/generated/train/pool_25_cases.json
data/generated/val/pool_10_cases.json
data/generated/val/pool_25_cases.json
data/generated/test/pool_10_cases.json
data/generated/test/pool_25_cases.json
```

`--max-cases-per-distractor-count` caps each individual split/pool file.

If any targeted `data/generated/{train,val,test}/pool_<N>_cases.json` files
already exist, `generate-cases` asks for confirmation before overwriting those
specific files. Pool files for distractor counts not included in the current
CLI call are left untouched. Use `--yes` for non-interactive runs:

```bash
python scripts/build_tool_library_dataset.py generate-cases \
  --output-dir data/generated \
  --same-server-distractors 2 \
  --distractor-counts 9 49 249 \
  --yes
```

Generate BM25 keyword queries from existing case files without regenerating
the cases:

```bash
python scripts/build_tool_library_dataset.py generate-bm25-keywords \
  --output-dir data/generated \
  --bm25-keyword-output data/generated/bm25_queries.jsonl
```

Limit keyword generation to the next 300 missing queries from existing case
files in the default `data/generated` directory:

```bash
python scripts/build_tool_library_dataset.py generate-bm25-keywords \
  --bm25-keyword-limit 300
```

Generate up to 300 missing keyword queries from every split/pool combination
and confirm the total before submitting the batch:

```bash
python scripts/build_tool_library_dataset.py generate-bm25-keywords \
  --bm25-keyword-limit 300 \
  --even-splits
```

Match the Anthropic notebook batch plan exactly by generating BM25 keywords for
the first 200 missing cases in each `train`/`val`/`test` and `50`/`250`/`1000`
split/pool file:

```bash
python scripts/build_tool_library_dataset.py generate-bm25-keywords \
  --bm25-keyword-limit 200 \
  --even-splits \
  --bm25-keyword-splits train val test \
  --bm25-keyword-pool-counts 50 250 1000
```

For a bounded BM25 test run, omit `--output-dir` and pass
`--max-source-rows`; `build-all --generate-bm25-keywords` writes to
`data/bm25_<N>` by default:

```bash
python scripts/build_tool_library_dataset.py build-all \
  --max-source-rows 300 \
  --distractor-counts 1 \
  --yes \
  --generate-bm25-keywords
```

## Notebook Memory Notes

Pool case files can become very large. For example, a train split with hundreds
of distractors per case can be multiple GB on disk and much larger once loaded
as Python objects. The notebooks are configured to avoid that by default:

- `POOL_DISTRACTOR_COUNT = 25`
- `EVAL_CASE_LIMIT = 1000`
- `TUNE_CASE_LIMIT = 500`

Increase those values gradually. Avoid opening large generated JSON files in
VSCode directly; use the notebooks, summaries, or shell tools instead.

## MCP Optimizer Evaluation

After cloning the full MCP Optimizer source into `final-experiment/mcp-optimizer`,
the local retrieval notebook can call the evaluator from that `uv` project. The
equivalent shell command is:

```bash
cd mcp-optimizer
uv run python examples/anthropic_comparison/evaluate_final_experiment_pools.py \
  --tools-file ../data/generated/canonical_tool_library.json \
  --cases-root ../data/generated \
  --output-dir ../results/<run_id> \
  --pool-size 25 \
  --split train \
  --split val \
  --split test \
  --reset-db
```

The evaluator ingests the canonical tool library once, then constrains each
query to that case's target plus distractor pool. Outputs are written under:

```text
results/<run_id>/mcp_optimizer/<split>/retrieval_<N>_results.json
results/<run_id>/mcp_optimizer/manifest.json
```
