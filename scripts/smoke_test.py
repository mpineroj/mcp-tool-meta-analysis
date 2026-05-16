import sys
from pathlib import Path
import json
import os
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import final_experiment.dataset_builder as db

# Try to sample the first 10 rows from MCP-Flow; fall back to synthetic rows if unavailable
try:
    from datasets import load_dataset
    print("Loading first 10 rows from MCP-Flow (this may download the dataset)...")
    ds = load_dataset("wwh0411/MCP-Flow", split="test")
    sample = ds.select(range(min(10, len(ds))))
    rows = [dict(r) for r in sample]
    print(f"Loaded {len(rows)} rows from MCP-Flow")
except Exception as e:
    print("Could not load MCP-Flow dataset (datasets missing or failed). Aborting:", e)
    raise

out = PROJECT_ROOT / "data" / "tmp_smoke"
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True, exist_ok=True)

# Build library
lib = db.build_tool_library(rows, {})
write_cfg = {"dataset_name": "smoke", "split": "test", "input_file": None, "server_info_file": None}
db.write_library_artifacts(lib, out, write_cfg)

# Generate small set of cases
mappings = lib["mappings"]
tool_library = lib["tool_library"]
cases = db.generate_split_cases(rows=rows, tool_library=tool_library, mappings=mappings, distractor_counts=[1,2], same_server_distractors=0)

# Write cases (no BM25 generation)
case_cfg = {"dataset_name":"smoke","split":"test","input_file":None,"distractor_counts":[1,2],"same_server_distractors":0}
db.write_case_artifacts(cases, out, case_cfg, yes=True, generate_bm25_keywords=False)

# Try to load ANTHROPIC_API_KEY from final-experiment .env only
# Only use the `final-experiment` project .env (PROJECT_ROOT/.env)
env_paths = [PROJECT_ROOT / ".env"]
for env_path in env_paths:
    if env_path.exists():
        try:
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
        except Exception as e:
            print(f"Warning: failed to load .env at {env_path}:", e)

# BM25 keyword generation (uses Anthropic). Errors are non-fatal for the smoke run.
keyword_path = out / 'bm25_queries.jsonl'
try:
    print("Starting BM25 keyword generation (smoke):", keyword_path)
    db.generate_bm25_keywords_for_cases(
        cases=cases,
        output_path=keyword_path,
        model="claude-haiku-4-5-20251001",
        max_tokens=100,
        batch_size=db.ANTHROPIC_MAX_BATCH_REQUESTS,
        poll_seconds=5,
    )
    print("BM25 keyword generation completed:", keyword_path.resolve())
except Exception as e:
    print("BM25 keyword generation skipped (exception):", e)

# Summarize outputs
print("--- SMOKE TEST SUMMARY ---")
for p in sorted(out.rglob('*')):
    rel = p.relative_to(out)
    print(rel, '(dir)' if p.is_dir() else p.stat().st_size)

print('\nLibrary mappings:')
print(json.dumps(lib['mappings'], indent=2))
print('\nWrote cases manifest:')
print((out / 'cases_manifest.json').resolve())
print('SMOKE_OK')
