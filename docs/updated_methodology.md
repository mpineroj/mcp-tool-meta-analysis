# 3. Methodology

## 3.1 Experimental Design

We evaluate tool retrieval on MCP-Flow-derived tool-use cases using two complementary tracks: a local retrieval track that we fully control and an Anthropic native tool-search track that exercises Anthropic's production deferred-tool search mechanisms. Both tracks use the same generated case artifacts, target tools, deterministic split assignments, and target-plus-distractor candidate sets wherever their pool sizes overlap.

The experiment is organized around 3,000 evaluation cases: 200 cases for each combination of split (`train`, `val`, `test`) and distractor count (`50`, `250`, `1,000`, `5,000`, `10,000`). In the code and result files this variable is named `pool_count`, but it represents the number of distractor tools. The actual candidate set contains the ground-truth target plus those distractors, so `pool_count=50` corresponds to 51 candidate tools.

Local retrieval track. We evaluate seven local retrieval strategies over the full 3,000-case set and all five distractor counts: BM25 over the original user instruction, BM25 over LLM-generated keyword queries, dense embedding retrieval, RRF over BM25-original plus embeddings, RRF over BM25-keywords plus embeddings, tuned BM25/embedding interpolation for the original-query BM25 variant, and tuned BM25/embedding interpolation for the generated-keyword BM25 variant. This yields 3,000 x 7 = 21,000 local evaluation rows. For each row we record target rank, hit@1/3/5/10, reciprocal rank, the top-10 retrieved tools, and pairwise target-vs-distractor comparisons.

Anthropic native tool-search track. We evaluate Anthropic's native `regex` and `bm25` tool-search backends on the overlapping 1,800-case subset: 200 cases for each split and distractor count 50, 250, and 1,000. Each case is run once with regex search and once with BM25 search, producing 1,800 rows per search type and 3,600 Anthropic rows total. The run uses `claude-haiku-4-5-20251001`, deferred tool definitions, and forced tool choice so that Claude invokes the appropriate search tool on every query. For each row we record Claude's generated regex pattern or BM25 search query, the retrieved tools, the final selected tool, whether the target was retrieved, whether the selected tool was correct, token counts, batch id, and error metadata.

The primary comparison is retrieval recall@5. For local strategies, recall@5 is computed from the rank of the target within the local ranking. For Anthropic strategies, recall@5 is operationalized as whether the target appears in the tool-search result set returned by Anthropic. We additionally track Anthropic end-to-end selection accuracy, which requires both retrieving the target and selecting it as the final tool.

## 3.2 MCP-Flow Query And Tool Corpus

We build the evaluation corpus from MCP-Flow (`wwh0411/MCP-Flow`), which pairs natural-language instructions with tool-use targets and candidate tool metadata. The builder canonicalizes server and tool names, extracts tool descriptions and JSON-schema parameters, and writes the shared artifacts under `data/generated/`.

Splits are deterministic at the server level. Each original server name is hashed with MD5 and assigned to `train`, `val`, or `test` using a 70/15/15 split. All tools and cases associated with a server therefore remain in a single split, which avoids leakage where the same server appears in both training/tuning and evaluation slices.

The generated corpus contains 1,088 canonical servers and 542,061 raw server/tool entries. For metadata analysis, duplicate raw entries are collapsed by tool name, yielding 10,643 unique tool names. The 3,000-case analysis set covers 2,665 unique raw queries, 1,537 unique target tools, and 557 target servers. Query lengths are long-tailed: the median raw query length is 36 words, while the median generated BM25 keyword query is 13 words.

## 3.3 Tool Pool Construction

For each resolved MCP-Flow row, the case generator constructs a target-plus-distractor candidate set within the same deterministic split as the target server. Candidate sets are generated independently for each split and distractor count. Each case contains:

- one ground-truth target tool;
- up to six same-server distractors, when available;
- additional distractors sampled deterministically from other servers in the same split;
- a stable case id derived from the split, source row, target, query, and distractor count.

The same ordered distractor list is reused across pool sizes for a case, so smaller pools are prefixes of the larger pool whenever the same source row/target combination appears at multiple sizes. This keeps pool-size comparisons focused on added distractor competition rather than on unrelated resampling noise.

The resulting evaluation condition is harder than the earlier uniform-random-only design because every case intentionally includes same-server distractors. In the current artifacts, every sampled case has six same-server distractors. As the distractor count grows, their share of the pool decreases from 12% at `pool_count=50` to 0.06% at `pool_count=10,000`, but the absolute number of close same-server competitors is held constant.

For Anthropic runs, the same target and distractor references are converted into Anthropic-compatible deferred tools. Tool names are sanitized into API-valid identifiers and mapped back to canonical `server/tool` keys after the response. Tool descriptions are truncated to the API-facing representation used by the notebook, and JSON-schema parameters are reconstructed from the canonical parameter map.

## 3.4 Query Generation And Retrieval Strategies

Raw user instruction. This is the original natural-language MCP-Flow instruction. Local `bm25_original_query` and embedding retrieval use this raw text directly.

Generated BM25 keywords. Before retrieval, we generate a keyword-oriented search query for each selected case using `claude-haiku-4-5-20251001`. The prompt instructs the model to emit only technical/API vocabulary, action verbs, domain nouns, and likely parameter names. These records are stored in `data/generated/bm25_queries.jsonl` and are used by `bm25_generated_keywords`, `rrf_bm25_generated_keywords`, and `interp_bm25_generated_keywords_alpha_0.2`. This gives the local BM25 baseline an explicit LLM-mediated query-rewriting condition, making it more comparable to Anthropic's native BM25 search behavior.

BM25. Local BM25 tokenizes tool documents and queries with a simple lowercase word tokenizer. Tool documents concatenate server name, server description, tool name, tool description, parameter names, and parameter descriptions. BM25 is evaluated in two variants: raw instruction and generated keyword query.

Embedding retrieval. Dense retrieval uses `all-MiniLM-L6-v2` sentence-transformer embeddings. Tool documents and queries are encoded into normalized vectors, and candidate tools are ranked by cosine similarity/dot product within the case-specific candidate set.

Reciprocal Rank Fusion. RRF combines the BM25 ranking and embedding ranking for the same candidate set using the standard score sum `1 / (60 + rank)`. We evaluate RRF separately for the original-query BM25 and generated-keyword BM25 variants.

Interpolated BM25 plus embedding. We also evaluate a tuned linear interpolation of normalized BM25 and embedding scores. The interpolation weight is tuned on a validation subset at the smallest shared pool size. The selected value in the recorded run is `alpha=0.2` for both BM25 variants.

Anthropic native regex. Claude is given deferred tool definitions and forced to call Anthropic's regex tool-search backend. Claude generates a regex pattern, Anthropic searches over the deferred tool metadata, and the returned candidate tools are then available for final selection.

Anthropic native BM25. Claude is given the same deferred tool definitions and forced to call Anthropic's BM25 tool-search backend. Claude generates a natural-language search query for the backend, Anthropic returns matching tools, and Claude selects from the retrieved set.

## 3.5 Evaluation Metrics

The primary metric is recall@5, reported as a binary hit for each case/strategy row and averaged by strategy and pool size. We use recall@5 because the intended retrieval stage is a narrowing step: if the target is not in the small candidate set returned by search, a downstream model cannot select it correctly.

For local retrieval, recall@5 is computed directly from the full ranked candidate list. We also report hit@1, hit@3, hit@10, reciprocal rank, whether the target outranks every distractor, and the pairwise win rate between the target and distractors.

For Anthropic native tool search, we report retrieval hit rate and selection accuracy separately. Retrieval hit rate measures whether the target appears among the tools returned by Anthropic search. Selection accuracy measures whether Claude ultimately selects the target tool. This supports a three-way error decomposition: success, retrieval failure, and selection failure.

The metadata analysis notebook normalizes local and Anthropic outputs into a common schema, then performs apples-to-apples recall comparisons on the shared pool sizes 50, 250, and 1,000. It also augments each row with tool, query, and distractor metadata to analyze which metadata features correlate with retrieval success.

## 3.6 Limitations

The evaluation assumes a single ground-truth target tool per query, even though some user requests may admit multiple semantically reasonable tools. Recall@5 is binary and does not distinguish a target ranked first from one ranked fifth. Pool construction includes fixed same-server distractors, but it still may not represent all realistic deployment distributions. Finally, Anthropic's native regex and BM25 backends are closed-source, so we observe their inputs and outputs but cannot fully inspect their ranking implementation.
