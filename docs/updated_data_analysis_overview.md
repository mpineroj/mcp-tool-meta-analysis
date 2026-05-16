# 5. Data Analysis

## 5.1 Overview

The data analysis asks which properties of an MCP tool interface make that tool easier or harder to retrieve from a large candidate pool. We combine the local retrieval runs and the Anthropic native tool-search runs into a single normalized result table with one row per `(case, strategy, pool size)` evaluation. Each row records the retrieval family, strategy, split, pool size, target tool, binary retrieval hit, rank where available, retrieved tools, and Anthropic-specific selection fields where applicable.

The normalized analysis set contains 24,600 retrieval rows: 21,000 local rows from seven local strategies across five pool sizes, plus 3,600 Anthropic rows from regex and BM25 native tool search across the three shared pool sizes. For the primary comparison, we first restrict to the cases shared by every loaded strategy. This apples-to-apples subset contains 16,200 rows, corresponding to nine strategies evaluated on the same 1,800 `(split, pool size, case)` combinations for pool sizes 50, 250, and 1,000.

After the recall comparison, we augment each row with three kinds of explanatory metadata: target-tool interface features, query and query-rewrite features, and candidate-pool competition features. This lets us treat retrieval success as an ergonomics problem: a tool is easier to discover when its name, description, parameters, and surrounding pool context make it distinguishable from plausible alternatives.

The analysis proceeds in four stages. First, we summarize recall@5 by strategy and pool size. Second, we inspect the distribution and coverage of metadata features. Third, we compute feature-success correlations within each strategy and pool size. Fourth, we train strategy-specific predictive models and use feature-importance and SHAP analyses to identify which metadata and pool properties most consistently explain retrieval success or failure.

## 5.2 Feature Extraction

We extract features at three levels: the target tool itself, the user query and generated search query, and the competitive pool around the target. The notebook keeps machine-readable column names for reproducibility, but the analysis is organized around the following human-interpretable features.

Target-tool interface features capture whether the tool exposes a clear, searchable interface:

- Tool name length: how many characters or words appear in the target tool name.
- Namespaced tool name: whether the tool name includes a namespace-like prefix, such as `github_create_issue` or `server.tool`.
- Action verb in name: whether the tool name includes an operation word such as get, create, search, update, delete, list, or send.
- Tool description length: the number of words in the tool description.
- Has tool description: whether the target has a non-empty description.
- Keyword density: the fraction of meaningful content words in the tool name/description representation.
- Parameter count: the number of input parameters exposed by the tool.
- Required parameter count: the number of required inputs.
- Parameter description coverage: whether parameters include usable descriptions.
- Full tool document length: the length of the combined searchable text built from server name, server description, tool name, tool description, parameter names, and parameter descriptions.
- Duplicate/raw occurrence features: how often the same tool identity appears in the raw MCP-Flow-derived corpus and across raw servers.
- Owning-server tool count: how many tools belong to the target tool's server, which approximates server-level namespace crowding.

Query features describe both the original user instruction and the LLM-generated BM25 keyword query:

- Raw query length: the number of words in the original MCP-Flow instruction.
- Generated BM25 query length: the number of words in the keyword query generated for lexical search.
- Generated/raw query length ratio: how compressed or expanded the generated keyword query is relative to the original instruction.
- Raw/generated token overlap: the token-level overlap between the raw instruction and the generated BM25 query.

Pool-context features describe the competitive environment in which the target must be found:

- Same-server distractor count and ratio: how many candidate tools come from the same MCP server as the target, and what fraction of the pool they represent.
- Maximum distractor similarity: the highest token-overlap similarity between the target tool and any distractor.
- Mean distractor similarity: the average token-overlap similarity between the target and all distractors.
- Maximum distractor name overlap: the strongest name-token overlap between the target and any distractor.
- Mean distractor name overlap: the average name-token overlap between the target and all distractors.
- Mean pool description length: the average description length among tools in the candidate pool.
- Mean pool parameter count: the average number of parameters among tools in the pool.
- Pool description coverage: the fraction of pool tools with non-empty descriptions.
- Target-vs-pool description length gap: whether the target tool is more or less richly described than the average tool in its candidate pool.

The current modeling pass uses the pool-context and query-rewrite features as the main predictive feature set because these features have complete coverage across all 24,600 rows. Target-tool interface features are still used for exploratory metadata analysis, but several have lower coverage after joining normalized strategy outputs to the tool metadata table, so the predictive models apply a coverage threshold before fitting.

## 5.3 Modeling And Interpretation

For each retrieval strategy, we model the binary recall@5 outcome using the cleaned metadata feature set. The notebook evaluates multiple model families, including logistic regression, random forests, extra trees, gradient boosting, histogram gradient boosting, and XGBoost when available. Models are fit separately by strategy rather than pooling all strategies together, because lexical BM25, embedding retrieval, hybrid retrieval, and Anthropic native search can fail for different reasons.

Model interpretation uses two complementary views. Correlation heatmaps show the marginal relationship between each feature and retrieval success within a strategy/pool-size slice. SHAP and model feature-importance plots then estimate which features matter most after accounting for interactions among query length, pool size, distractor similarity, and pool composition.

This analysis is not intended to prove that one metadata field causally determines success. Instead, it identifies stable retrieval ergonomics signals: cases where the target is more distinguishable from nearby tools, where query rewriting produces a compact and relevant lexical representation, and where the candidate pool contains fewer close name/description competitors are generally easier retrieval settings.
