# Evaluation Agent — integration guide

For the repository snapshot `117d1dd9a229bdba44898d9c477d46ca41d7c166` (27 November 2026).

## Files
- `evaluator.py`: rubric, judge prompt, Pydantic models, grounding checks and deterministic score.
- `aggregation.py`: existing main-question-only aggregation policy, with failed/invalid scores omitted instead of treated as zero.
- `data/evaluation_dataset.json`: 40 synthetic cases (10 questions × correct/partial/incorrect/blank), across the three project tracks. Expected ranges are proposed labels, not independent human annotations. Ask a teammate to review them and add a held-out set before claiming accuracy.
- `benchmark.py`: live scoring benchmark; repeated scores, agreement with expected ranges, failures, and latency. Uses fixed reference fixtures unless `--live-rag` is supplied.
- `tests/`: offline unit/contract tests; no model or vector database required.
- `orchestrator/agents/real.py`: adds `RealEvaluation`, reuses existing Groq client and RAG retrieval function.
- `orchestrator/state.py`: declares additional fields in the existing evaluation state.
- `orchestrator/nodes.py`: imports the shared aggregation function (same public name).

## Install / run (Windows PowerShell)
From the project root, with Python and uv available:

```powershell
uv sync
cd src
uv run pytest evaluation_agent/tests -q
```

The repo's `.python-version` and `pyproject.toml` specify Python 3.13; follow them rather than the outdated README's 3.11 example. Do not commit `.env` or API keys. Existing dependency resolution may require help from the team.

For live evaluation, place `GROQ_API_KEY=...` in the project root `.env` using the team's approved key and model (`GROQ_MODEL` if configured). From `src`:

```powershell
uv run python -m evaluation_agent.benchmark --limit 4 --repeats 1
uv run python -m evaluation_agent.benchmark --repeats 3 --output evaluation_results.json
uv run python -m evaluation_agent.benchmark --live-rag --limit 4 --repeats 1 --output live_rag_results.json
```

The first live run tests one question with four answer types; the full fixed-reference benchmark makes up to 90 model evaluations (plus client retries), since blank answers bypass APIs. Live RAG needs the team's existing Chroma/embedding/reranking environment. Review costs and errors before increasing the run size. Three repeats allow checking the project target of score spread <=1/10. No live results are included.

To activate the real evaluation within the existing app from `src`:

```powershell
$env:ORCH_EVALUATION = 'real'
uv run uvicorn orchestrator.api:app --reload
```

Other agents keep their own existing environment settings. Restart the server after changing settings. The first RAG initialization may take time. For all-real workflows coordinate settings with teammates; this patch does not implement their missing classes.

## Proposed scoring rubric
Technical accuracy 40%, completeness 25%, relevance 15%, communication 10%, problem solving 10%. All dimensions are 0–10. For purely factual questions the judge returns null for problem solving and Python normalizes remaining weights. Weight choices and applicability are proposed, not an approved team decision. Overall score is calculated by Python, not the judge. The team's existing weak-skill threshold (<6), main-question-only aggregation, and adaptive thresholds are preserved. Missing/failed grades are excluded, whereas genuine unanswered questions receive zero. An unassessed skill is absent from skill scores, not a demonstrated weakness; the existing reporting/learning modules should communicate that distinction.

## Grounding and error behavior
RAG query uses question and skill, not candidate answer. Candidate content and context are treated as untrusted data. The judge must provide exact evidence quotes; Python checks that they occur in the supplied context. This is a provenance check, not a proof of correctness or entailment. If no verifiable evidence is returned, the grade is provisional (`grounding_status=insufficient_context`) and still flows to the current adaptive system; discuss whether to suppress provisional scores with the orchestrator owner. Service/validation errors propagate to existing orchestrator retries and error handling. Blank answers receive deterministic zero without calling services; no suggested answer is generated for blanks in this implementation. The team should decide whether the UI must show one. Prompt injection resistance and actual evidence relevance require live testing. No model fine-tuning.

## Testing evidence (local offline run)
22 unit/contract tests passed with Python 3.13.5, Pydantic 2.13.5 and pytest 9.0.2. Tests use injected fake LLM and retriever; no live API calls. The existing LangGraph end-to-end suite was not run because LangGraph is not installed in the test runtime. The benchmark must be run with real credentials to report actual model quality, consistency and latency. Fixed reference fixtures do not measure retrieval quality; use the separate live RAG mode and inspect relevance manually. Do not present the 22 tests as model accuracy.

## Git integration
Create a feature branch from the current repository. Copy the package's `src` files into the repo preserving paths. If teammates changed `real.py`, `nodes.py` or `state.py` since the snapshot, merge the small changes manually or use the accompanying patch and resolve conflicts instead of overwriting their work. Review `git diff`, run tests, commit only the relevant files, push your feature branch and open a pull request for review. Do not commit the generated benchmark output without reviewing its contents.
