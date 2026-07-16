# prompt-eval-harness

I built this to answer a question I kept running into while iterating on prompts
and small agents: *did that change actually make things better, or did it just
break something I wasn't looking at?* This is a small, dependency-light harness
for running a prompt or agent over a golden dataset, scoring the results with
pluggable scorers (including an LLM-as-judge), recording each run, and diffing
two runs to surface regressions.

The whole thing runs offline with `--mock`, so you can try it end to end without
an API key.

## What it does

- **Golden datasets** — eval cases live in a JSONL file (`id`, `input`,
  `expected`, `tags`), with clear validation errors for malformed rows.
- **Pluggable scorers** — `exact_match`, `contains`, `regex_match`,
  `numeric_tolerance`, and `llm_judge` (a rubric prompt that returns a 1–5 score
  and rationale, parsed defensively). Every scorer returns a normalized score in
  `[0, 1]` plus a human-readable detail string. Adding a scorer is one decorator.
- **Run tracking** — each run records per-case results with latency, aggregates
  by tag, and is written as a timestamped JSON file under `runs/`.
- **Regression diffs** — compare two runs and get cases classified as
  regressions, improvements, or unchanged, with per-case deltas.

## Architecture

```mermaid
flowchart LR
    D[dataset.jsonl] --> R[runner]
    C[config.json] --> R
    T["target<br/>(callable or model+prompt)"] --> R
    R -->|per-case| S[scorers]
    S -->|llm_judge| L["llm<br/>(Anthropic SDK / MockClient)"]
    R --> RUN[(runs/*.json)]
    RUN --> RPT[report]
    RUN --> DF[diff]
```

The `llm` module is a thin wrapper over the `anthropic` SDK with a drop-in
`MockClient`, so the judge scorer and any prompt-based target work identically
online and offline. Everything downstream of a run operates on plain JSON, so
`report` and `diff` never need the model or the dataset.

## Design decisions

- **Scorers return `{score, detail}` and nothing else.** A uniform, normalized
  contract means the runner can average across heterogeneous scorers (a regex
  check and an LLM judge) without special cases, and the detail string keeps
  results debuggable.
- **One LLM seam, mockable everywhere.** All model access goes through a single
  `complete(prompt, system)` protocol. `--mock` swaps in a deterministic client
  so the demo — and the entire test suite — needs zero API keys and makes zero
  network calls.
- **The judge is parsed defensively.** Models don't always answer in the format
  you ask for, so `llm_judge` accepts JSON, `Score: N`, `N/5`, or a bare number,
  clamps out-of-range values, and falls back safely when it can't find a score.
- **Runs are just JSON.** Reporting and diffing read committed artifacts, which
  makes runs easy to store, diff in CI, and reason about long after the fact.
- **Scorers select cases by tag.** A scorer can target `math` cases with
  `numeric_tolerance` while `reasoning` cases go to the judge — configured in
  JSON, no code changes.

## Quickstart

Python 3.11+ is the only requirement to run the demo and the tests.

### Without an API key (fully offline)

```bash
# Run the example evaluation with the mock LLM
python3 -m evalharness run --config examples/config.json --mock

# Render a markdown report from a recorded run
python3 -m evalharness report examples/run_baseline.json

# Diff two runs to see the regression (exits non-zero if any case regressed)
python3 -m evalharness diff examples/run_baseline.json examples/run_regressed.json
```

The diff on the two shipped example runs looks like this:

```
- run_baseline.json mean score: 0.938
- run_regressed.json mean score: 0.792
- Overall delta: -0.146
- Regressions: 2 | Improvements: 1 | Unchanged: 9
```

### With an API key (live LLM judge)

Drop `--mock` and the `llm_judge` scorer calls the real API:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_MODEL=claude-sonnet-5      # optional; this is the default
pip install -r requirements.txt
python3 -m evalharness run --config examples/config.json
```

If `ANTHROPIC_API_KEY` is missing when a live run needs it, you get a friendly
error pointing you at `--mock` rather than a stack trace.

### Config format

```json
{
  "dataset": "examples/dataset.jsonl",
  "target": {"type": "python", "ref": "examples.targets:solve"},
  "scorers": [
    {"name": "numeric_tolerance", "tags": ["math"], "params": {"tolerance": 0.001}},
    {"name": "exact_match", "tags": ["extraction"]},
    {"name": "regex_match", "tags": ["format"]},
    {"name": "llm_judge", "tags": ["reasoning"], "params": {"max_score": 5}}
  ]
}
```

A target is either a Python callable (`{"type": "python", "ref": "module:attr"}`)
or a prompt template against a model (`{"type": "prompt", "template": "..."}`).
A scorer with no `tags` applies to every case; otherwise it runs only on cases
that share a tag.

## How I know it works

The test suite is stdlib `unittest` with mocks only — no pip installs required
to run it:

```bash
python3 -m unittest discover -s tests -v
```

It covers every scorer (including the judge-output parsing edge cases: JSON,
`Score: N`, fractions, bare numbers, out-of-range clamping, and unparseable
fallback), the runner's aggregation math and tag grouping, the diff
classification (regression / improvement / unchanged / added / removed), and the
dataset validation for malformed rows. There's also an end-to-end test that runs
the shipped example config through the mock client.

To check that every module is import-clean:

```bash
python3 -m py_compile evalharness/*.py examples/*.py tests/*.py
```

## Limitations

- **This is an offline-first evaluation harness, not a benchmarking service.**
  It runs cases sequentially in one process; there's no concurrency, retry
  backoff, caching, or cost accounting for large live runs.
- **`llm_judge` is only as good as its rubric.** LLM-as-judge is useful for
  open-ended cases but is noisier than deterministic scorers — treat its scores
  as directional, and prefer exact/regex/numeric checks where you can express
  them.
- **The example `target` is a deliberately simple rule-based stand-in** for a
  real prompt or agent. It exists so the demo produces meaningful scores
  offline, not because rule-based solving is the point.
- **No statistical significance testing.** The diff reports raw per-case deltas;
  it doesn't tell you whether a change is within run-to-run noise. For
  non-deterministic targets you'd want multiple runs and a threshold.
- **Datasets are held in memory.** That's fine for the hundreds-to-thousands of
  cases this is built for, but it isn't designed for very large corpora.
