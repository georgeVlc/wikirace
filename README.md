# WikiRace: semantic search, supervised learning and LLM navigation

A reproducible study of three navigation methods under a common partially observed Wikipedia-navigation protocol: classical semantic search, supervised graph-aware learning and a local large language model (LLM).

The published experiment contains 4,500 held-out gameplay records: 1,000 warm and 1,000 cold for each search method, and a fixed 250-task subset per environment for the LLM. All three are compared on the identical 500 tasks. The repository includes the trained model, fixed splits, cached title embeddings, reference results and analysis tools.

## 1. Setup

Clone the repository and install the dependencies (Python 3.10+):

```bash
git clone https://github.com/georgeVlc/wikirace.git
cd wikirace
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
# CPU wheel is sufficient for Graph ML:
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m wikirace download
python -m wikirace check
python -m unittest discover -s tests -v
```

For exact original numerical/runtime replication, use the original Python environment (NumPy 2.2.6, PyTorch 2.7.1+cu118 for Graph ML, one CPU thread). A CPU-only PyTorch wheel is a practical alternative, but different kernels, hardware and versions can affect floating-point ties and LLM output. The reference reports record the actual original configurations. No sentence-transformer installation or GPU training is required for the search methods: the release uses the original cached title vectors and trained weights.

For LLM games, install and start Ollama separately. Use the original **0.40.18** server for the closest replication, a supported GPU with full model residency, one parallel request slot, unmodified model configuration and the exact model digest:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama ps
```

If launching Ollama manually (only if an existing service is not already listening on port 11434):

```bash
OLLAMA_NUM_PARALLEL=1 ollama serve
```

For an existing service, set `OLLAMA_NUM_PARALLEL=1` for sequential inference. Every LLM run performs the original model digest, constrained-output, context and full GPU-residency preflight. It connects only to `127.0.0.1:11434`. The pinned full model digest is `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`; if the registry tag changes, the preflight refuses it. An original local model must then be preserved/restored. No API key is needed.

## 2. Play a game (or several)

Every solver uses the same interface. `warm` and `cold` refer to the **final test** environments; the project is already frozen, so there is no experimental test-unlock flag in this release. Games use raw URL-encoded article IDs, or a zero-based index into the full fixed 1,000-task manifest. No solver receives the hidden graph or oracle.

```bash
python -m wikirace demo --method classical --split warm --index 0
python -m wikirace demo --method graph_ml --split cold --index 0
python -m wikirace demo --method llm --split warm --index 0
# Five consecutive tasks, displaying each route:
python -m wikirace demo --method graph_ml --split warm --index 10 --count 5
# Any two distinct raw article IDs present in the chosen graph:
python -m wikirace demo --method classical --split warm --source Radium --target Osmium
```

A positive `--delay` is for interactive viewing only; it is never used in benchmarks. The CLI reports oracle distance only after each demonstration. Arbitrary demo endpoints may be unreachable; these demonstrations are not included in published results.

## 3. Recreate the final benchmarks

Run sequentially (avoid simultaneous workloads):

```bash
python -m wikirace benchmark --method classical --all-splits
python -m wikirace benchmark --method graph_ml --all-splits
python -m wikirace benchmark --method llm --all-splits
```

Omit `--all-splits` and select `--split warm` or `--split cold` to run a single environment. Classical and Graph ML always evaluate the full 1,000 tasks per split; LLM always evaluates the original fixed 250-task subset per split. No pilot, training, weight or alternate-architecture switches exist. Benchmark outputs are atomically checkpointed in `results/runs/` (every LLM game, every ten search games and at completion). Repeating a command resumes an identical configuration and task list. To start over, move its run report elsewhere; do not touch the reference reports. LLM inference took about 3h 9m of gameplay in the published 500 games, excluding extra replay overhead. Hardware and runtime vary.

The compact runner uses the same observation/action rules, scoring operations and memory replay sampling as the original. It uses a common singleton evaluator for all methods; the original Graph ML timing included a small singleton scheduling overhead. New timings should be treated as independent measurements, not guaranteed reproduction of wall-clock values. On completion, it compares recorded navigation fields to the original reference. Differences must be investigated, not silently discarded. LLM determinism across hardware/software is not guaranteed.

## 4. Reproduce the analysis without running models

```bash
python analysis/analyze.py
```

Analysis requires only the included reference reports, not model weights, graph data or Ollama. It verifies all reference-file fingerprints, recorded configurations, task alignment, subset quotas, per-game invariants and reported aggregates. It regenerates:

- `analysis/published/statistics.json`: full structured results;
- `metrics.csv`, `difficulty.csv`, `paired.csv`: machine-readable tables;
- seven figures in vector PDF and 300-DPI PNG format.

After a fresh complete six-report run, use `python analysis/analyze.py --runs` to regenerate the same analysis under `analysis/reproduced/` and print route/record parity against the published evidence. The reported confidence intervals are percentile intervals from 20,000 target-cluster bootstrap draws; resampling is paired and stratified by environment. Each comparison uses its own seed-42 stream. The reported path-quality means condition on success; paired common-success differences are separate. See `report/research_report.pdf` for the scientific analysis, mathematical derivations and limitations.

Optional: rebuild the typeset report from its editable Markdown source (Pandoc + XeLaTeX required, not required for gameplay):

```bash
cd report
pandoc research_report.md --pdf-engine=xelatex -o research_report.pdf
```

The report describes the published data, not any subsequently reproduced run. Update its narrative explicitly if publishing a new experiment.

## Repository map

```
wikirace/
  __main__.py            shared CLI, fixed benchmark and resume
  data.py                official dataset fetch and canonical graph loading
  splits.py              manifest audit and graph construction
  embeddings.py         read-only pinned vector lookup
  environment.py        browser navigation and budgets
  protocol.py           observations/actions
  routing.py            shortest legal routes on observed graph
  oracle.py             evaluator-only reverse BFS
  runner.py             gameplay, trace and metrics
solvers/
  classical.py          original frozen V6 search
  graph_ml.py           final G5A MLP + G6 projected inference only
  llm.py                original frozen A6R agent
assets/                 pinned manifest, final weights and vectors
results/reference/      six held-out reports, original freeze, subset plan
analysis/               one analysis program, compact development summaries, figures/tables
report/                 editable report and typeset PDF
tests/                  behavioral and release regression tests
```

## Reproducibility and scope

The checkpoint was supervised-trained offline (9,064 snapshots, 18,128 updates). This repository supports inference, benchmark reproduction and statistical analysis. Training and ablation experiments are documented in the report and summarized in `analysis/ablation_history.json`; their executable training pipelines and intermediate checkpoints are outside the scope of this release.

The final classical and Graph ML implementations reproduced all 4,000 held-out navigation records exactly in a repeat evaluation on the original workstation. The LLM implementation is unchanged; its 500 held-out games were not rerun as part of this verification. Runtime and numerical behavior can vary across hardware and software versions. The asset manifest pins the dataset, model, vectors, reference results and runtime source fingerprints. The evaluator checks the shortest-path labels against the loaded graph, and new benchmarks report route and outcome agreement with the reference records.

Dataset: [Stanford SNAP Wikispeedia](https://snap.stanford.edu/data/wikispeedia.html). See `report/research_report.pdf` for the methods, experimental results and limitations. Respect the source dataset's licensing and attribution terms.
