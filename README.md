# WikiRace: semantic search, supervised learning and LLM navigation

A minimal benchmark release of three final solvers under the same partially observed Wikipedia-navigation protocol. This is a **new clean repository**, not a patch to the development repository. There are no historical models, training scripts, sweeps, alternate inference modes or legacy notebooks.

The published experiment contains 4,500 held-out gameplay records: 1,000 warm and 1,000 cold for each search method, and a fixed 250-task subset per environment for the LLM. All three are compared on the identical 500 tasks. The original reports and locked subset plan are retained byte-for-byte; the analysis uses only these records and a compact summary of the ablation history.

## 1. One-time migration (release owner only)

**Important:** this distributed ZIP is not yet a self-contained runnable clone. The original trained G5A checkpoint, exact split manifest and embedding caches were not available to the release builder. Import them from the original project before publishing this directory. Do not retrain or substitute an approximation.

Extract the ZIP into a new directory, **not over the original project**. Keep the original until the import and verification succeed. From the new `wikirace/` directory, with Python 3.10+ and the existing `.venv-graph` environment active:

```bash
python -m wikirace import-assets ~/Documents/projects/personal_projects/wikirace_project
python -m wikirace check
python -m unittest discover -s tests -v
```

The import verifies the original bytes against SHA-256 values recorded in the held-out reports and freeze record. It copies only `data/splits.json`, `approaches/graph_ml/input/model_g5a.npz`, `approaches/classical/input/test_warm.npz`, `test_cold.npz`, and (if present) `articles.tsv`/`links.tsv`. It refuses wrong or conflicting assets. No original files are moved or deleted. If the source data files are unavailable, run `python -m wikirace download` first (downloads the official Wikispeedia archive; extraction is restricted to the two TSVs).

Before sharing or cloning the new repository, commit these four verified assets:

```
assets/splits.json
assets/model_g5a.npz
assets/test_warm.npz
assets/test_cold.npz
```

They are intentionally **not** gitignored. The dataset is downloadable from SNAP and need not be committed. Respect its source licensing/attribution. Do not publish the old development tree or environment directories. The `results/reference/` files are final research evidence and should be committed. Never overwrite them with a new run.

## 2. Setup on a fresh clone

Once the release owner has imported and committed the four required assets:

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

For an existing service, ensure its environment sets `OLLAMA_NUM_PARALLEL=1` or the original equivalent, and do not leave the A8 parallel override active. Every LLM run performs the original model digest, constrained-output, context and full GPU-residency preflight. It connects only to `127.0.0.1:11434`. The pinned full model digest is `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`; if the registry tag changes, the preflight refuses it. An original local model must then be preserved/restored. No API key is needed.

## 3. Play a game (or several)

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

## 4. Recreate the final benchmarks

Run sequentially (avoid simultaneous workloads):

```bash
python -m wikirace benchmark --method classical --all-splits
python -m wikirace benchmark --method graph_ml --all-splits
python -m wikirace benchmark --method llm --all-splits
```

Omit `--all-splits` and select `--split warm` or `--split cold` to run a single environment. Classical and Graph ML always evaluate the full 1,000 tasks per split; LLM always evaluates the original fixed 250-task subset per split. No pilot, training, weight or alternate-architecture switches exist. Benchmark outputs are atomically checkpointed in `results/runs/` (every LLM game, every ten search games and at completion). Repeating a command resumes an identical configuration and task list. To start over, move its run report elsewhere; do not touch the reference reports. LLM inference took about 3h 9m of gameplay in the published 500 games, excluding extra replay overhead. Hardware and runtime vary.

The compact runner uses the same observation/action rules, scoring operations and memory replay sampling as the original. It uses a common singleton evaluator for all methods; the original Graph ML timing included a small singleton scheduling overhead. New timings should be treated as independent measurements, not guaranteed reproduction of wall-clock values. On completion, it compares recorded navigation fields to the original reference. Differences must be investigated, not silently discarded. LLM determinism across hardware/software is not guaranteed.

## 5. Reproduce the analysis without running models

```bash
python analysis/analyze.py
```

This works immediately on the distributed ZIP, without model weights, graph data or Ollama. It verifies all reference-file fingerprints, recorded configurations, task alignment, subset quotas, per-game invariants and reported aggregates. It regenerates:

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
  __main__.py            shared CLI, asset import, fixed benchmark and resume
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
assets/                 pinned manifest; final weights and vectors after import
results/reference/      six held-out reports, original freeze, subset plan
analysis/               one analysis program, compact development summaries, figures/tables
report/                 editable report and typeset PDF
tests/                  behavioral and release regression tests
```

The checkpoint was supervised-trained offline (9,064 snapshots, 18,128 updates); training code and historical checkpoints are deliberately excluded because this is an **inference and benchmark reproduction release**, not a training reproduction archive. The ablation history is preserved as summary data only. Reconstructing the full training pipeline would require the original development archive; it is outside this release's scope. Keep an offline copy privately if you want to preserve the ability to reproduce training and ablation experiments in the future.

## Release verification and limitations

The original source tree was reconstructed from the supplied update ZIPs and all 33 frozen code/config fingerprints matched the original freeze record. Classical and LLM solver files were copied unchanged; the compact Graph ML solver preserves the accepted projected numerical path while removing unused GNN classes and development modes. 31 offline tests passed; the compact solver matched original G6 actions, priorities, alternatives and telemetry in 250 synthetic games. All 4,500 published records were re-aggregated and matched to their planned tasks. The exact original model weights, vector assets, raw graph and live Ollama backend were unavailable to the builder, so real-graph benchmark parity must be verified by the release owner after importing the assets. The attempted official dataset download failed in the build environment. This release does not claim independent replay of the original hyperlinks or shortest-path oracle. It retains the original results and freeze record as historical evidence, not as a claim that the new compact source hashes equal the old frozen hashes. The compact release pins its own source hashes in `assets/manifest.json` and checks them before gameplay.
