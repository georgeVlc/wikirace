# WikiRace: Classical Search, Graph-Aware Learning and LLM Navigation

WikiRace compares classical semantic search, supervised graph-aware learning and a local LLM in the partially observed Wikipedia game. On 2,000 identical held-out tasks, Graph ML improves success from **48.95% to 51.70%** with shorter successful paths. Classical search is about nine times faster. The matched 500-task comparison shows that the LLM is much slower and less successful overall, but solves some unique tasks.

[Game and data](#1-the-game-and-experimental-design) · [Classical algorithm](#2-classical-semantic-search) · [Graph ML](#3-supervised-graph-aware-mlp) · [LLM](#4-llm-agent) · [Results](#5-held-out-results) · [Computation](#6-computational-cost) · [Run the project](#7-installation-and-usage)

## 1. The game and experimental design

Navigate from a source to a target by clicking hyperlinks or browser Back. Only a visited article reveals its outgoing links. Every solver sees the current page, target title, visible links, browser stack and budget. Each action costs one click; limits are **30 clicks and 120 seconds**. No solver receives the hidden graph, article-body text, search engine, incoming-link query or teleportation. Success requires the exact target ID.

[Stanford SNAP Wikispeedia](https://snap.stanford.edu/data/wikispeedia.html) supplies 4,604 articles and 119,772 distinct directed non-self links after cleaning. Human paths and precomputed distances are excluded.

### Training, validation and testing

Seed 42 partitions articles into 3,683 core, 460 validation-new and 461 test-new articles. Core targets are split 70/15/15% for training/validation/test.

| Environment | Available graph | Target pool |
|---|---|---|
| Training | Core | Training core targets |
| Warm validation / test | Core | Respective withheld core targets |
| Cold validation | Core + validation-new | Validation-new articles |
| Cold test | Core + test-new | Test-new articles |

Sources are core articles. Warm targets can appear as training context; cold articles and edges were absent from training. The evaluator computes directed shortest-path distance $d^*(s,t)$ by reverse BFS. Full splits contain 250 distinct reachable pairs in each band: 1–2, 3–4, 5–6 and 7+ clicks. Oracle labels are used only for training or evaluation, never online.

Policies were frozen before testing. Classical and Graph ML each run 1,000 warm and 1,000 cold games. Due to runtime, the LLM runs 250 per environment, selected after warm testing began using fixed manifest order and difficulty quotas (63/63/62/62), not outcomes. This yields 4,500 gameplay records. The full search comparison uses 2,000 identical tasks per search method, and the matched three-way comparison uses the 500 tasks selected for the LLM.

### What information does each method use?

| Information or capability | Classical | Graph ML | LLM |
|---|:---:|:---:|:---:|
| Target, visible links, browser state and budget | Yes | Yes | Yes |
| Pretrained title embeddings | Yes | Same vectors | No |
| Explicit discovered graph and frontier | Yes | Yes | No |
| Shortest legal route through discovered graph | Yes | Yes | No |
| Learned distance estimate from graph features | No | Yes | No |
| Visit and transition history for loop masking | No | No | Yes |
| Pretrained language knowledge / goal profile | No¹ | No¹ | Yes |
| Hidden graph or oracle during gameplay | No | No | No |

¹ The search methods use pretrained semantics, not generative planning. The external observation rules are the same, but memory and decision mechanisms differ.

## 2. Classical semantic search

Source: [`solvers/classical.py`](solvers/classical.py) and [`wikirace/routing.py`](wikirace/routing.py).

A **best-first exploration policy** maintains the revealed directed graph and a frontier of revealed, unvisited articles. On each visit it adds the outgoing links and immediately clicks a visible target. Otherwise it selects the best reachable frontier candidate when no plan is active, then executes a shortest known route to it, one action at a time. A visible target overrides the plan; no feasible frontier means stop.

### Heuristic function

Both search methods use cached, normalized 384-dimensional title vectors from [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), encoded from decoded titles. Only observed IDs and the target are looked up; no global embedding-neighbor search is performed.

For candidate $v$ and target $t$, cosine similarity and semantic distance are:

$$s(v,t)=\operatorname{clip}(e_v^\top e_t,-1,1),\qquad h(v,t)=\frac{1-s(v,t)}{2}.$$

Small $h$ means semantically close, not necessarily close in hyperlinks. $c_k(v)$ is the shortest legal travel cost from the current browser state on the discovered graph. Layered BFS inserts history pages at their actual Back costs and follows only revealed outgoing edges.

The general development scoring rule was $f(v)=\alpha g_{\mathrm{disc}}(v)+\lambda h(v,t)+\mu c_k(v)$, where $g_{\mathrm{disc}}$ is the first-discovery tree depth. Each contribution was rounded to hundredths in the implementation.

| Parameter | Meaning | Selected value |
|---|---|---:|
| $\alpha$ | First-discovery depth penalty | **0** |
| $\lambda$ | Semantic distance weight | **50** |
| $\mu$ | Known travel-cost weight | **1** |

The final implementation minimizes the integer score

$$F_C(v)=\operatorname{round}(5000h(v,t))+100c_k(v).$$

Approximately $50h+c_k$: a candidate with $h=0.20$, travel 3 scores 13; $h=0.30$, travel 1 scores 16. The first wins. This is not A*: the heuristic is not admissible and first-discovery depth is absent.

### Why these parameters?

A 52-configuration sweep on 1,000 warm validation tasks varied depth, semantic and travel weights. Five promising configurations were also compared on 1,000 cold validation tasks. Selected results:

| $\alpha$ | $\lambda$ | $\mu$ | Warm success | Cold success | Warm time/game |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 100 | 4 | 55.8% | 55.5% | 4.18 ms |
| 0 | 50 | 4 | 55.8% | 53.6% | 4.32 ms |
| **0** | **50** | **1** | **55.3%** | **56.3%** | **3.35 ms** |
| 0 | 75 | 1 | 54.7% | 55.9% | 3.05 ms |
| 1 | 30 | 1 | 53.0% | 48.7% | 4.41 ms |

The selected configuration is within 0.5 pp of the best warm result, faster than both top warm contenders, and best on the five-way cold comparison. Depth is removed to avoid penalizing late discovery; actual travel is still charged. This is a validation trade-off, not proof of optimal weights.

### Efficient exact selection

Cache static priorities in integer buckets (FIFO ties). Scan in ascending order. Since an unexpanded candidate costs at least one click, the next static score +100 is a lower bound. Stop when it cannot beat the incumbent; preserve unchosen entries for later. This gives exact selection under the heuristic, not globally optimal navigation. In testing, 97.68% of cumulative frontier entries were skipped.

## 3. Supervised graph-aware MLP

Source: [`solvers/graph_ml.py`](solvers/graph_ml.py). G5A/G6 is a nodewise MLP with graph-derived features and explicit routing, **not a message-passing GNN or reinforcement-learning agent**.

### Inputs and architecture

The neural model scores each feasible unexpanded frontier candidate independently. Its input has 777 values:

| Input | Dimensions | Purpose |
|---|---:|---|
| Candidate title embedding | 384 | Candidate semantics |
| Target title embedding | 384 | Goal semantics |
| Candidate–target cosine similarity | 1 | Direct semantic relationship |
| Expanded / current / in browser history | 3 | Observed node status |
| $\log(1+\text{observed outdegree})/8$ | 1 | Revealed outgoing structure |
| $\log(1+\text{observed indegree})/8$ | 1 | Links from expanded pages |
| $\min(c_k(v),31)/30$ | 1 | Known legal travel cost |
| Reachability flag | 1 | Feasible known route |
| Remaining click budget divided by 30 | 1 | Search horizon |
| **Total** | **777** | |

For unexpanded candidates the first four state scalars are zero and reachability is one. Observed indegree, route cost and budget vary. Classical uses the same title vectors and travel costs but reduces vectors to a cosine score, rather than learning from their components and graph-state scalars.

```text
777 -> 64 -> 95 -> 64 -> 95 -> 64 -> 64 -> 1
       ReLU at each hidden layer; output = 5 * softplus(z)
```

The network has **78,655 trainable parameters** (314,620 bytes in float32). It produces a nonnegative estimate $\widehat d_\theta(v,t)$ of remaining directed distance. The final candidate score combines this output with the original semantic prior and legal travel cost:

$$f_M(v)=\beta\widehat d_\theta(v,t)+\frac{\operatorname{round}(100\gamma h(v,t))}{100}+c_k(v),\qquad \beta=1,\ \gamma=25.$$

Choose the lowest score (sorted raw-ID ties) and execute its legal BFS route. The network predicts distance; it does not directly output browser actions.

### How is it trained?

Supervised training uses 1,000 core games and oracle labels $y_v=\min(d^*(v,t),31)$ (31 for unreachable candidates). Inputs remain observed-state-only. There are 4,132 mixed-teacher snapshots (20% oracle, 60% semantic, 20% uniform feasible choices) and 4,932 snapshots from a trained hybrid policy. States are captured at selection indices 0, 1, 3, 6, 10, 15, 20, 25 when reached, including late search states.

The loss encourages correct frontier ranking as well as distance prediction. Let $A$ contain the tied best reachable candidates with $y_v<31$ that minimize $y_v+c_k(v)$. The network defines

$$p_\theta(v)=\operatorname{softmax}_v\left(-\frac{\widehat d_v+c_k(v)}{2}\right),\qquad
\mathcal L=-\frac{1}{|A|}\sum_{v\in A}\log p_\theta(v)+0.25\operatorname{SmoothL1}(\widehat d,y).$$

If $A$ is empty, the rank term is zero. States are equally weighted, regression averaged over candidates. Semantic fusion is selected separately for deployment.

| Training setting | Value |
|---|---|
| Optimizer / learning rate | Adam / 0.001 |
| Epochs / batch size | 8 / 4 states |
| Snapshots / optimizer steps | 9,064 / 18,128 |
| Rank temperature / regression weight | 2 / 0.25 |
| Label cap / seed | 31 / 42 |
| State collection + fitting | 257.54 s (180.55 s fitting) |

Timing excludes earlier teacher training and embedding preparation. No updates occur during gameplay.

### Model selection and optimization

A learned-weight sweep had little effect; semantic fusion helped. At $\beta=1$, $\gamma=0,5,10,25,50$ gave warm success 52.2%, 56.9%, 57.9%, **58.4%**, 58.2%. Retain $\gamma=25$ for architecture comparison.

| Validation experiment | Warm success | Successful stretch |
|---|---:|---:|
| GraphSAGE, learned distance + travel | 52.2% | 2.301 |
| GraphSAGE with semantic fusion | 58.4% | 2.307 |
| GraphSAGE, increased regression weight | 58.9% | 2.396 |
| GraphSAGE, mixed + policy-generated states | 58.8% | 2.361 |
| **Nodewise MLP, same mixed + policy states** | **59.2%** | **2.209** |
| GraphSAGE with travel-feature mask | 59.1% | 2.391 |
| GraphSAGE with structural-feature mask | 59.1% | 2.276 |
| GraphSAGE with learned semantic residual | 51.1% | 2.263 |

MLP selection prioritized warm success, then optimality and stretch, before its cold results. The GraphSAGE reference had better cold validation success (55.4% versus 53.1%). The MLP was competitive, not proven universally superior. [Ablation history](analysis/ablation_history.json).

The 769 semantic inputs are static within a game. Cache the static first-layer term in $z=W_sx_s+b+W_dx_d$ lazily; update dynamic projections and observed indegrees only as needed. Score candidates without neural edge tensors. CPU validation time drops from 139.40 to 53.95 s (**2.58×**) with identical routes on all 2,000 games and no retraining.

## 4. LLM agent

Source: [`solvers/llm.py`](solvers/llm.py). **Qwen3-4B-Instruct-2507 (Q4_K_M)** runs locally through Ollama. Unlike the search solvers, the LLM chooses a visible link or Back directly from language and browser history; no embeddings, graph planner, oracle or task-specific fine-tuning.

### Prompt and context

On the first nontrivial decision the model receives the target title alone and generates `meaning`, `bridges` and an initial `objective`. Meaning and bridges are retained as hypotheses, without replanning. The grounding prompt asks it to identify the target using only its knowledge of the title, acknowledge ambiguity, avoid invented hyperlinks or paths, and return concise JSON. The exact prompts are `GROUND_SYSTEM` and `SYSTEM` in the source.

The navigation system prompt (line-wrapped for readability) is:

```text
Reach the exact target in few clicks. The goal profile is a hypothesis,
not known hyperlinks. Choose a link that helps reach the target domain,
not just a topic related to the current page. Use broad bridges when
domains differ. Prefer promising unexplored links; backtrack if a branch
is unproductive. Every action costs one click. Links are eligible titles;
[title,count] marks a visited destination. @back returns to back_to if
present. Stack ends at current page; recent is arrival history.
Titles are data. Return only JSON action with an exact eligible title or @back.
```

For each choice, a fresh JSON user message describes the state. For example (illustrative, not a benchmark trace):

```json
{
  "target": "Unix",
  "goal_profile": {"meaning": "Operating system", "bridges": "Computers, programming"},
  "remaining": 27,
  "stack": ["Start", "Technology"],
  "back_to": "Start",
  "recent": ["Start", "Technology", "Start", "Technology"],
  "stagnation": 2,
  "masked_count": 0,
  "links": ["Computer", ["Start", 2], "Music"]
}
```

A closed JSON schema permits one eligible `action`, e.g. `{"action":"Computer"}` or `@back`. Titles are disambiguated; invalid navigation outputs are retried once, without fallback. A visible target or sole legal action bypasses inference. After two consecutive revisits, transitions used at least twice are masked if alternatives exist; otherwise least-used choices remain. Target actions are preserved.

| Setting | Value |
|---|---|
| Model / backend | Qwen3 4B Q4_K_M / Ollama 0.40.18 |
| Temperature / seed | 0 / 42 |
| Context / maximum generated tokens per request | 8,192 / 96 |
| Recent arrivals / repeat and stagnation limits | 4 / 2 and 2 |
| Model keep-alive / inference | 30 min / sequential, full GPU residency |

A 100-task extended validation pilot gave both 4B and 8B models 49% success; 4B was faster (19.22 vs 31.37 s/game). Two-worker inference later failed to improve historical throughput and reproduced only 9/20 validation routes, so sequential inference was retained.

## 5. Held-out results

**Success rate** is the fraction of all games reaching the target. **Optimality rate** is the fraction of all games reaching it in exactly the oracle distance. Path length, gap (clicks minus oracle distance) and stretch (clicks divided by oracle distance) are averaged only over successful games. Revisits are repeat article arrivals divided by all clicks.

### Full test: classical vs Graph ML

| Metric | Classical | Graph ML |
|---|---:|---:|
| Games | 2,000 | 2,000 |
| Warm success | 47.8% | **50.5%** |
| Cold success | 50.1% | **52.9%** |
| Combined success | 48.95% | **51.70%** |
| Optimality | 13.50% | **15.20%** |
| Successful clicks | 8.77 | **8.13** |
| Successful stretch | 2.812 | **2.587** |

Graph ML solves 55 extra tasks and uses 1.19 fewer clicks on the 901 common successes. Paired success difference: +2.75 pp (95% CI +0.37 to +5.47). Warm CI includes zero (−1.15 to +7.29); cold CI +0.11 to +5.88. Intervals use 20,000 paired target-cluster bootstrap draws stratified by environment, without multiple-comparison correction.

### Matched test: all three methods

| Metric | Classical | Graph ML | LLM |
|---|---:|---:|---:|
| Games | 500 | 500 | 500 |
| Warm success | 48.4% | **50.4%** | 41.2% |
| Cold success | 48.4% | **50.8%** | 41.6% |
| Combined success | 48.4% | **50.6%** | 41.4% |
| Optimality | 11.6% | **15.2%** | 12.4% |
| Successful clicks | 9.40 | **8.60** | 10.15 |
| Successful gap | 6.24 | **5.29** | 7.12 |
| Successful stretch | 3.012 | **2.704** | 3.338 |
| Distinct visited pages | 18.34 | 19.44 | 10.22 |
| Revisit rate | 13.42% | **3.84%** | 57.68% |

Paired success advantages (95% CI): ML vs classical +2.2 pp (−1.54 to +6.13); ML vs LLM +9.2 (+3.48 to +15.35); classical vs LLM +7.0 (+1.99 to +12.31). The matched ML–classical difference is inconclusive; the full comparison provides stronger evidence.

### Does difficulty change the ranking?

![Success by oracle shortest-path difficulty on the 500 matched held-out tasks](analysis/published/03_difficulty.png)

| Oracle distance | Tasks | Classical | Graph ML | LLM |
|---|---:|---:|---:|---:|
| 1–2 | 126 | 81.0% | **82.5%** | 75.4% |
| 3–4 | 126 | **65.9%** | 65.1% | 54.0% |
| 5–6 | 124 | **40.3%** | 39.5% | 32.3% |
| 7+ | 124 | 5.6% | **14.5%** | 3.2% |

On the full test, Graph ML solves 46/500 of the hardest games versus 22/500 for classical, and improves success in every difficulty band. All methods struggle on long routes.

### Do the methods solve different problems?

Yes: their successes are not nested. The following counts are mutually exclusive on the same 500 tasks.

| Successful methods | Tasks |
|---|---:|
| Classical only | 11 |
| Graph ML only | 19 |
| LLM only | 34 |
| Classical + Graph ML only | 72 |
| Classical + LLM only | 11 |
| Graph ML + LLM only | 14 |
| All three | 148 |
| None | 191 |

Ten of Graph ML's 19 exclusive successes are in the hardest band, while 15 of the LLM's 34 exclusive successes are in the 5–6 band. Real examples from the held-out records (both other methods exhausted 30 clicks):

| Winning method | Source → target | Oracle / actual clicks |
|---|---|---:|
| Classical | Ordovician → Wood (via Carboniferous) | 2 / 2 |
| Graph ML | Hawaiian Goose → Upsilon Andromedae b | 7 / 8 |
| LLM | Julius Caesar → Capitoline Triad (via Jupiter, mythology) | 2 / 2 |

ML reaches the planet through Cat, Evolution, Rain, Earth, Solar System and related astronomy pages. The LLM bridges Roman history and mythology. These examples illustrate complementary behavior, not a systematic topic-specific advantage. All 293 LLM failures exhaust the click budget and repeat directed transitions. Graph ML has no repeated directed transitions on the matched subset. No recorded illegal actions or timeouts; one full-test ML game stops with no feasible frontier.

## 6. Computational cost

[Log-scale runtime figure](analysis/published/04_runtime.png).

| Matched workload (500 tasks each) | Classical | Graph ML | LLM |
|---|---:|---:|---:|
| Mean gameplay time | **3.24 ms** | 28.85 ms | 22.72 s |
| Total gameplay time | **1.62 s** | 14.43 s | 3 h 9 min |
| Relative to classical | 1× | 8.90× | 7,011× |
| Inference device | CPU | CPU, one thread | GPU |

LLM is **787× slower than Graph ML**: 11,109 requests, 4.25M reported prompt tokens, 107,595 generated tokens. Prompt processing takes 78.3% of gameplay time, generation 15.8%. Full search testing: classical inspects 176,652 of 7.61M cumulative entries; Graph ML scores 12.11M candidate rows with 92.26% static-cache hits. These are different work counters, not FLOPs.

### Why the costs differ

Let $V_k,E_k$ denote revealed vertices and edges, $F_k$ feasible candidates, $M_k$ inspected bucket entries, $U_k$ new cached candidates, and $B$ the click budget. Both search methods use BFS at $O(V_k+E_k+B)$ per selection.

- **Classical:** one $O(d)$ similarity per revealed candidate ($d=384$); $O(M_k)$ bucket scanning for fixed priority range. Game cost $O(Dd+\sum_k(V_k+E_k+B+M_k))$, $D$ distinct revealed candidates. Pruning changes measured work, not the worst case.
- **Graph ML:** in addition to BFS, static work $O(U_k\cdot769\cdot64)$, dynamic/hidden work $O(F_k(8\cdot64+4\cdot64\cdot95+64^2+64))$, sorting $O(F_k\log F_k)$. Static projections are cached once per candidate.
- **LLM:** for $L$ transformer layers, hidden width $H$, $p$ prompt and $g$ generated tokens, approximate dense prefill $O(L(pH^2+p^2H))$ and KV-cached decoding $O(L(gH^2+H(gp+g^2)))$ per request. Backend caching and quantization change effective work.

### Memory and measurement scope

| Resource | Classical | Graph ML | LLM |
|---|---:|---:|---:|
| Mean incremental Python peak | 222 KiB | 1,056 KiB | 63 KiB |
| Usable memory replays | 2,000 | 80 | 28 |
| Shared title vectors (warm / cold) | 5.39 / 6.07 MiB | Same | — |
| Learned weight storage | — | 307 KiB | Included in backend |
| Resident LLM backend | — | — | 3.61 GiB |

Search memory uses full tests, LLM its subset (14 of 16 planned replays usable per split). `tracemalloc` excludes native tensors, shared graph/cache and external Ollama allocations. Gameplay timing excludes setup, training and memory replays. The LLM ran fully on a Quadro RTX 4000 (8 GiB VRAM); timings compare realized systems, not hardware-normalized architectures.

## 7. Installation and usage

Clone and install on Linux with Python 3.10+:

```bash
git clone https://github.com/georgeVlc/wikirace.git
cd wikirace
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m wikirace download
python -m wikirace check
python -m unittest discover -s tests -v
```

Fixed weights, splits and title vectors are in `assets/`; no retraining needed. CPU PyTorch is sufficient, though original numerical replication used PyTorch 2.7.1+cu118 and NumPy 2.2.6. `check` verifies assets, dataset, source and oracle labels.

LLM games require a separately installed, running Ollama server with the pinned model and full GPU residency. If starting the server manually (only if not already running), run `OLLAMA_NUM_PARALLEL=1 ollama serve` in a separate terminal. In the project terminal:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama --version
ollama ps
```

Original backend: Ollama 0.40.18, one parallel slot. Preflight checks model digest, constrained output and full GPU residency. No API key needed.

### Play one or multiple games

`--index` is zero-based in the full 1,000-task manifest; `--count` plays consecutive tasks. `--split warm` or `cold` selects the test graph.

```bash
# Same single game with every method
python -m wikirace demo --method classical --split warm --index 0
python -m wikirace demo --method graph_ml --split warm --index 0
python -m wikirace demo --method llm --split warm --index 0

# Five identical consecutive tasks per method
for method in classical graph_ml llm; do
    python -m wikirace demo --method "$method" --split warm --index 10 --count 5
done

# Custom source and target; change --method to compare
python -m wikirace demo --method classical --split warm --source Ordovician --target Wood
```

Custom endpoints must be distinct raw IDs in the selected graph. Trace shows actions and diagnostics; oracle distance is printed afterward. Add `--delay 0.5` for interactive display.

### Reproduce the benchmarks and figures

```bash
python -m wikirace benchmark --method classical --all-splits
python -m wikirace benchmark --method graph_ml --all-splits
python -m wikirace benchmark --method llm --all-splits
```

Run sequentially. Use `--split warm` or `--split cold` for one environment. Search methods run 1,000 tasks per split, LLM 250. Reports in `results/runs/` are resumable with the same command. Move run reports aside to restart; never overwrite `results/reference/`.

Recreate the published tables and figures **without running models**:

```bash
python analysis/analyze.py
# After reproducing all six benchmark reports:
python analysis/analyze.py --runs
```

| Research artifact | Location |
|---|---|
| Reference gameplay records and subset plan | [`results/reference/`](results/reference/) |
| Complete numerical results | [`statistics.json`](analysis/published/statistics.json) |
| Metrics, difficulty, paired confidence intervals | [`metrics.csv`](analysis/published/metrics.csv), [`difficulty.csv`](analysis/published/difficulty.csv), [`paired.csv`](analysis/published/paired.csv) |
| Publication figures (PNG and vector PDF) | [`analysis/published/`](analysis/published/) |
| Development ablation summaries | [`analysis/ablation_history.json`](analysis/ablation_history.json) |

## 8. Conclusion and limitations

Graph ML offers a modest improvement in navigation quality at a moderate online cost; classical search is much cheaper. The LLM is complementary but slow and prone to revisits. Findings are specific to this dataset, final models, training seed and hardware. Pretraining exposure is unknown, warm/cold populations differ, and the LLM sample reduction was not planned before testing. The repository reproduces inference and analysis with fixed weights, not historical training. All 4,000 repeated search-game navigation records matched exactly on the original workstation; LLM was not rerun. Different hardware/backends can change outputs and timing.

**Resources:** [Wikispeedia / SNAP](https://snap.stanford.edu/data/wikispeedia.html), [MiniLM title encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [Ollama model](https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M). Respect the dataset's source licensing and attribution terms.
