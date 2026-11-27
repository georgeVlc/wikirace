---
title: "Navigating Wikipedia under partial observability"
subtitle: "A comparative study of semantic search, supervised graph-aware learning and a local language-model agent"
date: "27 November 2026"
geometry: "margin=20mm"
fontsize: 11pt
papersize: a4
colorlinks: true
linkcolor: teal
urlcolor: teal
header-includes:
  - \usepackage{booktabs}
  - \usepackage{microtype}
  - \usepackage{float}
  - \usepackage{needspace}
  - \floatplacement{figure}{H}
  - \setlength{\parindent}{0pt}
  - \setlength{\parskip}{5pt}
---

# Abstract

The Wikipedia navigation game is a directed graph-search problem in which a player can observe only the current article's outgoing hyperlinks and its browser history. We investigate whether supervised learning and a locally deployed large language model (LLM) improve navigation relative to an efficient semantic heuristic search under identical information and click budgets. All three policies were frozen before held-out evaluation. On a stratified full test set of 2,000 tasks, the graph-aware supervised model solved 1,034 (51.70%) and classical search solved 979 (48.95%), a paired difference of 2.75 percentage points (pp; target-cluster bootstrap 95% interval 0.37 to 5.47 pp). On 500 matched tasks, success was 50.6%, 48.4% and 41.4% for the learned, classical and LLM approaches, respectively. Their mean per-game latencies were 28.85 ms, 3.24 ms and 22.72 s. The learned model solved 46 of 500 hardest full-test tasks versus 22 for classical search. It also used 1.19 fewer clicks on the 901 full-test tasks solved by both. Controlled validation ablations found that a small nodewise multilayer perceptron (MLP) was competitive with directed GraphSAGE. A behavior-preserving implementation optimization reduced its combined validation CPU runtime by 2.58 times, with exact agreement on all 2,000 routes. The LLM exhibited complementary successes but frequent revisits and high inference cost. We report these findings as a comparison of specified algorithms on a fixed benchmark and hardware configuration, not as a universal ranking of learning or language models.

**Keywords:** partially observed search; Wikispeedia; semantic heuristics; supervised ranking; inference efficiency; language-model agents.

# 1. Research questions and scope

A fully observed graph permits a shortest-path algorithm to find an optimal route without trial-and-error. That is not the navigation problem considered here: a player must acquire information by actually visiting pages. This makes an efficient decision about the next exploration destination more valuable than global graph search alone. We ask three questions:

1. Does a supervised, graph-aware heuristic improve the success and path quality of a strong semantic search baseline on held-out tasks?
2. How do the methods trade off navigation quality, online work, runtime and memory under the same game rules?
3. Are graph neural message passing and expensive LLM reasoning necessary for useful improvements, and how much can engineering optimization reduce online cost?

The term *classical* describes the search policy, not a fully non-learned system: both classical and supervised methods share pretrained sentence embeddings. The additional supervision in the learned method is task-specific distance and ranking training. The LLM uses its pretrained language knowledge and a constrained local action interface; it is not supplied with the embedding cache or a known-graph BFS planner. No method is granted access to the oracle during gameplay. Reinforcement learning was not used.

The final comparison is between three fixed implementations (Classical V6, Graph ML G5A with G6 projected inference, and LLM A6R). Development experiments are summarized for context; they do not constitute independent held-out evidence.

# 2. Dataset and evaluation design

## 2.1 Directed graph and observation model

The source is Stanford SNAP's Wikispeedia paths-and-graph archive [1]. Only `articles.tsv` and `links.tsv` are used. The recorded loader produced 4,604 distinct articles and 119,772 unique directed non-self links after removing 110 self or duplicate link rows. The raw article identifiers are retained; URL decoding and underscore replacement are used for display and title embedding. Human gameplay paths and any precomputed all-pairs distance matrix are excluded.

Let $G=(V,E)$ be the evaluator's graph, $s$ the source, $t$ the target, and $u_k$ the active page after $k$ clicks. At step $k$, the environment exposes

$$o_k=(u_k,t,\operatorname{out}(u_k),H_k,k,B),$$

where $H_k$ is the browser stack and $B=30$ the click budget. A hyperlink click appends a visible destination to the stack. A Back action pops one entry if available; both actions cost one click. There is no search engine, URL teleportation, incoming-link query, browser forward action or hidden graph lookup. The wall-clock limit is 120 seconds per game, checked around solver decisions; the LLM also uses a cooperative request deadline. The source counts as the first explored article but does not cost a click. A game succeeds only upon reaching the exact raw target ID.

For the search policies, $G_k$ comprises the outgoing adjacency lists of expanded pages and their revealed endpoints. An unexpanded endpoint cannot serve as an intermediate click origin until it is visited. The target's title is known at initialization even if its vertex has not been revealed. Title-vector access is limited to observed IDs and the target. No global embedding-neighbor search is performed.

## 2.2 Split design and oracle

A fixed seed of 42 is used to shuffle the article IDs. The 80% core contains 3,683 articles; 460 validation-new and 461 test-new articles are held out of the core. Core target IDs are separately shuffled into 70% training, 15% validation and 15% test target partitions (2,578, 552 and 553 IDs). The five task sets are constructed as follows.

\Needspace{10\baselineskip}

| Task set | Graph available to evaluator | Source pool | Target pool |
|:--|:--|:--|:--|
| Train | Core | Core | Train core targets |
| Validation warm | Core | Core | Validation core targets |
| Test warm | Core | Core | Test core targets |
| Validation cold | Core + validation-new | Core | Validation-new |
| Test cold | Core + test-new | Core | Test-new |

An exact reverse BFS from each candidate target yields directed shortest-path distances $d^*(s,t)$. Only distinct, reachable source-target pairs are retained. The task generator sorts candidates, samples at most 100 possible source articles per target per difficulty band, samples 250 pairs per band from the combined pools and shuffles the task list. Bands are $1$–$2$, $3$–$4$, $5$–$6$ and $7+$ clicks. Each split has 1,000 tasks. Training uses the core graph and train-target oracle labels; held-out labels are evaluation-only. The target partitions are disjoint, but warm validation/test target articles may appear as intermediate context in training graphs. The new cold articles do not appear in training topology.

The oracle ignores Back because on the original directed graph a route containing a Back can have the immediately undone segment removed; Back cannot create a shorter route than an optimal sequence of forward clicks from the source. It is an offline lower bound, not a legal fully informed online solver.

## 2.3 Final test protocol

All final policies were selected using development and validation evidence and frozen before held-out testing. The original freeze record pins the model, manifest, relevant source and validation evidence hashes. G5A was selected by a warm-only ranking before inspecting its cold results; its development reference G4C had been chosen using both validation environments.

\Needspace{9\baselineskip}

| Approach | Warm test | Cold test | Total games |
|:--|--:|--:|--:|
| Classical | 1,000 | 1,000 | 2,000 |
| Graph ML | 1,000 | 1,000 | 2,000 |
| LLM | 250 | 250 | 500 |
| Total | 2,250 | 2,250 | 4,500 |

Because LLM inference took hours, its test budget was reduced after the warm run had begun. The locked plan takes the first 63, 63, 62 and 62 manifest tasks in the four bands, independently of navigation outcomes. It reuses 174 completed warm games. The original task sets are unchanged; unplayed tasks are not treated as failures. The full comparison includes 2,000 identical tasks for classical and Graph ML; the three-way comparison uses only the 500 tasks selected for the LLM. The latter is a subset of the full comparison, not a second independent experiment. The plan and the six original reports are included with the release.

# 3. Algorithms

## 3.1 Shared semantic features and known-route search

Classical and Graph ML use the same normalized 384-dimensional title vectors from the pinned `sentence-transformers/all-MiniLM-L6-v2` revision [2]. The embedding cache contains all allowed titles for the split; only requested observed or target vectors enter gameplay. For unit vectors $e_v,e_t$, define

$$h_{\cos}(v,t)=\frac{1-\operatorname{clip}(e_v^\top e_t,-1,1)}{2}.$$

A crucial distinction is the cost of reaching a revealed candidate from the current browser position. Let $c_k(v)$ denote the shortest legal known-route cost from $u_k$ to candidate $v$, respecting remaining budget. A shortest known route consists of zero or more initial Back actions followed by clicks: if a click is subsequently undone by Back, that excursion can be removed. Therefore a layered BFS can insert browser history pages as roots at their exact Back costs $0,1,\ldots$. Expanded adjacency alone may be traversed. First discovery in this layered search gives the shortest legal cost, including backward navigation. Parent pointers reconstruct the selected route. This is exact on the observed graph, not on unseen links.

Both policies execute the reconstructed route one browser action at a time, expanding any visited intermediate pages. An immediately visible target takes priority over an existing plan. If no unexpanded candidate is reachable within the remaining budget, the solver stops. Both evaluate frontier candidates that have been revealed but not expanded.

## 3.2 Classical semantic heuristic search (V6)

The integer priority is

$$f_C(v)=\operatorname{round}(5000h_{\cos}(v,t))+100c_k(v).$$

Ignoring quantization and dividing by 100, this is $25(1-e_v^\top e_t)+c_k(v)$. The model uses no first-discovery-depth term and no task-specific fitting. The first term is cached once upon discovery. Candidates are stored in static-priority buckets with FIFO order within each bucket. The known-route BFS provides feasible travel costs at selection time.

To avoid scoring the entire frontier, the solver scans buckets in increasing static priority, discarding expanded nodes and temporarily removing other inspected entries. Because a feasible unexpanded candidate costs at least one click, the next static priority plus 100 is a lower bound on its final integer score. Once that bound is greater than or equal to the incumbent's score, no later candidate can improve the incumbent under the static-priority/FIFO tie rule. All unchosen unexpanded entries are restored in their original order. Thus pruning preserves exact selection under this heuristic, but does not make the heuristic admissible or guarantee a globally optimal game route.

## 3.3 Graph-aware supervised heuristic (G5A)

The original research investigated directed mean GraphSAGE. The final model replaces neural message passing with a parameter-matched nodewise MLP while retaining graph-derived scalar features and explicit legal routing. It is a graph-aware supervised model, not a GNN.

The input to the trained network is a 777-vector: 384 article features, 384 target features, cosine similarity, and eight observed-state scalars. The latter are expanded flag, current flag, browser-history membership, $\log(1+\text{observed outdegree})/8$, $\log(1+\text{observed indegree})/8$, capped legal-route cost divided by 30, reachability flag, and remaining budget fraction. For a feasible unexpanded candidate, the first four state scalars are zero and reachability is one; observed indegree, route cost and budget remain state-dependent. Features are not derived from hidden topology.

The MLP maps 777 inputs to 64 hidden units, then uses two independent blocks of 64–95–64 with ReLU activations, followed by a 64–64–1 head and $5\operatorname{softplus}$ output. Its parameter count is

$$\begin{aligned}
P={}&(777\cdot64+64)\\
&+2[(64\cdot95+95)+(95\cdot64+64)]\\
&+(64\cdot64+64)+(64+1)\\
={}&78,655.
\end{aligned}$$

The training target for a frontier node is its capped directed oracle distance $y_v=\min(d^*(v,t),31)$, with unreachable nodes assigned 31. Training states are collected from 1,000 core train tasks. The mixed teacher selects an oracle-guided, semantic-guided or uniform feasible frontier candidate with probabilities 0.2, 0.6 and 0.2, respectively. The final state collection contains 4,132 mixed states and 4,932 policy-generated states from the frozen G3 hybrid, collected at selection indices 0, 1, 3, 6, 10, 15, 20 and 25 under a 30-click cap. No privileged labels enter the deployed network inputs.

Let $\widehat d_v$ be its distance output and $A$ the tied oracle-best candidates minimizing $c_k(v)+y_v$ among uncapped reachable labels. For each state, training minimizes a ranking cross-entropy over candidates plus Smooth L1 regression:

$$\begin{aligned}
p_\theta(v)&=\operatorname{softmax}_v[-(\widehat d_v+c_k(v))/2],\\
\mathcal L_{\rm rank}&=-\frac{1}{|A|}\sum_{v\in A}\log p_\theta(v),\\
\mathcal L&=\mathcal L_{\rm rank}+0.25\operatorname{SmoothL1}(\widehat d,y).
\end{aligned}$$

If no uncapped reachable candidate exists, the rank term is zero. Regression uses capped candidate labels; states are equally weighted. Adam, learning rate 0.001, batch size four states, eight epochs, and seed 42 yield 18,128 optimizer updates. The final 9,064 snapshots have exactly the G4C state fingerprint, not just the same count. The reported training time was 257.54 s, including shared state collection and 180.55 s fitting; the earlier teacher model's training cost and title embedding preparation are not included.

At inference, the final score is

$$f_M(v)=\widehat d_v+\frac{\operatorname{round}(2500h_{\cos}(v,t))}{100}+c_k(v).$$

Ties use sorted raw article IDs. The learned weight is one and semantic weight is 25. This learned score is a ranking heuristic, not a guaranteed admissible distance. The model was chosen by warm validation success, with optimality and stretch as tie-break criteria, not by held-out test performance.

## 3.4 Behavior-preserving projected inference (G6)

A nodewise MLP does not require the neural graph's edge tensor. G6 keeps the observed adjacency for legal routing but updates indegrees incrementally and constructs features only for feasible frontier candidates. The 769 title/goal/cosine inputs are invariant within a game; the remaining eight are state-dependent. Partitioning the first-layer affine map gives

$$z_v=W_s x_s(v,t)+W_d x_d(v,G_k)+b.$$

Cache $q_v=W_sx_s+b$ lazily when the candidate first becomes feasible. At later selections compute $z_v=q_v+W_dx_d$ and the remaining MLP layers. The cache is private to each game, never precomputed over unseen articles. The semantic score is also cached. This is algebraically the same affine transformation, but numerical operation order may alter near-ties. Consequently G6 was accepted only after all 2,000 validation routes and navigation records exactly matched the original G5A policy, including failed games and all scheduled memory replays. The original CPU and CUDA routes also matched on both validation splits. Combined CPU gameplay fell from 139.40 to 53.95 s, a 2.58-fold speedup. The compact release preserves this selected projected inference path; it does not include alternative implementations.

## 3.5 Constrained LLM agent (A6R)

The local model is Qwen3-4B-Instruct-2507 with Q4_K_M quantization [3,4], served through Ollama 0.40.18. The digest, prompt and action policy are pinned. The agent uses temperature zero, seed 42, an 8,192-token context and at most 96 generated tokens per request. On its first nontrivial model decision, it requests a concise target profile (meaning, related conceptual bridges, objective) from the target title alone; it retains meaning and bridges for navigation and does not replan.

Each navigation request supplies the target, goal profile, remaining budget, browser stack, available Back destination, recent four arrivals, stagnation count and eligible link titles with visit counts. A closed JSON schema enumerates only legal choices; decoded-title collisions are resolved to unique labels. Invalid replies are retried once, with no heuristic fallback. A visible exact target or sole environment-legal action is executed without model inference. The moderate loop mask activates after at least two consecutive revisits, suppresses repeatedly used transitions where alternatives exist, and restores least-used transitions if all are repeated. Click and Back aliases share destination counts; the target is never masked. The agent receives no title embeddings, oracle distances or graph-route planner. It maintains its own history and counters. Backend failures are distinct from navigation failures.

# 4. Mathematical computational complexity

We separate **online inference** from shared preparation, offline oracle computation and supervised training. Let $N$ be split article count, $D$ the distinct revealed candidates in one game, $V_k,E_k$ the size of the observed graph at a selection, $F_k$ feasible unexpanded candidates, $M_k$ inspected bucket entries, $U_k$ newly cached candidates, $B=30$, $d=384$ vector dimension, $r=8$ dynamic inputs, $h=64$ hidden width, $m=95$ block width, and $S\le B$ the number of frontier selections. These are counts of the observed graph, not the complete hidden topology. Constants from tracing and Python data structures are omitted unless material.

## 4.1 Legal routing

A layer of BFS introduces at most one history seed per possible Back cost; every discovered vertex is enqueued at most once and every expanded adjacency entry is scanned at most once. Thus one known-route computation is

$$T_{\rm route}(k)=O(V_k+E_k+B),\qquad S_{\rm route}(k)=O(V_k+B).$$

Route reconstruction costs $O(B)$ time and space. The persistent observed adjacency occupies $O(V_k+E_k)$ references; it does not copy the full evaluator graph. The layered root argument above establishes exact shortest costs for known paths with Back. These bounds assume constant-time hash-table operations on raw article IDs.

## 4.2 Classical search

Each newly revealed article needs one dot product of length $d$, giving $O(Dd)$ cumulative per-game scoring. Let $P=5001$ be the number of possible integer static priorities, and $w$ a machine-word width. Bucket queues support constant-time deque operations, but the Python integer bitmask for the smallest priority uses at most $O(\lceil P/w\rceil)$ word operations. Scanning and restoring $M_k$ entries therefore costs $O(M_k\lceil P/w\rceil)$, including a constant-size top-three diagnostic. With fixed $P$, this is linear in inspected entries. The worst case scans the whole frontier; the pruning bound changes observed work rather than its worst-case order. Total online cost is

$$T_C=O\left(Dd+\sum_{k=1}^S[V_k+E_k+B+M_k\lceil P/w\rceil]\right).$$

Persistent extra space is $O(V_k+E_k+D+P/w+B)$ plus temporary inspected entries (at most $O(D)$). Shared vectors occupy $4Nd$ bytes of float32 storage. The search baseline does not charge shared pretrained encoder fitting or cache construction to per-game latency.

## 4.3 Graph ML projected inference

An unoptimized nodewise forward over all observed nodes repeatedly projects 777 features and executes the hidden blocks. G6 instead forms projections for $U_k$ new candidates and runs the dynamic and hidden layers only for $F_k$ feasible candidates. The first-layer split has a static dimension $d_s=2d+1=769$. The static projection work is $O(U_kd_sh)$, the dynamic term $O(F_krh)$, and the two hidden blocks plus head $O(F_k(4hm+h^2+h))$. Sorting feasible IDs for deterministic ties costs $O(F_k\log F_k)$; scoring, minimum selection and fixed-size diagnostic alternatives cost $O(F_k)$. In addition to known routing, indegrees are updated once per newly revealed outgoing edge, and static semantic dot products are computed lazily once per candidate.

Since each static row is cached at most once, $\sum U_k\le D$. A per-game bound is

$$\begin{aligned}
T_M=O\bigg(&Dd_sh+E_{\rm obs}+\\
&\sum_{k=1}^S[V_k+E_k+B+F_k\log F_k\\
&\qquad+F_k(rh+hm+h^2)]\bigg),
\end{aligned}$$

where $E_{\rm obs}$ is the total number of distinct expanded adjacency entries. The formula suppresses fixed block multipliers. Persistent space is $O(V_k+E_k+Dh+B)$ plus title lookup references and per-candidate scalar caches. Temporary arrays for a cache-miss batch and inference cost $O(U_kd_s+F_k(h+m+r))$. The shared model stores 314,620 bytes of float32 parameters. There is no neural $O(E_kh)$ aggregation term in the final model. Earlier two-layer directed mean GraphSAGE added edge aggregation plus nodewise transformations, with cost $O(V_kd_sh+E_kh+V_kh^2)$ per selection. Both architectures still require observed-graph routing.

The inference model's training workload is separate: approximately one forward and backward pass over each disjoint batch of observed training states per epoch; the final checkpoint reports 18,128 optimizer steps. The release intentionally does not include a training pipeline or assume zero cost for the previous supervised development.

## 4.4 LLM inference

Let $J$ be model requests per game, $L$ transformer layers, $H$ hidden width, $p_j$ prompt tokens and $g_j$ generated tokens for request $j$. For a standard dense causal transformer, ignoring architecture-specific constants and using an uncached prefill as a conservative reference, projections and attention require

$$T_{\rm prefill}(j)=O(L(p_jH^2+p_j^2H)).$$

With KV caching, autoregressive decoding still requires projections for each new token and attention over the prefix:

$$T_{\rm decode}(j)=O(L[g_jH^2+H(g_jp_j+g_j^2)]).$$

The game cost sums these terms over $J$ plus prompt construction, schema processing, network loopback and agent bookkeeping. Reused prefix caches, grouped-query attention, quantization and optimized kernels change constants and effective work; the expression is not an exact operation count for Ollama. With KV width $H_{KV}$ and active context $C$, KV storage is $O(LC H_{KV})$ elements per concurrent sequence, plus quantized model weight storage and runtime buffers. The Python agent also stores visits, transitions, history, and local legal action/prompt data; these are small relative to backend memory. Repeated prompt processing dominates measured latency even when output JSON is short. Model size and hardware differ from the search policies, so the latency ratios are empirical system-level comparisons, not asymptotic complexity ratios.

## 4.5 Metric and statistical definitions

For $n$ tasks, success rate is $n^{-1}\sum_i I_i$ and optimality rate is $n^{-1}\sum_i I_i\mathbf1[c_i=d_i^*]$, using *all* tasks as denominator. On successes, mean clicks, optimality gap $c_i-d_i^*$ and stretch $c_i/d_i^*$ summarize path quality; they do not charge unsuccessful games artificial path lengths. Because different methods succeed on different tasks, the common-success paired click difference is separately calculated. Explored nodes count distinct visited pages including the source. Revisit rate is the total number of arrivals at previously visited pages divided by total clicks, not a mean of per-game rates. Repeated directed transitions are computed from adjacent route IDs and therefore include both Back and click transitions with the same endpoints.

Success differences are paired on source, target, oracle distance and band. To account for correlation across tasks sharing a target, we group paired success differences by target and sample target clusters with replacement 20,000 times within each split. Each draw divides the sum of sampled differences by the number of sampled games; the combined statistic equally weights warm and cold rates. We use seed 42 per comparison and the 2.5th/97.5th percentiles. The intervals are conditional on this benchmark and cluster scheme, unadjusted for multiple comparisons, and not a guarantee of inference to arbitrary Wikipedia games. Target-specific difficulty and sample-selection effects can remain.

Runtime is recorded online gameplay with no visualization delay. It excludes graph and shared embedding loading, model preflight, report writing, offline training, and separate memory replays. The original Graph ML uses a singleton group timer (including a small scheduling overhead); the compact release uses the common singleton runner. Python peak allocation is measured with `tracemalloc` in a separate replay, retained only when route and failure status match. Classical measures all games, Graph ML up to ten per band, and the LLM subset reuses the intersection of full-split replay indices with selected tasks. Native tensor allocations, external process memory and shared model/embedding storage are not captured by incremental Python peaks; these must be reported separately.

# 5. Results: full held-out comparison

![Success on the full fixed test sets (1,000 tasks per environment).](../analysis/published/01_full_success.pdf){width=90%}

\Needspace{17\baselineskip}

| Metric | Classical | Graph ML |
|:--|--:|--:|
| Games | 2,000 | 2,000 |
| Successes | 979 | 1,034 |
| Success (%) | 48.95 | 51.70 |
| Optimality (%) | 13.50 | 15.20 |
| Successful clicks | 8.773 | 8.132 |
| Successful gap | 5.626 | 4.875 |
| Successful stretch | 2.812 | 2.587 |
| Distinct explored nodes | 17.908 | 18.978 |
| Revisit rate (%) | 13.78 | 3.83 |
| Mean gameplay (ms) | 3.160 | 28.151 |
| Mean Python peak (KiB) | 222.4 | 1,056.4 |
| Memory samples | 2,000 | 80 |

The final learned policy solves 55 more games and achieves 34 additional optimal solutions. It explores slightly more distinct nodes but spends substantially fewer clicks revisiting articles. On the 901 games both solve, its routes are on average 1.19 clicks shorter and stretch is lower by 0.312. These paired route differences complement the conditional means. Classical remains approximately 8.9 times faster online.

\Needspace{8\baselineskip}

| Split | Both solve | ML only | Classical only | Neither | Difference (pp) | 95% interval (pp) |
|:--|--:|--:|--:|--:|--:|:--|
| Warm | 431 | 74 | 47 | 448 | +2.70 | -1.15, +7.29 |
| Cold | 470 | 59 | 31 | 440 | +2.80 | +0.11, +5.88 |
| Combined | 901 | 133 | 78 | 888 | +2.75 | +0.37, +5.47 |

The combined interval excludes zero, providing evidence for a modest success improvement under this protocol; the warm interval alone does not. The cold lower bound is close to zero. This is not a claim that the learned method dominates on every target, nor that validation choices would generalize to other datasets. There are 78 tasks solved only by classical search. All classical failures and 965 of 966 Graph ML failures exhaust the click budget; the other Graph ML game stops with no feasible unexpanded frontier. Neither method records an illegal action or timeout.

\Needspace{9\baselineskip}

| Oracle distance | Tasks | Classical solves | ML solves | Difference (pp) |
|:--|--:|--:|--:|--:|
| 1–2 | 500 | 414 | 421 | +1.4 |
| 3–4 | 500 | 338 | 347 | +1.8 |
| 5–6 | 500 | 205 | 220 | +3.0 |
| 7+ | 500 | 22 | 46 | +4.8 |

The hardest stratum shows the largest absolute improvement, with more than twice as many solved tasks (9.2% versus 4.4%). Both methods remain poor on this stratum. Only 4.8 additional percentage points separate them, so the relative improvement should not obscure the low absolute success.

# 6. Results: three-way matched held-out comparison

![Success on identical LLM-selected tasks (250 per environment).](../analysis/published/02_matched_success.pdf){width=90%}

\Needspace{15\baselineskip}

| Metric | Classical | Graph ML | LLM |
|:--|--:|--:|--:|
| Games | 500 | 500 | 500 |
| Successes | 242 | 253 | 207 |
| Success (%) | 48.4 | 50.6 | 41.4 |
| Optimality (%) | 11.6 | 15.2 | 12.4 |
| Successful clicks | 9.397 | 8.601 | 10.155 |
| Successful gap | 6.236 | 5.292 | 7.116 |
| Successful stretch | 3.012 | 2.704 | 3.338 |
| Distinct nodes explored | 18.340 | 19.436 | 10.220 |
| Revisit rate (%) | 13.42 | 3.84 | 57.68 |
| Mean gameplay (ms) | 3.241 | 28.853 | 22,719.365 |

\Needspace{8\baselineskip}

| Paired comparison | A-only | B-only | Difference (pp) | 95% interval (pp) |
|:--|--:|--:|--:|:--|
| Graph ML vs classical | 33 | 22 | +2.2 | -1.54, +6.13 |
| Graph ML vs LLM | 91 | 45 | +9.2 | +3.48, +15.35 |
| Classical vs LLM | 83 | 48 | +7.0 | +1.99, +12.31 |

![Combined paired target-cluster bootstrap confidence intervals.](../analysis/published/06_paired_intervals.pdf){width=90%}

Both search-based methods have higher observed success than the LLM and their paired intervals exclude zero on the combined matched sample. The matched Graph ML-versus-classical interval includes zero, consistent with the smaller sample and effect size. The LLM attains slightly higher optimality than classical on the matched sample, despite lower overall success. This is not a contradiction: the LLM finds some very short paths but fails on more other tasks.

![Matched success by oracle shortest-path difficulty.](../analysis/published/03_difficulty.pdf){width=90%}

The three methods solve 148 tasks in common, and 191 are not solved by any. The LLM uniquely solves 34 tasks; classical uniquely solves 11 and Graph ML uniquely solves 19. Across 162 matched tasks solved by both Graph ML and LLM, Graph ML needs 2.54 fewer clicks on average. These results suggest complementary strengths, but they do not establish the performance of an untested ensemble.

# 7. Runtime, memory and failure behavior

![Matched mean gameplay latency on a logarithmic millisecond axis.](../analysis/published/04_runtime.pdf){width=90%}

The LLM needs 22.72 s per matched task, versus 28.85 ms for Graph ML and 3.24 ms for classical. This is roughly 787 and 7,011 times slower, respectively. The recorded gameplay totals for the same 500 tasks are 1.62 s, 14.43 s and 11,359.68 s (3 h 9 min). All these timings exclude preparation and memory replays. The original search policies used one CPU thread for learned inference and local CPU operations for classical; LLM inference used a Quadro RTX 4000 with 8 GiB VRAM and full GPU residency. Thus these are realized system costs, not a hardware-normalized architecture comparison.

\Needspace{15\baselineskip}

| Work counter | Classical, full | Graph ML, full | LLM, matched |
|:--|--:|--:|--:|
| Frontier selections | 32,837 | 34,922 | – |
| Cumulative frontier entries | 7,611,504 | – | – |
| Inspected entries | 176,652 | – | – |
| Feasible scored | 139,295 | 12,105,142 | – |
| Neural edge preparations | – | 0 | – |
| Static projection hits | – | 11,168,009 | – |
| Static projection misses | – | 937,133 | – |
| Inference requests | – | – | 11,109 |
| Prompt tokens reported | – | – | 4,249,134 |
| Generated tokens | – | – | 107,595 |

Classical prunes 97.68% of cumulative frontier entries by its bound. This explains why explicit graph routing and strong semantic priorities remain so cheap even on a large revealed frontier. Graph ML's static projection cache hits 92.26% of candidate evaluations, and the incremental graph adds 1,717,471 observed adjacency entries across full testing. These different counters measure different operations; their raw values are not interchangeable FLOP counts. For the LLM, server-reported prompt-processing time is 8,895.66 s (78.3% of gameplay); generation takes 1,799.77 s (15.8%). Server counters are aggregate request measurements and include cached prompt-token reporting; token counts do not directly equal novel token work. There are no recorded invalid model responses. The primary bottleneck is repeated prompt processing rather than long generation.

![Revisited article arrivals as a percentage of all clicks, on the matched subset.](../analysis/published/05_revisits.pdf){width=90%}

LLM games visit fewer distinct nodes, but 57.68% of arrivals are revisits, compared with 13.42% and 3.84% for the two search policies. Every one of its 293 failures contains a repeated directed transition and exhausts the click budget. This is an observed association, not proof that revisits alone cause all failures. Graph ML has no repeated directed transitions on the matched subset and only three games with repeats in full testing. Repeated visits can be useful when the known-route policy must traverse a previously expanded hub; the metric should not be minimized independently of success.

\Needspace{10\baselineskip}

| Memory resource | Classical | Graph ML | LLM |
|:--|--:|--:|--:|
| Incremental Python peak (KiB) | 222.4 | 1,056.4 | 63.1 |
| Memory samples | 2,000 | 80 | 28 |
| Shared title vectors (warm/cold MiB) | 5.39 / 6.07 | 5.39 / 6.07 | – |
| Learned parameter bytes | – | 314,620 | Included in model |
| Resident backend model (GiB) | – | – | 3.61 |

Memory replay protocols differ: search values above are full-test averages; the LLM uses its 500-task subset. Each LLM subset scheduled 16 replays, of which 14 yielded usable measurements. The incremental Python measurements do not measure native tensor allocations, the graph loaded by the evaluator, shared caches or external Ollama memory. The LLM's small Python peak therefore does not imply a small total memory footprint. Absolute process RSS and energy were not measured.

# 8. Development ablations and optimization history

![Warm-validation success across supervised development variants; G6 is route-identical to G5A.](../analysis/published/07_ablations.pdf){width=90%}

## 8.1 Learned heuristic and architecture

\Needspace{16\baselineskip}

| Stage | Change | Warm success (%) |
|:--|:--|--:|
| G1 | Directed GraphSAGE, learned distance + travel | 52.2 |
| G2 | Sweep learned weights 0.5–10 | 51.9–52.3 |
| G3 | Semantic fusion, selected $\beta=1,\gamma=25$ | 58.4 |
| G4A | Later mixed-teacher states | 57.3 |
| G4B | G4A with increased regression weight | 58.9 |
| G4C | Mixed + policy-generated states | 58.8 |
| G5A | Parameter-matched MLP, no message passing | 59.2 |
| G5B | Remove direct travel-related input features | 59.1 |
| G5C | Remove handcrafted structural scalar features | 59.1 |
| G5D | Signed residual, fused rank and regression | 51.1 |
| G6 | Projected CPU inference, no retraining | 59.2 |

The G2 learned-weight sweep produced less than half a percentage point spread. G3's fusion of the learned output with a semantic prior brought a substantially larger warm-validation gain: +6.2 pp over G1. G3 evaluated seven fixed weight combinations including the original classical delegate. The warm-selected hybrid did not improve cold success over classical, motivating further study of state coverage.

G4A extends the original teacher rollout to later states. G4B changes only the regression coefficient from 0.25 to 1.0 on the same G4A states. G4C adds frozen G3 policy states, raising training snapshots from 4,132 to 9,064 and optimizer steps from 8,264 to 18,128. Its cold success rises from G3's 52.0% to 55.4%; G4B obtains 53.8%. Extra training examples and optimizer updates are confounded, so this is not isolated evidence for policy-generated states alone. G4C was used as the development reference after examining both splits.

G5A–D all use exactly G4C's 9,064 training-state fingerprint and 18,128 optimizer updates. G5A replaces the two directed GraphSAGE aggregation layers with a nodewise MLP of 78,655 parameters versus 78,721 in GraphSAGE. The model retains scalar graph-state features. G5B and G5C mask subsets of the original scalar inputs while retaining the graph edges. Removing a feature does not guarantee removal of all correlated information. G5D predicts a signed correction to the semantic prior and directly optimizes fused ranking and distance regression. Its much lower fused mean absolute error on the 80-state diagnostic sample (1.68 versus 10.51 for G4C) does not translate into better gameplay: warm success is only 51.1%. Calibration to oracle distances is not equivalent to robust closed-loop navigation.

The G5A warm success advantage over G4C is only 0.4 pp, and the corresponding exploratory interval crosses zero. G5A has lower successful stretch (2.209 versus 2.361) and lower neural work, but G4C has better cold success (55.4% versus 53.1%). This supports the *sufficiency* of a simple MLP in this setting, not a formal equivalence result or a general finding that graph structure is unnecessary. The selection rule was fixed before G5A cold results; we retained that selection. G6 changed no weights and reproduced all validation routes. Its optimization demonstrates that removing redundant graph/tensor preparation and static affine work can matter more than GPU batching for this small MLP.

## 8.2 LLM development and concurrency experiment

\Needspace{13\baselineskip}

| Pilot variant | Warm pilot success (%) | Games |
|:--|--:|--:|
| A1: indexed native tool actions | 35 | 20 |
| A2: closed title enum | 30 | 20 |
| A345: goal profile and moderate masking | 50 | 20 |
| A6: hard novelty / waypoint constraints | 25 | 20 |
| A6R: restored moderate policy | 45 | 20 |
| A7: larger 8B model, A6R policy | 40 | 20 |
| A6R extended pilot | 49 | 100 |
| A7 extended pilot | 49 | 100 |

The pilots are development experiments, not tests of final generalization; the 100-task extended pilot is disjoint from the initial 20. Both model sizes achieved 49% success on the extended pilot. The 4B model had lower average latency (19.22 versus 31.37 s) and shorter successful paths, motivating the frozen A6R choice. The early A6 hard-constraint variant suffered grounding/replanning failures and was rejected. The chosen policy then completed 1,000 warm and 1,000 cold validation games, with 40.4% and 39.4% success.

After held-out warm evaluation began, an engineering-only attempt at two concurrent LLM games (A8) was tested on 20 historical validation tasks. The historical sequential total was 355.81 s; the two-worker total was 365.71 s, with 20 identical outcomes but only nine identical routes. Full GPU residency increased from approximately 3.61 to 4.74 GiB. This attempt failed both speed and strict route criteria; no parallel results were included in the test dataset. The comparison uses historical sequential timing rather than a contemporaneous randomized timing experiment. The raw A8 report was not available to the release builder, so these figures are attributed to the recorded console output only. No causal explanation of the failed speedup is established.

## 8.3 Final validation versus held-out outcomes

\Needspace{8\baselineskip}

| Approach | Warm val (%) | Warm test (%) | Cold val (%) | Cold test (%) |
|:--|--:|--:|--:|--:|
| Classical V6 | 55.3 | 47.8 | 56.3 | 50.1 |
| Graph ML G6 | 59.2 | 50.5 | 53.1 | 52.9 |
| LLM A6R | 40.4 | 41.2 | 39.4 | 41.6 |

The LLM test columns contain only 250 tasks each; the other columns contain 1,000. The Graph ML cold success remains near its validation value despite withheld articles, and its test success exceeds classical in both environments. These are descriptive differences across different target sets, not controlled causal estimates of generalization or overfitting. Warm and cold differ in graph composition and task distribution as well as target exposure.

# 9. Discussion and limitations

The principal finding is a modest improvement in held-out navigation quality with supervised learning while preserving sub-second inference. The learned policy improves full-test success, optimality, common-success path length and revisit rate. The cost is roughly ninefold higher online latency and a larger incremental Python working set than a highly optimized classical policy. If compute cost is dominant, classical search remains an excellent choice. If path quality and success are important and tens of milliseconds are acceptable, the learned heuristic offers a favorable measured trade-off. The difference is not large enough to dismiss the baseline.

Our LLM's relative weakness is not simply its lower number of distinct visited nodes; its revisit behavior often wastes the fixed click budget. Yet the 34 unique LLM successes demonstrate that a semantic reasoning policy can sometimes find routes missed by the search methods. Future work could test a hybrid with explicit graph-frontier memory, but doing so would define a new model and require a new evaluation protocol; it is not an achieved result of this experiment.

Several limitations qualify the claims. First, the 250-task LLM subset was chosen for resource reasons after testing began. Selection was fixed by manifest order and difficulty, not outcomes, but it is a smaller sample and the change was not pre-registered. Second, only one final quantized 4B LLM, prompt policy, dataset, seed for model training and hardware configuration were tested. Results cannot establish a general claim about all LLMs, GNNs or graph-navigation tasks. The pretrained encoder and language model may have been exposed to Wikipedia articles; no uncontaminated-pretraining guarantee is made. Third, graph splits prevent direct exposure to cold topology during supervised training, but warm test targets can be context articles in training states, and cold/warm task populations differ. Fourth, validation ablations involve repeated selection and their intervals are exploratory; there is no formal non-inferiority design, multi-seed model comparison or multiple-testing correction. Fifth, measured time excludes one-time setup and offline training, and memory scopes differ. The experiments do not measure energy, native allocations or full process RSS. Finally, the supplied reports permit internal consistency and recorded-provenance checks, not independent replay of original hyperlink legality and shortest-path labels without the raw graph. No such replay is claimed.

The streamlined release deliberately removes training code, alternative architectures, old checkpoints, historical benchmark files and sweep entry points. It retains compact ablation aggregates with source-file fingerprints, so the history can be described but not independently rerun from this release. Exact training reproduction would require the original development archive. This is an inference/benchmark-reproduction package, not a complete training-reproduction archive.

# 10. Reproducibility and release verification

The `results/reference/` directory contains the six immutable original held-out reports, the locked subset plan and the original freeze record. `analysis/analyze.py` verifies file hashes, task matching, policy metadata, per-game invariants and reported averages, then regenerates `statistics.json`, three CSV tables and seven publication figures from the records. The paper's tables use that recomputation, with a seed-42 stream per paired comparison, so the last digits of bootstrap intervals may differ from earlier exploratory summaries. The exact numerical table values are in `analysis/published/`.

The compact runtime consists of one shared environment, evaluator and CLI, plus the three final solver modules. The original code was reconstructed from the supplied source update archives; all 33 frozen code/config fingerprints matched. The classical and LLM solver files were copied unchanged. The Graph ML solver was flattened to retain only the selected projected path, deleting unused message-passing and development branches. Thirty-one offline tests passed, including original retained behavior tests; a direct comparison with reconstructed G6 produced identical actions, priorities, alternatives and telemetry across 250 randomized synthetic games with identical initialized MLP weights. This establishes synthetic implementation agreement, not real trained-model test parity. The original freeze record pertains to the original source layout; the compact release pins its own source hashes in the asset manifest, verifies them before gameplay, and records them on each fresh benchmark.

The builder did not possess the exact G5A checkpoint, embedding assets, split manifest or raw dataset; an attempted official archive download failed. A one-time `import-assets` command imports only the four original, SHA-256-pinned final assets from the owner's development repository and optionally the two TSVs. The owner must complete this step and commit the assets before another person can clone a fully runnable release. No surrogate checkpoint or synthetic benchmark evidence is supplied. New runs remain separate from the published evidence and report exact route agreement (or differences) at completion. Numerical parity on a new platform, in particular the local LLM backend, is not guaranteed. To reproduce the final held-out evaluation, follow the README and run the three benchmark commands; to reproduce the analysis only, no model or graph is required.

# 11. Conclusion

Under the defined partially observed navigation protocol, the final graph-aware supervised MLP achieves the highest observed held-out success and improved path quality while retaining practical CPU inference. Classical semantic best-first search is by far the most computationally efficient, and the constrained LLM is much slower and less successful overall, although it solves a distinct subset of tasks. The development trajectory shows that supervised ranking, semantic fusion and behavior-preserving engineering can be more valuable on this workload than neural message passing or simply scaling the language model. The primary scientific result is the measured trade-off, rather than a universal winner. Future experiments should use new frozen evaluation sets, multiple training seeds, additional LLMs, matched system resource measurements and pre-specified sampling plans.

# References and research artifacts

[1] Stanford Network Analysis Project (SNAP), *Wikispeedia paths and graph*. Dataset archive: <https://snap.stanford.edu/data/wikispeedia/wikispeedia_paths-and-graph.tar.gz>. Dataset page: <https://snap.stanford.edu/data/wikispeedia.html>.

[2] Sentence Transformers, *all-MiniLM-L6-v2* model repository. <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>. Pinned revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`.

[3] Qwen, *Qwen3-4B-Instruct-2507* model repository. <https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507>.

[4] Ollama, model tag `qwen3:4b-instruct-2507-q4_K_M`, served locally through the Ollama chat API. Full model digest recorded in the original LLM test reports. <https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M>.

[5] Project primary evidence: `results/reference/` (six original held-out reports, `subset_plan.json`, `original_freeze.json`); `analysis/ablation_history.json` (compact recorded development summaries and source fingerprints); `assets/manifest.json` (required input and evidence hashes). Computations: `analysis/analyze.py`; exact tables: `analysis/published/statistics.json`, `metrics.csv`, `difficulty.csv`, `paired.csv`.
