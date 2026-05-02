# Verifier-Aware Parallel Decoding: Training-Free Acceleration for Autoregressive Language Models

## Abstract

Autoregressive language models generate text sequentially, requiring one target-model step per committed token. Existing acceleration methods either train an auxiliary draft model, rely on fixed-length heuristic speculation, or modify the model through fine-tuning. We introduce **Verifier-Aware Parallel Decoding (VAPD)**, a training-free framework for accelerating autoregressive decoding by treating target-model verification as a budgeted resource. VAPD constructs candidate continuations using training-free proposers, organizes them into a prefix tree, estimates each candidate node’s survival probability from target-model uncertainty signals, and schedules verification to maximize expected accepted tokens per unit verification cost. Unlike fixed-depth prompt lookup or fixed-K speculative decoding, VAPD adapts branch depth and width to the local difficulty of the generation problem. Unlike learned parallel-token predictors, VAPD does not change model parameters or require distillation. We provide exactness guarantees for greedy decoding and a rejection-sampling extension that preserves the target distribution under sampling. We further develop a hardware-aware cost model and a vLLM-compatible tree-verification implementation. Across summarization, code completion, retrieval-augmented generation, chat, and mathematical reasoning, VAPD is designed to reduce verification waste, increase accepted tokens per target call, and improve wall-clock latency over vanilla greedy decoding, prompt lookup decoding, and training-free lookahead-style baselines.

---

## 1. Introduction

Autoregressive language models define a distribution over sequences by factorizing generation into a product of next-token conditionals. For a prompt or prefix \(x_{<t}\), the model predicts \(p_\theta(x_t \mid x_{<t})\), selects a token, appends it to the context, and repeats. This sequential dependency is a central bottleneck in large language model inference. Modern accelerators can process large matrix multiplications efficiently, but token-by-token decoding often underutilizes parallel hardware and repeatedly reads large model weights and KV-cache state for a single committed token.

A large body of work attempts to reduce the number of target-model synchronization steps. Speculative decoding proposes several future tokens with a draft model and verifies them with the target model in one forward pass. Prompt lookup decoding removes the draft model by copying n-gram continuations from the prompt. Lookahead decoding extracts and verifies n-grams directly with the target model and achieves training-free parallelism. Parallel Token Prediction (PTP) offers a more radical approach: it changes the model’s input semantics so that future tokens become deterministic functions of context and auxiliary random variables. However, this requires training, fine-tuning, or distillation because a pretrained autoregressive model does not natively understand those auxiliary variables.

This paper addresses the gap between these families. We ask:

> Can we obtain a practical fraction of parallel-token-prediction speedup without changing the model, training a draft model, or modifying the output distribution?

Our answer is **Verifier-Aware Parallel Decoding (VAPD)**. VAPD does not try to make an autoregressive model non-autoregressive. Instead, it optimizes the computation graph around the model. Its central observation is simple:

> In training-free parallel decoding, the scarce resource is not candidate generation alone; it is target-model verification budget.

Fixed-length speculative methods often verify tokens that are unlikely to be reached because an earlier candidate token will fail. Conversely, conservative methods waste opportunities in low-entropy regions where long candidate continuations are likely to be accepted. VAPD treats verification as a budgeted optimization problem. It assigns each candidate verification node an expected utility equal to the probability that the node is reached times its downstream acceptance value, divided by its incremental verification cost. The scheduler then selects the verification plan with the highest expected accepted tokens under a compute budget.

### Contributions

1. **Verifier-aware formulation.** We formulate training-free parallel decoding as budgeted expected-acceptance maximization, where verification nodes are selected according to survival probability and incremental cost.

2. **Adaptive candidate-tree scheduling.** We introduce a prefix-tree scheduler that adaptively chooses both branch depth and branch width, replacing fixed-K speculation with utility-aware verification.

3. **Exactness guarantees.** We prove that VAPD preserves vanilla greedy decoding exactly when only verified greedy-consistent tokens are committed. We also provide a sampling extension based on speculative rejection sampling that preserves the target distribution.

4. **Hardware-aware verification cost.** We extend the token-count cost model to a hardware-aware latency model incorporating branch sharing, attention cost, KV-cache reads, padding waste, and batching effects.

5. **Implementation path.** We provide a staged implementation plan from a Hugging Face prototype to a vLLM-compatible tree-verification engine, including metrics, baselines, datasets, and ablations.

---

## 2. Background and Motivation

### 2.1 Autoregressive decoding

An autoregressive language model defines

\[
P(x_{1:T}) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t}).
\]

Greedy decoding chooses

\[
x_t = \arg\max_x p_\theta(x \mid x_{<t}).
\]

Sampling draws \(x_t\) from the conditional distribution. In either case, the next conditional cannot be evaluated until the previous token is committed.

### 2.2 Speculative decoding

Speculative decoding accelerates inference by using a cheaper proposal mechanism to generate candidate tokens. The target model verifies multiple candidate positions in parallel. If the candidate prefix matches or passes the acceptance test, multiple tokens can be committed from one target-model call.

The limitation is that verification is usually uniform: one proposes a fixed number of tokens and verifies them regardless of whether the continuation is locally easy or hard.

### 2.3 Prompt lookup decoding

Prompt lookup decoding is training-free. It finds n-gram overlaps between the current suffix and earlier prompt/context tokens, then proposes the subsequent tokens from the earlier occurrence. This works well in copy-heavy tasks such as summarization, translation, and retrieval-augmented generation. However, fixed prompt lookup is brittle: when candidate length is too short, it leaves speedup unused; when too long, it wastes verification on tokens that will be rejected.

### 2.4 Lookahead decoding

Lookahead decoding is a training-free exact parallel decoding algorithm that extracts and verifies n-grams directly using the target LLM. It demonstrates that one can trade additional per-step computation for fewer decoding steps. However, the broader class of training-free methods still leaves open a scheduling problem: given many possible continuation candidates, which candidate tokens should be verified first?

### 2.5 Parallel Token Prediction

Parallel Token Prediction changes the generative model itself. By feeding auxiliary random variables into the model, future tokens can become deterministic functions of context and randomness. This enables true joint prediction of multiple dependent tokens. However, the pretrained model must learn the semantics of those auxiliary variables, so the method requires training, fine-tuning, or distillation.

VAPD is deliberately different. It does not claim true non-autoregressive generation. It keeps the target model unchanged and optimizes the verification schedule around it.

---

## 3. Problem Setup

Let \(M_\theta\) be a fixed pretrained autoregressive language model. At decoding round \(r\), we have a committed context \(c\). A training-free proposer produces a set of candidate continuations:

\[
\mathcal{Y}(c) = \{y^{(1)}, y^{(2)}, \dots, y^{(m)}\},
\]

where each candidate \(y^{(i)} = (y^{(i)}_1, \dots, y^{(i)}_{\ell_i})\).

Instead of verifying all candidates uniformly, we construct a prefix tree \(\mathcal{T}\). Each node \(v \in \mathcal{T}\) corresponds to a candidate token at some depth. The path from the root to \(v\) corresponds to a candidate prefix.

A **verification plan** \(\pi\) is a subset of nodes to verify subject to prefix feasibility:

\[
\pi \subseteq \mathcal{T}, \quad v \in \pi \Rightarrow \text{ancestors}(v) \subseteq \pi.
\]

The goal is to choose \(\pi\) under a compute budget \(B\):

\[
\pi^\star = \arg\max_{\pi: C(\pi) \le B} \mathbb{E}[A(\pi)],
\]

where \(A(\pi)\) is the number of accepted tokens and \(C(\pi)\) is verification cost.

---

## 4. Verifier-Aware Utility

### 4.1 Survival probability

For a candidate path \(y_{1:k}\), define \(q_j\) as the probability that candidate token \(y_j\) passes target verification conditional on previous candidate tokens being accepted.

For greedy decoding, the exact event is:

\[
y_j = \arg\max_x p_\theta(x \mid c, y_{<j}).
\]

Before verification, we do not know this event exactly. VAPD estimates it with uncertainty signals available from the target model and proposer:

- candidate first-token probability,
- top-1/top-2 margin,
- entropy of the next-token distribution,
- proposer type,
- prompt n-gram match length,
- local repetition/copy score,
- historical online acceptance statistics.

The estimated survival probability of a path is

\[
S_k = \prod_{j=1}^{k} q_j.
\]

### 4.2 Expected accepted length

If a candidate path has length \(L\), its expected accepted length is

\[
U(y_{1:L}) = \sum_{k=1}^{L} \prod_{j=1}^{k} q_j.
\]

This expression captures a key fact: a token at depth \(k\) has value only if all earlier tokens on the path survive. Therefore, verifying deep tokens after an uncertain prefix has low expected utility.

### 4.3 Marginal utility of a tree node

For a tree node \(v\), define:

\[
\Delta U(v \mid \pi) = S(v) \cdot R(v),
\]

where \(S(v)\) is the estimated probability that the prefix path to \(v\) survives, and \(R(v)\) is the downstream reward of verifying \(v\). In the simplest setting, \(R(v)=1\). In the tree setting, \(R(v)\) can include expected value from enabling descendants.

The cost-aware score is

\[
\text{score}(v \mid \pi) = \frac{\Delta U(v \mid \pi)}{\Delta C(v \mid \pi)}.
\]

Here \(\Delta C(v \mid \pi)\) is incremental verification cost given already selected nodes. If \(v\) shares prefix computation with selected nodes, its incremental cost is lower.

---

## 5. VAPD Algorithm

### 5.1 Overview

At each decoding round:

1. **Probe** the current target-model distribution.
2. **Propose** candidate continuations using training-free proposers.
3. **Merge** candidates into a prefix tree.
4. **Score** each feasible verification node using survival probability and cost.
5. **Schedule** a verification plan under budget.
6. **Verify** selected nodes with the target model.
7. **Commit** the longest verified valid prefix.
8. **Fallback** to one target greedy/sampled token if needed.

### 5.2 Candidate proposers

VAPD is proposer-agnostic. The initial implementation uses only training-free proposers.

#### Prompt n-gram proposer

Find the longest suffix of the current context that appears earlier in the prompt/context. Copy the subsequent tokens from the earlier occurrence as a candidate continuation.

#### Lookahead-style proposer

Use target-model parallel lookahead structure to extract possible future n-grams without a separate draft model.

#### Low-entropy top-k branch proposer

When the current next-token distribution is sharp, expand the top token deeper. When top-1/top-2 margin is small, consider branching. This proposer is conservative and only expands when uncertainty signals indicate likely survival.

#### Retrieval/copy proposer

For RAG and summarization, propose spans from retrieved documents or source text when the current suffix overlaps with source spans.

### 5.3 Candidate tree construction

Given candidate sequences, merge common prefixes into a tree. For example, candidates

\[
(a,b,c), \quad (a,b,d), \quad (a,e)
\]

become a tree with shared root branch \(a\). This reduces verification cost and allows branching decisions to be made at token granularity.

### 5.4 Budgeted scheduler

The scheduler greedily adds feasible nodes with maximum marginal utility per incremental cost:

```
Algorithm 1: VAPD Scheduler
Input: tree T, budget B, current plan pi = empty
while budget remains:
    F = feasible nodes whose ancestors are already selected
    for v in F:
        score(v) = DeltaU(v | pi) / DeltaC(v | pi)
    choose v* = argmax score(v)
    if score(v*) < threshold: break
    pi = pi union {v*}
return pi
```

### 5.5 Verification and commit

For greedy decoding, VAPD verifies candidate tokens against the target model’s greedy choices. It commits only a contiguous prefix from the selected tree path that matches target greedy decisions.

For sampling, VAPD uses speculative rejection sampling. Candidate tokens are accepted according to target/draft probability ratios, and if a token is rejected, a correction token is sampled from the residual distribution. This preserves the target distribution.

---

## 6. Exactness Guarantees

### Theorem 1: Greedy exactness

Let \(G(c)\) denote the sequence produced by vanilla greedy decoding from context \(c\). Suppose VAPD commits a candidate token \(y_t\) only when target verification confirms

\[
y_t = \arg\max_x p_\theta(x \mid c, y_{<t}).
\]

If VAPD falls back to the target greedy token at the first mismatch, then VAPD produces exactly the same output sequence as vanilla greedy decoding.

#### Proof sketch

Proceed by induction over committed token positions. At position \(t\), assume VAPD and vanilla greedy have identical context. If VAPD commits a candidate token, verification ensures it equals the vanilla greedy token under the same context. If the candidate fails, VAPD commits the verified target greedy token. Therefore, after position \(t\), both contexts remain identical. By induction, the complete output is identical.

### Theorem 2: Sampling preservation

Assume candidate tokens are proposed from a proposal distribution \(q\), and accepted using standard speculative rejection sampling with target distribution \(p_\theta\). If rejected tokens are sampled from the correct residual distribution, then VAPD samples from the same distribution as target autoregressive sampling.

#### Proof sketch

At each position, speculative rejection sampling constructs a mixture of accepted proposal mass and residual correction mass equal to the target distribution. Because VAPD only changes which proposal tokens are verified and does not alter the acceptance rule, the conditional distribution of each committed token equals the target distribution. Applying this position-wise preserves the autoregressive joint distribution.

---

## 7. Hardware-Aware Cost Model

### 7.1 Token-count cost

The first prototype uses

\[
C(\pi) = |\pi|,
\]

where \(|\pi|\) is the number of verified tree nodes.

### 7.2 Hardware-aware cost

A real implementation should account for:

- KV-cache reads,
- attention FLOPs,
- MLP FLOPs,
- tree branch sharing,
- padding waste,
- kernel launch overhead,
- batch size,
- sequence length,
- GPU memory bandwidth,
- tensor parallelism and paged attention layout.

We model cost as

\[
C(\pi) = \alpha \cdot \text{KVRead}(\pi) + \beta \cdot \text{AttnFLOPs}(\pi) + \gamma \cdot \text{MLPFLOPs}(\pi) + \delta \cdot \text{PaddingWaste}(\pi) + \eta \cdot \text{LaunchOverhead}(\pi).
\]

In practice, the implementation can use a profiled latency predictor:

\[
\hat{C}(\pi) = f_\text{profile}(\text{depth}, \text{width}, \text{shared-prefix nodes}, \text{context length}, \text{batch size}).
\]

### 7.3 Prefix sharing

If two candidate branches share a prefix, verifying them separately wastes computation. VAPD therefore computes incremental cost:

\[
\Delta C(v \mid \pi) = C(\pi \cup \{v\}) - C(\pi).
\]

Nodes with shared prefix may have lower incremental cost and should be favored by the scheduler when survival probabilities are comparable.

---

## 8. Implementation Plan

This section specifies a staged implementation path. Each phase produces measurable results and derisks the next phase.

### Phase 1: Hugging Face greedy sequence prototype

**Goal.** Validate exactness and basic scheduler behavior without custom kernels.

**Scope.**

- Hugging Face `AutoModelForCausalLM`.
- Batch size 1.
- Greedy decoding only.
- Candidate sequences, not trees.
- Token-count cost.
- Prompt n-gram proposer.
- Optional diagnostic low-entropy rollout.

**Metrics.**

- exact match with vanilla greedy,
- accepted tokens per verification round,
- target calls per generated token,
- verified-token waste ratio,
- rejection rate,
- chosen candidate length distribution.

**Success criteria.**

- 100% exact match against vanilla greedy.
- Higher accepted tokens per verification round than fixed prompt lookup on at least one copy-heavy dataset.
- Lower waste ratio than fixed-K prompt lookup.

### Phase 2: Candidate sequence to candidate tree

**Goal.** Move from selecting one candidate sequence to selecting a verification tree.

**Changes.**

- Generate multiple candidates per round.
- Merge candidates into prefix tree.
- Use marginal utility scheduler over tree nodes.
- Support branch width and branch depth adaptation.

**Candidate sources.**

- prompt n-gram candidates,
- top-k first-token branches,
- source-copy spans,
- lookahead-style candidates.

**Metrics.**

- accepted tokens per selected tree,
- tree node utilization,
- branch survival rate,
- incremental cost savings from shared prefixes,
- depth/width distribution.

**Success criteria.**

- Tree scheduling improves accepted tokens per verification node over best single-sequence scheduling.
- Branching is used selectively rather than degenerating to fixed width.

### Phase 3: Token-count cost to hardware-aware cost

**Goal.** Replace simple cost \(|\pi|\) with a measured or predicted latency cost.

**Changes.**

- Profile verification latency as a function of:
  - context length,
  - number of tree nodes,
  - depth,
  - width,
  - shared-prefix ratio,
  - batch size.
- Train or fit a lightweight non-model-specific latency table.
- Use incremental profiled cost in scheduler.

**Metrics.**

- predicted latency vs measured latency,
- wall-clock tokens/sec,
- inter-token latency,
- GPU utilization,
- memory bandwidth proxy,
- padding waste.

**Success criteria.**

- Hardware-aware scheduling beats token-count scheduling in wall-clock latency.
- Benefits are visible especially at long context or high branch sharing.

### Phase 4: Python Hugging Face to vLLM

**Goal.** Move from correctness prototype to realistic serving implementation.

**Changes.**

- Implement candidate proposer and scheduler outside vLLM engine.
- Integrate tree verification with vLLM paged KV cache.
- Pack candidate tree nodes into model execution batches.
- Reuse KV cache across accepted prefixes.
- Support continuous batching constraints.

**Metrics.**

- end-to-end latency,
- throughput under batch size 1, 4, 8, 16,
- inter-token latency,
- request-level speedup,
- memory overhead,
- scheduler overhead.

**Success criteria.**

- VAPD gives real wall-clock speedup over vLLM greedy and vLLM n-gram speculation on at least some task families.
- Scheduler overhead is small relative to model execution.

### Phase 5: Greedy exactness to sampling exactness

**Goal.** Extend from greedy decoding to temperature/top-p sampling while preserving target distribution.

**Changes.**

- Define proposal distribution for candidate paths.
- Track proposal probabilities for candidate tokens when available.
- Apply speculative rejection sampling.
- On rejection, sample from residual target distribution.
- Support temperature, top-k, and top-p as part of target distribution.

**Metrics.**

- distributional equivalence tests,
- KL divergence over token histograms,
- acceptance rate under sampling,
- quality metrics under stochastic decoding,
- latency under sampling.

**Success criteria.**

- Sampling outputs pass distributional sanity checks.
- VAPD maintains speedup under moderate temperature settings.

---

## 9. Experimental Design

### 9.1 Models

Initial models:

- Llama 3.2 1B Instruct,
- Qwen2.5 1.5B Instruct,
- Qwen2.5 3B Instruct.

Scaling models:

- Mistral 7B Instruct,
- Qwen2.5 7B Instruct,
- Llama 3.1 8B Instruct.

Optional large-scale:

- 14B or 70B model if compute allows.

### 9.2 Datasets

#### Summarization

Use CNN/DailyMail or XSum. Prompt format:

```
Article:
{article}

Summarize the article in 3 bullet points:
```

Rationale: input-grounded generation and copy-heavy outputs are favorable to prompt lookup and VAPD.

#### Code generation

Use HumanEval and MBPP. Prompt format:

```
{function signature and docstring}
```

Rationale: code has local syntax regularity, low-entropy spans, and structured continuation patterns.

#### Retrieval-augmented generation

Use Natural Questions or a synthetic RAG setting with retrieved passages. Prompt format:

```
Context:
{retrieved passages}

Question:
{question}

Answer using the context:
```

Rationale: copy and entity reuse should favor prompt n-gram and source-copy proposers.

#### Chat

Use MT-Bench-style prompts or a small curated chat set.

Rationale: general-purpose conversational generation tests robustness.

#### Math reasoning

Use GSM8K. Prompt format:

```
Question: {question}
Let's solve step by step.
```

Rationale: high-entropy reasoning is a stress test where VAPD should adapt conservatively.

### 9.3 Baselines

1. **Vanilla greedy decoding.** One target step per token.
2. **Fixed-K prompt lookup.** K in {2, 4, 8, 16}.
3. **Hugging Face prompt lookup generation.** Used for reference where available.
4. **Lookahead decoding.** Training-free exact baseline.
5. **vLLM n-gram speculation.** System baseline in vLLM phase.
6. **Draft-model speculative decoding.** Optional non-training-free comparison.
7. **PTP or trained multi-token methods.** Optional upper-reference, not a direct training-free baseline.

### 9.4 Metrics

Primary metrics:

- exact match rate with vanilla greedy,
- target calls per output token,
- accepted tokens per verification round,
- verified-token waste ratio,
- wall-clock latency,
- tokens/sec,
- inter-token latency.

Secondary metrics:

- branch survival probability calibration,
- candidate source breakdown,
- chosen depth distribution,
- chosen width distribution,
- scheduler overhead,
- GPU utilization proxy,
- memory overhead,
- quality equivalence.

### 9.5 Ablations

#### Scheduler ablation

- fixed K,
- utility only,
- utility/cost,
- marginal utility/cost,
- hardware-aware marginal utility/cost.

#### Scoring ablation

- first-token probability,
- entropy,
- margin,
- prompt n-gram length,
- online acceptance statistics,
- combined score.

#### Candidate ablation

- prompt lookup only,
- low-entropy top-k only,
- lookahead candidates only,
- all candidates.

#### Cost model ablation

- token count,
- latency table,
- analytical hardware model,
- measured online latency model.

---

## 10. Expected Results and Interpretation

### 10.1 Expected positive domains

VAPD should work best on:

- summarization,
- RAG,
- code completion,
- repetitive or source-grounded generation,
- low-entropy spans.

In these cases, candidate prefixes often survive several tokens, and fixed-K methods waste verification on overly long candidates. Adaptive scheduling should reduce waste.

### 10.2 Expected hard domains

VAPD may provide smaller gains on:

- mathematical reasoning,
- open-ended creative writing,
- high-temperature sampling,
- contexts with flat next-token distributions.

In these cases, the correct behavior is to choose shorter verification plans. A good VAPD scheduler should degrade gracefully toward vanilla decoding rather than waste compute.

### 10.3 Central empirical claim

The paper should not claim universal speedup. The defensible claim is:

> VAPD improves training-free parallel decoding by reducing wasted verification and adapting computation to local uncertainty. It achieves speedups when the generation process contains exploitable low-entropy or source-grounded spans, and it degrades conservatively when it does not.

---

## 11. Limitations

1. **No true non-autoregressive generation.** VAPD does not remove the autoregressive factorization. It only reduces the number of target-model synchronization steps.

2. **Speedup is workload-dependent.** Gains depend on candidate survival. Open-ended high-entropy tasks may see limited acceleration.

3. **Implementation matters.** Python-level prototypes may not show wall-clock gains even if algorithmic metrics improve. Real speedups require efficient packing, KV-cache reuse, and low-overhead scheduling.

4. **Sampling exactness is more complex than greedy exactness.** Greedy exactness is straightforward. Exact sampling requires careful implementation of proposal probabilities and residual distributions.

5. **Hardware-aware cost models may not transfer perfectly.** Latency depends on GPU, batch size, context length, kernel implementation, and serving engine.

6. **Candidate generation remains a bottleneck.** If training-free proposers produce weak candidates, verifier-aware scheduling cannot recover large speedups.

---

## 12. Broader Impact

VAPD aims to reduce inference latency and improve hardware utilization for language models without additional training. This can lower serving cost and improve accessibility of LLM applications. However, faster inference can also increase the rate at which harmful content, spam, or misinformation is generated. Because VAPD preserves the target model’s behavior, it does not mitigate underlying model risks or biases. Deployment should therefore be paired with the same safety filters, monitoring, and policy controls used for the base model.

---

## 13. Conclusion

We proposed Verifier-Aware Parallel Decoding, a training-free framework for accelerating autoregressive language model inference by optimizing target-model verification. Rather than training a parallel-token model or relying on fixed-length speculation, VAPD constructs candidate trees, estimates survival probabilities, and schedules verification according to expected acceptance utility per cost. The method preserves greedy decoding exactly and extends to exact sampling through speculative rejection sampling. Its staged implementation path progresses from a Hugging Face prototype to a vLLM-compatible hardware-aware system. VAPD occupies a practical middle ground between purely sequential decoding and trained parallel-token prediction: it does not change what the model computes, but it changes how efficiently we ask the model to verify possible futures.

---

# Appendix A: Hugging Face Prototype Pseudocode

## A.1 Prompt n-gram proposer

```python
def prompt_ngram_propose(input_ids, max_ngram=6, num_tokens=8):
    n = len(input_ids)
    for gram in range(max_ngram, 0, -1):
        if n < gram:
            continue
        suffix = input_ids[-gram:]
        for i in range(n - gram - 1, -1, -1):
            if input_ids[i:i + gram] == suffix:
                start = i + gram
                end = min(start + num_tokens, n)
                cand = input_ids[start:end]
                if len(cand) > 0:
                    return cand
    return []
```

## A.2 Expected accepted length

```python
def expected_accepted(qs):
    survival = 1.0
    total = 0.0
    for q in qs:
        survival *= q
        total += survival
    return total
```

## A.3 Adaptive length selection

```python
def choose_length_by_survival(candidate, q1, alpha=0.9, tau=0.1):
    survival = 1.0
    chosen = []
    for i, tok in enumerate(candidate):
        q = max(0.01, min(0.99, q1 * (alpha ** i)))
        survival *= q
        if survival < tau:
            break
        chosen.append(tok)
    return chosen
```

## A.4 Greedy verification

```python
@torch.no_grad()
def verify_greedy(model, ctx_ids, cand_ids):
    if len(cand_ids) == 0:
        out = model(ctx_ids)
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1).item()
        return [], next_tok, 1

    device = ctx_ids.device
    cand = torch.tensor(cand_ids, device=device).view(1, -1)
    full = torch.cat([ctx_ids, cand], dim=1)
    out = model(full)
    logits = out.logits

    T = ctx_ids.shape[1]
    accepted = []

    for j, y in enumerate(cand_ids):
        pred_pos = T - 1 + j
        greedy_tok = torch.argmax(logits[:, pred_pos, :], dim=-1).item()
        if greedy_tok == y:
            accepted.append(y)
        else:
            return accepted, greedy_tok, len(cand_ids)

    final_next = torch.argmax(logits[:, T - 1 + len(cand_ids), :], dim=-1).item()
    return accepted, final_next, len(cand_ids)
```

---

# Appendix B: Evaluation Tables

## B.1 Main algorithmic table

| Method | Exact Match | Target Calls / Token ↓ | Accepted / Round ↑ | Waste Ratio ↓ | Chosen K |
|---|---:|---:|---:|---:|---:|
| Greedy | 100% | 1.00 | 1.00 | 0.00 | 1.0 |
| PromptLookup K=4 | 100% | TBD | TBD | TBD | 4.0 |
| PromptLookup K=8 | 100% | TBD | TBD | TBD | 8.0 |
| VAPD-Sequence | 100% | TBD | TBD | TBD | adaptive |
| VAPD-Tree | 100% | TBD | TBD | TBD | adaptive |

## B.2 System table

| Method | Engine | Tokens/s ↑ | ITL ↓ | Accepted / Target Call ↑ | GPU Utilization ↑ | Memory Overhead ↓ |
|---|---|---:|---:|---:|---:|---:|
| vLLM Greedy | vLLM | TBD | TBD | 1.00 | TBD | baseline |
| vLLM N-gram Spec | vLLM | TBD | TBD | TBD | TBD | TBD |
| VAPD-TokenCost | vLLM | TBD | TBD | TBD | TBD | TBD |
| VAPD-HardwareCost | vLLM | TBD | TBD | TBD | TBD | TBD |

---

# Appendix C: Paper Development Timeline

## Milestone 1: Correctness prototype

- Implement greedy vanilla baseline.
- Implement prompt n-gram proposer.
- Implement fixed-K prompt lookup baseline.
- Implement sequence-level VAPD scheduler.
- Verify 100% exact match.

## Milestone 2: Algorithmic validation

- Run CNN/DailyMail, HumanEval, GSM8K.
- Compare accepted tokens per round and waste ratio.
- Tune survival threshold and decay factor.
- Identify domains where scheduler helps.

## Milestone 3: Candidate tree

- Implement candidate tree construction.
- Implement marginal utility scheduler.
- Add branch-depth and branch-width adaptation.
- Measure tree node utilization.

## Milestone 4: Hardware-aware cost

- Profile verification latency.
- Fit latency table.
- Replace token-count cost with profiled cost.
- Measure wall-clock improvement.

## Milestone 5: vLLM implementation

- Integrate proposer and scheduler with vLLM offline inference.
- Implement packed tree verification.
- Measure real latency and throughput.

## Milestone 6: Sampling exactness

- Implement speculative rejection sampling.
- Validate distributional equivalence.
- Benchmark temperature/top-p generation.

---

# Appendix D: Minimal Claim Hierarchy

The paper should maintain a strict claim hierarchy:

1. **Always claim:** VAPD is training-free and preserves the target model under exact verification.
2. **Claim after Phase 1:** VAPD improves accepted-token efficiency over fixed prompt lookup in selected tasks.
3. **Claim after Phase 3:** Hardware-aware scheduling improves latency over token-count scheduling.
4. **Claim after Phase 4:** VAPD improves wall-clock speed in vLLM on favorable task families.
5. **Do not claim:** VAPD eliminates autoregressive dependency or matches trained PTP in theoretical expressivity.

---

# References

- Leviathan et al. Fast Inference from Transformers via Speculative Decoding.
- Chen et al. Accelerating Large Language Model Decoding with Speculative Sampling.
- Fu et al. Break the Sequential Dependency of LLM Inference Using Lookahead Decoding.
- Saxena. Prompt Lookup Decoding.
- Cai et al. Medusa.
- Li et al. EAGLE.
- Draxler et al. Parallel Token Prediction for Language Models.
- Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention.

