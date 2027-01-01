# LLM Inference Engineering — Learning Plan & Progress Tracker

**Last reconciled:** 31 October 2026\
**Status:** Source of truth for this project\
**Primary goal:** Build genuine hands-on competence in PyTorch, LLM inference, and vLLM, progressing toward meaningful inference-engineering work.

I want to build the hands-on skills to implement, debug, and profile a model runtime myself.

## 1. What this update replaces

This version **supersedes the earlier pacing assumptions**, not the long-term learning goals.

### Replaced
- ❌ ~10 hours/week
- ❌ 90-day / 6-month / 12-month delivery promises
- ❌ fixed month-by-month deadlines
- ❌ assumptions that earlier exercises or milestones have already been completed
- ❌ treating a merged upstream PR as a required milestone

### New working assumptions
- ✅ **3 hours/week to start**
- ✅ Use the **RTX 3090 desktop**
- ✅ Two 90-minute sessions is a convenient default, **not a fixed schedule**
- ✅ Prioritize **coding, tests, debugging, and reproducible benchmarks**
- ✅ Use reading to support what is being built
- ✅ Progress through **capability gates**, not calendar dates
- ✅ A merged upstream PR is a **possible outcome**, not a guarantee

## 2. Long-term goals that remain unchanged

The learning direction remains:

> **PyTorch fundamentals → Transformer inference → prefill/decode → KV cache → serving → vLLM internals → scheduling/KV specialization → deeper GPU/runtime work**

Over time I want to be able to:

- implement and explain a modern decoder-only Transformer;
- reason precisely about tensor shapes, dtypes, memory, and execution;
- understand prefill vs decode and KV caching;
- understand MHA / MQA / GQA, RoPE, RMSNorm, SwiGLU;
- profile PyTorch inference code and explain bottlenecks;
- understand continuous batching, scheduling, TTFT/TPOT/throughput trade-offs;
- understand paged KV-cache management and prefix caching;
- trace requests through vLLM;
- make a bounded source-level change to vLLM;
- eventually become comfortable with `torch.compile`, Inductor, CUDA graphs, Triton/custom ops, and GPU profiling;
- eventually understand multimodal serving, quantization, speculative decoding, distributed inference, and RL rollout inference;
- produce a portfolio of reproducible code, benchmarks, notes, and possibly open-source contributions.

The key change is **pace**: depth and repetition matter more than finishing on a preset date.

## 3. Working method

At 3 hours/week, each topic should follow this loop:

1. **Read only enough to support the next implementation.**
2. **Write the smallest useful version.**
3. **Add tests before expanding it.**
4. **Break it deliberately and debug it.**
5. **Benchmark only after correctness is established.**
6. **Explain the code without notes.**
7. Move on only when the concept feels operational rather than merely familiar.

A week is an **adjustable milestone**, not a deadline. If one topic needs two or three weeks, take the time.

# 4. Reconciled learning progression

## Phase A — PyTorch mechanics

### A1. Tensors, shapes, indexing, broadcasting
Build comfort with:
- tensor creation;
- rank / shape / dtype / device;
- indexing and slicing;
- reshape / view;
- transpose / permute;
- broadcasting;
- matrix multiplication;
- basic contiguity intuition.

**Primary book support**
- *Deep Learning with Python, 3rd ed.* — Chapter 2.2 and 2.3
- *Hands-On Large Language Models* — Chapter 2 tokenization sections only as light context

**Exit capability**
Given a short tensor expression, I can predict the output shape before running it.

### A2. Autograd and a tiny training loop
Build:
- one-parameter or tiny linear-regression model;
- manual forward pass;
- loss;
- `loss.backward()`;
- gradient inspection;
- optimizer update;
- gradient reset.

Understand:
- leaf tensors;
- `requires_grad`;
- `.grad`;
- forward vs backward pass;
- why gradients accumulate.

**Primary book support**
- *Deep Learning with Python* — Chapter 2.4
- *Deep Learning with Python* — Chapter 3.4 PyTorch

**Exit capability**
I can explain and debug a tiny training loop without relying on high-level training abstractions.

The [optional embedding-loss exercises](#18-optional-study-embedding-training-and-retrieval) build on this autograd work and revisit the same tensor operations and cross-entropy used elsewhere in the plan.

## Phase B — Attention and a small decoder

### B1. Scaled dot-product attention
Build:
- Q/K/V matrices;
- scaled dot-product attention;
- causal mask;
- tests for tensor shapes;
- tests proving future tokens cannot be attended to.

**Primary books**
- *Deep Learning with Python* — Chapter 15.3
- *Hands-On Large Language Models* — Chapter 3

**Primary paper**
- **Attention Is All You Need**
  - first pass: Sections 3.1–3.5;
  - focus on attention, multi-head attention, FFN, residual structure.

**Exit capability**
I can derive and implement:

`softmax(QKᵀ / sqrt(d_k))V`

and explain every tensor dimension.

### B2. Consolidation and debugging
Before adding more concepts:
- rewrite core attention from memory;
- explain each line aloud;
- introduce shape bugs and mask bugs intentionally;
- fix them without copying the previous implementation.

This consolidation step is mandatory.

### B3. Modern decoder block
Add:
- multi-head attention;
- RMSNorm;
- RoPE;
- SwiGLU;
- residual connections;
- a small decoder-only stack.

**Papers**
- **RMSNorm**
- **GLU Variants Improve Transformer**
- **RoFormer / RoPE**

Read them when implementing the relevant component rather than in one large literature block.

### B4. MHA → MQA → GQA
Implement or inspect:
- MHA;
- MQA;
- GQA.

**Papers**
- **Fast Transformer Decoding: One Write-Head Is All You Need**
- **GQA: Training Generalized Multi-Query Transformer Models**

**Exit capability**
I can explain how reducing KV heads affects:
- KV-cache size;
- memory traffic during decode;
- model quality / capacity trade-offs.

# 5. Prefill, decode, and KV caching

This comes **before vLLM**.

Build the same small decoder in two modes:

### Uncached path
For every output token:
- rerun the whole sequence.

### Cached path
Separate:
- `prefill(prompt_tokens)`
- `decode_one_token(new_token, kv_cache)`

Then test:
- [ ] cached logits match uncached logits within tolerance;
- [ ] generated tokens match for deterministic decoding;
- [ ] cache grows by exactly one position per decode step;
- [ ] KV shape and memory are measurable.

Implement a small KV-memory calculator:

`KV bytes = 2 × layers × tokens × KV_heads × head_dim × bytes_per_element`

**Primary book support**
- *Hands-On Large Language Models* — Chapter 3 KV-cache and MQA/GQA sections
- *Deep Learning with Python* — Chapter 16.2 decoding / sampling

**Exit capability**
I can explain:
- why Q is not cached;
- prefill vs decode;
- what exactly lives in the KV cache;
- why context length impacts memory;
- why GQA helps decode.

# 6. PyTorch execution and performance layer

Only after the model and KV path are comfortable.

Study:
- strides;
- contiguity;
- `view` vs `reshape`;
- `transpose` / `permute`;
- `torch.no_grad`;
- `torch.inference_mode`;
- basic profiler usage.

Then introduce:
- `torch.compile`
- TorchDynamo
- FX graphs
- guards
- graph breaks
- recompilation
- TorchInductor

**Book support**
- *Deep Learning with Python* — Chapter 3.4
- revisit Chapter 2 tensor mechanics

**Paper / docs**
- PyTorch 2 compiler material
- PyTorch compiler documentation

### Later in this phase
Study:
- FlashAttention
- GPU memory hierarchy at a conceptual level
- PyTorch Profiler
- Nsight Systems

**Papers**
- **FlashAttention**
- **FlashAttention-2**

### Deferred here
Do **not** specialize deeply in CUDA/Triton yet.

The goal is first to understand the path:

`PyTorch → compiler/runtime → kernels → GPU`

# 7. Small inference server

After cached decoding works correctly:

Build a minimal inference service or local request runner with:
- multiple requests;
- token streaming if useful;
- deterministic test mode;
- simple benchmark harness.

Measure:
- TTFT;
- TPOT / inter-token latency;
- end-to-end latency;
- tokens/sec;
- requests/sec;
- peak VRAM.

Start with:
- one request;
- then fixed batches;
- then heterogeneous request lengths.

# 8. Scheduling and serving systems

## Continuous batching

### Paper
- **Orca: A Distributed Serving System for Transformer-Based Generative Models**

Build a small scheduler with:
- waiting;
- running;
- finished;
- token budget;
- max requests.

Understand:
- why static batching wastes work;
- iteration-level scheduling;
- head-of-line blocking;
- throughput vs latency.

## Paged KV memory

### Paper
- **Efficient Memory Management for Large Language Model Serving with PagedAttention**

Build a simplified:
- fixed-size block pool;
- per-request block table;
- dynamic allocation;
- free list;
- reference counts.

Later add simple prefix sharing.

Do not aim to reproduce vLLM performance. The purpose is to make vLLM's architecture intuitive.

# 9. First vLLM phase

Only after the previous layers are understandable.

## Step 1 — serve a small model with vLLM
- run current vLLM;
- record versions/config;
- reproduce a deterministic request;
- create a small benchmark script.

## Step 2 — compare against the small custom engine
Compare:
- TTFT;
- TPOT;
- throughput;
- VRAM.

## Step 3 — trace one request
Trace conceptually:

`API → engine → scheduler → KV manager → worker/model runner → model/attention → sampler → output`

Write notes mapping each vLLM component to the simplified version previously built.

## Step 4 — bounded source-level change
Choose one small change:
- instrumentation;
- extra metric;
- logging;
- test;
- tiny correctness fix;
- simple behavior change.

Success means:
- I can make the change;
- tests pass;
- I understand the code path.

Upstreaming it is optional.

# 10. Longer-term specializations retained

These remain important, but have **no fixed calendar commitment**.

## Scheduling and advanced serving
Papers:
- **Sarathi-Serve**
- **DistServe**
- **Mooncake**
- **SGLang**

Topics:
- chunked prefill;
- prefill/decode interference;
- goodput;
- disaggregated serving;
- distributed KV caches.

## Prefix caching and agentic workloads
Papers:
- **Preble**
- **InferCept**

Topics:
- shared prefixes;
- session-aware cache reuse;
- cache affinity;
- cache prefetch;
- cache eviction;
- tool-call pauses;
- agent/session-aware scheduling.

This remains a strong potential capstone direction.

## Quantization
Book:
- *Deep Learning with Python* — Chapter 18.3

Papers:
- **SmoothQuant**
- **AWQ**

## Multimodal inference
Books:
- *Hands-On Large Language Models* — Chapter 9
- *Deep Learning with Python* — Chapter 9.6 and Chapter 16.4 multimodal section

Papers:
- **ViT**
- **CLIP**
- **BLIP-2**

## RL / post-training inference
Books:
- *Hands-On Large Language Models* — Chapter 12 selected sections
- *Deep Learning with Python* — Chapter 16.3–16.4 selected sections

Papers:
- **LoRA**
- **InstructGPT**
- **DPO**

## Speculative decoding
Papers:
- **Fast Inference from Transformers via Speculative Decoding**
- **Medusa**

## Architecture diversity
Papers:
- **Mamba**
- **Mixtral of Experts**
- **DeepSeek-V2** — especially MLA

Questions to ask:
- what state is cached?
- how does state grow?
- what is compute-bound vs bandwidth-bound?
- what changes in batching and scheduling?

# 11. Paper reading order

Do not read all papers now.

## First group
1. **Attention Is All You Need**
2. RMSNorm
3. GLU Variants
4. RoFormer
5. MQA
6. GQA

## Second group
7. FlashAttention
8. FlashAttention-2

## Third group
9. Orca
10. PagedAttention / vLLM

## Later
11. SGLang
12. Sarathi-Serve
13. DistServe
14. Mooncake
15. Preble
16. InferCept
17. SmoothQuant
18. AWQ
19. ViT / CLIP / BLIP-2
20. LoRA / InstructGPT / DPO
21. Speculative Decoding / Medusa
22. Mamba / Mixtral / DeepSeek-V2

# 12. Progress evaluation

No delivery date is attached to these gates.

## Gate 1 — PyTorch mechanics
- [ ] predict tensor shapes correctly;
- [ ] use indexing/slicing/broadcasting confidently;
- [ ] write a tiny autograd training loop;
- [ ] inspect gradients;
- [ ] write tests.

## Gate 2 — attention
- [ ] implement scaled dot-product attention;
- [ ] implement causal masking;
- [ ] pass shape/mask tests;
- [ ] explain attention without notes;
- [ ] understand the key sections of *Attention Is All You Need*.

## Gate 3 — decoder + KV cache
- [ ] modern block;
- [ ] deterministic decoding;
- [ ] prefill/decode split;
- [ ] cached vs uncached correctness test;
- [ ] KV-memory calculation.

## Gate 4 — execution/performance
- [ ] understand strides/contiguity;
- [ ] basic profiling;
- [ ] eager vs compiled experiment;
- [ ] understand graph breaks;
- [ ] understand FlashAttention's IO argument.

## Gate 5 — serving
- [ ] benchmark harness;
- [ ] TTFT/TPOT/throughput metrics;
- [ ] fixed-batch experiment;
- [ ] continuous-batching prototype.

## Gate 6 — vLLM
- [ ] serve model;
- [ ] reproducible benchmark;
- [ ] request trace;
- [ ] bounded source modification;
- [ ] tests pass.

# 13. Immediate first four milestones

These are adjustable; one may take more than one week.

1. **Tensors, shapes, indexing, broadcasting**
2. **Autograd + tiny linear regression + gradient inspection**
3. **Scaled dot-product attention + shape checks + causal-mask tests**
4. **Consolidation: rewrite, explain, and debug without notes**

Only after those are comfortable:

5. **Prefill/decode + KV cache + cached-vs-uncached correctness**

Then:
- inference serving;
- benchmark harness;
- vLLM serving;
- request tracing;
- bounded source change.

# 14. Actionable first-week plan — 3 hours total

The goal of the first week is **not** to learn Transformers.\
The goal is to become precise and comfortable with PyTorch tensor behavior.

## Session A — 90 minutes

### 0–15 min — setup
Create:

```text
llm-inference-lab/
├── 01_tensors/
│   ├── tensors.py
│   └── test_tensors.py
└── notes/
    └── week01.md
```

Confirm PyTorch and CUDA:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

### 15–40 min — targeted reading
Read only:

**Deep Learning with Python, Chapter 2**
- 2.2 Data representations
- start of 2.3 Tensor operations
- broadcasting
- tensor product / matmul
- reshaping

Translate each NumPy example mentally into PyTorch.

### 40–80 min — coding exercises
Create scalar, vector, matrix, and rank-3 tensors.

For each, inspect:
- shape;
- dtype;
- device;
- ndim.

Then:

```python
x = torch.randn(2, 3, 4)
```

Practice:
- `x[0]`
- `x[:, 1]`
- `x[:, :, -1]`
- reshape to `(6, 4)`
- transpose axes

Predict shapes before running.

Broadcasting:

```python
x = torch.randn(2, 3, 4)
b = torch.randn(4)
y = x + b
```

Explain why it works, then try incompatible shapes and read the error.

### 80–90 min — tests
Add tests for:
- expected slice shape;
- reshape preserving element count;
- broadcasting matching manual expansion;
- invalid reshape or matmul failing.

## Session B — 90 minutes

### 0–15 min — review without notes
Predict shapes for five tensor expressions before running them.

### 15–45 min — attention-like shape exercises
Practice:

```text
[B, S, H]
[2, 8, 64]
→ [2, 8, 4, 16]
→ [2, 4, 8, 16]
```

using reshape/view + transpose/permute.

Do not implement attention yet.

### 45–70 min — matrix multiplication
Use:

```python
x = torch.randn(2, 8, 64)
W = torch.randn(64, 192)
qkv = x @ W
```

Before running:
- predict the output shape;
- explain what `192 = 3 × 64` could represent in a future QKV projection.

### 70–85 min — tests + deliberate bugs
Add tests for reshape, permutation, broadcasting, and matmul.

Deliberately:
- swap dimensions;
- use an incompatible matrix;
- use a wrong reshape.

Read and explain each failure.

### 85–90 min — note
Write:

```markdown
## What I learned
## Two mistakes I made
## What broadcasting actually means
## Shapes I can now reason about
## What is still unclear
```

# 15. First-week completion test

Do not move on just because 3 hours elapsed.

Milestone 1 is complete when I can answer without notes:

1. What is the difference between rank and shape?
2. Why does `[2,3,4] + [4]` work?
3. Why does `[2,3,4] + [3]` fail?
4. What shape results from `[B,S,H] @ [H,3H]`?
5. How do I transform `[B,S,H]` into `[B,heads,S,head_dim]`?
6. What is the difference between indexing and reshaping?
7. What tests would catch a swapped-head/sequence dimension bug?

If these are not comfortable, repeat tensor exercises before starting autograd.

# 16. Deferred for now

The following are explicitly **not near-term priorities**:

- deep CUDA programming;
- deep Triton specialization;
- distributed inference;
- tensor/pipeline parallelism;
- quantization implementation;
- multimodal serving;
- RL framework integration;
- speculative decoding;
- complex agent-aware scheduling;
- open-source contribution targets.

They remain in the plan, but only after PyTorch fundamentals, attention, KV caching, serving, and basic vLLM tracing are comfortable.

# 17. Current next action

Start **Milestone 1: PyTorch tensors, shapes, indexing, and broadcasting**.

The next milestone after that is:

> **Autograd + a tiny linear-regression training loop with direct gradient inspection.**

# 18. Optional study: embedding training and retrieval

Use this sequence after A2 if I want more practice with matrix multiplication, cross-entropy, and inspecting gradients. Keep it within the existing study budget. The same ideas are useful later when reading about CLIP and multimodal inference. [Embedding-loss conversation](https://chatgpt.com/share/6b372c84-9478-83ec-a660-6552cfd26d9d)

| Phase | Build | Check that I understand it |
| --- | --- | --- |
| 1. Similarity and collapse | Compute dot products and cosine similarities for a few query and document vectors. Try the positive-only loss `1 - cosine(q, p)`. | Show that mapping every example to the same nonzero vector makes that loss zero and leaves retrieval unable to distinguish candidates. |
| 2. Triplet loss | Score a query, its positive document, and a negative. Compute `max(0, margin + score_negative - score_positive)` by hand and in PyTorch. | Predict when the loss is zero and explain why a plausible but irrelevant result can teach more than an obviously unrelated one. |
| 3. In-batch contrastive loss | Stack query and document vectors as `Q` and `D` with shape `[B, d]`. Compute `Q @ D.T / temperature` and apply cross-entropy with targets `0, …, B-1`. For cosine similarity, normalize rows before the matrix multiply. | Explain why logits have shape `[B, B]`, why the targets are on the diagonal, and how temperature changes the softmax. Compare the loss for aligned and deliberately shuffled pairs and inspect gradients in a tiny encoder. |
| 4. Training pairs and retrieval | Make a tiny set of query/document or paraphrase pairs. Add plausible hard negatives and check retrieval rankings on a few held-out queries. | Spot a false negative, such as another document in the batch that also answers the query, and explain how the chosen pairs shape what the model learns to retrieve. |

In next-token training, cross-entropy selects the correct token from vocabulary logits. In the in-batch embedding exercise, it selects the matching document from similarity logits. At retrieval time the trained encoder produces vectors that can be compared directly. The embedding loss belongs to training.
