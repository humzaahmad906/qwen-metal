# Research: Minimising Fixed Per-Token Decode Overhead on Apple GPUs

**Date:** 2026-12-10
**Hardware context:** M3 Pro (11-core GPU, 150 GB/s bandwidth), macOS 27.0
**Model context:** Qwen3.5-0.8B, 24 layers (18 GDN + 6 attention), ~183 fast-path dispatches per decode step, 1 command buffer, serial encoder, GPU argmax, CPU reads token and encodes the next step.

**Problem:** In bf16 our engine matches MLX on decode (77 tok/s vs 78). In Q8 we reach only 103 tok/s vs MLX 130 — weight bytes halved, so the fixed per-step overhead that was invisible at bf16 now dominates. Estimated overhead: ours ~3 ms/step, MLX ~1 ms/step.

---

## 1. What Does a Decode Step Cost?

### 1.1 Anatomy of Our Decode Step (M3 Pro, fast path)

```
CPU: setup_pos_ids + stage_token_ids         ~5 us
CPU: pass->begin (create CB + encoder)       ~20-50 us
GPU: 183 serial dispatches                   variable
CPU: pass->commit (endEncoding + commit)     ~10-20 us
GPU: execute command buffer                  ~10-13 ms (bf16)
CPU: waitUntilCompleted                      blocks until GPU done
CPU: read argmax_buf->contents()             ~1 us (shared memory)
                                             --------
Total wall time per step:                    ~13 ms (bf16, 77 tok/s)
                                             ~9.7 ms (Q8, 103 tok/s)
```

At Q8 the GPU compute portion drops (fewer weight bytes to stream), but the fixed costs (CB creation, encoding 183 dispatches, commit/wait roundtrip) stay constant. This is why Q8 utilisation drops to 68%.

### 1.2 Measured Dispatch Overhead on Apple GPUs

| Measurement | Value | Chip | Source | Rating |
|---|---|---|---|---|
| GPU-side dispatch boundary | ~3.0 us | Apple (unnamed, likely M2-M4) | arXiv 2610.31479 | PEER-REVIEWED (preprint) |
| CPU dispatch encoding | ~0.54 ms total/token (hidden by pipeline) | Same | arXiv 2610.31479 | PEER-REVIEWED (preprint) |
| Per-CB overhead (commit+complete) | ~20 us GPU time | M3 Ultra | MLX issue #4521 | REPRODUCIBLE REPO |
| Empty CB roundtrip | ~120 us | M2 Max | Apple Developer Forums | ANECDOTE |
| Empty CB roundtrip (worst case) | up to 2.5 ms | Unspecified | Apple MPS Tuning Hints | VENDOR CLAIM |
| WebGPU Metal dispatch | 32-71 us per dispatch | Apple (unspecified) | arXiv 2604.02344 | PEER-REVIEWED (withdrawn, superseded) |
| MLX queued dispatch | ~2.0 us per op | M4 (metal-arena) | github/Bakalala/metal-arena | REPRODUCIBLE REPO |
| Per-op overhead regression | ~1 us/op (0.32.5) | M4 Pro, M3, M5 | MLX issue #5021 | REPRODUCIBLE REPO |
| Pipelined vs sync decode gap | 9-12% improvement | M4 base | NeurIPS 2026 "The Gap Is the Loop" | PEER-REVIEWED |
| CB limit raise (50->1000 ops) | +5-8% decode on MoE | M3 Ultra | MLX issue #4521 | REPRODUCIBLE REPO |
| CB limit raise (50 ops, MB raised) | +12-14% decode on MoE | M5 Max | MLX issue #4521 follow-up | REPRODUCIBLE REPO |

**Three Most Credible Measurements:**

1. **~3 us GPU-side dispatch boundary** (arXiv 2610.31479). This is a peer-reviewed (preprint) measurement on Apple silicon under MLX. With 183 dispatches per step, the pure GPU boundary cost is 183 x 3 = ~549 us = 0.55 ms. This is a minimum bound on dispatch overhead.

2. **~20 us per-CB overhead on M3 Ultra** (MLX issue #4521). The reporter measured 45-90 command buffers per decode step on a MoE model (1600 kernels/token). Raising limits from default 50/50 to 1000/400 gave +5-8% on M3 Ultra, +12-14% on M5 Max. This demonstrates that CB boundaries are a real, measurable cost on M3-class hardware.

3. **9-12% decode improvement from pipelined CPU-GPU overlap** (NeurIPS 2026 "The Gap Is the Loop"). On a base M4 with an 8B model, making the decode loop asynchronous (submit token n+1 before reading token n) eliminated 95% of the CPU-GPU idle gap. The GPU idles ~6% of each step while the CPU core downclocks after submission.

### 1.3 Implications for Our Engine

Our 183 dispatches in a single CB means:
- GPU boundary cost: 183 x 3 us = **~0.55 ms** (from measurement #1)
- CB creation + commit + wait: **~0.1-0.5 ms** (from measurement #2, single CB)
- CPU encoding 183 dispatches: **~0.5 ms** (from arXiv 2610.31479 estimate)
- CPU-GPU sync idle gap: **~0.5-1.0 ms** (from measurement #3)

Total estimated fixed overhead: **~1.7-2.5 ms/step**

The 3 ms estimate in the problem statement is consistent with this breakdown. MLX likely achieves ~1 ms by: (a) pipelined async eval hiding CPU encoding time, (b) graph-level fusion reducing dispatch count, and (c) lazy evaluation batching work efficiently.

---

## 2. What MLX Actually Does Per Decode Step

### 2.1 MLX Dispatch Architecture

MLX uses lazy evaluation: operations are recorded as a compute graph, then compiled and executed in bulk when `mx.eval()` or `mx.async_eval()` is called.

**Default CB limits (from MLX source, via issue #4521 and #5021):**
- Base/Pro chips: 40 ops and 40 MB per command buffer
- Max/Ultra chips: 50 ops and 50 MB per command buffer
- Overridable via `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER`

**Estimated dispatch count per decode step for a small dense model (Qwen-class 0.5-1B):**
No published figure exists for MLX specifically. Based on the architecture:
- Per layer: matmul (q/k/v or in_proj), attention, o_proj, gate_proj, up_proj, down_proj, plus norms and activations = ~8-12 Metal dispatches after MLX fusion
- 24 layers x ~10 dispatches = ~240 unfused, ~120-180 after elementwise fusion
- With `mx.compile`: potentially fewer (fuses adjacent elementwise ops into single Metal kernels)
- With `mx.fast.scaled_dot_product_attention`: fused attention = 1 dispatch per attention layer

**MLX pipelining (from "The Gap Is the Loop"):**
mlx-lm uses `mx.async_eval()` to submit token n+1 to the GPU before reading back token n. This overlaps CPU graph-building/encoding with GPU execution. The measured benefit is 9-12% on a base M4 — consistent with ~6% of step time being CPU-GPU idle.

### 2.2 Why MLX's Overhead Is Lower Than Ours

| Aspect | Our engine | MLX | Gap |
|---|---|---|---|
| Dispatches per step | 183 | est. 120-150 | Fewer due to elementwise fusion |
| CB per step | 1 | 1-4 (depending on ops/MB limit) | Similar or slightly more |
| CPU encoding | Synchronous, blocks until done | Async via async_eval, overlapped with GPU | MLX hides this |
| GPU argmax | In command buffer (good) | Likely graph-fused with LM head | Similar |
| CB commit/wait | waitUntilCompleted blocks CPU | Pipelined: submit next before reading current | MLX hides ~6% idle |
| Pipeline state switching | Per-dispatch (function constants cached) | Per-dispatch (PSO cache) | Similar |

The main MLX advantages are **async pipelining** (hiding CPU time) and **graph-level elementwise fusion** (fewer dispatches). These together likely account for 1-2 ms of the 2 ms gap.

---

## 3. Techniques to Reduce Fixed Overhead

### 3.1 Pipelined Decode (Async CB Submission)

**Technique:** Encode and submit the command buffer for token n+1 while the GPU is still executing token n. Do not call `waitUntilCompleted`; instead use a completion handler or poll for the previous CB's completion.

**Evidence:** "The Gap Is the Loop" (NeurIPS 2026): +9-12% on M4 base, 8B model. Source: PEER-REVIEWED.

**Expected gain for our engine:** At 77 tok/s bf16 (13 ms/step), the CPU idle gap is ~0.5-1.0 ms. Pipelining hides this. Expected: **+6-10% = +5-8 tok/s bf16, +6-10 tok/s Q8.**

**Implementation:**
1. Use double-buffered command buffers: while CB_a executes, encode CB_b.
2. After CB_a completes (checked via `MTLCommandBuffer.status` or completion handler), read the argmax result.
3. Immediately start encoding CB_b with the read-back token.
4. The challenge: argmax result must be available before encoding the next step's embedding. With GPU argmax in the same CB, the token is available only after CB completion. Solution: embed the token from the previous step's result (which is known once the previous CB completes) while the current CB is still running.

**Complexity:** Moderate. Requires refactoring the decode loop from synchronous to double-buffered. No kernel changes needed.

### 3.2 Dispatch Count Reduction via Kernel Fusion

**Technique:** Fuse adjacent small kernels to reduce the number of Metal dispatches per step.

**Evidence:**
- Our fast path already fuses RMSNorm+GEMV, GEMV+SwiGLU, etc. (183 vs 406 dispatches in v0 path)
- WebGPU study (arXiv 2604.02344): Vulkan fusion from 876 to 564 dispatches gave +53%. PEER-REVIEWED.
- arXiv 2610.31479: "dispatch boundaries are nearly free" on MLX. PEER-REVIEWED (but conflicts with above).
- MLX issue #4521: raising ops-per-CB from 50 to 1000 gave +5-8%. REPRODUCIBLE REPO.

**Key observation:** The two peer-reviewed sources disagree. The resolution is likely that dispatch boundaries are cheap (~3 us each) but NOT free, and they add up. 183 x 3 us = 0.55 ms is significant at Q8 step times of ~7 ms (target after bandwidth improvement). The WebGPU result is more relevant to our case because we, like WebGPU, use explicit dispatch encoding (not lazy graphs).

**Specific fusion opportunities in our fast path:**

| Current dispatches | Proposed fusion | Dispatches saved | Est. time saved |
|---|---|---|---|
| GDN: gemvf_rmsnorm + gemvf_rmsnorm(a) = 2 dispatches per GDN layer (Q8 path) | Fuse a_proj into the 3-segment Q8 dispatch (add 4th segment) | 18 dispatches | 18 x 3 = 54 us |
| GDN: gdnf_decode + out_proj(accumulate) = 2 dispatches | Cannot fuse (different kernels, different shapes) | 0 | 0 |
| Attn: qkv_prep + attn_decode + combine = 3 dispatches | Fuse prep into decode (single kernel loads QKV, applies norm/RoPE, computes attention) | 6 dispatches | 18 us |
| Final: lmhead_argmax + argmax_reduce = 2 dispatches | Already fused into 2 | 0 | 0 |
| Embedding = 1 dispatch | Already minimal | 0 | 0 |

**Total potential dispatch reduction:** ~24 dispatches, saving ~72 us. Modest gain.

**Higher-impact fusion: Q8 segment consolidation.** Currently the Q8 GDN path uses 2 dispatches for in_proj (3 Q8 segments + 1 bf16 segment for a_proj). Adding a 4th Q8 segment for a_proj (requires quantising the 16x1024 a_proj weight) would eliminate 18 dispatches (one per GDN layer). This is a weights-format change, not just a kernel change.

### 3.3 Multi-Step Command Buffer Encoding

**Technique:** Encode N decode steps into a single command buffer. The GPU executes all N steps without CPU intervention. After N steps, CPU reads back all N token IDs.

**Evidence:**
- BaseRT paper (arXiv 2607.00501): claims "decode scheduling scheme amortizes CPU-GPU synchronization across multiple tokens." VENDOR CLAIM (proprietary engine, no measured per-technique breakdown).
- WebGPU GPU-resident spec decode (arXiv 2610.39761): encodes a window of several steps into one CB, keeps two windows in flight. GPU never waits on CPU decision. PEER-REVIEWED.
- Apple MPS Tuning Hints: empty CB roundtrip up to 2.5 ms. VENDOR CLAIM.

**Expected gain:** If CB commit/wait costs ~0.1-0.5 ms, encoding 4 steps per CB saves 3 x 0.3 = ~0.9 ms over 4 tokens = ~0.23 ms/token. At Q8 (9.7 ms/step target ~7 ms), this is **~3% improvement.**

**Critical challenge:** Each step's embedding depends on the previous step's argmax. Without CPU readback, the GPU must do the full sampling loop:
1. GPU argmax (or top-k/top-p) writes the next token ID to a buffer
2. GPU embedding kernel reads from that buffer directly
3. No CPU involvement needed for greedy decode

This requires the embedding dispatch to reference the argmax output buffer from the previous step. Since all buffers are pre-allocated and the argmax_buf is GPU-writable, this is architecturally feasible. The key change: the token ID staging area in `pos_ids_buf` must be written by GPU (from argmax_buf) rather than CPU.

**Implementation:**
1. Add a small "token_copy" kernel: copies argmax_buf[0] into the token staging slot of pos_ids_buf.
2. Encode N steps: for step i>0, replace `stage_token_ids` (CPU) with the token_copy dispatch (GPU).
3. Encode all N steps into one CB. Commit once. Read back N tokens after completion.
4. EOS handling: either ignore EOS during the N-step window (post-filter), or add a GPU-side EOS check that sets a flag buffer (more complex).

**Complexity:** Moderate-High. Requires the GPU token_copy kernel, refactored decode loop, and EOS handling.

### 3.4 Concurrent Dispatch of Independent Operations

**Technique:** Use `MTLDispatchTypeConcurrent` with explicit memory barriers to run independent dispatches in parallel.

**Evidence:**
- llama.cpp uses `ggml_metal_graph_optimize_reorder` to group independent dispatches between barriers. REPRODUCIBLE REPO.
- mlx-native uses barrier-delimited concurrent groups, with ~440 barriers per token. REPRODUCIBLE REPO.
- Apple docs: `MTLDispatchType.concurrent` runs encoded commands concurrently. VENDOR CLAIM.

**Applicability to our engine:** In our fast decode path, almost all 183 dispatches are **dependent** (each layer's output feeds the next layer). The only independent dispatches within a layer are:
- Q8 GDN: the a_proj bf16 dispatch is independent of the 3-segment Q8 dispatch (both read the same input, write to different output regions). These two could run concurrently.
- Attention: q/k/v projections are independent (but already fused into one multi-segment dispatch).

**Expected gain:** Minimal. At most 18 pairs of concurrent dispatches (one per GDN layer), each saving ~3 us of boundary time. Total: ~54 us. **Not worth the complexity.**

### 3.5 Metal 4 Argument Tables and Residency Sets

**Technique:** Metal 4 introduces `MTL4ArgumentTable` for explicit buffer binding and `MTLResidencySet` for coarser-grained residency management. This reduces per-dispatch overhead compared to per-encoder `useResource` calls.

**Evidence:**
- Apple WWDC25 session 205: "Adding allocations to a residency set requires less overhead than the equivalent methods of a command encoder." VENDOR CLAIM (no measured gain published).
- Metal 4 available on M1+ with macOS 26+. Our dev box (M3 Pro, macOS 27) supports it.

**Expected gain:** Unknown. Apple has not published per-dispatch cost reduction numbers. The benefit should be proportional to the number of distinct buffers bound per dispatch. Our engine binds ~10-20 buffers per dispatch. If residency sets save ~1 us per dispatch: 183 x 1 = ~0.18 ms. **Speculative: 0.1-0.3 ms/step.**

**Complexity:** High. Requires migrating from MTL3-style command encoding to MTL4 API. All buffer bindings must be restructured to use argument tables.

### 3.6 Megakernel (Single-Dispatch Decode)

**Technique:** Fuse the entire forward pass into a single persistent kernel. The GPU reads an instruction stream and executes all layers without returning to the command processor.

**Evidence:**
- Hazy Research "Look Ma, No Bubbles!" (2025): Llama-1B megakernel on H100 reaches 78% bandwidth, ~2.5x over vLLM. REPRODUCIBLE REPO (CUDA only).
- AutoMegaKernel (arXiv 2606.09682): auto-compiles HF models into single persistent kernels. PEER-REVIEWED.
- Cohere production megakernel: 1.58x serving speedup on H100. VENDOR CLAIM.

**Apple GPU blockers:**
1. **No grid-wide sync.** Metal has no `cooperative_groups::grid::sync()` equivalent. No documented forward-progress guarantee for threadgroup co-residency. Spin-waits on global memory may deadlock. Source: Apple Developer Forums thread (unanswered), DotCompute docs ("Grid barriers are NOT supported on Metal").
2. **No persistent kernel idiom.** Without grid-wide sync, persistent kernels cannot coordinate phases across threadgroups. The standard Metal recommendation is "split work into separate dispatches."
3. **Device-scope atomics exist** (`atomic_fetch_add_explicit(device, memory_order_relaxed)`), and device-scope fences are available. A counter-based protocol (like the megakernel's) is theoretically possible but has no forward-progress guarantee.

**Expected gain if feasible:** Eliminates all 183 dispatch boundaries: 183 x 3 us = 0.55 ms saved. Plus eliminates CB overhead entirely for the decode portion. **Total: ~0.7-1.0 ms/step.**

**Feasibility on Apple GPUs:** LOW. The lack of grid-wide sync and forward-progress guarantees makes this unreliable. A partial megakernel (fusing 2-3 adjacent ops with known co-residency within a single threadgroup) is feasible but provides only incremental dispatch reduction (see 3.2).

### 3.7 Reduce CPU Encoding Cost per Dispatch

**Technique:** Pre-compute and cache as much dispatch state as possible. Avoid redundant pipeline lookups, function constant compilation, and buffer binding on every step.

**Evidence:**
- MLX issue #5021: per-op overhead of ~1 us traced to `config::get` lookups, `MTLSharedEvent` creation, and pipeline state bookkeeping. REPRODUCIBLE REPO.
- mlx-native: pre-baked dispatch records produce same Metal command stream. REPRODUCIBLE REPO.

**Our current engine:** Each dispatch calls `set_pipeline()` which looks up the pipeline in a hash map (function name + constants). This lookup runs ~183 times per step.

**Specific optimisations:**
1. **Cache pipeline state objects per session.** At session init, pre-create all PSOs needed for decode. During decode, skip the hash lookup; use a direct pointer.
2. **Pre-build dispatch descriptors.** For each layer, pre-compute (pipeline, buffer bindings, grid/TG sizes) in an array. The decode loop iterates the array and calls a minimal `encode_dispatch(descriptor)` function.
3. **Avoid redundant `set_tg_memory` calls.** If the TG memory size is the same as the previous dispatch's, skip the call.

**Expected gain:** At ~1 us/dispatch for bookkeeping: 183 x 1 = ~0.18 ms. If pipeline lookup is ~2 us: 183 x 2 = ~0.37 ms. **Conservative: 0.2-0.4 ms/step.**

**Complexity:** Low-Medium. Requires refactoring dispatch helpers to use pre-computed descriptors.

---

## 4. Ranked Changes: Expected ms Saved Per Decode Step

| Rank | Change | Expected ms/step saved | Evidence strength | Complexity | Risk |
|---|---|---|---|---|---|
| 1 | Pipelined async decode (double-buffered CBs) | 0.5-1.0 | HIGH (NeurIPS 2026 measurement) | Medium | Low |
| 2 | Multi-step CB (4 steps, GPU-resident token relay) | 0.7-1.2 (over 4 steps = 0.18-0.30/step) | MEDIUM (BaseRT claim + WebGPU paper) | Medium-High | Medium (EOS) |
| 3 | Pre-computed dispatch descriptors + PSO cache | 0.2-0.4 | MEDIUM (MLX issue #5021 measurement) | Low-Medium | Low |
| 4 | Dispatch reduction via Q8 segment consolidation | 0.05-0.07 | MEDIUM (arXiv dispatch boundary measurement) | Low | Low |
| 5 | Metal 4 argument tables / residency sets | 0.1-0.3 | LOW (vendor claim, no measurement) | High | Medium |
| 6 | Concurrent dispatch (MTLDispatchTypeConcurrent) | 0.05 | MEDIUM (Apple docs) | Medium | Low |
| 7 | Megakernel (whole-pass single dispatch) | 0.7-1.0 | HIGH (CUDA measurements) | Very High | HIGH (no grid sync) |

### Combined impact of Rank 1-4:

If all four are implemented: **0.95-1.77 ms saved per step.**

At Q8 (current 9.7 ms/step), this would yield:
- Best case: 9.7 - 1.77 = 7.93 ms/step = **126 tok/s** (vs MLX 130)
- Conservative: 9.7 - 0.95 = 8.75 ms/step = **114 tok/s**

At bf16 (current 13.0 ms/step):
- Best case: 13.0 - 1.77 = 11.23 ms/step = **89 tok/s** (vs MLX 78)
- Conservative: 13.0 - 0.95 = 12.05 ms/step = **83 tok/s**

---

## 5. Measurement Plan

Before implementing any changes, measure the following on our M3 Pro with the current engine to establish baselines:

### 5.1 GPU Dispatch Boundary Cost (Priority: HIGHEST)

**Method:** Use the existing `profile_mode` to split each operation group into its own CB. Measure GPU time per CB. Then measure total GPU time with all ops in one CB. The difference, divided by dispatch count, gives the per-dispatch boundary cost on our hardware.

**What to measure:**
```
A) Total GPU time for 100 decode steps, profile_mode=false (1 CB/step)
B) Total GPU time for 100 decode steps, profile_mode=true (1 CB/group)
C) Per-dispatch cost = (B - A) / (100 * num_groups)
```

The existing `dupe_class` ablation can also measure per-op-class incremental cost.

### 5.2 CPU Encoding Time (Priority: HIGH)

**Method:** Time the CPU-side work between `pass->begin()` and `pass->commit()` using `mach_absolute_time()`. This measures how long it takes the CPU to encode 183 dispatches.

**What to measure:**
```
D) CPU encoding time per step (begin to commit, excluding GPU wait)
E) CPU idle time per step (commit to waitUntilCompleted return, minus GPU time)
```

E gives the CPU-GPU synchronisation overhead that pipelining (Rank 1) would hide.

### 5.3 Per-Pipeline-Lookup Cost (Priority: MEDIUM)

**Method:** Profile `set_pipeline()` calls. Add a timer around the pipeline lookup to measure average cost. Compare against a pre-cached path.

```
F) Average time per set_pipeline() call (183 calls per step)
G) Total pipeline lookup time per step = F * 183
```

### 5.4 CB Creation and Commit Overhead (Priority: MEDIUM)

**Method:** Run an empty CB (begin + commit, no dispatches). Measure wall time and GPU time.

```
H) Empty CB roundtrip time (wall clock)
I) Empty CB GPU time (GPUEndTime - GPUStartTime)
```

### 5.5 Multi-Step CB Feasibility (Priority: LOWER)

**Method:** Encode 2 decode steps in one CB manually (hardcode the second step's token ID). Compare total GPU time for 2 steps in 1 CB vs 2 steps in 2 CBs.

```
J) 2-step single-CB GPU time
K) 2-step dual-CB GPU time
L) Overhead per CB boundary = K - J
```

---

## 6. Contradictions Found

### 6.1 "Dispatch Boundaries Are Nearly Free" vs "5-8% From Raising CB Limits"

**arXiv 2610.31479** concludes dispatch boundaries are "nearly free" on Apple/MLX and byte traffic dominates. **MLX issue #4521** shows +5-8% from reducing CB boundaries on the same chip family (M3 Ultra).

**Resolution:** Both are correct in their context. The arXiv paper measured a dense model where bandwidth dominates; the MLX issue measured a MoE model with 1600 dispatches/token where boundaries are proportionally larger. For our 183-dispatch Qwen3.5-0.8B Q8, the truth is in between: boundaries are not the bottleneck, but they are not negligible either (~5-8% of step time).

### 6.2 "Speculative Decoding Fails on Apple" vs "BaseRT/MLX MTP Works"

**arXiv 2610.31479** says all evaluated speculative decoding methods reduce throughput on Apple. **Our MTP** achieves 1.28x with adaptive switching. **MTPLX** claims 2.24x on M5 Max.

**Resolution:** The arXiv paper evaluated external drafters (EAGLE, Medusa) with high per-token overhead. Built-in MTP heads with low overhead succeed because the draft cost is a small fraction of the verify cost. The lesson for overhead reduction: the absolute per-token overhead matters more than the technique's theoretical speedup.

### 6.3 Measured GPU-Side Dispatch Cost: 2 us vs 3 us vs 32-71 us

Three sources give different numbers. The 2 us (metal-arena) and 3 us (arXiv 2610.31479) are GPU-side, back-to-back within a command buffer. The 32-71 us (WebGPU study) is CPU-side API overhead per dispatch including JS/native bridge. These measure different things and do not contradict.

---

## 7. What We Do Not Know

1. **Exact dispatch count for MLX on Qwen3.5-0.8B.** No published figure. Need to instrument or use Xcode GPU timeline.
2. **Cost of Metal 4 argument tables vs Metal 3 per-dispatch binding.** Apple has not published measurements.
3. **Whether Apple GPUs have undocumented forward-progress guarantees for persistent kernels.** The developer forum question is unanswered.
4. **BaseRT's exact multi-step CB implementation.** Engine is proprietary; paper gives no per-technique breakdown.
5. **Core AI pipelined decode engine internals.** No public documentation of the mechanism that achieves 181 tok/s on iPhone 17 Pro (1.6x over MLX).

---

## Sources

### Peer-Reviewed / Preprint
- arXiv 2610.31479 — "Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon" (Yemets et al., 2026). Dispatch boundary ~3 us, fusion yields +1-1.8%, spec decode fails on Apple.
- arXiv 2604.02344 — "Characterizing WebGPU Dispatch Overhead for LLM Inference" (withdrawn, superseded by 2608.08730). Metal dispatch 32-71 us (CPU-side). Fusion +53% on Vulkan.
- arXiv 2607.00501 — "BaseRT: Best-in-Class LLM Inference on Apple Silicon via Native Metal" (Base Compute, 2026). Chip-specific fusion, zero-allocation decode, up to 1.56x over llama.cpp.
- arXiv 2610.39761 — "GPU-Resident Speculative Decoding for In-Browser LLM Inference with WebGPU." Multi-step CB, GPU-resident token relay.
- NeurIPS 2026 — "The Gap Is the Loop: What Background Work Really Costs On-Device LLM Decode on Apple Silicon." Pipelining gives +9-12%, GPU idle 6% per step.
- arXiv 2607.22785 — "FusionML: Prefill, Not Decode." CPU+GPU co-execution helps prefill 1.15-1.38x; decode gets no benefit.
- Hazy Research — "Look Ma, No Bubbles!" (2025). Llama-1B megakernel, 78% H100 bandwidth, 2.5x over vLLM.

### Reproducible Repo / Community
- MLX issue #4521 — Command buffer limits cost 5-8% decode. M3 Ultra measurements. 20 us per CB boundary.
- MLX issue #5021 — ~1 us per-op overhead regression in 0.32.5. M4 Pro, M3, M5.
- MLX PR #4647 — "Add config module" (closes #4521).
- mlx-native — Rust Metal inference library, dispatch profiling, ~440 barriers/token.
- metal-arena — Per-dispatch benchmark: MLX 2.0 us, Metal 2.8 us queued.

### Vendor / Official
- Apple MPS Tuning Hints — Empty CB up to 2.5 ms roundtrip.
- Apple Metal docs — MTLDispatchTypeConcurrent, residency sets, argument tables.
- Apple WWDC25 Session 205 — Metal 4 argument tables "require less overhead."
- Apple Developer Forums — No grid-wide sync, no forward-progress guarantee documented.
