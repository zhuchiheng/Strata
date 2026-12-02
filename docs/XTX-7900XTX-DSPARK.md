# RX 7900 XTX — DSpark (native speculative decoding)

The Inkling-2-Mini ships a native MTP/DSpark drafter (`mtp.safetensors`, BF16, 3 layers, block size 8). Our ik2 engine can drive it directly; with the model's structured prompts it is the fastest decode mode measured.

## Results (greedy bit-exact)

| Prompt | Gen | Aggregate tok/s | Accept (tokens/step) |
| --- | ---: | ---: | ---: |
| table-long | 256 | 243–247 | 7.7/8 |
| table-long (best single run) | 64 | **265** | 7.7/8 |
| code-long | 256 | 217 | 7.5/8 |
| prose | — | — | 5.73/8 |
| capital-style | — | — | 2.25/8 |
| table @ 256K context | — | ~34 (loses to AR) | 1.96/8 |

Accept rate is **workload-dependent**: repetitive/structured text sustains 7.5–7.7 of 8; prose and capital-style reasoning drop sharply. B=8 (the trained block size) is optimal: an `IK2_SPEC_N` sweep gave B=6→151, B=4→148, B=2→86 tok/s.

## What made it work on gfx1100

- **Device-only verify** (`IK2_VERIFY_FAST=1`): the default T=8 verify path took the general `forward()` route with 48 device→host routing syncs per step (~169 ms). Device-only routing cut verify to ~60 ms; graph capture of the verify step was neutral (GPU-execution bound, not launch bound).
- **Draft WMMA**: the drafter's small GEMMs run through the RDNA3 WMMA path (10 → 5.8 ms/step).
- **Slot-major MoE** + `MV_NW=6` → L2 locality and fewer waves.
- **INT4 draft head** (926 → 240 MB) frees VRAM for long-context residency.
- **argmax race fix**: `argmax_sum` used device globals `g_argmax_v/i[1024]`; with two concurrent CUDA graphs (or even one graph + a second verify stream) both wrote the same 197 partial slots → near-tie logit flips (e.g. slot0 diverged at token 16). Made the argmax partials per-Work (fresh allocation for the cloned stream) → dual-stream bit-exact 0 diffs.
- **Ring-cache drafter context** (`IK2_DRAFT_CTX_CAP=1`): local drafter layers use a 2048-row ring instead of ctx, saving VRAM at long context (bit-exact).

## When not to use it

At 256K context the accept rate collapses to 1.96/8 (~34 tok/s) and DSpark loses to plain AR. The 8-token batched verify over 256K KV costs more than 8 GQA-shared AR steps. Non-bit-exact "faster" variants were tried and rejected: `IK2_VERIFY_GQA` combined grid → 531 ms verify (3.7× slower); flat graph → 68 tok/s with token diffs; K-step persistent graphs → no speedup on gfx1100. See [LIMITS](XTX-7900XTX-LIMITS.md).

## Running

DSpark is enabled by the `--draft` CLI flag with the native `mtp.safetensors`. In serve mode, `IK2_SERVE_DSPEC=1` enables greedy DSpark in the request path (default 0 = AR). The Desktop App auto-adds `--draft off` for Inkling engines; our engine treats that as a no-op plain-AR request.

## The verify's dense projections, and what else was measured (2026-11-29)

`IK2_INT4_DENSE_MULTI=1` lets the T=8 verify read each dense INT4 weight row once instead of once per row. On the RX 7900 XTX with this build (32-token prompt, `IK2_VERIFY_FAST=1 IK2_VERIFY_GRAPH=1 IK2_SPEC_N=8`, 20K context) the verify went from **57.0 to 41.5 ms a step**, and the 11-case quality set went 46.6 to **54.7 tok/s with 11/11 still passing**. It is not bit-exact (a 64-token greedy run first differs at token 46), so it stays opt-in.

What did not help, measured the same day: `IK2_BATCH_MOE_DEVICE=1` (57.0 ms: the batch MoE needs `W.batch`, which the verify never sets), `IK2_BATCH_MOE_COMPACT=1` (56.8), `IK2_VERIFY_MSHARED=1` and `IK2_DRAFT_ATTN_GQA=1` (no change), `IK2_MOE_GROUP_EXPERT=1` (no change at 20K, 2.9x worse at 655K).

The draft side can be approximated for free: every emitted token is the target's own argmax (`generate_speculative`, `engine/src/ik2/ik2_engine.cu:5492-5508`), so a lossy drafter changes only the accept rate, never the output. Measured: `IK2_DRAFT_CAND=1` gave 0 of 64 token differences, but drafting got slower (11.5 vs 6.1 ms a step) and the accept rate fell (1.66 vs 1.97 tokens a step), so it stays off; `IK2_DRAFT_MARKOV_FUSE=1` changed nothing.

At a 640K context in serve mode speculation is still 3-5x slower than AR (repetitive prompt 12.65 vs 38.54 tok/s, prose 11.43 vs 62.32): the verify reads the KV for 8 rows and the expert weights once per slot. AR stays the default.

## The ring cache used to crash, and DSpark at 48K (2026-11-29)

IK2_DRAFT_CTX_CAP gives the local draft layers a 2048-row ring instead of a ctx-sized cache, and
IK2_DRAFT_KV_FP8 stores that cache in E4M3. Together they crashed: any prompt past 2048 positions
ended the engine at the first decode token with ik2::k::int4_matvec: launch failed: unspecified launch
failure (or cudaStreamSynchronize(g_s) at engine/src/ik2/ik2_engine.cu:4485), twice out of two.

Cause: only the F32 cache had a ring. The FP8 write packed its rows at (pos0 + a) * KD and
draft_attn_fp8_kernel read them at (k_lo + j) * KD, both linear, so from position 2048 on they
walked off the end of a 2048-row buffer. Fix: pack_e4m3_ring writes row r to ((pos0 + r) & ring_mask)
(one block per row, so a block never straddles the wrap), draft_attn_fp8 takes the ing_mask and
masks both the K and the V read, and IK2_DRAFT_CTX_CAP now implies IK2_DRAFT_KV_FP8 because the F32
path still writes linearly and has no ring of its own.

With that, DSpark runs at a long prompt. Measured in serve mode, a 51,745-token prompt, 64K context,
greedy, 96 tokens:

| | prefill | decode | draft | verify | accept |
| --- | --- | --- | --- | --- | --- |
| AR | 2,587 tok/s (20.0 s) | **85.6 tok/s** | — | — | — |
| DSpark | same | 29.3 tok/s (3.33 a step) | 37.7 ms | 75.9 ms | 3.33 / 8 |
| DSpark, next turn | — | 54.0 tok/s (6.20 a step) | 38.5 ms | 76.4 ms | 6.20 / 8 |

So DSpark still loses at 48K, for two reasons that are worth keeping apart:

- **The draft step is O(P) in the worst possible shape.** The one global draft layer attends every
  position, and draft_attn_fp8_kernel walks them one key per warp iteration, so 51,745 keys cost
  37.7 ms. The bytes are 106 MB, which is 0.11 ms at this card's bandwidth: the kernel is 340x off its
  own memory floor. A key-tiled draft attention (or a window on the global layer) would bring it to
  ~3 ms.
- **Even with a free draft step the verify is not cheap enough.** At 48K a T=8 verify costs 9.5 ms a
  token against AR's 11.7 ms: the expert sidecars are read per routed row, so 8 rows buy only a 1.2x
  discount. Break-even needs an accept rate of about 7 of 8, which is a short-context, highly
  repetitive workload — not a 48K conversation.

At 20K the same drafter measures 6.1 ms drafting and 41.7 ms verifying, i.e. the verify grows 1.8x and
the draft 6.2x between 20K and 48K. DSpark stays a short-context lever; AR stays the default.## 本机复测 (2026-12-02, HIP SDK 6.4 / clang 20)

Re-measured after the int4 fixes above went in (the lane-reduction and f16 conversion bugs), so
these numbers are from a build whose kernel parity set is 356 ok / 0 fail. 8K context, INT4 experts
+ INT4 dense + INT4 head + INT4 KV, `IK2_VERIFY_FAST=1`, one GPU, greedy.

### The verify does not scale with the window width

| IK2_SPEC_N | verify | ms per token | accept | tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 57.8 ms | 7.2 | 2.94 | 44.8 |
| 4 | 50.0 ms | 12.5 | 2.94 | 50.9 |
| 2 | 45.8 ms | 22.9 | 1.52 | 28.4 |

Shrinking the window 4x cuts the verify by only 21%. There is about **40 ms of fixed cost** per
verify regardless of B: the 48 visits are a RAW chain (attention, then MoE, then attention), and one
visit cannot start before the previous one finishes. Only the per-token part (about 2 ms) shrinks.
This is the "48 visit dependency chain" LIMITS names, measured as a number.

### Where the accept rate is lost

The CLI prints the per-position tally (`accepted drafts: 14 11 1 2 0 0 0 0` for a repetitive prompt):

- positions 1 and 2 accept often (14 and 11 of 28 steps)
- positions 3 and 4 almost never (1 and 2)
- positions 5 to 8 never

The drafter predicts the first two tokens and then diverges. The published 7.7 of 8 for table-long
is not reproducible here with `mtp.safetensors` against the 48-visit `inkling2` export, whether the
prompt is a table, a numbered list or repeated code. A plausible cause is that the drafter's taps
(visits 5, 23, 41 and the final normed state) do not line up with this model file, but that is a
hypothesis, not a measurement.

### IK2_INT4_DENSE_MULTI is a real 28 % verify cut, and it costs more than it gives

| | verify | accept | tok/s |
| --- | ---: | ---: | ---: |
| default | 57.9 ms | 1.68 | 25.5 |
| `IK2_INT4_DENSE_MULTI=1` | **41.6 ms** | **1.12** | 22.7 |

The 57.0 to 41.5 ms recorded above reproduces exactly. But the accept rate drops with it (the tally
collapses to `37 5 0 0 0 0 0 0`): the batched INT4 GEMM changes the logits enough that the drafter's
guesses stop matching. Net loss, which is consistent with the note that it is not bit-exact.

### Against plain AR on the same build

| | ms per token | tok/s |
| --- | ---: | ---: |
| plain AR (serve, short prompt) | 9.7 | 103.5 |
| DSpark, B=8 | 22.3 | 44.8 |
| DSpark, B=8, DENSE_MULTI | 36.8 | 27.2 |

Speculation needs an accept rate above `step_ms / 9.7`, which is **6.8 of 8** at B=8, to break even
with AR on this engine. Even a perfect 8 of 8 would give 8 / 65.6 ms = 122 tok/s, only 18 % above AR.
The full table for the width sweep:

```
B=8  verify 57.8 ms  step 65.6 ms  accept 2.94  -> 44.8 tok/s   (AR 9.7 ms/token)
B=4  verify 50.0 ms  step 57.8 ms  accept 2.94  -> 50.9 tok/s
B=2  verify 45.8 ms  step 53.6 ms  accept 1.52  -> 28.4 tok/s
```

Conclusion for this build: DSpark is a short-context lever that needs an accept rate this drafter
does not reach here, on an engine whose verify carries 40 ms that no window width removes. AR stays
the default.

## Can the verify cost be reduced? (2026-12-02, analysis)

The verify is 8 rows through 48 visits. Its cost splits roughly as follows, taking the per-phase
ablation in [LIMITS](XTX-7900XTX-LIMITS.md) at a 64-token prompt (experts 2.98 ms, norms 1.66,
attention 1.40, projections 1.03, router 0.60, wo 0.47, head 0.32) and scaling the row-dependent
phases by 8:

| phase | per row | 8 rows | share of 41.6 ms |
| --- | ---: | ---: | ---: |
| experts (MoE) | 2.98 | 23.8 | **57 %** |
| norms | 1.66 | 1.7 (batched) | 4 % |
| attention | 1.40 | 1.4 | 3 % |
| projections | 1.03 | 1.1 | 3 % |
| router + wo + head | 1.39 | 1.5 | 4 % |
| fixed chain, launches | 0.53 | 40 ms floor | 29 % |

Two things follow, and they point in opposite directions:

1. **The MoE is the only large reducible block.** The 8 rows rout to different experts, so the
   sidecar bytes are read per routed row and 8 rows buy only a 1.2x discount. Making the rows share
   expert reads is the one lever with more than 20 % in it. `IK2_MOE_GROUP_EXPERT=1` was measured as
   no change at 20K and 2.9x worse at 655K, so grouping by expert as it stands is not it.
2. **40 ms of the 41.6 is chain, not work.** It is the 48 sequential visits, and the LIMITS entry
   records that merging graphs, submitting from host threads and flat fork/join graphs were all
   slower or not bit-exact. Nothing in the phase table above can remove it.

### The one untried path: the device batch MoE is gated on a flag the verify never sets

`batch_moe_ok` (`ik2_engine.cu:4433`) requires `W.batch`. Only `batched_forward` sets it, and only
for the multi-slot decode path, where each row is an independent slot with its own history. The
verify is one sequence of 8 consecutive tokens that share history and positions, so it cannot use
that path as it stands. That is why `IK2_BATCH_MOE_DEVICE=1` measured 57.0 ms with no change: the
gate was never open.

The MoE itself, unlike the conv wrappers, does not need per-row history, so a verify-only flag that
sets just the MoE gate is conceivable. It needs the `W.i4_pf_*` prefill buffers allocated in verify
mode and it must be checked for bit-exactness. Upside if it works: if the 23.8 ms of expert reads
shares across the 8 rows the way the dense projections do under `IK2_INT4_DENSE_MULTI` (57.9 to
41.6), the verify could reach roughly 25 ms, which with an accept rate of 6 would give
6 / (25 + 8) = 181 tok/s. That is the only arithmetic here that beats AR by a wide margin.

It is unstarted, not disproven. The blockers are the buffer plumbing and the bit-exactness gate,
not a measured ceiling.

### Tried: it is slower, so the ceiling is real (2026-12-02)

The gate was opened. `batch_moe_ok` now also accepts a verify-only flag (`g_verify_moe_batch`), set
for the duration of the speculative verify, because `W.batch` cannot be used there: it would also
send the conv wrappers through per-row history tables a verify window does not have. All the
`W.i4_pf_*` scratch the branch needs is already allocated at load time (prefill chunk capacity), so
no plumbing was missing after all.

| | verify | accept |
| --- | ---: | ---: |
| default (`IK2_VERIFY_FAST`) | 57.9 ms | 1.68 |
| `IK2_BATCH_MOE_DEVICE=1` | **74.3 ms** | 1.62 |
| `IK2_BATCH_MOE_DEVICE=1 IK2_BATCH_MOE_COMPACT=1` | **70.0 ms** | 1.62 |

The batched MoE is 21 to 28 % slower than the per-slot path it replaces. The 8 rows do share one
`rot_pack8` and one expert-major GEMM, but that is outweighed by what the batch path adds:
`moe_batch_perm_kernel` sorts 8 rows over 128 experts, `int4_rot_pack8` pads to 256 rows, and the
masked GEMM still walks a grid of E experts. The 8 rows also only share weights when they route to
the same expert, which for 8 rows over 128 experts top-8 is rarely.

It is also not bit-exact here: the token stream differs from the per-slot path past about 30 tokens
(`122 68014 68025 220 16 13 220 6085 ...` versus `122 68014 68025 220 16 13 220 6085 ...` diverging
later), so `int4_gemm8_moe_masked` is not row-order-identical to `int4_matvec_grouped` for this row
count even though its own parity case passes at N=1 per expert.

The change was reverted. The conclusion for the MoE block stands: **the per-slot matvec the verify
already uses is the faster of the two available paths, and the 23.8 ms of expert reads is not
recoverable by batching.** verify stays at 57.9 ms, and the break-even accept rate stays at 6.8 of 8.