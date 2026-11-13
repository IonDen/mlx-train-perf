# Three Apple-GPU kernels that ran faster beyond the accumulator budget

*A research memo from `mlx-train-perf`: why a per-lane accumulator budget is where the tuning of a tiled Apple-GPU kernel starts and not where it stops, and why a compile-time thread limit alone cannot reliably rank the candidates*

> 📄 [Read on the website](https://ineshin.space/papers/three-apple-gpu-kernels-that-ran-faster-beyond-the-accumulator-budget/) — same paper, formatted for reading.

When you choose how much of its output a tiled Apple-GPU kernel holds at once, a per-lane register budget is a starting point and not a ceiling. A compile-time thread limit alone cannot reliably rank the candidate widths. A measured sweep can. This applies to kernels that can trade accumulator width, the output held at once, against redoing part of the work.

The budget, counted per lane (one thread of a SIMD-group), is the project's own working assumption, grown from its earlier cross-entropy kernels. This memo sets three recorded ladders against it: width sweeps of the forward and the two backward flash-attention kernels in `mlx-train-perf`. The widest accumulator recorded the highest rate in all three, but in the two backward ones canary size (the rows timed), warm-up and run order changed along with the width. The thread-limit evidence covers the forward kernel only: by a source comment, the limit read the same at every width.

The evidence is the sweep records and the two backward sweep drivers under `_artifacts/`, two separate forward timings with their drivers, the kernel source, the dispatch table and the register-pressure probe, all linked at the [v0.9.1 tag](https://github.com/IonDen/mlx-train-perf/tree/v0.9.1). Every record names mlx 0.32.0, the version v0.9.1 pins, and none names a machine. The [0.2.0 release notes](https://github.com/IonDen/mlx-train-perf/blob/v0.10.2/CHANGELOG.md#020---2026-07-14) report the project's flash-attention measurements on an Apple M1 Max with 32 GB of unified memory and macOS 26.5. They are the only source for the hardware given here. Nothing was rerun for this memo: no sweep, probe, kernel or test. As of 2026-12-23, the kernel source and the records are unchanged from v0.9.1 to v0.10.2 apart from comments.

## 1. A budget of about 32 fp32 per lane

The project's [fused linear cross-entropy forward](https://github.com/IonDen/mlx-train-perf/blob/main/docs/papers/fused-linear-cross-entropy-apple-gpus.md) went through two tiling designs. The first kept partial dot products in ordinary per-thread arrays. The second used Metal's `simdgroup_matrix` tiles, 8×8 matrices whose elements are spread across the 32 lanes of a SIMD-group. That paper reports the same curve for both: throughput rose with tile size and then fell. The matrix design peaked at "roughly 32 fp32 accumulator elements per lane", and doubling one tile dimension made it much slower.

The paper drew a narrow conclusion: "Across both design families, more data reuse helped only while the extra per-lane state did not make the compiled kernel materially heavier." It called this "a qualitative design heuristic, not a fitted model or a universal Apple GPU law."

A broader reading is easy to reach: plan any Apple-GPU kernel around roughly 32 fp32 of accumulator state per lane, whatever mechanism holds the state. That became the project's own working budget. Its attention source at v0.9.1 calls it ["the ~32-fp32/lane accumulator heuristic"](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/source.py#L220-L231).

Register arithmetic seems to support it. [Dougall Johnson's reverse-engineering notes on the Apple G13 GPU](https://dougallj.github.io/applegpu/docs.html) describe up to 128 general-purpose 32-bit registers per thread; this is not Apple documentation. If each live fp32 value takes one register, thirty-two accumulators leave room for operands, addresses and loop state. On the same assumption, several times that number would spill: the compiler would park some values in memory and reload them, adding traffic to the inner loop.

## 2. What a slab is, and what it costs

Of the three kernels, two are backward: dQ for the query gradient, dK/dV for the key and value gradients. All three share one tile layout. A threadgroup is a single SIMD-group of 32 lanes. In the forward and dQ it owns a block of 32 query rows and walks the keys in blocks of 32; in dK/dV it owns 32 keys and walks the queries. Its output for the block is a 32 × `head_dim` fp32 matrix, declared as 8×8 `simdgroup_float8x8` tiles. Each tile's 64 values sit two per lane, so a full 32 × 128 output is 64 tiles and 128 fp32 values per lane.

**Slab width** is how many `head_dim` columns of that output the kernel accumulates in one pass. The slab loop is the outer loop, so at `head_dim` 128 a slab of 16 makes eight passes over the keys (or queries) and a slab of 128 makes one.

**Logical state per lane** means the fp32 values that the declared tiles assign to each lane. It is arithmetic from the source, not compiler output; nobody measured allocated registers. The persistent accumulator is 16 fp32 per lane at slab 16 and 128 at slab 128. dK/dV keeps two accumulators, so it holds twice that.

**A recompute pass** is the price of a narrow slab. The score block does not depend on which output columns are being built, but the kernel does not keep it between passes, so every pass recomputes it. The forward recomputes `QKᵀ` and the softmax step. The [dQ kernel](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/source.py#L842-L851) recomputes the scores, the probabilities and `dO·Vᵀ`, and the [dK/dV kernel](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/source.py#L1412-L1421) recomputes their transposes. The [forward source](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/source.py#L232-L242) states the trade: bounding the accumulator "forces RECOMPUTING the QK^T + softmax per slab".

![One 32 by 128 output block is cut two ways: eight 16-column slabs need 16 fp32 per lane and recompute the score block in eight passes; one slab needs 128 per lane and one pass](https://raw.githubusercontent.com/IonDen/mlx-train-perf/main/docs/papers/diagrams/accumulator-slab-trade.svg)

*Figure 1. A narrower slab holds less accumulator state and recomputes more. The forward and dQ are shown; dK/dV walks the queries and keeps two accumulators, so twice the count. Counts are declared state, not allocated registers, and leave out the score block's tiles. The editable [PlantUML source](https://github.com/IonDen/mlx-train-perf/blob/main/docs/papers/diagrams/accumulator-slab-trade.puml) is published with the paper.*

Score tiles add to the logical state. The forward declares 32 fp32 per lane of them, and the [dQ](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/source.py#L919-L998) and [dK/dV](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/source.py#L1483-L1605) kernels 64 each. These are declared tiles; whether all of them are live at once is not shown. By this count slab 128 comes to 160 fp32 per lane in the forward, 192 in dQ and 320 in dK/dV, before any pointer or operand. All three exceed the 128-register model, so the broad reading expects slab 128 to fare worst.

## 3. Three ladders, one direction

Each kernel was swept over slab widths 16, 32, 64 and 128 at what the project calls its flagship shape: batch 1, 32 query heads, 8 KV heads, N=8192 tokens, `head_dim` 128, bfloat16 inputs, causal mask. The [dispatch table's docstring](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/dispatch.py#L6-L19) calls this shape "occupancy-saturated": each GPU core should have enough resident SIMD-groups to hide its memory latency. That is the intent; no record measures occupancy.

The rate is **G MAC/s**, billions of multiply-accumulates per second. Recomputed work earns no credit. The backward drivers count a fixed amount per query row, `3·head_dim` per key for [dQ](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/launch.py#L808-L813) and `4·head_dim` for [dK/dV](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/launch.py#L1070-L1077).

The backward sweeps timed a **canary**, the last *r* query rows of the problem, and the recorded rate credits every one of those rows with all N keys. The causal kernels skip whole blocks outside the causal triangle and mask the excluded pairs inside the diagonal blocks, leaving out about half the pairs in a full pass and a smaller share in a canary. The drivers allow for this in a full pass, crediting N²/2 pairs, about 0.01% under the exact causal count. They do not in a canary, so recorded canary and full-pass rates are not on one scale.

Counting only the allowed pairs puts them on one scale. For the last *r* rows it multiplies the recorded rate by

```text
1 - (r - 1) / (2N)
```

The wider slabs ran larger canaries, so their rates shrink more. Table 1 gives both counts. Every ratio and comparison in this memo uses the causal one.

| kernel | pairs counted | slab 16 | slab 32 | slab 64 | slab 128 | full pass, slab 128 |
|---|---|---:|---:|---:|---:|---:|
| forward (O) | causal (inferred, Section 4) | 513.95 | 931.67 | 1360.96 | **1462.74** | see Section 4 |
| backward dQ | all keys, as recorded | 422.46 | 744.18 | 1143.63 | 2027.67 | |
| backward dQ | causal | 413 | 714 | 1077 | **1854** | 2025 |
| backward dK/dV | all keys, as recorded | 513.41 | 903.23 | 1444.36 | 1857.94 | |
| backward dK/dV | causal | 484 | 817 | 1241 | **1579** | 1436 |

*Table 1. G MAC/s at the flagship shape, median of five timings (three for the full passes), mlx 0.32.0; hardware per the release notes, M1 Max 32 GB. From the [forward records](https://github.com/IonDen/mlx-train-perf/tree/v0.9.1/_artifacts/attention_fwd_rungs) (`rung2b_dslab*.json`) and the [backward records](https://github.com/IonDen/mlx-train-perf/tree/v0.9.1/_artifacts/attention_bwd_rungs) (`rungB1_dq_mma_*.json`, `rungB2_dkv_mma_*.json`). The causal canary rows are computed here from the recorded rate and `canary_rows`. The note below lists what the records lack.*

> **Note on the records, 2026-12-23.** The script that wrote the four forward records (`rung2b_dslab16`, `32`, `64`, `128`) is not in the repository. They name development commit `dff6f70`. The backward records name `9096451` (dQ) and `a64b561` (dK/dV) and have their drivers beside them. None of the three commits is on the main branch, and the drivers entered version control later, in [pull request #18](https://github.com/IonDen/mlx-train-perf/pull/18), so the exact code behind each number is not pinned. No record names a machine, an OS or a date, or says whether the working tree was clean. The hardware is what the project's release notes report. The sweep records do not state their shape either: the drivers fix it for the backward kernels, and the dispatch table supplies it for the forward.

All three ladders rise at every step, on either count. In each one, the slowest of the five repetitions at one width still ran at a higher rate than the fastest at the next narrower width. That holds for rates; the raw seconds overlap in the dQ ladder, because the canaries differ in size. Five repetitions from one run show the spread inside that run, not how well the result repeats.

Counting only the persistent accumulator, 32 fp32 per lane picks slab 32 for the forward and dQ and slab 16 for dK/dV. Against those choices slab 128 recorded 1.57× the rate in the forward, 2.60× in dQ and 3.26× in dK/dV. Against slab 64 it recorded 1.07×, 1.72× and 1.27×. In the backward ladders other things changed along with the width (Section 4).

At n=256 the largest recorded numerical difference did not change with width: 0.001953125 in the forward records, and against the project's scalar kernels 0.0 for dQ and 0.0078125 for dK/dV. That says nothing about correctness at the timed shape.

## 4. How the ladders were timed, and what that limits

The two backward drivers, [`rungB1_dq_mma_sweep.py`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/attention_bwd_rungs/rungB1_dq_mma_sweep.py) and [`rungB2_dkv_mma_sweep.py`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/attention_bwd_rungs/rungB2_dkv_mma_sweep.py), run the widths in ascending order. Each width first runs a small n=256 comparison of the same kernel, then gets one untimed 64-row dispatch as a warm-up. A second one is timed once, to size the canary for about 0.25 s. Five timed canaries follow.

| kernel | canary | slab 16 | slab 32 | slab 64 | slab 128 |
|---|---|---:|---:|---:|---:|
| dQ | query rows | 384 | 672 | 960 | 1,408 |
| dQ | median, s | 0.0915 | 0.0909 | 0.0845 | 0.0699 |
| dK/dV | query rows | 928 | 1,568 | 2,304 | 2,464 |
| dK/dV | median, s | 0.2426 | 0.2330 | 0.2141 | 0.1780 |

*Table 2. Canary size and median time in the backward sweeps, mlx 0.32.0; hardware per the release notes. Same records as Table 1; the note in Section 3 applies.*

Sized from a single short timed dispatch, the canaries missed their target: the medians are 0.070 to 0.092 s in dQ and 0.178 to 0.243 s in dK/dV. The dQ timings at slab 128 also fell steadily through the five repeats, from 0.0750 to 0.0661 s.

So the slab width, the canary size and the work the GPU had already done changed together along each backward ladder. The dQ kernel launches one SIMD-group per 32 query rows per head, so its narrow slabs also ran on a smaller grid of SIMD-groups. The dK/dV kernel launches one per 32 keys for all 8,192 keys at every width ([launch.py](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/launch.py#L1238-L1242)). Its fixed grid removes grid size as an explanation there and nothing else. The records cannot separate these effects from the slab width.

Only slab 128 got a full backward pass. On the causal count, the dQ full pass came in about 9% above its canary and the dK/dV full pass about 9% below. A canary can miss in either direction, and how far the narrower ones miss was never measured. The backward ordering rests on canaries alone.

The forward ladder has no script, so its procedure and sweep order are unrecorded. The records allow one internal check. At [two multiply-accumulates per head dimension per pair](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/launch.py#L152-L157), a whole causal forward at this shape is about 274.9 billion. Median time multiplied by recorded rate gives 274.8 to 274.9 billion at all four widths. That is consistent with every forward width having been timed as a whole causal pass.

Two other committed timings cover the same forward at slab 128, which the dispatch table selects at this shape: [0.1831 s](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/attention_bwd_rungs/step1_bwd_timing.json) at development commit `2ccbee0` ([driver](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/attention_bwd_rungs/step1_bwd_timing.py)) and [0.1828 s](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/attention_bwd_rungs/t9b_e2e_flagship.json) at `e412ef6` ([driver](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/attention_bwd_rungs/t9b_e2e_flagship.py)). The ladder's slab-128 median is 0.1879 s, about 3% slower. For the other three widths, no second timing states its slab width.

## 5. What the wider slab buys

In these records fewer passes went with a higher rate at every step of all three ladders, including the steps whose declared state exceeds 128 registers at one register per live fp32 value. The evidence does not say how. Four hypotheses fit it:

1. The compiler spilled part of the slab-128 state to memory, and the spill cost less than the recompute it replaced.
2. The compiler needed fewer registers than a per-lane count of declared tile elements implies, and no spill occurred.
3. Spill occurred, and at this shape enough SIMD-groups were resident on each core to hide its latency. With less work in flight, the same spill could cost more.
4. Part of the gain came from fewer repeated operand loads and less loop and address work. This can hold together with any of the above.

None of these was observed. The evidence holds no compiled ISA, register count, spill statistic or occupancy counter. The third hypothesis matters most for anyone reusing the result. If it holds, the ranking may change on smaller problems, which these ladders did not test.

The forward medians show that the trade is not a fixed price per pass. Going from slab 16 to 32 saved 0.060 s for each pass removed, from 32 to 64 it saved 0.047 s, and from 64 to 128 it saved 0.014 s. The gain per pass shrinks, and the records do not say why. That is a reason to keep measuring rather than assume that the widest slab always wins.

The three ladders are not independent experiments: the backward kernels were built on the forward's tile layout and matrix machinery.

## 6. The probe that could not tell the widths apart

The project ships a register-pressure probe, [`devtools/regpressure.py`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/devtools/regpressure.py). It recompiles the Metal source that MLX's JIT generated for a kernel and reads `MTLComputePipelineState.maxTotalThreadsPerThreadgroup`: the largest threadgroup the compiled pipeline will accept. That value, the opening's compile-time thread limit, is called the **compiled ceiling** below. The probe treats a drop in it as a sign that the compiler assigned more registers per lane, so what it says about registers is indirect.

In the cross-entropy work the ceiling did separate tiles. That paper reports a higher ceiling for its 4×4 register-array tile than for two larger ones, in line with a register budget.

For the flash forward it separated nothing. A [comment beside the register-pressure test](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/tests/test_devtools.py#L230-L239) says that a sweep over slab widths read the same ceiling at every width and every head dimension. The comment is the only source: no record file keeps those readings, and the test asserts only that the ceiling lies in a broad range. The swept backward kernels have no recorded ceilings; the backward readings in the repository belong to the earlier scalar versions.

If the comment is right, the probe gave one answer for widths whose measured rates differ almost threefold. Alone, it could not have ranked them.

There is a second reason to discount it here. All three kernels launch threadgroups of exactly 32 threads ([forward](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/launch.py#L467-L470), [dQ](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/launch.py#L952-L955), [dK/dV](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/attention/kernel/launch.py#L1238-L1242)), so a ceiling above that never limits a real launch. Nor does the ceiling say how many SIMD-groups share a core during the run, or whether state fits in registers or was spilled to make it fit.

The probe's own docstring calls the value "a register-pressure TELLTALE, not a performance verdict", and adds: "Two kernel variants compiled at the exact SAME ceiling can still differ substantially in measured throughput".

## 7. A boundary, not a reversal

The flash ladders do not show that the cross-entropy result was wrong. They limit the broad reading, which treated the budget as independent of kernel family and accumulator mechanism. Three related kernels from another family went the other way at every step, out to four to eight times the budgeted accumulator state.

This is not a matched comparison with the cross-entropy ladder. The mlx version and the kernel family differ. So does the accumulator mechanism: the cross-entropy matrix kernel grew its tile for more load reuse, while the flash kernels grow the slab to stop recomputing. Any of these could account for the different outcome, and this evidence cannot say which.

## 8. A working rule for the next kernel

About 32 fp32 per lane remains a reasonable place to start. For a tiled kernel whose accumulator width trades against recompute, sweep past it and judge by measured rate. A cleaner sweep than the backward ones here would:

- time the same query rows at every width;
- warm each width on its own until its timings settle;
- shuffle the order of the widths, so that drift does not line up with slab size;
- give a full pass to the closest competitors, not only to the winner;
- use the compiled ceiling as a sign that something changed, never as a prediction of which variant wins.

The library's own dispatch uses slab 128 for `head_dim` 128. It marks that choice as measured only in the N=8192 bucket and provisional elsewhere, and it keeps slab 32 as a provisional default for the unmeasured head dimensions 64 and 96.

## 9. Limitations

The sweeps cover one shape, one dtype, one mlx version and, by the release notes, one machine, with no recorded repeat of any sweep. Sections 3 and 4 list what the records lack and what the backward ladders cannot separate.

These ladders rank widths inside one kernel family, not flash attention against its alternatives. In the project's published pairs, unpacked training at 8,192 tokens ran about 15 to 17% slower with flash than with stock attention on mlx 0.32.4 and 0.32.5, one pair per version ([benchmarks](https://github.com/IonDen/mlx-train-perf/blob/v0.10.2/docs/benchmarks.md)). The cause was not measured, and the 0.32.4 flash run recorded less free memory than expected, which can slow a run. [When the Bottleneck Moved](https://github.com/IonDen/mlx-train-perf/blob/main/docs/papers/when-the-bottleneck-moved.md) covers why the project adopted flash attention.

## 10. Sources and reproduction

All records and the drivers that exist are under [`_artifacts/attention_fwd_rungs`](https://github.com/IonDen/mlx-train-perf/tree/v0.9.1/_artifacts/attention_fwd_rungs) and [`_artifacts/attention_bwd_rungs`](https://github.com/IonDen/mlx-train-perf/tree/v0.9.1/_artifacts/attention_bwd_rungs) at v0.9.1. Each backward sweep driver runs with `uv run python <driver>` from a checkout. It skips any slab whose record already exists, so a fresh measurement needs the committed records moved aside.

---
*Denis Ineshin · 2026-12-26 · [ineshin.space](https://ineshin.space)*
