# Why a short Metal dispatch measures the wrong rate

*A research memo from `mlx-train-perf`: a launch guard has to know how fast a kernel runs, and one short, cold dispatch is a poor way to find out*

> 📄 [Read on the website](https://ineshin.space/papers/why-a-short-metal-dispatch-measures-the-wrong-rate/) — same paper, formatted for reading.

This memo shows how one short, cold launch of a GPU kernel can mislead you about that kernel's speed, and what to measure instead. It does so through one prediction that failed.

`mlx-train-perf` sizes the launches of its fused cross-entropy kernel from a measured throughput, and it used to take that throughput from one such launch, a small "probe". Its guard assumed that the probe's rate would carry over to the production launch within a 2× margin. For three of four quantized-kernel variants, the first raw guard rate on record fell short of the sustained rate by more than 2×. A guard that halves such a rate can refuse work that fits. That these first rates came from such probes is our inference.

The evidence is the set of JSON records committed under [`_artifacts/quant_opt_rungs/`](https://github.com/IonDen/mlx-train-perf/tree/v0.9.1/_artifacts/quant_opt_rungs) at the repository's v0.9.1 tag, with the calibration code and its unit tests at the same tag. The records name mlx 0.31.2, macOS 26.5.1 and an `arm64` machine; the project reports its reference machine as an Apple M1 Max with 32 GB of unified memory. Every rate below comes from a record of the production loss shape: N=8192 tokens, V=151936 vocabulary rows, D=4096 hidden width. The records have gaps, and a dated note in section 3 lists them. Nothing was rerun for this write-up.

## 1. Why the launcher needs a rate at all

A *dispatch* is one launch of a GPU compute kernel over a grid of threadgroups (blocks of threads); in MLX it is one call to a kernel built with `mx.fast.metal_kernel`. macOS appears to stop GPU work that holds the GPU for too long while the display is waiting on it. We call that the GPU interactivity watchdog. A companion paper, [How MLX packs Metal command buffers](https://github.com/IonDen/mlx-train-perf/blob/main/docs/papers/how-mlx-packs-metal-command-buffers.md), sets out what is known about it and what is inferred.

By the launcher's own account, a watchdog stop aborts the process with a SIGABRT that cannot be caught. The launcher's budget check gives that as the reason to refuse an oversized launch before submitting it ([`check_budget`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L63-L72)). We read that account as describing mlx 0.31.2, the version these records name. MLX 0.32.0 changed how such errors are reported ([ml-explore/mlx#3523](https://github.com/ml-explore/mlx/pull/3523)), and nothing here tests a watchdog stop on it.

The fused loss never builds the `(N, V)` logits matrix. It walks the vocabulary in tiles of `tile` rows, one dispatch per tile, and carries a running log-sum-exp from one dispatch to the next ([`forward_quantized`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L336-L373)). At the production tile of 8192, one forward pass is 19 dispatches. Before launching, the guard in v0.9.1 through v0.10.2 projects the time of one dispatch as `n × tile × d / rate`. It refuses the launch when that exceeds 1.0 s or when the whole pass exceeds 60 s ([`MAX_DISPATCH_SECONDS`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L33-L34)).

The rate is in G MAC/s, billions of multiply-accumulate operations per second. A tile-8192 dispatch at the production shape is 8192 × 8192 × 4096 ≈ 274.9 billion MACs, so a kernel running at 1,000 G MAC/s needs about 0.27 s for it.

Cutting long GPU work into pieces is a known answer to a watchdog. A GPU source-finding pipeline splits its work so that each kernel stays under the watchdog time, with a limit the user sets ([arXiv:1507.04941](https://arxiv.org/abs/1507.04941)). The Iray rendering system sizes the pieces from observed performance and aims at about one second per kernel ([arXiv:1705.01263](https://arxiv.org/abs/1705.01263)). The guard here also relies on observed performance, so it is only as good as the observation.

## 2. The prediction: a small probe predicts a large dispatch

The observation came from a *probe*. v0.9.1 no longer contains that code, but its launch module still describes it: a "lone tile-128 micro-probe", a single cold dispatch ([`launch.py`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L5-L12)). Tile 128 is also what [`probe_tile_for`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L376-L382) returns at this shape: the largest power-of-two tile whose dispatch stays under 0.5 s at a floor rate of 10 G MAC/s. That dispatch is about 4.29 billion MACs. The guard multiplied the raw rate by [`SAFETY_FACTOR`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L37-L39) = 0.5 to absorb session drift and probe noise.

The model behind the prediction was simple. A kernel's rate is roughly the smaller of two limits: how fast it can read its bytes and how much of the GPU its threadgroups can keep busy. Neither limit mentions the size of the dispatch. A tile-128 dispatch and a tile-8192 dispatch run the same code on the same hidden rows, so a rate measured on the first should transfer to the second, and the 2× factor should cover whatever is left. The model has no term for time that a dispatch costs once, whatever its size.

## 3. What the records show

The records cover four variants of the quantized-head kernel, with int4 weights in groups of 64. "Quant" dequantizes each weight with a per-element helper. "Hoist" loads each group's scale and bias once and keeps them in registers; it is the body the package ships ([`source.py`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/source.py#L215-L225)). Each comes at two row-tile counts, RT=2 or RT=4, which set how many hidden rows one simdgroup, a subset of a threadgroup, works on (8 × RT).

Every record of these variants stores the median of three full-vocabulary passes, a raw guard rate, and half of that raw rate, which is what the guard used. What the raw guard rate measured is an inference, because the script that wrote it is not in the repository. In the tile-8192 records it equals the full-pass rate at the previous tile, which is 4096 for quant RT=2 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung1_quant_rt2_tile4096.json)) and 2048 for the other three. In the tile-2048 records it is some other reading, and we take it to be the tile-128 probe. We call the raw guard readings of the tile-2048 records the inferred probes.

Two public texts support the inference. The launch module says such a probe was wrong "by up to ~3.6x", which fits the hoist RT=4 row below. The regression test fakes a tile-128 reading 2.7× below a production rate of 1363.4 G MAC/s, which fits the quant RT=4 row ([test](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/tests/test_kernel_launch_calibration.py#L62-L85)).

| variant | raw guard rate, tile-2048 record (G MAC/s) | full-pass rate at tile 8192 (G MAC/s) | raw ÷ full |
|---|---|---|---|
| quant RT=2 | 940.9 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung1_quant_rt2_tile2048.json)) | 778.8 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung1_quant_rt2_tile8192.json)) | 1.208 |
| quant RT=4 | 511.4 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung2b_quant_rt4_tile2048.json)) | 1363.4 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung2b_quant_rt4_tile8192.json)) | 0.375 |
| hoist RT=2 | 477.4 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung2_hoist_rt2_tile2048.json)) | 1308.0 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung2_hoist_rt2_tile8192.json)) | 0.365 |
| hoist RT=4 | 556.3 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung2_hoist_rt4_tile2048.json)) | 2019.5 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung2_hoist_rt4_tile8192.json)) | 0.275 |

*Table 1. Raw rates; the guard used half. mlx 0.31.2, macOS 26.5.1, N=8192, V=151936, D=4096. For what the records lack, see the note below.*

> **Note on the records (2026-12-23).** The script that wrote the records in `_artifacts/quant_opt_rungs` is not in the repository. The records name mlx 0.31.2, macOS 26.5.1 and `arm64`, and no chip, memory size, date or dtype. Their `code_sha` is a source fingerprint and not a git commit, so no commit can be named. That reading follows the library's own convention, the first 16 hex digits of a SHA-256 over the measured source files ([`artifacts.py`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/bench/artifacts.py#L101-L112)). The fingerprints are `45e139d784ff9387` (`rung1_*`), `a7b9a70c9b65d5b6` (`rung1b_*`), `13dd5bee6114a910` (`rung2_*`), `35132590099ec707` (`rung2b_*`) and `9ea8f464529f53bb` (`sweep_calib_*`).

Three raw rates sit far below the rate the kernel sustained, and one sits above it. They also rank the variants wrongly: quant RT=2 has the highest raw rate and the lowest full-pass rate. No single correction factor fits all four rows.

The table shows no more than that. One high reading is not a systematic bias. No inferred probe was recorded twice, so the scatter is unknown. Several alternatives stay open: the session, the order of the runs, any compile dispatch before the timed one, and the cost of submitting work and waiting for it. The three full passes behind each tile-8192 rate did agree closely, within 0.1% to 0.64%, but that says nothing about the inferred probes.

Two records of the dense (unquantized) RT=2 kernel can be read in two ways. They store a `calibrated_rate_macs_per_s` of 749.0 G MAC/s at [tile 2048](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung1b_dense_rt2_tile2048.json) and 774.7 at [tile 8192](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung1b_dense_rt2_tile8192.json), next to a `safety_factor` of 0.5. If those rates are already halved, as that field suggests, the raw readings are within about 7% and 2% of the full-pass rates, 1609.3 and 1587.3. If they are raw, they are a little under half of those rates. Which calibration wrote them is not recorded.

## 4. What a low rate costs

The package documents one false refusal. Its launch module says that the micro-probe "once projected a safe dispatch as over-budget" ([`launch.py`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L5-L12)). The run left no committed record. The regression test cited in section 3 does not repeat the refusal or call the budget check; it checks the control flow of the fix (section 6).

The surviving records show how such a refusal can arise, as arithmetic. The tile-2048 record of quant RT=4 holds a halved guard rate of 255.7 G MAC/s. At that rate a tile-8192 dispatch projects to about 1.075 s, over the 1.0 s budget. The same kernel's full pass at tile 8192 ran at 1363.4 G MAC/s, which puts one dispatch at about 0.20 s, an estimate from the whole-pass rate. This is a calculation from two records and not an observed refusal: the tile-8192 run was given a different rate, the previous tile's, and was not refused.

A guard holding the halved rate would turn away a dispatch that needs about a fifth of its budget. That takes both the low reading and the safety factor. The raw low reading, 511.4 G MAC/s, projects to about 0.54 s and would still have passed; halving it pushes the projection over the budget. Halving the production rate leaves room, at about 0.40 s. The guard's answer is an error that asks the user to reduce the tile or shape, or to pass a measured rate, when neither the tile nor the shape was at fault.

## 5. What could explain the gap

**A fixed cost per probe is a simple one-parameter fit to the three low readings.** Suppose the timer caught some time that does not depend on the size of the dispatch. Assume that the inferred probes ran at tile 128 and that the tile-8192 rate is the kernel's real one. The extra time each low reading then needs is 5.25 ms for quant RT=4, 5.71 ms for hoist RT=2 and 5.59 ms for hoist RT=4: nearly one number. Conversely, a shared cost of about 5.5 ms predicts all three readings within about 4%. The tile-128 work itself would take only 2.1 to 3.3 ms, so most of what the timer saw would not have been the kernel.

That is a calculation, and three readings are few. No record times such a cost, and its source is unknown: submitting and waiting, waking the GPU from idle, or clocks still rising would look alike here. It also does not fit quant RT=2, which would need a negative cost. A comment in the library's source at v0.10.3 reports that, on an M1 Max, the first dispatch after a pause took about the same extra time whatever its width ([`launch.py`](https://github.com/IonDen/mlx-train-perf/blob/v0.10.3/src/mlx_train_perf/core/kernel/launch.py#L35-L41)); as of 2026-12-26 that observation has no committed record, the comment names no cause for it, and it does not test the fit above.

Nor does the cost seem to recur on a busy GPU. Assume that it falls on every separately timed calibration dispatch. Assume also that it is absent from the full pass or spread out over it, as it would be if the pass submitted its dispatches together, the way the library's forward does. In the later records of section 6, 5.5 ms would then make the dense RT=4 calibration read about 5% low, and it reads level with the full pass. Those are different kernels and builds, and the script is missing, so this is a hint and not a test.

**Slow clocks are a hypothesis from the project's own code.** The launch module says that Apple's GPU DVFS (dynamic voltage and frequency scaling) "needs sustained work over roughly a second to reach peak clocks". No clock was read in any of these runs.

**Occupancy at small sizes is another.** The launcher runs 32 threadgroups for an RT=4 kernel at N=8192 and 64 for RT=2, whatever the tile ([`forward_quantized`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L356-L372)). If the inferred probes ran at tile 128, each threadgroup did 1/64 of its production work, so start-up, tail and imbalance could weigh more. In both pairs of Table 1 the RT=4 kernel has the lower ratio. That is weak support: a fixed cost also takes a larger share from a faster kernel, and the quant pair leans on the single high reading. No record varies occupancy alone.

**The sustained differences between tile 2048 and tile 8192 are too small to explain the low readings.** Full passes at tile 2048 last from 2.5 to 6.0 s, and for three variants their rate is within about 6% of the tile-8192 rate. Quant RT=2 differs by about 9%, 850.3 against 778.8 G MAC/s. The low readings are off by more than 2×. No record times a sustained run at tile 128, so the records cannot say whether duration alone would have fixed the probe.

**Nothing here fully explains the high reading.** Every variant's full-pass rate falls from tile 2048 to tile 8192. That trend could account for part of the quant RT=2 reading but not all of it, since the reading, 940.9 G MAC/s, is also above the tile-2048 rate. The guard used half of the reading, 470.5 G MAC/s, which stays below the recorded full-pass rate of 778.8.

## 6. The fix: ramp the probe, then sustain it

A fixed cost, slow clocks and low occupancy all call for the same remedy: measure at the production size, on a GPU that is already busy. A fixed cost that dominates a dispatch of a few milliseconds becomes a small share of a long one, whatever its source.

The calibration in v0.9.1, [`calibrate`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L414-L439), does this in steps. It starts at tile 128 for this shape and times one dispatch. From half of that rate it picks the largest power-of-two tile, up to 8192, that projects within the 1.0 s budget ([`next_probe_tile`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L385-L398)). It repeats this for at most three stages and stops once the tile no longer grows, so it reaches the production tile only if the projection allows it. The first dispatch at each new tile is left untimed, since it pays the Metal compile.

At the final tile, `calibrate` then runs extra back-to-back dispatches. Their number is computed once, from the last ramp timing, to aim at about 0.75 s of work, and is capped at eight, so the duration is a target and not a guarantee ([`sustain_reps`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L401-L411)). Only then does it time three dispatches and take the median. The caller halves the result with the same `SAFETY_FACTOR` and caches it ([`calibrated_rate_quantized`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L488-L522)). As of 2026-12-23, the calibration code is identical at v0.9.1 and v0.10.2.

Callers on older releases should know about one side effect. In releases up to v0.10.2, the calibration reset MLX's global random state to a fixed seed ([`_probe_hidden`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/launch.py#L442-L449)). Later draws from that state, dropout masks included, could then repeat an earlier sequence. v0.10.3 draws its probe data from its own keys ([`_probe_keys`](https://github.com/IonDen/mlx-train-perf/blob/v0.10.3/src/mlx_train_perf/core/kernel/launch.py#L455-L460)) and leaves that state alone ([changelog](https://github.com/IonDen/mlx-train-perf/blob/v0.10.3/CHANGELOG.md#0103---2026-12-24)).

The regression test checks the control flow without a GPU: given a fake tile-128 reading that is 2.7× low, the ramp climbs 128 → 4096 → 8192 and returns the high rate.

A separate set of records checks the ramped calibration on the GPU. Each stores, for one configuration, the raw calibrated rate, the time the calibration took, and timings of three full-vocabulary passes at tile 8192:

| configuration | raw calibrated ÷ full | full-pass rate (G MAC/s) | calibration time (s) |
|---|---|---|---|
| dense RT=2 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/sweep_calib_dense_rt2.json)) | 1.001 | 1590.8 | 1.775 |
| dense RT=4 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/sweep_calib_dense_rt4.json)) | 1.000 | 2432.5 | 1.406 |
| later quantized kernel, RT=2 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/sweep_calib_quant_rt2.json)) | 0.984 | 1306.1 | 1.965 |
| later quantized kernel, RT=4 ([record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/sweep_calib_quant_rt4.json)) | 0.989 | 2042.1 | 1.552 |

*Table 2. Raw rates, before halving. mlx 0.31.2, macOS 26.5.1, N=8192, V=151936, D=4096. For what the records lack, see the note in section 3.*

Every raw calibrated rate lands within about 1.6% of its full-pass rate. This is not a matched before and after. The four records share a fingerprint that no record in Table 1 has, and they do not say which kernel body they ran. Their quantized rates sit next to the hoist rows of Table 1 (1308.0 and 2019.5), so we infer that they ran the hoisted body. If so, no record checks the ramp on the plain quant body.

The fingerprint also names no commit, so the records cannot show that the calibration they ran is exactly the code linked above. They do not store the tiles the ramp visited, and none covers another production tile. The ramp changes the dispatch size and the length of continuous work together, so its success does not say which explanation in section 5 is right. All measurements here are from mlx 0.31.2, while v0.9.1 pins mlx 0.32.0.

## 7. A second proxy that misleads: the thread ceiling

`maxTotalThreadsPerThreadgroup` is the largest threadgroup a compiled Metal pipeline can launch. It drops as the compiler gives each thread more registers ([`regpressure.py`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/devtools/regpressure.py#L3-L19)). A low ceiling next to a low inferred probe invites a neat story: register pressure, lost occupancy, a slow kernel. Plain quant RT=4 had both signs. So did hoist RT=4, the fastest variant in Table 1.

The [ceilings record](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung2_ceilings.json) puts quant RT=2 at 512, dense RT=4 at 448, and quant RT=4, hoist RT=2 and hoist RT=4 all at 384. Hoist RT=4 and quant RT=4 share a ceiling and run 1.48× apart at tile 8192. Hoist RT=4 also reaches 83% of the 2428.4 G MAC/s of a [dense RT=4 control](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/_artifacts/quant_opt_rungs/rung1_dense_control.json), at the lower ceiling of the two.

What separates the two quantized kernels is the inner loop. The plain one calls a helper for every weight element, and each call reads the packed word, the group scale and the group bias ([`mtp_dq4`](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/source.py#L199-L207)). The hoisted one reads the scale and bias once per 64-column group, and it moves some pointer arithmetic out of the loop as well ([hoisted loop](https://github.com/IonDen/mlx-train-perf/blob/v0.9.1/src/mlx_train_perf/core/kernel/source.py#L279-L331)).

The ceiling hints at register pressure, but for these kernels it does not predict the rate. No register counts or achieved occupancy were measured. The [fused cross-entropy paper](https://github.com/IonDen/mlx-train-perf/blob/main/docs/papers/fused-linear-cross-entropy-apple-gpus.md) reached the same caution from different kernels.

## 8. What carries over

A rate timed on one short, cold dispatch is not a property of the kernel. It can also contain a cost that the launch pays once. Three of the raw guard readings here were low. If these were tile-128 probes, such a cost, longer than the work itself, is a simple one-parameter fit to the three low readings. The same cost cannot explain the high reading.

A safety factor does not repair a low reading; it makes a trade. The dangerous direction is a probe that reads high, and halving the rate protects against one that is high by less than 2×. The price comes when the probe reads low: in the section 4 example the raw reading would have passed, and only the halved rate crosses the budget. What helps is a better measurement: ramp to the production size, sustain the work, and only then time it.

Two habits made this reconstruction possible. First, the records of the four quantized variants store the rate that fed the guard next to the rate the kernel reached, so the two could be compared later without a rerun. The dense control stores no guard rate. Second, the calibration logic is a pure function that takes its timer as an argument, so a unit test can feed it a low first reading and check the recovery without a GPU.

---
*Denis Ineshin · 2026-12-26 · [ineshin.space](https://ineshin.space)*
