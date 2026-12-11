# mlx 0.32.4 run records

This folder holds the result files behind the project's mlx 0.32.4 training-run figures, together with the harness scripts that wrote them. All runs fine-tune Qwen3-8B-4bit with LoRA on one Apple M1 Max with 32 GB of memory.

These records were measured on mlx 0.32.4. That version is not among the versions this release supports (0.32.0 and 0.32.5), and the figures are not claimed for 0.32.5.

## What is here

- Four run sets, one folder each. An arm is one configuration that was run. Each set holds every arm that ran for its comparison on its date, not only the files a figure comes from.
- Each arm has three files: `<arm>.json` (the result), `<arm>.provenance.json` (versions, hardware, start time, library commit) and `<arm>.mem.json` (the highest memory readings from samples taken during the run).
- `harness/`: the scripts that ran the arms.
- `MANIFEST.json`: one row per file, with its SHA-256 hash, and for each result file its session id, mlx version, script fingerprint and library fingerprint.

The file names are the harness's own. Nothing was renamed.

Local folder paths were removed from the files: the repository's parent folder prefix became `<workspace>/`, then the home folder prefix became `<home>/`, and no other byte changed. Each changed file's manifest row says `"transform": "path-scrub-v1"` and keeps the hash of the original file in `source_sha256`; every other file is byte for byte (`"transform": null`). A second step, `path-scrub-v2`, then cut the packing records' `data` field down to the data file's name (`alpaca_qwen3.jsonl`; the record's `dataset_sha` still identifies the data) and gave the two summaries plain titles; a row whose file went through both steps lists both, in order. The files in `harness/` are byte copies of the scripts as they ran, comments included.

## The run sets

| In the record | Added afterwards |
|---|---|
| `fused-loss-2026-11-17/`: the fused loss (`q8-s-8192`, `"stock": false`) against mlx-lm's own loss (`q8-s-8192-sce`, `"stock": true`), stock attention, 8,192 tokens, 7 steps each, started 2026-11-17. Script fingerprint `9b1af026a323bd03`. The fused-loss arm recorded a memory warning (less free memory than expected). Four arms run on the night of 2026-11-23 carry the same session id; they are not part of this set. | The harness was edited after this run (gating, provenance and abort handling). The committed revision reproduces the run's recorded settings, its loss curve and its peak memory figures: its run of this arm on 2026-12-04 (`attention-pair-2026-12-04/q8-s-8192`) recorded the same losses and peaks; speed, the memory warning and the code fingerprints differ. Label: measured on unverified mlx 0.32.4 (verification gate bypassed for measurement). |
| `packing-2026-11-24/`: plain batching (`a-*`), packed rows with dense attention (`b-4096`, `b-8192`) and packed rows with packed flash attention (`c-4096`, `c-8192`), started 2026-11-24. Script fingerprint `7820d4ea89613c4d`. `b-8192` was stopped by the memory watchdog (`aborted_memory_ceiling`), so its file holds the reading at the stop, not a peak. Also here: the launch gate's reading (`gate_release_n87_20261124T001539.json`, 23.683 GiB against a bar of 21.5), the list of stopped arms (`aborted_arms`) and `summary.md`. | The harness was edited after this run (gating, provenance and abort handling). The committed revision reproduces the run's recorded settings. Label: measured on unverified mlx 0.32.4 (verification gate bypassed for measurement). `summary.md` is published as it is now: it was regenerated on 2026-12-04, so it also lists the 2026-12-04 `b-6144` arm, which belongs to the `packing-2026-12-04/` set. |
| `packing-2026-12-04/`: one arm, `b-6144`, packed rows of 6,144 tokens with dense attention, started 2026-12-04. Script fingerprint `74e4dc5b88c8ce68`. It carries the same session id as the 2026-11-24 set, because both runs wrote to the same output folder and the harness reads the id from a file kept there; its date and script fingerprint tell the two apart. | Launch gate: gate bar 19.8 (standing 21.5), load max 100 (standing 5.0); "standing" is the gate's usual setting, described under this table. Label: measured on unverified mlx 0.32.4 (verification gate bypassed for measurement). |
| `attention-pair-2026-12-04/`: flash attention (`q8-f-8192`) against stock attention (`q8-s-8192`), both with the fused loss, 8,192 tokens, 7 steps each, one session, flash first, started 2026-12-04. Script fingerprint `1478ff3fd50dd21f`. The flash arm recorded a memory warning. Also here: `pair-summary.md`. | Launch gate: gate bar 19.8 (standing 21.5), load max 100 (standing 5.0). Label: measured on unverified mlx 0.32.4 (verification gate bypassed for measurement). `pair-summary.md` prints 83.468 and 98.17 tokens per second (tokens divided by the median step time); the figures the project quotes are the records' own `tokens_per_sec_median`, 83.316 and 98.169. |

The launch gate held each night's runs until free memory reached a bar (in GiB) and the 5-minute load average was at or under a limit. The standing values are 21.5 GiB and 5.0. The 2026-12-04 runs started under a lower bar and a load limit of 100, which in practice turns the load check off.

"Unverified" means that when these runs were made, the library's version check did not list mlx 0.32.4 and refused it. The harness lifted that refusal for each run so the measurement could happen.[^unverified]

## Which scripts match

A script fingerprint is the first 16 hex digits of a SHA-256 hash. For the `q8-*` arms it covers `n67_arm.py` alone. For the packing arms it covers five files read in this order: `n87_arm.py`, `n87_worker.py`, `n87_model.py`, `n87_data.py`, `n67_arm.py`.

The two 2026-12-04 sets reproduce their script fingerprint from the files in `harness/`. The 2026-11-17 and 2026-11-24 sets do not: the script bytes they ran on were not kept, and the published harness is the later revision. Their manifest rows say `"script_match": false` and explain the gap in `script_note`.

To check, from this folder:

```sh
shasum -a 256 harness/n67_arm.py | cut -c1-16
cat harness/n87_arm.py harness/n87_worker.py harness/n87_model.py harness/n87_data.py harness/n67_arm.py | shasum -a 256 | cut -c1-16
```

The first prints `1478ff3fd50dd21f` and the second `74e4dc5b88c8ce68`.

`harness/n87_const.py` holds one constant the packing scripts import. It is not part of the fingerprint.

Not published: the summary scripts `n87_summarize.py` and `n67_summarize.py`, and the shell scripts that launched the runs. `n87_summarize.py` was changed after these runs, and `n67_summarize.py` and the main launch scripts hold local folder paths. No figure is taken from their output.

## Library code

Each provenance file names the library commit it ran from, and says the checkout was clean (`"dirty": false`). Each result file's `code_sha` is a hash of the library files on the measured path at that commit. The manifest lists those files (`code_deps`) and the commit (`code_commit`), so the fingerprint can be rebuilt from the repository's history.

[^unverified]: The records show this as `"allow_unverified_mlx": true` and `"verification_gate_bypassed": true` in each arm's `identity`.
