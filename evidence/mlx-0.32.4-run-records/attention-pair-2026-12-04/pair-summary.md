# Attention pair: summary

| arm | status | label | median_step_s | tokens_per_sec | total_peak_gb | marginal_peak_gb | active_plus_cache_peak_gb | cache_peak_gb | guard_footprint_peak_gb | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|
| q8-f-8192 | ok | measured on unverified mlx 0.32.4 (verification gate bypassed for measurement) | 98.145397 | 83.468 | 12.7462 | 8.3736 | 13.8028 | 2.3567 | None | 700.4 |
| q8-f-8192.provenance | None | None | None | None | None | None | None | None | None | None |
| q8-s-8192 | ok | measured on unverified mlx 0.32.4 (verification gate bypassed for measurement) | 83.447082 | 98.17 | 12.7149 | 8.3423 | 13.8714 | 2.3572 | None | 589.1 |
| q8-s-8192.provenance | None | None | None | None | None | None | None | None | None | None |

## Readings

```json
{
  "a_unpacked_flash": {
    "8192": {
      "peak_ratio": 0.9975,
      "time_ratio": 0.8502,
      "matters": false
    }
  },
  "control_validity": "not enough arms",
  "b_packing_gain": "not enough arms",
  "c_loss_lever": "not enough arms",
  "d_refit_points": {
    "stock_fused": [
      {
        "n": 8192,
        "mlx_active_marginal_gb": 8.3423
      }
    ],
    "stock_ce": [],
    "flash": [
      {
        "n": 8192,
        "mlx_active_marginal_gb": 8.3736
      }
    ]
  },
  "unverified_arms": {
    "q8-f-8192": "measured on unverified mlx 0.32.4 (verification gate bypassed for measurement)",
    "q8-s-8192": "measured on unverified mlx 0.32.4 (verification gate bypassed for measurement)"
  }
}
```

## Re-measure

- none

## Pair (same session)

- tok/s flash/stock 0.8502 (q8-f-8192 83.468, q8-s-8192 98.17)
- total peak stock/flash 0.9975 (q8-s-8192 12.7149 GiB, q8-f-8192 12.7462 GiB)
- q8-f-8192 provenance start 2026-12-04T11:18:08+01:00 finish 2026-12-04T11:29:47+01:00
- q8-s-8192 provenance start 2026-12-04T11:29:52+01:00 finish 2026-12-04T11:39:40+01:00
