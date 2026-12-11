# Attention pair: summary

| arm | status | label | median_step_s | tokens_per_sec | total_peak_gb | marginal_peak_gb | active_plus_cache_peak_gb | cache_peak_gb | guard_footprint_peak_gb | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|
| q8-f-8192 | ok | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement) | 99.022108 | 82.729 | 11.1378 | 6.7652 | 12.6409 | 2.3682 | None | 705.9 |
| q8-s-8192-sce | ok | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement) | 77.96336 | 105.075 | 13.2983 | 8.9257 | 14.1126 | 2.3369 | None | 549.2 |
| q8-s-8192 | ok | measured on unverified mlx 0.32.5 (verification gate bypassed for measurement) | 81.741803 | 100.218 | 11.1378 | 6.7652 | 12.6409 | 2.3303 | None | 579.0 |

## Readings

```json
{
  "a_unpacked_flash": {
    "8192": {
      "peak_ratio": 1.0,
      "time_ratio": 0.8255,
      "matters": false
    }
  },
  "control_validity": "not enough arms",
  "b_packing_gain": "not enough arms",
  "c_loss_lever": {
    "8192": {
      "delta_ce_gb": 2.1605,
      "delta_attn_gb": 0.0,
      "ce_is_larger_n_dependent_difference": true
    }
  },
  "d_refit_points": {
    "stock_fused": [
      {
        "n": 8192,
        "mlx_active_marginal_gb": 6.7652
      }
    ],
    "stock_ce": [
      {
        "n": 8192,
        "mlx_active_marginal_gb": 8.9257
      }
    ],
    "flash": [
      {
        "n": 8192,
        "mlx_active_marginal_gb": 6.7652
      }
    ]
  },
  "unverified_arms": {
    "q8-f-8192": "measured on unverified mlx 0.32.5 (verification gate bypassed for measurement)",
    "q8-s-8192-sce": "measured on unverified mlx 0.32.5 (verification gate bypassed for measurement)",
    "q8-s-8192": "measured on unverified mlx 0.32.5 (verification gate bypassed for measurement)"
  }
}
```

## Re-measure

- none

## Pair (same session)

- tok/s flash/stock 0.8255 (q8-f-8192 82.729, q8-s-8192 100.218)
- total peak stock/flash 1.0000 (q8-s-8192 11.1378 GiB, q8-f-8192 11.1378 GiB)
- fused-loss saving 2.16 GiB (q8-s-8192-sce 13.2983 GiB minus q8-s-8192 11.1378 GiB)
- q8-f-8192 provenance start 2026-12-11T10:03:40+01:00 finish 2026-12-11T10:15:25+01:00
- q8-s-8192 provenance start 2026-12-11T10:15:35+01:00 finish 2026-12-11T10:25:13+01:00
- q8-s-8192-sce provenance start 2026-12-11T10:25:23+01:00 finish 2026-12-11T10:34:32+01:00
- skipped below floor: none
