# Recipes

What `sparkrun recipe list` shows for this registry. Both two-Spark recipes pin
checkpoint `ursuciprian/Qwen3.8-Flash-Next-NVFP4-GDN-MSE` @ `03f4a057` (plus shard 35 of `7c4f1bc1`), use a public
ghcr image, and need no mods, no host mounts and no `--trust`. Both run the
model across two DGX Sparks (tensor parallel 2).

| recipe | image | use |
|---|---|---|
| [`qwen3.8-flash-next-2x-dgx-spark`](qwen3.8-flash-next/qwen3.8-flash-next-2x-dgx-spark.yaml) | `k104s-20261016-21e0b201-d21d7ade-10d0acc8-warm` (also `2x-v2.2.0`) | **Recommended.** Current build, v2.2.0 (2026-10-16: GDN prefill views, drafter D3). |
| [`qwen3.8-flash-next-2x-dgx-spark-previous`](qwen3.8-flash-next/qwen3.8-flash-next-2x-dgx-spark-previous.yaml) | `k94-20261013-21e0b201-d21d7ade-warm` (also `2x-v2.1.0`) | Rollback: v2.1.0 (2026-10-13: drafter D3 without GDN prefill views). |

Renamed 2026-09-25; old names and where the one-hot draft recipe went: [RENAMES.md](RENAMES.md).

```bash
sparkrun run qwen3.8-flash-next-2x-dgx-spark --hosts <head-ip>,<worker-ip>
```

Every other recipe (bisection arms, rejected experiments, other checkpoints,
the SGLang-era route) is in [`archive/recipes/`](../archive/recipes/README.md);
sparkrun does not scan it. Where each file moved: [RENAMES.md](RENAMES.md).
`scripts/validate_recipes.py` fails any recipe here that lacks `--revision`,
uses an image without a registry host, or needs mods or volumes.

The single-Spark recipes moved to [qwen3.8-flash-next-1x-dgx-spark](https://github.com/ursuciprian/qwen3.8-flash-next-1x-dgx-spark) on 2026-10-08 (shipped release is v2.5.0). The
`qwen3.8-flash-next-1x-dgx-spark` and `-previous` files here are compatibility copies for existing `sparkrun run`
setups and raw links; they get no new builds.
