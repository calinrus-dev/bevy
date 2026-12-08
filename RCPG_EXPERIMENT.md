# Bevy Solari: RCPG V9 Experiment (Radiance Cascades Path Guiding)

> **Status:** Closed experiment on my personal fork (`calinrus-dev/bevy`, branch `explore/solari-rcpg-v9`). **No PR opened against `bevyengine/bevy`.**
>
> **Bottom line:** Unbiased (`< 0.01%` furnace bias), race-free, within `wgpu`'s `128 MiB` buffer limit, and **byte-for-byte identical in SPIR-V when turned off**. In pure `f32` WGSL on top of Bevy Solari, however, it loses at equal GPU time against stock `control` on general interiors (*The Modern Living Room*) and is too expensive next to ReSTIR (`+5.35 ms` in `living-evening` for `-0.18%` RMSE). Leaving it public here as a reference.

## Benchmarks, Charts, and Renders

All 180 raw Vulkan runs (RTX 3070 Ti Laptop GPU, driver `621.40`), charts, side-by-side renders, and the standalone patch live in a dedicated repository:

- **Experiment repo:** [`calinrus-dev/bevy-solari-rcpg-experiment`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment)
- **Benchmark summary chart:** [`v9_r3_benchmark_summary.png`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment/blob/main/benchmarks/v9_r3_benchmark_summary.png)
- **Visual comparison:** [`v9_r3_renders_comparison.png`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment/blob/main/benchmarks/v9_r3_renders_comparison.png)
- **Raw data:** [`metrics.csv`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment/blob/main/benchmarks/metrics.csv) · [`summary.json`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment/blob/main/benchmarks/summary.json)
- **Standalone patch (`7fc0f55`):** [`solari-rcpg-v9.patch`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment/blob/main/solari-rcpg-v9.patch)
- **Paper:** *RCPG: Real-Time Product Path Guiding Using Radiance Cascades* (Ikkala, Jääskeläinen & Mäkitalo, *ACM TOG* 2026, `10.1145/3840291`).

## Blind Audit Summary (`7fc0f55`)

| Gate | Verdict | Summary |
|---|---|---|
| **1. Math and unbiasedness** | **PASS** | `< 0.01%` bias across 4 furnace scenes (`-0.009%` to `-0.001%`), `< 0.05%` vs `control` on synthetic and *Living Room* Pathtracer scenes, `0` NaN/Inf in 172 runs. |
| **2. Concurrency, memory, OFF parity** | **PASS** | `180/180` clean exits, `0` Vulkan errors, `23/23` unit tests and `clippy -D warnings` pass; **7/7 OFF-mode shaders byte-for-byte identical in SPIR-V**; max buffer `31.0 MiB`. |
| **3. Quality and convergence** | **CONDITIONAL PASS** | Clear win on heavily occluded indirect light (`bounce-card`: `-65.1%` dRMSE equal spp, **`-53.7%` dRMSE equal GPU time**), but loses at equal GPU time on 5/6 Pathtracer scenes (all 3 *Living Room* views) and barely moves ReSTIR (`< 1.2%`). |
| **4. GPU performance** | **FAIL** | Cascade build takes `0.17–0.32 ms` (`32³`) / `0.61–0.81 ms` (`64³`), while **per-pixel consumer traversal accounts for 85–95% of the overhead**: `1.46x–3.93x` in Pathtracer and `2.77x` (`3.26 -> 9.03 ms`) in `living-evening` ReSTIR. |

## Key Takeaways

1. **Throughput-driven Russian Roulette cancels path guiding:** killing rays by `saturate(luminance(throughput))` in `pathtracer.wesl` cancels `p_mix` on bounce 0. Tracking reflectance separately (`rr_throughput`) restores guiding without bias.
2. **Per-pixel `f32` traversal is the real bottleneck in Bevy/`wgpu`:** without `f16vec2` SIMD or `textureGather` on `texture_2d_array`, evaluating 7 LTC quads in `f32` (`+1.2–2.9 ms` PT, `+4.3–5.3 ms` ReSTIR) costs more than the `0.2%–1.7%` equal-spp gain when NEE + World Cache + ReSTIR already handle the scene.
3. **If revisited later:** look at `shader-f16` + `textureGather`, midpoint evaluation on coarse cascades (`c >= 2`), and leaving ReSTIR bounce 0 unguided (guiding secondary bounces or `world_cache_update` only).

## AI Disclosure

Used Gemini 4 Neon to assist with shader iteration, benchmark automation, and independent auditing.
