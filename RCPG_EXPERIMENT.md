# Bevy Solari — Experimento RCPG V9 (Path Guiding con Radiance Cascades)

> **Estado:** Experimento cerrado en mi fork personal (`calinrus-dev/bevy`, rama `explore/solari-rcpg-v9`). **No se abre PR a `bevyengine/bevy`.**
>
> **Conclusión directa:** La implementación es matemáticamente insesgada (`< 0,01 %` en furnace), sin carreras de datos, bajo el límite de `128 MiB` de `wgpu` y **100 % idéntica byte a byte en SPIR-V cuando está desactivada**. Aun así, en WGSL `f32` puro sobre Bevy Solari pierde a igual tiempo GPU frente a `control` en interiores generales (*The Modern Living Room*) y resulta costosa junto a ReSTIR (`+5,35 ms` en `living-evening` por `-0,18 %` de RMSE). Se deja documentada aquí como referencia pública.

## Repositorio de benchmarks y renders

Todos los datos crudos (180 ejecuciones Vulkan en RTX 3070 Ti Laptop, driver `621.40`), gráficas, comparativas visuales y parche autocontenido están publicados en:

- **Repo del experimento:** [`calinrus-dev/bevy-solari-rcpg-experiment`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment)
- **Gráfica resumen:** [`v9_r3_benchmark_summary.png`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment/blob/main/benchmarks/v9_r3_benchmark_summary.png)
- **Comparativa visual:** [`v9_r3_renders_comparison.png`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment/blob/main/benchmarks/v9_r3_renders_comparison.png)
- **Datos crudos:** [`metrics.csv`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment/blob/main/benchmarks/metrics.csv) · [`summary.json`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment/blob/main/benchmarks/summary.json)
- **Parche del código auditado (`7fc0f55`):** [`solari-rcpg-v9.patch`](https://github.com/calinrus-dev/bevy-solari-rcpg-experiment/blob/main/solari-rcpg-v9.patch)
- **Paper de referencia:** *RCPG: Real-Time Product Path Guiding Using Radiance Cascades* (Ikkala, Jääskeläinen & Mäkitalo, *ACM TOG* 2026, `10.1145/3840291`).

## Veredicto de auditoría ciega (commit `7fc0f55`)

| Puerta | Resultado | Resumen |
|---|---|---|
| **1 · Matemáticas e insesgamiento** | **PASS** | Sesgo `< 0,01 %` en las 4 escenas furnace (`-0,009 %` a `-0,001 %`), `< 0,05 %` frente a `control` en Pathtracer sintético y *Living Room*, `0` NaN/Inf en 172 corridas. |
| **2 · Concurrencia, memoria y paridad OFF** | **PASS** | `180/180` salidas limpias, `0` errores Vulkan, `23/23` unit tests y `clippy -D warnings` OK; **7/7 shaders en modo OFF idénticos byte a byte en SPIR-V**; buffers `<= 31,0 MiB`. |
| **3 · Calidad y convergencia** | **CONDITIONAL PASS** | Gana con claridad en transporte indirecto muy ocluido (`bounce-card`: `-65,1 %` dRMSE a igual spp y **`-53,7 %` dRMSE a igual tiempo GPU**), pero **pierde a igual tiempo GPU en 5/6 escenas de Pathtracer** (incluidas las 3 *Living Room*) y apenas mueve ReSTIR (`< 1,2 %`). |
| **4 · Rendimiento GPU** | **FAIL** | Construir las cascadas cuesta `0,17–0,32 ms` (`32³`) / `0,61–0,81 ms` (`64³`), pero **la evaluación por píxel en el consumidor supone el 85–95 % del coste**: `1,46×–3,93×` en Pathtracer y `2,77×` (`3,26 → 9,03 ms`) en `living-evening` ReSTIR. |

## Lecciones principales

1. **La Ruleta Rusa por `throughput` anula el path guiding:** en `pathtracer.wesl`, matar rayos por `saturate(luminance(throughput))` en rebotes guiados cancelaba `p_mix` en el rebote 0; rastrear `rr_throughput` basado en reflectancia restauró la ganancia sin sesgo.
2. **El cuello real en Bevy/wgpu está en la travesía por píxel en `f32`:** sin `f16vec2` SIMD ni `textureGather` sobre `texture_2d_array`, evaluar 7 quads LTC en `f32` (`+1,2–2,9 ms` en PT, `+4,3–5,3 ms` en ReSTIR) pesa más que el `0,2 %–1,7 %` de mejora a igual spp cuando NEE + World Cache + ReSTIR ya cubren la escena.
3. **Posibles vías futuras si se retoma:** `shader-f16` + `textureGather`, evaluación de punto medio en cascadas superiores (`c >= 2`), y desacoplar el rebote 0 en ReSTIR (guiar solo rebotes secundarios o `world_cache_update`).
