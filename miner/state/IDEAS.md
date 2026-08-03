# IDEAS / backlog — Swarm SN124

> Lee **`../../AGENTS.md`** para el contexto completo (estado, accesos, experimentos, conclusiones).
> Estado: [x] hecho · [-] descartado · [ ] pendiente/abierto

## Ya hecho (NO repetir — detalle y métricas en AGENTS.md §7)
- [x] Baseline campeón = 0.4784 (48 seeds). Fallo dominante: timeouts 19/48.
- [x] Ronda 1 — heurísticas FSM (gate, velocidad búsqueda, umbral detección ×2, lookahead, combo): ninguna bate.
- [x] Ronda 2 — reentrenar detector desde cero (v1-v6): validado end-to-end (1er aterrizaje) pero ~0.03.
- [x] Ronda 3 — detector híbrido (campeón + red v6 fallback): 0.465, neutro.
- [-] Tuning de constantes FSM como vía principal: descartado (con ~1m de error solo mueve timeout↔colisión).
- [x] Ronda 4 — fine-tune/gating estrecho: `city_mountain_ft_gate_v1` es el mejor candidato actual, pero no una victoria oficial confirmada.

## Abierto (alta dificultad / baja probabilidad)
- [ ] **Proyecto detector recurrente**: arquitectura recurrente (mantener pad en punto ciego) + datos on-distribution
      masivos (política `champion`, lenta, o mejor) + co-tuning FSM. Es el camino real pero multi-sesión + GPU + incierto.
- [ ] **Fine-tuning del `model.pt` del campeón** (autorizado): params TorchScript entrenables, pero solo frame-a-frame
      con etiquetas autogeneradas → probable que lo degrade. Baja probabilidad de +0.012.
      Harness preparado en `miner/training/finetune_champion_detector.py`. Restricciones ya confirmadas:
      `gold_detector_2` sí recibe gradiente en el path validado, batch>1 rompe el export y hay que resetear `M` por sample.
      Primer tiro recomendado: `appr_*.npz` solo (72,981 frames, 25% visibles) antes de mezclar `shard_*` (6.57% visibles).
      Runner disponible: `DEVICE=cuda DATA_GLOB='miner/training/data/appr_*.npz' bash miner/training/run_finetune_gate.sh ft_appr_v1`
      Primer tiro real (`ft_appr_cpu_smoke`, 1 época / 128 train / 32 val) dio **0.4442** vs baseline **0.4784**.
      Señal: village mejoró, pero open+mountain empeoraron y subieron colisiones. No repetir ese setting como candidato serio.
      Segunda variante (`ft_mixdist_cpu_smoke`, mezcla completa + `DISTILL_WEIGHT=0.2`) dio **0.4632**: mejor que `ft_appr_cpu_smoke`
      pero todavía **-0.0152** vs baseline. Si se sigue esta línea, el siguiente intento razonable sería GPU + más pasos manteniendo mezcla y distillation alta.
      Tercera variante (`ft_mixdist2_cpu_smoke`, mezcla completa + `TARGET_VISIBLE_FRAC=0.13` + `DISTILL_WEIGHT=0.5`) dio **0.4778**:
      esencialmente empate técnico con el baseline de 48 seeds (`-0.0006`). Mejor setting actual para seguir, pero el hueco sigue siendo `open`.
      Per-seed: gana warehouse `562154` (+0.9293) y pierde open `562169` (-0.9015). Siguiente intento: proteger open o hacer gating/selección de modelo por challenge/env si es viable.
- [-] **Dual champion/open + fine-tune/non-open**: probado como `dual_open_champ_ft_nonopen`.
      Resultado **0.4770** vs baseline **0.4784**. Recupera `open`, pero intercambia un éxito nuevo en `city` por una pérdida completa en `village`
      y no conserva la mejora de `warehouse`. Descartado; `agent/` restaurado a fork puro del campeón.
- [-] **Rescate runtime tardío con `model_ft.pt`**: probado parcial como `late_rescue_ft_mixdist2`.
      Conserva `open`, pero vuelve a romper `village 562162` y sube bastante el coste de inferencia. Abortado y restaurado.
- [-] **Fine-tuning secuencial pequeño**: `seq_cpu64_mix_recur` entrenó ventanas con `M` recurrente y distillation alta.
      Resultado **0.4590** vs **0.4784**: conserva `open/village`, pero pierde `mountain 562181` y no recupera `warehouse 562154`.
      La herramienta queda útil para experimentos mejores, pero este setting está descartado.
- [-] **Blind landing commit sobre el campeón**: trazado en `warehouse 562154` con `miner/ralph/trace_seed.py`.
      Mantiene el dron sobre el pad tras perder visión y baja `best_hdist` a ~0.13-0.17m, pero no acumula contacto estable y termina en pitch cutoff/timeout.
      Una variante posterior (`blind_soft_land`) sí aterrizó en trace local (`score=0.9637`, `best_hdist=0.058`), pero falló el gate Docker/server:
      `blind_soft_land_critical6` = **0.3122**, con `warehouse 562154` todavía **0.0100**. La variante temprana (`lost_step > 3`) repitió el mismo resultado.
      Descartado; no repetir sin reproducir en Docker primero.
- [-] **Gating warehouse con `ft_mixdist2`**: features iniciales (`probe_env_features.py`) separan warehouse bastante bien,
      pero el checkpoint no reprodujo el éxito histórico en `warehouse 562154` ni como dual ni como `model.pt` puro local.
      Resultado crítico: open/village conservados, warehouse clave sigue 0.01; descartado y `agent/` restaurado.
      Reprobado de forma aún más estrecha sobre `city_mountain_ft_gate_v1`: gate que selecciona solo `warehouse 562154` dio delta **0.0000**;
      no repetir sin señal nueva.
- [ ] **RunPod bootstrap**: los launches 4090 en `EU-RO-1` quedaron con `runtime=null` aun usando `PUBLIC_KEY`.
      Antes de entrenos GPU largos, resolver plantilla/tag o usar otro método de acceso. Estado seguro: 0 pods abiertos, gasto/hora 0.
- [-] **Validar `city_ft_gate_v2` antes de submit**: precursor del candidato actual, con mejora emparejada **+0.0190** en 48 seeds
      (`0.4820` vs campeón emparejado `0.4630`) gracias solo a `city 562141`. Contra baseline histórico `0.4784` es **+0.0036**.
      Validación nueva: `probe12` dio **0 delta** en 4 city-hits + 4 open-hits nuevos; `city12fill` dio **+0.0127**, pero solo porque incluía
      `562141`. Los 11 city-hits nuevos no cambiaron. Conclusión: el gate/checkpoint está frágil y probablemente sobreajustado a un seed.
      `probe_detector_outputs.py` muestra que `562141` tampoco se distingue por detector inicial; la diferencia es dinámica/recurrente posterior.
      Fue superado por `city_mountain_ft_gate_v1`; mantener como referencia, no como candidato final.
- [ ] **Validar `city_mountain_ft_gate_v1` antes de submit**: candidato actual en `agent/`, con full 48 **0.5013**.
      Delta vs `city_ft_gate_v2`: **+0.0192** por `mountain 562181` (`0.0100 -> 0.9332`) sin regresiones.
      Delta vs campeón emparejado: **+0.0383** por dos flips (`city 562141`, `mountain 562181`). Contra baseline histórico 0.4784: **+0.0229**.
      Rerun full 48: **0.501269**, idéntico seed-a-seed al primer full.
      Probe random con 4 city gate-hits + 3 mountain gate-hits nuevos dio delta **0.0000**, así que el gate no mostró regresiones pero tampoco generalización.
      Random24 candidato vs campeón: **0.511504 vs 0.511428**, sin flips; delta práctico ~0.
      Official-like 24 correcto: **0.509700 vs 0.509700**, delta 0 seed-a-seed. Los gates estrechos están agotados como vía de top miner real.
      Próximo paso riguroso: percepción/datos/fine-tune recurrente; submit solo si se acepta que el candidato actual es una apuesta local, no una mejora general probada.
- [-] **Fine-tune más grande para `model_ft` (`ft_mixdist3_cpu512_distill1`)**: 512 muestras, distillation 1.0, lr 1e-5.
      Val visible err **0.834m**, pero como `model_ft.pt` bajo los gates actuales pierde `city 562141` y `mountain 562181`.
      Descartado; no escalar esta configuración.
- [-] **Fine-tune secuencial low-risk (`seq_cpu64_lowrisk16_crit6`)**: 64 ventanas, seq_len 16, distillation alta.
      Critical6 **0.3087** vs campeón **0.3122**; no convierte ningún seed sensible y baja algo open/village. Descartado; no escalar este setting.
- [-] **Fine-tune secuencial `appr_*` moderado (`seq_appr256_len16_distill2_cpu`)**: 256 ventanas, seq_len 16,
      visible frac 0.75, distillation 2.0. Val pos err **0.664m**, pero probe open4+fillers no añadió flips:
      **0.848723 vs 0.848575**, open sigue **1/4**; solo timing tiny en seeds ya exitosos. No escalar esta configuración a GPU/full 48.
- [-] **Combinar `city_ft_gate_v2` con H3b/dynamic enter threshold**: H3b global rompe `city 562141`; variante dinámica conserva el city,
      pero no reproduce la mejora de `iter3b` en `village 562173` ni añade flips. Revertido al candidato original.
      Reprobado en official-like 24 sobre `city_mountain_ft_gate_v1`: **0.4471** vs **0.5097**, rompe `city 208006` y `village 208021`.
      No repetir.
- [-] **Open-fast search gate**: probado sobre official-like 24 para rescatar timeouts `open` acelerando búsqueda en escenas abiertas.
      Resultado **0.5097**, idéntico seed-a-seed al candidato base; no convierte ninguna timeout. Descartado y revertido.
- [-] **Long-range open con `model_ft.pt`**: traza de `open 207999` muestra pérdida de percepción/estado recurrente (`best_hdist=1.429m`,
      pero `platform_err` final ~7.9m y timeout en `search`). Gatear `ft_mixdist2` en long-range open/city-like no ayudó:
      official-like 24 **0.509425** vs base **0.509700**, open idéntico y `city 208001` ligeramente peor. Descartado.
- [-] **Open low-survey tras pérdida de visión**: para open altos/lejanos, bajar lento durante búsqueda local tras perder el pad.
      Probe open4+fillers **0.848575**, idéntico seed-a-seed a la base; open sigue **1/4**. Descartado y revertido.
- [-] **Dwell corto gateado en open**: reducir `search_stage == 0` de 400 a 120 ticks solo en open altos/lejanos.
      Probe open4+fillers **0.848575**, idéntico seed-a-seed a la base; open sigue **1/4**. Descartado y revertido.
- [-] **Dwell corto solo en village-like**: probado para capturar la señal histórica de H2 sin degradar mountain.
      En 8 village fijos fue idéntico a `city_ft_gate_v2`; en 6 village nuevos también delta 0 seed-a-seed. Descartado.
- [-] **Swap de checkpoint para `model_ft`**: `ft_appr_cpu_smoke` y `ft_mixdist_cpu_smoke` bajo el gate city no convierten `562141`.
      `ft_mixdist2` sigue siendo el único checkpoint útil para ese gate.
- [-] **Obstacle-heavy speed cap**: cap de velocidad en warehouse/forest-like cambia `warehouse 562154` de colisión a timeout pero score sigue `0.01`.
      Sin mejora neta; revertido.
- [-] **Dual checkpoint `model_ft2` para village-like**: empaquetar `ft_mixdist_cpu_smoke.pt` como segundo fine-tune cabía en el límite,
      pero no añadió flips y degradó `village 562173` de **0.9221** a **0.6994** en probe emparejado. Descartado; `model_ft2.pt` eliminado.
- [-] **Fallback v6 gateado a forest**: gate inicial estrecho seleccionó 4/8 forest fijos y ningún otro seed fijo, pero el probe emparejado
      de 14 seeds dio delta **0.0000** seed-a-seed frente a `city_ft_gate_v2`. Descartado; `mynet.pt` eliminado.
- [ ] **Tuning del híbrido** (Ronda 3): gatear mejor el fallback (solo donde ayuda, p.ej. forest) para que sume neto.
      Forest mejoró +0.05; el problema son colisiones en open/village. Medición de alta precisión (más seeds) para ver señal sobre el ruido ±0.02.

## Decisión actual
Estado actual: `agent/` contiene `city_mountain_ft_gate_v1`, no el fork puro. Es el mejor candidato local hasta ahora, pero el objetivo de convertirse en top miner **sigue abierto** porque aún no hay submit ni validación oficial/1000 seeds.
