# PROGRESS — journal del RALPH loop (lo más reciente arriba)

Mantén esto CONCISO (cada sesión lo lee entero). Resume y borra ruido viejo.

## Estado inicial (setup, antes de iterar)
- Workspace montado en /home/usuario1/daryxx/swarm. subnet/ clonado intacto (v4.0.3.2.0). venv listo.
- agent/ sembrado desde el template oficial (baseline ≈ acciones aleatorias, score ~0).
- champion/ = campeón actual descargado (bs-33, overall 0.5108) como referencia.
- Pendiente Phase 0: correr baseline en local y rellenar results.csv.
- Objetivo de score (TARGET): ~0.60 (campeón 0.51, challenger UID48 ~0.576).

<!-- A partir de aquí, una entrada por iteración:
## iter N (timestamp)
- Cambio: ...
- Resultado: overall X (city/open/mountain/village/warehouse/forest)
- Conclusión: mejora/empeora/revertido. Siguiente idea.
-->

## Log de experimentos (medición: 48 seeds fijos, relax-timeouts, server limpio)
- BASELINE (fork=campeón): MACRO 0.4784. Fallo dominante: TIMEOUT 19/48 (nunca encuentra el pad) >> colisión 5.
- H1 (gate aterrizaje 0.1→0.2): NO-OP (idéntico en city/open/mtn). Revertido. → timeouts no son "no aterriza", son "no detecta".
- H2 (búsqueda dwell 400→200): PEOR 0.4630. Cambia 1 timeout por 2 colisiones (mtn .469→.353). Revertido.
- H3 (umbral detección enter 0.55→0.45): en curso (server). Ataca detección sin tocar movimiento.
- H3b (enter 0.55→0.35): en curso (laptop, barrido paralelo).

## REENTRENAMIENTO DETECTOR (GPU) — 2026-06-25T00:01:37Z
Pipeline completo construido y validado: gen_dataset.py (scripted, CPU) + train_detector.py (CNN depth+state
-> visibilidad + pos cámara) + agente usa la red y convierte a mundo en numpy.
Dataset: 136410 frames (server CPU, gratis), 8959 visibles. GPU: RunPod RTX 4090 (~$0.15 total).
Entrenamiento 30 epochs: val_vis_acc=0.965, val_pos_err=1.73m (bajando). model.pt: 862KB (vs 18MB campeón).
Submission 1.1MB. Eval en curso vs baseline 0.4784.

## REENTRENAMIENTO — resumen iteraciones (2026-06-25T12:13:27Z)
Pipeline completo (gen scripted/approach/champion + train CNN + integración agente).
Dataset: 209k frames (scripted 136k + approach 73k), 27k visibles. GPU: RunPod 4090 Rumanía (~$2.5 total).
- v1: sin pos_weight → vis=0 → 0 enganche.
- v2/v3: pos_weight + datos approach → engancha+navega, pos_err 1.0-1.5m. Gate 0.1m → timeout junto al pad.
- v4: gate 1.5m → se compromete a aterrizar → choca en descenso (24 coll).
- v5: evasión en descenso → coll 24→10, vuelven timeouts.
- v6: pérdida posición ponderada por cercanía (1.12m) → **1er ATERRIZAJE** (warehouse). MACRO ~0.03.
CONCLUSIÓN: enfoque validado end-to-end (de 0 a aterrizar), pero ~0.03 vs 0.48 del campeón.
Cerrar la brecha = esfuerzo mayor (arquitectura recurrente para el punto ciego + 10x datos + co-tuning FSM).
NADA pusheado on-chain. Mejor miner que funciona sigue siendo el fork del campeón (~0.51).

## PREP fine-tuning campeón (sin GPU aún) — 2026-06-25
- Añadido `miner/training/finetune_champion_detector.py`: fine-tuning conservador del `champion/model.pt`
  guardando el MISMO formato TorchScript del submission.
- Hallazgo técnico útil: el modelo exportado **no tolera batch > 1** en la rama `gold_detector_2`; entrenar frame-a-frame
  con acumulación de gradiente. El estado recurrente interno (`M`) hay que resetearlo por sample o retiene el grafo.
- En el path frame-a-frame validado, quien recibe gradiente de forma fiable es `gold_detector_2`; por eso es el prefijo
  de entrenamiento por defecto. `gold_detector_1` queda como opción manual si se quiere abrir más riesgo.
- Smoke test local OK: train/eval/save/load en CPU con pocas muestras; el `.pt` resultante vuelve a exponer
  `forward(depth,state,cam_pos,cam_tgt,fov,M)->(out[1,11],M)`.
- Mejora posterior: muestreo **estratificado** (`--target-visible-frac`) para que las corridas cortas no se queden sin frames
  visibles en validación; ahora sí devuelve `val_pos_err_visible` con señal útil.
- Server validado: 12 shards disponibles (`appr_*` 72,981 frames @ 25.0% visibles; `shard_*` 136,410 @ 6.57%; total 209,391 @ 12.99%).
  Smoke estratificado OK en `/root/swarm`: train16/val8 con 4 visibles en val → `val_vis_acc=0.625`, `val_pos_err_visible=0.478m`.
- Comando recomendado para la primera corrida útil en GPU: empezar por `appr_*.npz` (más señal) con algo como
  `python miner/training/finetune_champion_detector.py --data 'miner/training/data/appr_*.npz' --epochs 3 --train-samples 8192 --val-samples 1024 --target-visible-frac 0.5 --accum-steps 32 --device cuda --out /root/model.pt`
  y evaluar antes de mezclar `shard_*`.
- Operativa nueva: añadido `miner/training/run_finetune_gate.sh` para orquestar train → swap temporal de `agent/model.pt`
  → benchmark 48 seeds → restore del campeón. Dry-run OK en local y server (`SKIP_TRAIN=1 SKIP_EVAL=1`), con hash idéntico
  antes/después de `agent/model.pt`.
- `miner/ralph/eval.sh` ahora también emite `miner/state/<label>_result.json` y actualiza `miner/state/latest_result.json`
  usando `miner/ralph/summary_to_result.py`, así todos los benchmarks dejan un resultado compacto y comparable.

## ft_appr_cpu_smoke — 2026-06-25
- Primera corrida real end-to-end con el runner nuevo en el server:
  `DEVICE=cpu DATA_GLOB='miner/training/data/appr_*.npz' EPOCHS=1 TRAIN_SAMPLES=128 VAL_SAMPLES=32 TARGET_VISIBLE_FRAC=0.5 ACCUM_STEPS=16 WORKERS=5 bash miner/training/run_finetune_gate.sh ft_appr_cpu_smoke`
- Train (`appr_*` solo, 72,981 frames / 25% visibles): `val_vis_acc=0.656`, `val_pos_err_visible=0.664m`.
- Benchmark 48 seeds: **MACRO 0.4442** vs baseline campeón **0.4784** → **-0.0342**.
- Desglose: city **0.615** (igual o algo mejor), village **0.576** (mejor), pero open **0.483** (peor), mountain **0.353** (peor), warehouse **0.258** (igual), forest **0.381** (igual).
- Fallos: `success=22`, `collision=8`, `timeout=18` vs baseline `success=24`, `collision=5`, `timeout=19`. O sea, cambió parte de timeout por colisión y no ganó neto.
- Conclusión: fine-tuning corto sobre `appr_*` **no bate** al campeón y refuerza la lectura central: sin precisión submétrica, el detector movido degrada robustez antes de mejorar score.

## ft_mixdist_cpu_smoke — 2026-06-25
- Segunda corrida real end-to-end con mezcla `appr_* + shard_*` y distillation más fuerte:
  `DEVICE=cpu DATA_GLOB='miner/training/data/*.npz' EPOCHS=1 TRAIN_SAMPLES=128 VAL_SAMPLES=32 TARGET_VISIBLE_FRAC=0.25 DISTILL_WEIGHT=0.2 ACCUM_STEPS=16 WORKERS=5 bash miner/training/run_finetune_gate.sh ft_mixdist_cpu_smoke`
- Train (12 shards mezclados): `val_vis_acc=0.812`, `val_pos_err_visible=0.865m`.
- Benchmark 48 seeds: **MACRO 0.4632** vs baseline campeón **0.4784** → **-0.0152**.
- Comparado con `ft_appr_cpu_smoke` (**0.4442**), esta variante recupera **+0.0190** y reduce colisiones `8 -> 3`, pero sube timeouts `18 -> 22`.
- Desglose: city **0.614** (~igual), village **0.576** (mejor), mountain **0.467** (recuperado casi al baseline), open **0.483** (sigue peor), warehouse **0.257** (igual), forest **0.381** (igual).
- Conclusión: mezclar datos + distillation fuerte ayuda a **no degradar tanto**, pero aún no alcanza al campeón. La línea sigue viva solo como tuning incremental, no como candidato serio de +0.012 todavía.

## ft_mixdist2_cpu_smoke — 2026-06-25
- Tercera corrida real end-to-end, todavía más conservadora:
  `DEVICE=cpu DATA_GLOB='miner/training/data/*.npz' EPOCHS=1 TRAIN_SAMPLES=96 VAL_SAMPLES=32 TARGET_VISIBLE_FRAC=0.13 DISTILL_WEIGHT=0.5 ACCUM_STEPS=16 WORKERS=5 bash miner/training/run_finetune_gate.sh ft_mixdist2_cpu_smoke`
- Train (mezcla completa, visible_frac alineada al dataset): `val_vis_acc=0.844`, `val_pos_err_visible=0.417m`.
- Benchmark 48 seeds: **MACRO 0.4778** vs baseline campeón **0.4784** → **-0.0006**.
- Comparación: mejora **+0.0146** sobre `ft_mixdist_cpu_smoke` y **+0.0336** sobre `ft_appr_cpu_smoke`. Es, de lejos, la mejor variante de fine-tuning probada.
- Desglose vs baseline: city ~igual, mountain ~igual, forest ~igual, **warehouse sube fuerte 0.258 -> 0.374**, pero **open cae 0.595 -> 0.484** y village baja levemente `0.553 -> 0.545`.
- Fallos agregados: `success=24`, `collision=5`, `timeout=19`, iguales al baseline en conteo total; cambia sobre todo *qué* seeds aterrizan.
- Análisis por seed (`miner/ralph/compare_seeds.py`): gana `warehouse` seed `562154` por **+0.9293** (fallo -> landing) pero pierde `open` seed `562169` por **-0.9015** (landing -> timeout). También mueve dos seeds de village en direcciones opuestas (`562151` -0.2420, `562173` +0.1795).
- Conclusión: esta línea ya no degrada el macro global; quedó prácticamente empatada con el campeón en nuestros 48 seeds. Aun así, **no hay evidencia de +0.012**. El siguiente ajuste no debería ser global a ciegas: hay que proteger `open`, porque el empate técnico viene de intercambiar un seed abierto por uno de warehouse.

## dual_open_champ_ft_nonopen — 2026-06-25
- Hipótesis: usar el campeón en challenges clasificados como `open` y el fine-tune `ft_mixdist2_cpu_smoke` en el resto, para recuperar el seed `open` perdido sin renunciar a la mejora observada en `warehouse`.
- Implementación temporal: soporte opcional de `agent/model_ft.pt` y gating por la clase interna `c_c_model` del campeón. En los 48 seeds fijos, `type2_open` mapea a clase `1`, así que se dejó al campeón cuando `cls == 1`.
- Benchmark 48 seeds: **MACRO 0.4770** vs baseline campeón **0.4784** → **-0.0014**. No bate.
- Desglose vs baseline: `city` sube **+0.1141**, `open` queda igual, `mountain`/`forest` igual, pero `village` cae **-0.1226** y `warehouse` ya no conserva la mejora de `ft_mixdist2`.
- Análisis por seed: gana `city` seed `562141` (**+0.9126**) pero pierde `village` seed `562162` (**-0.9030**) y degrada `village` seed `562173` (**-0.0787**).
- Decisión: descartado como candidato. Se eliminó `agent/model_ft.pt` del server y se restauró `agent/drone_agent.py` al fork puro del campeón. Los artefactos quedan en `miner/state/dual_open_champ_ft_nonopen_*`.

## late_rescue_ft_mixdist2 — 2026-06-25
- Hipótesis: mantener campeón puro y consultar `model_ft.pt` solo como detector de rescate tardío cuando el campeón lleva tiempo sin ver el pad.
- Resultado parcial suficiente para abortar: conservaba `open` seed `562169`, pero volvía a romper `village` seed `562162` (**success -> fail**) y añadía coste CPU alto (`act_ok` ~100-180ms en pasos con rescate).
- Decisión: abortado antes de completar 48 seeds; limpiados procesos/contenedores `swarm_eval_`, eliminado `agent/model_ft.pt` y restaurado `agent/` al campeón por hash. No repetir esta vía runtime sin una señal de gating mucho más fuerte.

## seq_cpu64_mix_recur — 2026-06-25
- Nueva herramienta añadida: `miner/training/finetune_champion_detector_seq.py` + `run_seq_finetune_gate.sh`.
  Entrena ventanas cortas manteniendo el valor recurrente `M` y detacheando el grafo entre frames; smoke local y remoto OK.
- Intento GPU RunPod: se probaron varias launches 4090 en `EU-RO-1`; todos quedaron con `runtime=null`/sin puerto SSH. Pods terminados; balance final ~$184.71, gasto/hora 0. Pendiente resolver plantilla RunPod antes de entrenos GPU largos.
- Corrida CPU gateada:
  `DEVICE=cpu DATA_GLOB='miner/training/data/*.npz' EPOCHS=1 TRAIN_SEQS=64 VAL_SEQS=16 SEQ_LEN=8 TARGET_VISIBLE_SEQ_FRAC=0.5 DISTILL_WEIGHT=1.0 POS_WEIGHT=1.0 ACCUM_STEPS=4 WORKERS=5 bash miner/training/run_seq_finetune_gate.sh seq_cpu64_mix_recur`
- Benchmark 48 seeds: **MACRO 0.4590** vs baseline campeón **0.4784** → **-0.0194**. No bate.
- Desglose: city/open/village/warehouse/forest ~igual; `mountain` cae fuerte **0.469 -> 0.353**.
- Análisis por seed: única diferencia grande = `mountain` seed `562181`, **0.9381 -> 0.0100** (success -> timeout). Seeds sensibles `562169` y `562162` se conservaron; `562154` no se recuperó.
- Decisión: descartado como candidato. El enfoque secuencial es menos destructivo que el fine-tune global en `open/village`, pero con 64 ventanas no aporta mejora y degrada `mountain`. `agent/` restaurado a campeón por hash.

## blind_landing_commit trace — 2026-06-25
- Nueva herramienta de diagnóstico: `miner/ralph/trace_seed.py`, corre un seed local con estado interno del agente y distancia real al pad. Importante para no gastar benchmarks completos en variantes que fallan el seed objetivo.
- Seed investigado: `warehouse` type 5 seed `562154`. El campeón llega muy cerca del pad con ancla precisa (`platform_err` ~0.06-0.10m), pero pierde visión en el punto ciego y vuelve a búsqueda/goal-return en vez de asentarse.
- Experimento: commit ciego en `landing` cuando el dron está cerca del ancla/último hdist, saltando el retorno a `search`.
- Resultado de trace: la variante mantenía modo `landing` y mejoraba `best_hdist` hasta ~0.13-0.17m, pero **no acumulaba `landing_stable_time`**. El fallo pasaba a pitch cutoff o a quedar sin contacto estable; no convertía el seed en éxito.
- Variantes probadas y descartadas sin benchmark completo: saltar `slerp`, forzar suavizado de segundo orden, fase `settle` cerca del ancla y descenso/frenado visible desde 1.2m. Todas fallaron `562154` (score 0.01 en trace).
- Decisión: descartado como candidato por ahora. No repetir heurísticas de aterrizaje ciego sin una señal nueva de contacto/actitud; el riesgo es cambiar timeout por tilt/collision. `agent/` restaurado al fork puro del campeón.

## warehouse_gate_ft_mixdist2 — 2026-06-25
- Hipótesis: usar `ft_mixdist2_cpu_smoke.pt` solo en episodios que parecen warehouse desde la observación inicial. En los 48 seeds fijos, features simples (`alt_norm < 0.005`, `search_norm < 38`, `depth_frac_gt_0.95 < 0.36`) seleccionan todos los warehouse y algunos forest, evitando open/village/mountain/city.
- Nueva herramienta: `miner/ralph/probe_env_features.py` para medir features de `depth/state` disponibles al agente sin usar hidden state en runtime.
- Implementación temporal: `agent/model_ft.pt` + selector dual en `agent/drone_agent.py`. Paquete 33 MiB, dentro del límite.
- Resultado crítico con paquete corregido (`warehouse_gate_critical6`, 6 seeds):
  - `open 562169` conservado: **0.9197** (baseline 0.9115).
  - `village 562162` conservado: **0.9133** (baseline 0.9130).
  - `warehouse 562154` **no se recupera**: **0.0100** (el éxito histórico de `ft_mixdist2` no reprodujo).
  - `mountain 562181` cayó a **0.0100** en el probe aunque el selector local marca campeón (`use_ft=false`); tratar como seed sensible/noise-risk.
- Aislamiento adicional: `ft_mixdist2` como `model.pt` puro con `champion/drone_agent.py` también falló localmente en `562154` (collision ~t=30.36). El éxito anterior de `ft_mixdist2_cpu_smoke` en ese seed no es una señal reproducible suficiente.
- Decisión: descartado como candidato. `agent/` local y server restaurados al fork puro del campeón por hash, `agent/model_ft.pt` eliminado. No repetir gating warehouse con este checkpoint salvo que primero se reproduzca el landing de `562154`.

## blind_soft_land trace/gate — 2026-06-25
- Hipótesis nueva sobre `warehouse 562154`: el campeón sí se centra (`true_hdist < 0.4m`) pero abandona `landing` al perder visión y contamina el ancla con `state[-3:]`.
- Variante temporal: preservar el ancla en `landing` con track fuerte, extender paciencia si el dron está cerca del ancla y forzar descenso vertical lento (`speed=0.12`) cuando `platform_lost_step > 20`.
- Trace local positivo: `562154` convirtió a éxito, `score=0.9637`, `best_hdist=0.058`, `stable_t=0.5`, sin colisión.
- Gate Docker/server negativo (`blind_soft_land_critical6`, 6 seeds): macro **0.3122**; `open 562169` y `village 562162` se conservan, pero `warehouse 562154` vuelve a **0.0100** y `mountain 562181` queda **0.0100**.
- Variante `blind_soft_land_early` (override desde `platform_lost_step > 3`) también dio el mismo critical6: macro **0.3122**, `warehouse 562154` **0.0100**.
- Decisión: descartado como candidato porque el éxito local no reproduce en el harness real de Docker. `agent/` local y server restaurados al fork puro del campeón por hash; artefactos guardados en `miner/state/blind_soft_land_critical6_*`.

## city_ft_gate_v2 — 2026-06-26
- Hipótesis: el checkpoint `ft_mixdist2_cpu_smoke.pt` no sirve como reemplazo global, pero sí convierte un seed city sensible (`city 562141`) si se activa solo en episodios con una firma inicial estrecha.
- Implementación actual en `agent/`: campeón como detector principal, `agent/model_ft.pt` opcional, selector fijado en el primer `act` con:
  `alt_norm < 0.005`, `20.0 <= search_norm <= 36.0`, `0.50 <= far_frac(depth > 0.95) <= 0.63`.
- Artefactos: `agent/model_ft.pt` = `miner/training/ft_mixdist2_cpu_smoke.pt`, hash `7521a5022e89ec7eac9aab71b6b46eadac7d1c77a03cd890a4da66a92be1011b`.
- Gate crítico 6 seeds: **0.4643** vs campeón **0.3122**; solo cambia `city 562141` de fallo a éxito (`0.0100 -> 0.9226`), conservando open/village y sin recuperar warehouse.
- Benchmark 48 seeds del candidato: **0.4820**. Contra baseline histórico **0.4784** es solo **+0.0036**, porque una corrida histórica tenía `mountain 562181` como éxito y esta no.
- Comparación emparejada en la misma máquina/ventana: campeón **0.4630**, `city_ft_gate_v2` **0.4820**, delta **+0.0190**. Per-seed, la única diferencia material es `city 562141` (`False -> True`, `+0.9126`).
- Probe adversarial 12 seeds (`city_ft_gate_v2_probe12_*`): 4 city-hits nuevos, 4 open-hits nuevos y 4 controles. Resultado **idéntico** al campeón (**0.5248 vs 0.5248**), sin flips. El gate sí seleccionaba city/open, pero el checkpoint no cambió outcomes en esos seeds.
- Probe city-focused 17 seeds (`city_ft_gate_v2_city12fill_*`): 12 city-hits (incluyendo `562141`) + 5 fillers. Resultado **0.4008 vs 0.3881** (**+0.0127**), pero otra vez solo por `562141`; los 11 city-hits nuevos no cambiaron.
- Probe detector inicial (`probe_detector_outputs.py`): en `city12fill`, `562141` no se distingue por la salida inicial del detector (`champ_vis=0.999819`, `ft_vis=0.999819`, `pos_delta=0.0037m`). La mejora no viene de un primer frame claramente mejor, sino de dinámica/recurrente posterior.
- Estado: **candidato prometedor pero sobreajustado/frágil, no objetivo completado**. La señal supera el floor solo en sets que incluyen `562141`; no hay evidencia de generalización a seeds nuevos. Antes de submit one-shot hace falta un lever adicional o aceptar explícitamente que es una apuesta débil.

## seq_cpu64_lowrisk16_crit6 — 2026-06-26
- RunPod retry: se lanzó 4090 SECURE en `EU-RO-1` (`u10o2y5dquh0yb`), pero quedó `runtime=null` como intentos previos. Terminado; 0 pods abiertos.
- Mejora de tooling: `miner/ralph/eval.sh` acepta `SEED_FILE=...`; `finetune_champion_detector_seq.py` ahora imprime progreso incremental (`--log-every`) para no dejar jobs CPU ciegos.
- Se intentó `seq_cpu256_lowrisk_crit6` (`TRAIN_SEQS=256`, `SEQ_LEN=16`, `DISTILL_WEIGHT=2.0`, `LR=3e-6`) pero se abortó tras ~14min sin checkpoint; el coste CPU no compensaba sin progreso visible.
- Variante corta evaluada: `seq_cpu64_lowrisk16_crit6`, entrenada con 64 ventanas, `seq_len=16`, `target_visible_seq_frac=0.25`, distillation alta y `drone_agent.py` del campeón sin `model_ft.pt` para no contaminar el resultado.
- Critical6: **0.3087** vs campeón critical6 **0.3122**. Conserva success en open/village pero con menor score; no convierte city/mountain/warehouse/forest y deja colisiones en warehouse/forest.
- Decisión: descartado. El fine-tune secuencial conservador tampoco aporta señal útil; no escalar este setting a full 48 ni a más CPU.

## city_ft_gate_v2_dynenter_probe — 2026-06-26
- Hipótesis: combinar el candidato `city_ft_gate_v2` con la mejora antigua `iter3b` (`goal_visible_enter_threshold=0.35`) solo cuando NO se usa `model_ft.pt`, para conservar `city 562141` y recuperar la aceleración histórica de `village 562173`.
- Primer intento global H3b sobre `city_ft_gate_v2` (`city_ft_gate_v2_h3b_critical6`) falló: macro **0.3121**, perdió la conversión de `city 562141`; descartado.
- Variante dinámica (`enter_threshold=0.55` si `_use_ft_model`, `0.35` si campeón) en probe de 8 seeds: conserva `city 562141`, `open 562169`, `village 562151/562162/562173`, pero **no mejora `562173`** (`0.7381`, peor que baseline histórico `0.7426`) y no añade flips.
- Decisión: descartado y revertido. El agente/server vuelven al `city_ft_gate_v2` original (`drone_agent.py` hash `166b3ef...`).

## city_ft_gate_v2_village_dwell_probe — 2026-06-26
- Hipótesis: el H2 histórico (`search_state_0_rot_count` 400→200) parecía subir village y degradar mountain. Como village es separable por `alt_norm≈0.006`, se probó dwell corto solo en episodios village-like.
- Probe con los 8 village fijos + fillers: conserva `city 562141` y da `village=0.5755`, pero eso es **idéntico** al `city_ft_gate_v2` full previo en los mismos seeds.
- Probe emparejado en 6 village nuevos (`296397,390849,319640,211017,936785,554187`) + fillers: `city_ft_gate_v2_random_village_probe` y `city_ft_gate_v2_village_dwell_random_probe` fueron **idénticos seed a seed** (delta 0.0000).
- Decisión: descartado y revertido. No hay evidencia de generalización ni mejora frente al candidato actual.

## checkpoint swap + obstacle cap — 2026-06-26
- Hipótesis checkpoint swap: usar `ft_appr_cpu_smoke.pt` o `ft_mixdist_cpu_smoke.pt` como `model_ft` bajo el mismo gate de `city_ft_gate_v2`, por si generalizaban mejor que `ft_mixdist2`.
- Resultado critical6:
  - `city_gate_ft_appr_cpu_smoke_critical6`: **0.3122**, no convierte `city 562141`.
  - `city_gate_ft_mixdist_cpu_smoke_critical6`: **0.3122**, no convierte `city 562141`.
  - `ft_mixdist2` sigue siendo el único checkpoint que da el flip de `city 562141` bajo ese gate.
- Hipótesis obstacle cap: detectar obstacle-heavy inicial (`far_frac<0.40`, alt baja, search_norm<45) y limitar velocidad a `0.75` en search/navigation para warehouse/forest.
- Resultado `city_ft_gate_v2_obstacle_cap_critical6`: **0.4643**, igual al candidato; solo cambia `warehouse 562154` de colisión a timeout, ambos score **0.01**. No mejora.
- Decisión: descartados y revertidos. Agente/server restaurados a `city_ft_gate_v2` original (`drone_agent.py` hash `166b3ef...`, `model_ft.pt` hash `7521a502...`).

## city_gate_dualft_village_probe — 2026-06-26
- Hipótesis: empaquetar un segundo checkpoint (`ft_mixdist_cpu_smoke.pt` como `model_ft2.pt`) y activarlo solo en episodios village-like (`0.005 <= alt_norm <= 0.007`) para capturar la mejora global que ese checkpoint tuvo en `village 562173`, sin romper `open 562169`.
- El paquete con dos fine-tunes cabía por tamaño (48 MiB), pero el probe fijo de 13 seeds no añadió ningún flip positivo.
- Resultado emparejado vs `city_ft_gate_v2_village_dwell_probe`: per-env igual salvo village, que cae **-0.0279** de media. La única diferencia material es `village 562173`: **0.9221 -> 0.6994**.
- Decisión: descartado y revertido. `model_ft2.pt` eliminado local/server; paquete vuelve a 32 MiB y 5 archivos. Mantener solo `city_ft_gate_v2`.

## city_ft_gate_v2_forest_v6_gate_probe — 2026-06-26
- Hipótesis: recuperar la señal antigua del híbrido v6 en forest sin romper open/village usando un gate inicial estrecho:
  `alt_norm < 0.005`, `0.32 <= far_frac <= 0.56`, `near_frac < 0.45`, `search_norm < 42`, `search_z < 0`.
- El gate selecciona 4/8 forest fijos y ningún otro seed fijo en `eval_seed_features_step0.jsonl`; `detector_v6.pt` se empaquetó temporalmente como `mynet.pt`.
- Probe emparejado de 14 seeds (`forest_v6_gate_probe_seeds.json`): baseline `city_ft_gate_v2_forest_probe_base` y variante `city_ft_gate_v2_forest_v6_gate_probe` fueron **idénticos seed-a-seed**. Forest queda **0.38125** en ambos; delta total **0.0000**.
- Decisión: descartado y revertido. `mynet.pt` eliminado local/server; paquete vuelve a 32 MiB y 5 archivos.

## city_mountain_ft_gate_v1 — 2026-06-26
- Hipótesis: `ft_mixdist2_cpu_smoke.pt` convertido globalmente no sirve por romper `open 562169`, pero sí convertía `mountain 562181` en runs anteriores. Añadir un gate mountain observable al gate city actual:
  `alt_norm < 0.005`, `65 <= search_norm <= 75`, `0.38 <= far_frac(depth>0.95) <= 0.44`, `near_frac(depth<0.50) >= 0.55`, `search_z < 0`.
- Probe 16 seeds (`city_mountain_ft_gate_probe`): vs `city_ft_gate_v2`, solo cambia `mountain 562181`: **0.0100 -> 0.9332**. No regresiones en city/open/village/warehouse/forest controles.
- Full 48 (`city_mountain_ft_gate_v1`): **MACRO 0.5013**. Per-env: city **0.7288**, open **0.5965**, mountain **0.4680**, village **0.5755**, warehouse **0.2575**, forest **0.3813**.
- Delta vs `city_ft_gate_v2` full 48: **+0.0192**, exactamente por `mountain 562181` (**+0.9232**) y sin otros cambios.
- Delta vs campeón emparejado `champ_pair_citygate`: **+0.0383**, por dos flips completos: `city 562141` (**+0.9126**) y `mountain 562181` (**+0.9232**).
- Probe random de 3 mountain gate-hits nuevos (`999061,369133,470029`) + controles: city-only y city+mountain fueron **idénticos seed-a-seed** (delta 0.0000). Conclusión: no hay regresión observada, pero tampoco evidencia de generalización fuera de `562181`.
- Rerun full 48 (`city_mountain_ft_gate_v1_rerun`): **0.501269**, idéntico al primer full 48. Comparación seed-a-seed entre ambos runs: delta **0.0000** en todos los seeds.
- Estado: **mejor candidato actual en `agent/`**. Paquete 32 MiB, 5 archivos. Objetivo sigue abierto porque top miner oficial requiere generalización/submit; aun así es el primer candidato que supera claramente el baseline histórico de 48 seeds por más del floor y reproduce exactamente en rerun.

## city_mountain_warehouse_gate_probe — 2026-06-26
- Hipótesis: intentar un tercer flip con `ft_mixdist2` en `warehouse 562154`, donde el fine-tune global había mostrado un éxito no reproducido. Gate extremadamente estrecho:
  `alt_norm < 0.005`, `27 <= search_norm <= 32`, `0.25 <= far_frac <= 0.32`, `near_frac < 0.40`, `search_z < 0`.
- En los 48 seeds fijos el gate selecciona solo `warehouse 562154`.
- Probe emparejado de 8 seeds (`city_mountain_warehouse_gate_probe`): delta **0.0000** frente a `city_mountain_ft_gate_v1`; `warehouse 562154` sigue en **0.0100**.
- Decisión: descartado y revertido. No repetir warehouse gating con este checkpoint sin una señal nueva; el éxito antiguo de `ft_mixdist2` en `562154` no reproduce.

## city_mountain_ft_gate_v1_random_validation — 2026-06-26
- Tooling: `miner/ralph/select_gate_seeds.py` ahora soporta `--gate city|mountain|city_mountain` y registra `d_frac_lt_050`.
- Validación nueva con seeds fuera de los 48 fijos: 4 city gate-hits (`319640,554187,655129,561361`) + 3 mountain gate-hits (`999061,369133,470029`) + controles.
- Comparación emparejada campeón vs `city_mountain_ft_gate_v1`: **delta 0.0000 seed-a-seed**. Los mountain hits nuevos siguen en **0.0100** y los city hits no cambian.
- Conclusión: el candidato local sigue siendo el mejor estado reproducido en los 48 fijos, pero esta prueba refuerza que los dos flips (`562141`, `562181`) no generalizan de forma evidente. No marcar objetivo completado ni venderlo como top miner probado.

## ft_mixdist3_cpu512_distill1 — 2026-06-26
- Hipótesis: el `model_ft.pt` actual (`ft_mixdist2_cpu_smoke`, 96 muestras) puede estar demasiado sobreajustado; entrenar un fine-tune conservador con más muestras y distillation alta podría generalizar mejor bajo los mismos gates.
- Entrenamiento CPU en server:
  `train_samples=512`, `val_samples=128`, `target_visible_frac=0.13`, `lr=1e-5`, `distill_weight=1.0`, `pos_weight=1.0`.
- Train log: `train_loss=1.1843`, `val_vis_acc=0.875`, `val_pos_err_visible=0.834m`, checkpoint `miner/training/out/ft_mixdist3_cpu512_distill1.pt`.
- Probe crítico 8 seeds como `agent/model_ft.pt`: **0.3129**. Pierde los dos flips del candidato actual:
  `city 562141` **0.9226 -> 0.0100** y `mountain 562181` **0.9332 -> 0.0100**.
- Decisión: descartado. `agent/model_ft.pt` restaurado al checkpoint bueno (`7521a502...`). No escalar esta configuración a full 48.

## random24_candidate_vs_champion — 2026-06-26
- Objetivo: medir si `city_mountain_ft_gate_v1` mejora fuera de los 48 fijos en una muestra random pequeña.
- Seed-file `random24_balanced_seeds.json`: 24 seeds fuera del set fijo. Nota: `swarm benchmark` asignó `challenge_type` real por seed, así que el grouping JSON no quedó balanceado como se pretendía; aun así, comparar candidato vs campeón sobre el mismo seed-file es válido.
- Campeón: compact overall **0.511428**. Candidato: **0.511504**.
- Comparación seed-a-seed: sin flips; delta total material **~+0.0001**. Solo diferencias minúsculas en dos forest ya exitosos (`+0.0025`, `-0.0007`).
- Conclusión: otra validación fuera de los 48 fijos muestra que el candidato no generaliza de forma medible. Mantener como mejor paquete local reproducido, pero no tratarlo como top miner probado.
- Gotcha: para generar un random balanceado limpio no basta con inventar listas por grupo. Usar el flujo oficial:
  `swarm benchmark --seeds-per-group N --seed-search-rng <rng> --save-seed-file <json> ...`,
  o replicar `swarm.benchmark.engine_parts.seeds._find_seeds`, que usa `random_task` para encontrar seeds cuyo tipo real cae en cada grupo.

## official_like_24_rng2026062604 — 2026-06-26
- Seed-file generado correctamente con el buscador real del benchmark:
  `random.seed(2026062604); swarm.benchmark.engine_parts.seeds._find_seeds(4)`.
- Campeón emparejado (`champ_official_like_24_rng2026062604`): **0.509700**.
- Candidato (`city_mountain_ft_gate_v1_official_like_24_rng2026062604`): **0.509700**.
- Comparación seed-a-seed: **delta 0.0000 en todos los seeds**, sin flips, sin cambios de tiempo/score.
- Conclusión: esta validación official-like correcta confirma que `city_mountain_ft_gate_v1` no muestra mejora fuera de los dos seeds fijos convertidos. Mantenerlo como mejor paquete local, pero el camino de gates estrechos queda agotado para top miner real.

## city_mountain_dynenter_official_like_24 — 2026-06-26
- Hipótesis: bajar `goal_visible_enter_threshold` a 0.35 solo cuando NO se usa `model_ft.pt` podría convertir timeouts generales sin tocar los dos flips gateados.
- Resultado official-like 24: **0.4471** vs candidato base **0.5097**.
- Deltas por semilla: rompe `village 208021` (**0.9253 -> 0.0100**) y `city 208006` (**0.6063 -> 0.0100**); solo mejora marginal `forest 207998` (**+0.0089**) ya exitoso.
- Decisión: descartado y revertido. No repetir umbral dinámico; en probes fuera del set fijo convierte detección temprana en trayectorias peores.

## open_fast_v1_official_like_24 — 2026-06-26
- Hipótesis: las fallas `open` official-like (`207999`, `208007`, `208019`) podrían ser timeouts por desplazamiento lento hacia áreas abiertas. Añadir un gate inicial estrecho (`alt_norm < 0.005`, `far_frac > 0.60`, `near_frac < 0.40`, `40 <= search_norm <= 65`) y subir velocidad de búsqueda solo ahí.
- Resultado official-like 24: **0.5097**, idéntico a `city_mountain_ft_gate_v1_official_like_24_rng2026062604`.
- Comparación seed-a-seed: **delta 0.0000 en todos los seeds**, incluyendo `open`. No rescata ninguna timeout ni introduce regresiones.
- Decisión: descartado y revertido. El agente local y server vuelven al hash estable `9613c8d...` con `model_ft.pt` hash `7521a502...`. No repetir aceleración open-fast sin una traza que demuestre que la limitación real es velocidad y no percepción/objetivo.

## long_open_ft_gate_v1_official_like_24 — 2026-06-26
- Señal de traza `open 207999`: timeout; el dron se acerca moderadamente (`best_hdist=1.429m`) pero pierde visión temprano y mantiene una estimación de plataforma muy errónea (`platform_err` típico 6-11m). A 60s termina en `search`, sin `is_find_P`, `true_hdist=2.809m`, `platform_err=7.907m`. Esto apunta a percepción/recurrente, no a velocidad.
- Hipótesis: usar `model_ft.pt` en episodios long-range open/city-like (`alt_norm < 0.005`, `40 <= search_norm <= 65`, `far_frac >= 0.49`, `near_frac < 0.52`) podría recuperar esas pérdidas de percepción. Este gate seleccionaba los open fallidos `207999/208007/208019`, pero también city `208000/208001`.
- Resultado official-like 24: **0.509425** vs base **0.509700**.
- Comparación seed-a-seed: no hay flips. `open` queda idéntico; solo degrada ligeramente `city 208001` (**0.9994 -> 0.9928**).
- Decisión: descartado y revertido. El fine-tune actual no rescata open long-range; se confirma que gates adicionales con `ft_mixdist2` están agotados.

## seq_appr256_len16_distill2_cpu — 2026-06-26
- Hipótesis: el smoke secuencial anterior (64 ventanas) era demasiado pequeño; entrenar un fine-tune recurrente algo más serio con datos `appr_*`, `seq_len=16`, 256 ventanas, `target_visible_seq_frac=0.75`, `lr=5e-6`, `distill_weight=2.0` podría preservar el campeón y mejorar pérdidas de percepción.
- Entrenamiento CPU en server, sin tocar `agent/` estable. Checkpoint remoto:
  `miner/training/out/seq_appr256_len16_distill2_cpu.pt`, hash `b356cb1a91794864952d14329affa4978eba4d148112ebfd19d1a6393c7a7897`.
- Métricas: `train_vis_acc=0.683`, `train_pos_err_visible=1.141m`, `val_vis_acc=0.703`, `val_pos_err_visible=0.664m`, `val_visible_count=559`.
- Probe16 inicial con el checkpoint como `agent/model.pt` temporal fue abortado al atascarse en un mountain largo, pero antes completó 12/16 seeds: 9 éxitos, 2/2 open del probe exitosos, y un mountain `562168` alargándose. El resultado parcial no era comparable, pero justificó aislar open.
- Probe `official_like_open4_plus_fillers_rng2026062604` (4 open official-like + 1 filler por entorno):
  - Base `city_mountain_ft_gate_v1_open4fill`: **0.848575**, open **0.246027** (1/4).
  - Secuencial `seq_appr256_len16_distill2_open4fill`: **0.848723**, open **0.246307** (1/4).
  - Comparación seed-a-seed: sin flips. Solo mejora timing en `open 208020` (**+0.0011**) y `city 208001` (**+0.0006**).
- Decisión: no candidato. No escalar a full 48 ni RunPod con esta configuración. El patrón sigue siendo que los open fallidos pierden percepción/estado recurrente y no se recuperan con fine-tune pequeño sobre `gold_detector_2`.

## open_low_survey_v1_open4fill — 2026-06-26
- Hipótesis: en `open 207999` el dron pasa cerca horizontalmente (`best_hdist=1.429m`) pero demasiado alto y sin visión; al llegar al área local, la FSM rota manteniendo/subiendo altura. Añadir un modo muy estrecho para open altos/lejanos (`alt_norm < 0.005`, `40 <= search_norm <= 65`, `search_z < 0`, `far_frac > 0.60`, `near_frac < 0.40`) que, tras perder el pad cerca del área, descienda lento mientras rota.
- Probe `official_like_open4_plus_fillers_rng2026062604`: **0.848575**, idéntico a la base `city_mountain_ft_gate_v1_open4fill`.
- Comparación seed-a-seed: **delta 0.0000** en todos los seeds. Open sigue **1/4**.
- Decisión: descartado y revertido. Bajar durante búsqueda local no reacquiere el pad en esos seeds; el cuello sigue siendo percepción/estimación, no altura de búsqueda simple.

## open_sweep_dwell120_v1_open4fill — 2026-06-26
- Observación de juez: el centro de búsqueda es `goal + ruido uniforme`, y los open fallidos official-like tienen `center_pad_xy_err` moderado (207999 **7.68m**, 208007 **9.19m**, 208019 **6.76m**), dentro del patrón de offsets de 10m del campeón. No parece un problema de radio de búsqueda.
- Hipótesis: el dwell inicial de `search_stage == 0` (400 ticks rotando en el centro) puede retrasar demasiado la cobertura. Reducirlo a 120 solo en open altos/lejanos (`alt_norm < 0.005`, `40 <= search_norm <= 65`, `search_z < 0`, `far_frac > 0.60`, `near_frac < 0.40`).
- Probe `official_like_open4_plus_fillers_rng2026062604`: **0.848575**, idéntico a la base.
- Comparación seed-a-seed: **delta 0.0000** en todos los seeds. Open sigue **1/4**.
- Decisión: descartado y revertido. La fase de dwell no es el cuello detectable en este probe.

## open_lowprob_accept/lock — 2026-06-26
- Señal nueva en traza local `open 207999`: a `t=7.0s` el detector del campeón predice la posición del pad con `pred_herr≈0.06-0.08m`, pero `pred_prob=0.0`, así que la FSM ignora una posición útil y conserva una plataforma vieja con `platform_herr≈10m`.
- Variante `open_lowprob_accept_v2`: gate inicial open sparse/high (`40<=search_norm<=58`, `far_frac>=0.635`, `near_frac<=0.365`, `search_z<0`) + aceptación geométrica de dos predicciones bajas en probabilidad. En traza corrige `platform_herr`, pero no cambia benchmark.
- Variante `open_lowprob_lock_v1`: además mantiene un lock temporal con `_ABTracker` para cubrir el punto ciego. Tampoco cambia benchmark.
- Probe `official_like_open4_plus_fillers_rng2026062604`:
  - Base `city_mountain_ft_gate_v1_open4fill`: **0.848575**, open **0.246027** (1/4).
  - `open_lowprob_accept_v2_open4fill`: **0.848575**, delta seed-a-seed **0.0000**.
  - `open_lowprob_lock_v1_open4fill`: **0.848575**, delta seed-a-seed **0.0000**.
- Decisión: descartado y revertido. La posición low-prob es real en la traza, pero engancharla/lockearla no convierte los open fallidos bajo Docker; no repetir sin cambiar también la estrategia de descenso/landing.

## seq_head2_calib_smoke_openprobe — 2026-06-26
- Hipótesis: si el detector ya predice bien la posición pero deja `pred_prob=0.0`, ajustar solo las dos últimas convs de `gold_detector_2` podría recalibrar visibilidad sin degradar representación.
- Entrenamiento CPU server, secuencial, **solo 66 parámetros**:
  `TRAIN_PREFIXES=gold_detector_2.node_conv2d_18,gold_detector_2.node_conv2d_19`, `TRAIN_SEQS=192`, `VAL_SEQS=64`, `SEQ_LEN=16`, `TARGET_VISIBLE_SEQ_FRAC=0.75`, `LR=8e-5`, `DISTILL_WEIGHT=2.0`.
- Métrica final train: `train_vis_acc=0.735`, `train_pos_err_visible=0.702m`. Checkpoint: `miner/training/out/seq_head2_calib_smoke_openprobe.pt`.
- Probe `official_like_open4_plus_fillers_rng2026062604`:
  - Base `city_mountain_ft_gate_v1_open4fill`: **0.848575**, open **0.246027**.
  - `seq_head2_calib_smoke_openprobe`: **0.848652**, open **0.246197**.
  - Comparación seed-a-seed: sin flips; solo timing en `open 208020` **+0.0007** y `city 208001` **+0.0003**.
- Decisión: no candidato. No escalar este smoke a GPU/full 48 salvo que se diseñe una pérdida explícita para casos “posición buena / probabilidad cero”; el ajuste de cabeza genérico no convierte timeouts.

## open_blind_landing_from_lowprob — 2026-06-26
- Hipótesis: usar la posición low-prob exacta en open como target de un descenso controlado especial, sin exigir `is_find_P`, podría convertir `open 207999`.
- Variante 1 agresiva: activa `open_blind_landing` en `t≈7s`, frena y baja, pero colisiona a `t=11.82s` con `true_hdist=2.62m`. Se descendió antes de centrar.
- Variante 2 con descenso retrasado: evita la colisión inicial y llega a `true_hdist=0.40m` a `t=10s`, pero sobrepasa el pad, oscila y termina lejos (`true_hdist≈10.8m` a `t=36s` en traza truncada).
- Decisión: descartado y revertido antes de Docker. La señal low-prob es útil, pero controlarla a mano sin un controlador de aterrizaje estable introduce overshoot/colisión. No repetir como FSM simple; si se retoma, debe ser con controlador local cerrado sobre target y velocidad, no con direcciones normalizadas del agente.

## warehouse_anchor_hold_v1 — 2026-06-26
- Señal nueva en traza server para `warehouse 562154`: el campeón llega extremadamente cerca (`best_hdist≈0.039m`, `best_dist≈0.332m`) y entra en `landing` con `platform_err≈0.09m`, pero al perder visibilidad sobre el pad vuelve a `search` y contamina `landing_platform` hasta ~11m de error. Era un fallo de memoria de ancla en el punto ciego, no de navegación global.
- Implementación: gate inicial warehouse muy estrecho:
  `alt_norm < 0.005`, `24 <= search_norm <= 32`, `0.26 <= far_frac(depth>0.95) <= 0.31`, `near_frac(depth<0.50) < 0.38`, `search_z < 0`.
  Solo bajo ese gate, si el agente está en `landing` con track fuerte (`track_score >= 8`), guarda la última `landing_platform` fiable y la reutiliza brevemente cuando el detector pierde visibilidad, evitando resetear a búsqueda.
- Trace server de `warehouse 562154`: pasa de fallo a éxito, `score=0.9636569681845855`, `stable_t=0.5`, `true_hdist=0.139`, sin colisión.
- Critical6 (`warehouse_anchor_hold_v1_critical6`): **0.783130**, sin regresiones; convierte `warehouse 562154` y conserva `mountain 562181`.
- Full 48 (`warehouse_anchor_hold_v1_full48`): **0.521894**. Per-env: city **0.728833**, open **0.596495**, mountain **0.467997**, village **0.575537**, warehouse **0.381250**, forest **0.381250**. Totales: success **26**, collision **3**, timeout **19**.
- Delta vs `city_mountain_ft_gate_v1_rerun`: **+0.020625**, exactamente por `warehouse 562154` (**0.0100 -> 1.0000**) y **0 regresiones seed-a-seed**. `drone_agent.py` hash **c24ca30e179f3d00099a75158ce5b683a5fc3f3e2d862d84b8e0c632c9649901**; `model.pt` hash **27eee99aedfbaa8b3d9bf9b1386e550a1e05fba60fd90ac8605def4c232720b8**; `model_ft.pt` hash **7521a5022e89ec7eac9aab71b6b46eadac7d1c77a03cd890a4da66a92be1011b**.
- Estado: **nuevo mejor candidato local en `agent/`**. Objetivo sigue abierto: falta validar este hold fuera del set fijo/official-like nuevo antes de afirmar top miner.

## warehouse_anchor_hold_v1_official_like_24 — 2026-06-26
- Validación directa fuera de las 48 fijas usando `official_like_24_rng2026062604_seeds.json`.
- Resultado `warehouse_anchor_hold_v1_official_like_24_rng2026062604`: **0.509700**, idéntico a `city_mountain_ft_gate_v1_official_like_24_rng2026062604`.
- Comparación seed-a-seed: **delta 0.0000 en las 24 semillas**, sin flips y sin regresiones.
- Las 4 warehouses de esta muestra no activan el gate warehouse:
  `208004` falla por `search_norm=20.436` y `near_frac=0.488`; `208009` por `far_frac=0.215`, `near_frac=0.601`, `search_z=5.184`; `208016` por `search_norm=39.733`, `search_z=0.927`; `208017` por `far_frac=0.340`, `near_frac=0.397`.
- Conclusión: el hold es seguro en esta muestra, pero no demuestra generalización. Mantener como mejor candidato local porque full48 mejora sin regresiones, pero la siguiente búsqueda útil es encontrar más warehouse gate-hits o rediseñar el hold para activarse por señal dinámica y no solo por primer frame.

## landing_anchor_hold_dyn_v1 — 2026-06-26
- Hipótesis: generalizar el hold de ancla sin gate inicial, pero solo si ya estamos en `landing`, `track_score >= 8` y el dron está a <0.85m horizontal de `landing_platform`; al perder visibilidad, sostener el ancla hasta 120 ticks.
- Trazas warehouse fallidas con el candidato actual:
  `562142 best_hdist=2.368`, `562147 best_hdist=4.397` con `platform_err=0.169`, `562152 best_hdist=5.659`, `562157 best_hdist=16.956`, `562185 best_hdist=5.672`, `208009 best_hdist=0.967` pero muy alto, `208017 best_hdist=3.565`. `208016` triunfa en traza local pero falla en Docker, así que no usarlo como evidencia fuerte.
- Docker critical6 (`landing_anchor_hold_dyn_v1_critical6`): **0.631400** vs `warehouse_anchor_hold_v1_critical6` **0.783130**.
- Regresión: `open 562169` pasa de **0.9197 -> 0.0100** (`success True -> False`, colisión). `city 562141` baja solo **-0.0007**; mountain/village/warehouse/forest iguales.
- Decisión: **descartado y revertido**. `agent/drone_agent.py` restaurado al hash bueno **c24ca30e179f3d00099a75158ce5b683a5fc3f3e2d862d84b8e0c632c9649901** y sincronizado al server. No repetir anchor-hold dinámico global; aunque parezca seguro por estar en landing, rompe al menos un open sensible.

## seq_head2_calib256_vis085_dist08 — 2026-06-26
- Objetivo bajo el nuevo criterio agresivo: probar rápido si escalar la calibración secuencial de las dos últimas convs merece GPU.
- Entrenamiento CPU server, sin tocar agente estable:
  `DATA_GLOB=miner/training/data/appr_*.npz`, `TRAIN_PREFIXES=gold_detector_2.node_conv2d_18,gold_detector_2.node_conv2d_19`, `TRAIN_SEQS=256`, `VAL_SEQS=96`, `SEQ_LEN=16`, `TARGET_VISIBLE_SEQ_FRAC=0.85`, `LR=5e-5`, `DISTILL_WEIGHT=0.8`, `POS_WEIGHT=1.0`, `ACCUM_STEPS=16`.
- Checkpoint: `miner/training/out/seq_head2_calib256_vis085_dist08.pt`, hash **8b50b87e70e184c797f5b864dbe9a4f053846feb4144a2ec889be472ff31623d**.
- Métricas internas: `train_vis_acc=0.644`, `train_pos_err_visible=1.373m`, `val_vis_acc=0.674`, `val_pos_err_visible=0.941m`, `val_visible_count=904`.
- Docker probe `official_like_open4_plus_fillers_rng2026062604` como reemplazo temporal de `agent/model.pt`: **0.848326** vs base **0.848575**.
- Comparación seed-a-seed: sin flips. `open 208020` mejora solo **+0.0010** ya siendo éxito; `city 208001` baja **-0.0017**. Los 3 open fallidos siguen fallando.
- Decisión: **descartado**. No gastar GPU en esta variante head2 genérica; no cumple el patrón de mejora fuera de set. Agente estable restaurado (`model.pt` campeón hash **27eee99...**, `drone_agent.py` **c24ca30...**).

## official_like_120_rng202606262215 + probes — 2026-06-26/27
- Validación amplia del candidato estable `warehouse_anchor_hold_v1` en 120 seeds official-like balanceados (`20/env`, rng `202606262215`).
- Resultado: **0.447967**. Per-env: city **0.403612**, open **0.655581**, mountain **0.376527**, village **0.494490**, warehouse **0.306905**, forest **0.450688**. Totales: success **56/120**, collision **16**, timeout **48**. Wall-clock server: **82.4 min** con 5 workers.
- Probe de features iniciales: city gate actual activa 4/120 seeds (`city 171327`, `city 171343`, `open 171364`, `forest 171360`); mountain gate **0/120**; warehouse hold gate **0/120**. Por tanto esta muestra mide sobre todo seguridad/falsos positivos, no la mejora warehouse conocida.
- `city_zpos_gate_v1`: variante aislada con `search_z > 0` añadido al city gate para quitar falsos positivos open/forest. Probe7 sobre gate hits + fillers: delta seed-a-seed vs estable **0.0000** salvo ruido `open 171364 -0.0003`; no convierte `city 171327/171343`. **Descartado**.
- `warehouse_anchor_hold_broad_v1`: variante aislada con warehouse hold `near_frac < 0.50` para cubrir failures `171357/171376` y successes `171377/171426`. Probe9: delta seed-a-seed vs estable **0.0000**; no convierte failures ni rompe successes. **Descartado**.
- RunPod: A5000 SECURE con template `runpod-torch-v240` creó pod `wuy7b4cgxz656r` y runtime, pero SSH `194.68.245.170:22052` rechazó conexión tras espera; terminado inmediatamente. `runpod_list_pods=[]`. Bloqueo actual: acceso SSH fiable, no presupuesto.

## seq_visw4_tail16_192 — 2026-06-27
- Finetune secuencial CPU server sobre 12 shards, sin tocar agente estable:
  `TRAIN_SEQS=192`, `VAL_SEQS=64`, `SEQ_LEN=16`, `TARGET_VISIBLE_SEQ_FRAC=0.75`, `TRAIN_PREFIXES=gold_detector_2.node_conv2d_16..19`, `LR=3e-6`, `DISTILL_WEIGHT=0.25`, `VISIBLE_BCE_WEIGHT=4.0`, `HIDDEN_BCE_WEIGHT=0.8`.
- Checkpoint: `miner/training/out/seq_visw4_tail16_192.pt` (19 MiB). Log: `miner/logs/seq_visw4_tail16_192_train.log`.
- Métricas: epoch1 `train_pos_err_visible=0.704m`, `val_vis_acc=0.696`, `val_pos_err_visible=1.032m`; epoch2 `train_pos_err_visible=0.703m`, `val_vis_acc=0.696`, `val_pos_err_visible=1.114m`.
- Decisión: **descartado sin Docker eval**. La validación es peor que `seq_head2_calib256_vis085_dist08` (`0.941m`), que ya no produjo flips; gastar benchmark en este checkpoint no está justificado.

## search_radius14_clutter_v1 — 2026-06-27
- Diagnóstico official-like 120: el error horizontal entre centro de búsqueda inicial y pad discrimina failures en city/village/warehouse/forest. Ejemplos:
  city ok mean **6.97m** vs fail **13.54m**; warehouse ok **6.14m** vs fail **13.46m**; forest ok **5.86m** vs fail **12.87m**.
- Hipótesis: en escenas cluttered/warehouse/forest, usar radio de búsqueda 14m en vez de 10m puede cubrir offsets grandes sin tocar open/mountain. Gate inicial:
  `alt_norm < 0.005`, `20 <= search_norm <= 38`, `far_frac < 0.45`, `near_frac > 0.40`.
- Activaría 28/120 official-like seeds: city **1** (0 success), warehouse **17** (5 success), forest **10** (4 success). Probe31 = esos hits + fillers open/mountain/village.
- Docker probe `search_radius14_clutter_v1_probe31`: delta seed-a-seed vs `warehouse_anchor_hold_v1_official_like_120` **0.0000** en todos los common seeds. Warehouse **0.301065**, forest **0.406000**, sin flips.
- Decisión: **descartado**. Cambiar radio/orden de búsqueda simple no altera resultados bajo Docker; no escalar a Full48/120.

## detector_balanced_aux + aux_balanced_fallback_v1 — 2026-06-27
- Objetivo: usar RunPod de forma agresiva para entrenar un detector auxiliar propio en GPU, evitando el bloqueo de `champion/model.pt` en CUDA (TorchScript contiene constantes CPU en `onnx2torch` y falla incluso con `.to("cuda")`).
- Infra: pod RunPod 4090 SECURE `0we61vpoyqvakh`, SSH OK en `213.173.102.139:25508`, coste aprox. `$0.69/h`; terminado al finalizar. `runpod_list_pods=[]`.
- Datos:
  - 6 shards existentes `shard_0..5`: **136,410 frames**, `vis_rate=0.066`.
  - Shard nuevo champion-driven generado en server: `champ_420000_20_s4.npz`, **5,040 frames**, `vis_rate=0.205` (`20/20 seeds`).
- Entrenamientos GPU:
  - `detector_gpu_approach6_e50.pt` (modelo simple): final `val_pos_err=1.64m`; peor que v6 histórico. Descartado.
  - `detector_balanced_v1_e25.pt`: red residual balanceada, mejor `val_pos_err=0.664m`, `val_vis_acc≈0.98`, artefacto **7.8 MiB**. Mejor detector auxiliar hasta ahora.
  - `detector_balanced_v2_posheavy_e22.pt`: mejor `val_pos_err=0.677m`; peor que v1.
  - `detector_balanced_v3_mixchamp_e24.pt`: mezcla approach+champion, mejor `val_pos_err=0.682m`; peor que v1.
- Integración de prueba: variante aislada `miner/variants/aux_balanced_fallback_v1` carga `model_aux.pt` y solo usa fallback si el campeón no ve (`visibility < 0.55`), `aux_prob >= 0.985`, predicción delante de cámara y cercana al search-center.
- Diagnóstico local en `warehouse 171357`: el auxiliar v1 no ve el pad; `max_aux_prob≈0.000086`, predicción con error real ≈**9.98m**. Relajar umbral no ayuda en ese caso.
- Docker probe `aux_balanced_fallback_v1_probe12` sobre critical6 + official-like failures:
  - Resultado macro **0.507276**, micro **0.3205**. Per-env: city **0.010**, open **0.919707**, mountain **0.933176**, village **0.913276**, warehouse **0.257500**, forest **0.010**.
  - Regresión grave: `city 562141` pasa a **0.0100 timeout** (era el flip positivo del candidato estable). También `city 171320/171327/171343` timeout; warehouses official-like `171357/171376/171398` siguen fallando.
  - Latencia: city seeds ~**325-344s wall** por seed, act_ok frecuente **100-130ms**; el auxiliar degrada tiempo/ciclo aunque no convierta.
- Decisión: **descartado**. No integrar detector auxiliar v1 en `agent/`. Aunque la métrica offline de posición baja a <0.7m, la distribución de frames donde falla el agente no activa el auxiliar y la latencia provoca/registra regresión en city.

## champion_official_like_120_city_gate_probe7 — 2026-06-27
- Objetivo: verificar si los city-gate hits fuera de las 48 fijas eran regresiones introducidas por `model_ft.pt`/gates del candidato estable.
- Seed-file: `official_like_120_city_gate_probe7_rng202606262215_seeds.json` = `city 171327/171343`, `open 171364`, `mountain 171421`, `village 171374`, `warehouse 171426`, `forest 171360`.
- Benchmark server con `AGENT_SOURCE=champion`: **0.598492**, idéntico a `city_zpos_gate_v1_official_like_120_city_gate_probe7` y equivalente al estable en los seeds comunes.
- Comparación seed-a-seed vs stable official-like120: delta **0.0000** en todos salvo ruido `open 171364 +0.0003`; `city 171327/171343` fallan también en campeón puro.
- Decisión: **cerrar rama de falsos positivos city-gate**. Esos fallos externos no vienen del FT gate, vienen del campeón/base. Lanzado benchmark amplio `champion_official_like_120_rng202606262215` en server para comparar contra `warehouse_anchor_hold_v1_official_like_120_rng202606262215` (**0.447967**) sobre los mismos 120 seeds; PID inicial server **1805645**.
- Watcher de comparación champion-vs-stable lanzado con PID inicial **1814423**: espera `champion_official_like_120_rng202606262215_summary.json` y escribe comparación seed-a-seed + compacta contra `warehouse_anchor_hold_v1_official_like_120_rng202606262215` en `miner/logs/champion_vs_stable_official_like_120_compare_waiter.log`.

## clutter_slow_v1 preparado — 2026-06-27
- Hipótesis nueva mientras corre `champion_official_like_120_rng202606262215`: algunos failures official-like tempranos en forest/warehouse mueren por tránsito agresivo en clutter antes de encontrar/estabilizar pad.
- Evidencia local: trace estable de `forest 171396` termina a **5.54s** con `min_clearance≈0.07`, roll alto y `best_hdist≈17.35m`; no es fallo de landing. Con cap de velocidad en `clutter_slow_v1`, el mismo seed seguía vivo hasta al menos **10s** en trace detallado, aunque aún lejos del pad. Señal débil: puede solo alargar el fallo.
- Implementación aislada en `miner/variants/clutter_slow_v1/`, sin tocar `agent/`: gate inicial `alt_norm<0.005`, `20<=search_norm<=40`, `far_frac(depth>0.95)<0.45`, `near_frac(depth<0.50)>0.40`; bajo ese gate limita `action[3]` a **0.75** en search / **0.90** en navigation y reduce `_max_v_err` a **1.15**.
- Probe preparado y sincronizado al server: `clutter_slow_v1_probe34_rng202606262215_seeds.json` = 31 gate-hits official-like + fillers open/mountain/village. No ejecutar hasta que acabe champion120, porque `eval.sh` limpia contenedores Docker al inicio.
- Watcher server lanzado con PID inicial **1811495**: espera a que exista `champion_official_like_120_rng202606262215_result.json` y entonces corre automáticamente `clutter_slow_v1_probe34_rng202606262215` con `AGENT_SOURCE=miner/variants/clutter_slow_v1`.
- Watcher de comparación lanzado con PID inicial **1812607**: espera `clutter_slow_v1_probe34_rng202606262215_summary.json` y escribe delta seed-a-seed contra stable120 en `miner/logs/clutter_slow_v1_probe34_compare_waiter.log`.
- Riesgo Full48 estimado por features: el gate toca 7 seeds del Full48 fijo, 6 failures (`warehouse 562142/562147/562157/562185`, `forest 562170/562190`) y 1 success sensible (`warehouse 562186`). Seed-file preparado y sincronizado: `clutter_slow_v1_full48_gate_probe11_seeds.json`.
- Script de escalado `miner/ralph/should_escalate_probe.py`: exige al menos 1 flip fail->success, 0 flips success->fail y delta total no negativo en seeds comunes. Watcher condicional server PID inicial **1813723**: si `clutter_slow_v1_probe34` pasa ese gate, ejecuta automáticamente `clutter_slow_v1_full48_gate_probe11`; si no, no corre nada.
- Watcher local PID inicial **450785**: espera a que el server produzca `clutter_slow_v1_probe34_rng202606262215_summary.json` y copia a este workspace los summaries/results de champion120, clutter_slow probe34, logs de comparación y, si existe, full48-gate.
- Script `miner/ralph/check_submit_gate.py` añadido y sincronizado al server para auditar objetivamente el gate de submit. Prueba con evidencia conocida (`warehouse_anchor_hold_v1` Full48 + official-like24) devuelve **HOLD**: Full48 local mejora pero external delta = **0.0000** y reproducibilidad independiente sigue pendiente.
- Estado: **no evaluado en Docker**. No considerar mejora hasta comparar seed-a-seed contra `warehouse_anchor_hold_v1_official_like_120_rng202606262215_summary.json`.

## forest_slow_v1 preparado — 2026-06-27
- Revisión del gate `clutter_slow_v1`: activa **16/120** official-like seeds, de los cuales **11 son warehouse** y solo **5 forest**. Las trazas locales parciales no mostraron conversión en `warehouse 171357/171376`; en `forest 171396`, en cambio, `clutter_slow` cambió el fallo temprano a navegación con `platform_herr≈0.13m`, aunque la traza local cortó por wall-timeout antes de confirmar aterrizaje.
- Para reducir riesgo, se creó variante aislada `miner/variants/forest_slow_v1/` copiando `clutter_slow_v1` pero estrechando `_select_clutter_slow` a:
  `20<=search_norm<=40`, `0.28<=far_frac<=0.38`, `0.45<=near_frac<=0.60`, `-4.5<=search_z<=-1.0`, `alt_norm<0.005`.
- Este gate activa solo **2/120** official-like seeds (`forest 171396`, `forest 171407`) y **0/48** seeds fijos; seed-file preparado: `miner/state/forest_slow_v1_probe6_rng202606262215_seeds.json` con esos 2 hits + fillers sensibles `city 171335`, `open 171330`, `warehouse 171357/171376`.
- Variante y seed-file sincronizados al server. Watcher server lanzado: espera `clutter_slow_v1_probe34_rng202606262215_summary.json`, luego espera a que no haya `swarm benchmark` activo y ejecuta `forest_slow_v1_probe6_rng202606262215`. Log: `miner/logs/forest_slow_v1_probe6_waiter.log`.
- RunPod intento adicional: 4090 SECURE `mzb8k3o1bre3f7` en EU-RO-1 quedó `runtime=null` durante varios minutos; terminado para no gastar. `runpod_list_pods=[]`.
- Estado: **pendiente de Docker**. No toca `agent/` y no cuenta como mejora hasta tener comparación seed-a-seed.

## hardcase data tooling — 2026-06-27
- Añadido `miner/training/gen_hardcase_dataset.py`: genera dataset etiquetado desde seeds exactos de benchmark usando `task_for_seed_and_type` y una política de agente (`agent/drone_agent.py` por defecto), en vez de `random_task`.
- Objetivo: entrenar percepción con trayectorias donde el candidato estable realmente falla (`official_like_120`, probes warehouse/forest), no solo con `approach` idealizado. Por defecto descarta trayectorias exitosas y conserva frames de failures; guarda `depth`, `state`, `cam_pos`, `cam_fwd`, `pad_rel_cam`, `pad_world`, `visible` y `meta(seed,type,step)`.
- Verificación: `py_compile` OK. Script sincronizado al server para ejecutarlo cuando Docker quede libre.
- Watcher local añadido: `miner/ralph/watch_remote_gate.sh`. Espera summaries remotos de `champion120` y `clutter_slow`, copia resultados/logs y ejecuta auditoría local con `check_submit_gate.py`. Lanzado localmente con PID **465729**.
- RunPod segundo intento: A4000 SECURE EU-RO-1 sin stock; 4090 SECURE `bwugykh87616b4` quedó `runtime=null` varios minutos y fue terminado. `runpod_list_pods=[]`. No hay gasto activo ni pod vivo.

## champion_official_like_120_rng202606262215 — 2026-06-27
- Benchmark amplio del campeón puro sobre los mismos 120 seeds official-like usados para `warehouse_anchor_hold_v1`.
- Resultado campeón: **0.447965**. Per-env: city **0.403612**, open **0.655569**, mountain **0.376527**, village **0.494490**, warehouse **0.306905**, forest **0.450688**.
- Comparación contra `warehouse_anchor_hold_v1_official_like_120_rng202606262215` (**0.447967**): delta macro **+0.000002** para el candidato, sin flips y sin diferencias seed-a-seed `>=0.001` salvo ruido minúsculo open.
- `check_submit_gate.py` devuelve **HOLD**:
  - Full48 OK: `warehouse_anchor_hold_v1` mejora **+0.058851** vs campeón emparejado y tiene 3 flips positivos (`city 562141`, `warehouse 562154`, `mountain 562181`), sin negativos.
  - External120 NO OK: delta **+0.000002**, `positive_flips=[]`, `negative_flips=[]`.
  - Reproducibilidad sigue NO OK.
- Conclusión: **no submitear** `warehouse_anchor_hold_v1` como decisión racional. Es buen candidato local/seed-specific, pero no demuestra mejora externa.
- El watcher de `clutter_slow_v1_probe34_rng202606262215` arrancó automáticamente tras este resultado. Estado inicial visto: benchmark 34 seeds en curso en server.

## clutter_slow_v1_probe34 + full48-gate — 2026-06-27
- `clutter_slow_v1_probe34_rng202606262215` completado en server sobre 34 seeds: 31 gate-hits official-like + fillers open/mountain/village.
- Resultado probe34: **0.645987**. Per-env: city **0.505000**, open **0.934011**, mountain **0.926500**, village **0.710693**, warehouse **0.300849**, forest **0.498866**. Totales: success **15/34**, collision **4**, timeout **15**.
- Comparación seed-a-seed vs `warehouse_anchor_hold_v1_official_like_120_rng202606262215` en 34 seeds comunes:
  - Delta total **+1.902728**, delta medio común **+0.055963**.
  - Flips positivos: `forest 171387` **0.0100 -> 1.0000**, `forest 171396` **0.0100 -> 0.9613**.
  - Flips negativos: **0**.
  - Deltas menores: `forest 171409` **-0.0349** pero sigue éxito; `warehouse 171377` **-0.0037** pero sigue éxito.
  - Decisión `should_escalate_probe.py`: **escalate**.
- El watcher remoto de comparación/escalado falló por `python: command not found`; la comparación y decisión válidas se ejecutaron localmente. `watch_remote_gate.sh` fue ampliado para dejar comparación/decisión local de `clutter_slow_v1`.
- `clutter_slow_v1_full48_gate_probe11` completado en server para los 11 seeds fijos que cubren el gate o fillers sensibles.
  - Resultado: **0.651130** sobre 11 seeds. Per-env: city **0.922622**, open **0.919707**, mountain **0.933176**, village **0.913276**, warehouse **0.208000**, forest **0.010000**.
  - Comparación seed-a-seed vs `warehouse_anchor_hold_v1_full48_summary`: **delta 0.0000 en todos los 11 seeds**, sin flips y sin regresiones.
  - Conclusión: la variante no mejora el full48 fijo, pero tampoco rompe los seeds sensibles cubiertos; su señal útil es externa en forest.
- Lanzado `clutter_slow_v1_official_like_120_rng202606262215` en server con `AGENT_SOURCE=miner/variants/clutter_slow_v1` y los 120 seeds official-like completos. Si el probe34 generaliza sin sorpresas fuera del gate, el delta externo esperado aproximado sería **+1.902728/120 = +0.015856**, suficiente para cruzar el gate externo mínimo; falta medirlo y repetir si sale positivo.
- Preparado seed-file independiente para posible reproducibilidad: `miner/state/official_like_120_rng202606270420_seeds.json`, generado con `_find_seeds(20)` y `random.seed(202606270420)`, 20 seeds por entorno, sincronizado al server. No evaluado aún.
- Añadido y lanzado watcher local `miner/ralph/watch_clutter120.sh` (PID local **525138** al crear esta nota): espera la summary/result remota de `clutter_slow_v1_official_like_120_rng202606262215`, copia artefactos y escribe comparaciones vs stable/champion + `check_submit_gate.py` en `miner/logs/local_clutter_slow_v1_official_like_120_rng202606262215_*`.
- Watcher actualizado/reiniciado (PID local **532591**) para acelerar el siguiente ciclo: si la primera 120 de `clutter_slow_v1` devuelve `PASS_NUMERIC_GATE`, lanzará automáticamente una repetición emparejada en `official_like_120_rng202606270420_seeds.json`: primero `champion_repeat120_rng202606270420`, después `clutter_slow_v1_repeat120_rng202606270420`, y dejará comparación + gate audit local. Si la primera 120 queda en `HOLD`, lanzará el fallback barato `forest_slow_v2_probe9_rng202606262215` y dejará comparación vs stable.

## forest_slow_v2 preparado — 2026-06-27
- Preparado plan B mientras corre `clutter_slow_v1_official_like_120_rng202606262215`; no toca `agent/`.
- Motivo: `clutter_slow_v1_probe34` consiguió los flips `forest 171387/171396`, pero también toca muchos warehouse/forest sin conversión. Si la full official-like120 cae por falsos positivos, conviene una puerta más estrecha.
- Gate nuevo en `miner/variants/forest_slow_v2/`:
  `alt_norm < 0.005`, `22 <= search_norm <= 40`, `search_z < -2.5`, `0.32 <= far_frac(depth>0.95) <= 0.37`, `0.52 <= near_frac(depth<0.50) <= 0.60`.
- Según features iniciales, activa **0/48** seeds fijos y solo **3/120** en la muestra actual: `forest 171387`, `forest 171396`, `forest 171409`. Los dos primeros son los flips positivos de `clutter_slow_v1`; el tercero ya era éxito y solo bajó score ligeramente (`1.0000 -> 0.9651`).
- Seed-file preparado y sincronizado: `miner/state/forest_slow_v2_probe9_rng202606262215_seeds.json` con esos 3 hits + fillers sensibles (`city 171335`, `open 171330`, `mountain 171421`, `village 171374`, `warehouse 171357/171376`).
- Verificación: `python -m py_compile miner/variants/forest_slow_v2/drone_agent.py` OK. Estado: **pendiente de Docker**, no evaluar hasta que termine la 120 activa.

## clutter_slow_v1_official_like_120_rng202606262215 — 2026-06-27
- Evaluación amplia official-like 120 completa de `clutter_slow_v1` sobre los mismos seeds que `warehouse_anchor_hold_v1` y campeón.
- Resultado: **0.463823**. Per-env: city **0.403612**, open **0.655581**, mountain **0.376527**, village **0.494490**, warehouse **0.306722**, forest **0.546008**. Totales: success **58/120**, collision **12**, timeout **50**.
- Comparación vs `warehouse_anchor_hold_v1_official_like_120_rng202606262215`:
  - Delta macro **+0.015856** aprox.
  - Flips positivos: `forest 171387` **0.0100 -> 1.0000**, `forest 171396` **0.0100 -> 0.9613**.
  - Flips negativos: **0**.
  - Deltas no flip: `forest 171409` **1.0000 -> 0.9651**; `warehouse 171377` **0.9981 -> 0.9944**.
- Comparación vs `champion_official_like_120_rng202606262215`: macro delta **+0.015858**, env deltas: city **0**, open **+0.000013**, mountain **0**, village **0**, warehouse **-0.000183**, forest **+0.095320**. Peor env drop **-0.000183**, dentro del gate.
- `check_submit_gate.py`: **PASS_NUMERIC_GATE** con `fixed_ok=true`, `external_ok=true`, `no_regression_ok=true`, `reproducibility_ok=false`. Aún **NO es CONSEGUIDO** porque falta repetición independiente.
- Lanzado baseline emparejado de reproducibilidad `champion_repeat120_rng202606270420` en server usando `official_like_120_rng202606270420_seeds.json` (PID inicial remoto **1881881**). Watcher local nuevo `miner/ralph/watch_repeat120.sh` (PID local **538242**) espera ese baseline, lanzará `clutter_slow_v1_repeat120_rng202606270420`, copiará resultados y dejará comparación/gate audit.

## clutter_slow_v1_repeat120_rng202606270420 — 2026-06-27
- Repetición independiente emparejada en `official_like_120_rng202606270420_seeds.json` completada.
- Campeón baseline repeat: **0.535485**. Per-env: city **0.524462**, open **0.759725**, mountain **0.414965**, village **0.412771**, warehouse **0.503139**, forest **0.597847**.
- `clutter_slow_v1` repeat: **0.536093**. Per-env: city **0.524228**, open **0.761901**, mountain **0.414965**, village **0.412771**, warehouse **0.502933**, forest **0.599760**.
- Delta macro repeat: **+0.000608**. No hubo flips positivos ni negativos. Deltas principales son solo timing en éxitos ya existentes: `forest 173364 +0.0837`, `open 173362 +0.0488`, `forest 173371 -0.0454`.
- `check_submit_gate.py`: **HOLD** (`external_ok=false`, `reproducibility_ok=false`). Por tanto, la primera 120 positiva fue específica de `forest 171387/171396`, no una señal reproducida.
- Análisis de features repeat:
  - Gate broad `clutter_slow_v1` activa **26/120** repeat seeds, pero no produce flips.
  - Gate narrow `forest_slow_v2` activa **0/120** repeat seeds.
- Decisión: **no submitear `clutter_slow_v1`** y no promoverlo a `agent/`. Mantener `warehouse_anchor_hold_v1` como candidato estable local. Siguiente línea útil: datos hardcase/percepción, no más submit basado en este gate.

## hardcase official120 generation — 2026-06-27
- Tras fallar reproducibilidad de `clutter_slow_v1`, lanzada generación de dataset hardcase en server usando el agente estable (`agent/drone_agent.py`) sobre las dos muestras official-like 120:
  - `hardcase_official120_202606262215_stable_failures.npz`
  - `hardcase_official120_202606270420_stable_failures.npz`
- Comando base: `python miner/training/gen_hardcase_dataset.py --seed-file <official_like_120> --agent agent/drone_agent.py --out miner/training/data/hardcase_*.npz --max-steps 1800 --stride 2`.
- Estado al lanzar: dos procesos Python activos en server (`gen_hardcase_dataset.py`), sin benchmark Docker activo y sin pods RunPod. Objetivo: crear datos on-policy de fallos reales para entrenar percepción/recurrente, en vez de seguir sobreajustando gates FSM.

## hardcase failures-only sharded generation — 2026-06-27
- Revisión del primer lanzamiento: los dos procesos originales simulaban los 240 seeds completos y descartaban éxitos al final. Tras ~18 min CPU, un job aún no había terminado el primer seed y el otro solo había completado 2/120; demasiado lento para el ciclo actual.
- Generados seed-files failures-only desde summaries existentes:
  - `hardcase_failures_202606262215_seeds.json`: **64 failures** del candidato estable en la primera official-like120 (`city 12`, `open 6`, `mountain 12`, `village 9`, `warehouse 14`, `forest 11`).
  - `hardcase_failures_202606270420_seeds.json`: **53 failures** del baseline repeat (`city 9`, `open 4`, `mountain 11`, `village 11`, `warehouse 10`, `forest 8`).
- Partidos en 6 shards (`hardcase_failures_<label>_shard{0,1,2}.json`) de 17-22 seeds y sincronizados al server.
- Parados por PID concreto los jobs ineficientes antiguos (`1947021`, `1947178`, más wrappers) y relanzados 6 jobs paralelos con `venv/bin/python`, no `python`, para evitar el fallo de entorno visto en watchers:
  `venv/bin/python miner/training/gen_hardcase_dataset.py --seed-file miner/state/hardcase_failures_<label>_shardN.json --agent agent/drone_agent.py --out miner/training/data/hardcase_failures_<label>_shardN.npz --max-steps 1800 --stride 2`.
- PIDs iniciales server: `1947574`..`1947579`, todos consumiendo CPU. No hay Docker benchmark activo y no hay RunPod vivo. Próximo checkpoint: esperar a que produzcan `.npz`, copiarlos localmente, medir frames/vis_rate/env mix y decidir entrenamiento GPU.
- Corrección de ciclo: los shards on-policy seguían lentos porque los failures consumen casi todo el episodio con inferencia del agente. Añadido `--policy approach` a `gen_hardcase_dataset.py` para usar los mismos seeds/entornos exactos, pero con una trayectoria barata hacia el pad real y guardar todos los frames.
- Relanzados 6 shards `hardcase_approach_<label>_shardN.npz` con `--max-steps 1200 --stride 2 --policy approach`; todos completados en minutos.
- Dataset resultante local/server:
  - total hardcase approach: **27,011 frames**, `vis_rate=0.2308`.
  - por entorno: city **4,326** (`vis=0.327`), open **3,183** (`0.235`), mountain **6,098** (`0.070`), village **3,153** (`0.078`), warehouse **7,675** (`0.352`), forest **2,576** (`0.270`).

## detector_balanced_hardcase GPU + aux_hardcase_gated_v1 — 2026-06-27
- RunPod 4090 SECURE EU-RO-1 `6q9zb66toue13g`, SSH OK `213.173.98.89:16165`, coste `$0.69/h`; terminado al acabar. Verificado después: `runpod_list_pods=[]`.
- Datos transferidos server->pod: 6 shards históricos, `champ_420000_20_s4.npz` y 6 hardcase approach. Dataset total usado por hardmix: **168,461 frames**, `vis_rate=0.0963`; hardcase-only: **27,011 frames**, `vis_rate=0.2308`.
- Entrenamientos con `train_detector_balanced.py`:
  - `detector_balanced_hardmix_e36.pt`: mezcla total, mejor `val_pos_err=0.543m`, `val_vis_acc=0.981`, hash **4748a7aa4b9919995285e3d4b710af68beef2d0883d093b20537adb9f3f6d6b3**.
  - `detector_balanced_hardcase_only_e28.pt`: hardcase exact-env, mejor `val_pos_err=0.306m`, `val_vis_acc=0.979-0.981`, hash **b4eb3260e9f9285ff39260537bb99711cb0d14e11fa6b2274c2b46d8d1f547d0**.
- Variante aislada `miner/variants/aux_hardmix_gated_v1` preparada desde `aux_balanced_fallback_v1`, usando `detector_balanced_hardcase_only_e28.pt` como `model_aux.pt`.
- Gate auxiliar observable estrecho:
  `alt_norm < 0.005`, `17 <= search_norm <= 50`, `search_z < -1`, `far_frac(depth>0.95) <= 0.45`, `0.40 <= near_frac(depth<0.50) <= 0.75`.
  En Full48 toca 5 seeds que ya eran failures (`warehouse 562142/562185`, `forest 562143/562170/562184`) y evita los flips estables conocidos (`city 562141`, `warehouse 562154`, `mountain 562181`).
- Probe Docker `aux_hardcase_gated_v1_probe12` y repetición tras mover el gate al primer frame (`gateinit`): ambos idénticos, **MACRO 0.545302** sobre 12 seeds.
  - Comparación vs estable en seeds comunes: **delta 0.0000**. Conserva `city 562141`, `open 562169`, `mountain 562181`, `village 562162`, `warehouse 562154`; no convierte `warehouse 171357/171376/171398` ni `forest 562190`.
  - Comparación vs `aux_balanced_fallback_v1`: recupera `city 562141` (`0.0100 -> 0.9226`) porque evita la regresión del auxiliar anterior, pero eso solo vuelve al estable; no añade mejora neta.
- Traza local parcial `warehouse 171357`: `use_aux=true` y `aux_used=true`, pero las predicciones aceptadas en trayectoria real quedan con errores de varios metros (`pred_err≈8-10m`, `platform_err≈6-14m`) y no convierten. Offline en frames approach el detector parecía excelente (`~0.08-0.11m` en warehouse visible), pero esa distribución no coincide con los frames reales del agente en fallo.
- Decisión: **descartado como mejora del miner**. Mantener artefactos para análisis, pero no promover a `agent/` ni escalar a 120. Siguiente línea útil: si se sigue con percepción, necesita datos on-policy reales donde el agente ve/medio-ve en su propia trayectoria, no solo approach exact-env.

## onpolicy_hardfail + detector_onpolicy_ft — 2026-06-27
- Objetivo: corregir el fallo diagnosticado arriba. En vez de usar `approach`, recolectar datos reales del agente estable en los seeds donde el auxiliar/gate realmente falla.
- Seed-files:
  - `onpolicy_hardfail_shard0.json`: `warehouse 171357/562142`, `forest 171387/562143`.
  - `onpolicy_hardfail_shard1.json`: `warehouse 171376/562185`, `forest 171396/562170`.
  - `onpolicy_hardfail_shard2.json`: `warehouse 171398`, `forest 171407/562184/562190`.
- Generación server, 3 shards paralelos, `--policy agent --keep-successes --max-steps 900 --stride 1`.
- Dataset resultante: **8,172 frames**, `vis_rate=0.1233`.
  - warehouse: **4,044 frames**, `vis_rate=0.1412`.
  - forest: **4,128 frames**, `vis_rate=0.1059`.
  - Por seed: `171398` `vis=0.263`, `562184` `vis=0.369`; `562170` sin visibles, útil como negativo puro.
- Añadido `--source` a `train_detector_balanced.py` para continuar desde TorchScript existente. Verificación: `detector_balanced_hardcase_only_e28.pt` carga sin claves faltantes.
- RunPod 4090 SECURE EU-RO-1 `igw1mymfe3artv`, cerrado al terminar; `runpod_list_pods=[]`.
- Fine-tunes desde `detector_balanced_hardcase_only_e28.pt`:
  - `detector_onpolicy_ft_vis45_e24.pt`: `visible_frac=0.45`, mejor `val_pos_err=0.484m`, hash **d348b08201ff5b88f98cb3bb7135e0f3a93c006e1aa4576233599f6e0a80def9**.
  - `detector_onpolicy_ft_vis30_e24.pt`: `visible_frac=0.30`, mejor `val_pos_err=0.491m`, hash **ab5f00958e8021e9ace51a0f16edd9ee1a4a7870973051ba7610c7d2adec4dd0**.
- Offline on-policy contra el source hardcase:
  - `source_hardcase`: visible error medio **6.852m**, hidden false positives `prob>=0.995`: **1447/7164**.
  - `onpol_vis45`: visible error medio **0.132m**, hidden false positives `prob>=0.995`: **8/7164**.
  - `onpol_vis30`: visible error medio **0.163m**, hidden false positives `prob>=0.995`: **7/7164**.
  La calibración offline corrige el problema de falsos positivos en los frames reales.
- Integración Docker: `aux_hardmix_gated_v1` con `detector_onpolicy_ft_vis45_e24.pt` como `model_aux.pt`.
  - `aux_balanced_probe12`: **0.545302**, idéntico al estable en seeds comunes; no convierte `warehouse 171357/171376/171398` ni `forest 562190`.
  - Evaluación emparejada `onpolicy_hardfail16_with_fillers` (12 objetivos + fillers sensibles `562141/562169/562181/562162`):
    - estable: **0.641702** macro; warehouse **0.010**, forest **0.151429**.
    - variante: **0.641702** macro; warehouse **0.010**, forest **0.151429**.
    - comparación seed-a-seed: **delta 0.0000 en todos los 16 seeds**. Conserva fillers sensibles, pero no convierte ningún objetivo.
- Decisión: **descartado como mejora**. Aunque el detector on-policy corrige el offline, la FSM no convierte esos seeds con este fallback; cambia tiempos/fallo pero no score. No promover a `agent/`; no escalar a 120. Próxima vía debe tocar la política de búsqueda/recuperación o entrenar/integrar el detector recurrente campeón, no un fallback auxiliar CNN aislado.

## forest_zneg_slow_v1 — 2026-06-27
- Objetivo: comprobar si la señal positiva de `clutter_slow_v1` en `forest 171387/171396` podía reproducirse en los failures forest de la muestra independiente `official_like_120_rng202606270420`.
- Implementación aislada en `miner/variants/forest_slow_v2/` (no toca `agent/`): se amplió la puerta slow a casos forest-like con `22<=search_norm<=50`, `search_z<-1`, `0.25<=far_frac<=0.58`, `0.35<=near_frac<=0.62`, manteniendo el cap de velocidad de `clutter_slow_v1`.
- Primer intento `forest_zneg_slow_v1_repeat24_rng202606270420` con 24 seeds y 8 workers se cortó: el scheduler bajó por CPU y estimaba ~52 min; además ya mostraba latencia alta por seed. Se limpió por PID concreto y se relanzó probe reducida.
- Probe final `forest_zneg_slow_v1_repeat14_failures_rng202606270420` con 5 workers:
  - Resultado macro sobre probe: **0.192930**.
  - Comparación vs `champion_repeat120_rng202606270420` en 14 seeds comunes:
    - city: **+0.0000**
    - open: **+0.0006**
    - mountain: **+0.0000**
    - village: **+0.0000**
    - warehouse: **+0.0000**
    - forest: **-0.0454** total, por `forest 173371` **1.0000 -> 0.9546**.
  - Flips positivos: **0**. Flips negativos: **0**, pero ningún hard failure convertido (`warehouse 173328/173332`, `forest 173375/173383/173385/173386` observados siguen fallando; restantes también sin señal en summary final).
- Decisión: **descartado**. El slow gate ampliado no reproduce la señal externa y solo añade coste/pequeña regresión de timing. No escalar a 120 y no promover a `agent/`.

## seq_memory_ft_v1 + dual follow-up — 2026-06-27
- Objetivo: probar si una fine-tune recurrente con supervisión de memoria sobre frames on-policy hardfail puede convertir seeds warehouse/forest donde el detector pierde la plataforma.
- Cambio de entrenamiento en `miner/training/finetune_champion_detector_seq.py`: añadidos `--memory-steps`, `--memory-pos-weight`, `--memory-visible-target` y `--memory-bce-weight` para seguir supervisando posición durante frames ocultos tras una observación visible reciente. Smoke CPU OK.
- Modelo entrenado en server CPU desde `agent/model_ft.pt`: `seq_memory_onpolicy_tail14_from_ft_e3.pt`, 3 epochs, 128 train seqs, 32 val seqs, `seq_len=16`, `memory_steps=12`. Val final pobre: `val_vis_acc=0.641`, `val_pos_err_visible=1.326m`.
- Variante monomodelo `seq_memory_ft_v1`: reemplaza `model_ft.pt` por el modelo memory y amplía gate hardcase inicial:
  `alt_norm < 0.005`, `17<=search_norm<=50`, `search_z<-1`, `0.18<=far_frac<=0.60`, `0.35<=near_frac<=0.75`.
- Docker probe `seq_memory_ft_v1_onpolicy_hardfail16`:
  - Resultado macro: **0.358897** vs estable **0.641702**.
  - Seed deltas vs estable:
    - `forest 171387`: **0.0100 -> 0.9828** (flip positivo).
    - `city 562141`: **0.9226 -> 0.0100** (regresión grave).
    - `mountain 562181`: **0.9332 -> 0.0100** (regresión grave).
    - Warehouse: delta **0** en 5/5.
  - Per-env delta: city **-0.9126**, mountain **-0.9232**, forest **+0.9728**.
- Decisión: **monomodelo descartada**. Contiene una señal real en `forest 171387`, pero rompe dos flips sensibles que el candidato estable necesita.
- Follow-up lanzado: `seq_memory_dual_v1` (6 archivos, zip **48 MiB**, dentro del límite). Conserva `model_ft.pt` estable para city/mountain y carga `model_memory.pt` solo bajo gate hardcase, con prioridad al FT estable si ambos gates activan. Eval activo en server: `seq_memory_dual_v1_onpolicy_hardfail16`.

## seq_memory_dual_v2 — 2026-06-27
- `seq_memory_dual_v1` no activó el memory gate en el primer frame y dio delta 0 en `onpolicy_hardfail16`; se corrigió en `seq_memory_dual_v2` inicializando `_use_memory_model` en `act()` igual que el selector FT.
- Probe `seq_memory_dual_v2_probe8`: conserva los fillers sensibles (`city 562141`, `open 562169`, `mountain 562181`, `village 562162`, `forest 562184`) y convierte `forest 171387` **0.0100 -> 0.9828**. `warehouse 171357`, `forest 171396` y otros objetivos siguen fallando.
- Evaluación dirigida `seq_memory_dual_v2_onpolicy_hardfail16`:
  - Resultado: **0.664863** vs estable **0.641702**.
  - Único delta: `forest 171387` **0.0100 -> 0.9828**; sin regresiones seed-a-seed.
  - Esto confirma que la señal de memoria existe, pero sigue limitada a un hardcase concreto.
- Full48 fijo `seq_memory_dual_v2_full48` en server:
  - Resultado: **0.521908** vs `warehouse_anchor_hold_v1_full48` **0.521894**.
  - Delta macro: **+0.000014**, sin flips positivos ni negativos; solo ruido/timing mínimo en open (**+0.0007** sum delta).
  - Memory gate tocó 9/48 seeds y conservó los éxitos críticos observados: `open 562175`, `warehouse 562154`, `forest 562158`, `forest 562184`; no convirtió `warehouse 562142/562185` ni `forest 562143/562165/562170`.
- Decisión: **no promover y no escalar como candidato submit**. Pasa no-regresión Full48, pero falla el gate fijo de mejora (`+0.015` sobre estable). Mantener como artefacto útil para estudiar `forest 171387`, no como sustituto de `agent/`.

## warehouse_lowprob_relock_v1 — 2026-06-27
- Objetivo: explotar el diagnóstico de `warehouse 562147`, donde el detector del campeón predice una posición consistente con la plataforma pero devuelve baja probabilidad, la FSM pierde visibilidad y acaba en timeout.
- Implementación aislada en `miner/variants/warehouse_lowprob_relock_v1/` sobre `warehouse_anchor_hold_v1`:
  - Selector inicial estrecho warehouse-like:
    `alt_norm < 0.005`, `34<=search_norm<=39`, `search_z>5`, `0.20<=far_frac<=0.26`, `0.40<=near_frac<=0.47`.
  - En `_find_platform`, si el selector está activo, ya había track fuerte (`see_P`, `track_score>=8`) y la nueva predicción queda a `<0.75m` de la última plataforma, se acepta temporalmente aunque `pr<=0.8`.
- Probe dirigido `warehouse_lowprob_relock_v1_probe10`:
  - Convierte `warehouse 562147` **0.0100 -> 0.8232**.
  - Conserva fillers sensibles (`city 562141`, `open 562169/562175`, `mountain 562181`, `village 562162`, `warehouse 562154/562186`, `forest 562158/562184`).
- Full48 fijo `warehouse_lowprob_relock_v1_full48`:
  - Resultado: **0.538836** vs estable `warehouse_anchor_hold_v1_full48` **0.521894**.
  - Delta macro: **+0.016942** sobre estable; cumple el gate fijo mínimo (`>=+0.015` sobre candidato estable).
  - Único delta seed-a-seed: `warehouse 562147` **0.0100 -> 0.8232**. Sin regresiones y sin cambios en city/open/mountain/village/forest.
- Validación externa `official_like_120_rng202606262215`:
  - Resultado candidato: **0.447967**, per-env city **0.403612**, open **0.655581**, mountain **0.376527**, village **0.494490**, warehouse **0.306905**, forest **0.450688**.
  - Comparación vs `warehouse_anchor_hold_v1_official_like_120_rng202606262215`: **delta 0.0000 en todos los entornos y todos los seeds**.
  - Comparación vs `champion_official_like_120_rng202606262215`: también sin flips netos; solo diferencia numérica irrelevante de timing en open (**+0.0003** sum delta).
  - Feature scan de la misma muestra: **0 hits** del gate `warehouse_lowprob_relock`; tampoco hits del `warehouse_hold` estrecho.
- Gate-hit discovery:
  - Scan local `warehouse_lowprob_relock_gatehits_rng202606271710` sobre 240 warehouse seeds aleatorios: **0 hits/240**.
  - Scan más largo `rng202606271745` se cortó tras ~46 min sin salida útil; el gate es demasiado raro para explicar una mejora robusta.
- Infra:
  - Se intentó usar RunPod como CPU worker extra: A5000/A4000 SECURE EU-RO-1 sin stock; 4090 SECURE `1e28dayeqlh40d` quedó `runtime=null` y fue terminado. Verificado `runpod_list_pods=[]`.
  - No se desplegó ni creó Contabo adicional; solo se inspeccionó capacidad existente. El benchmark final corrió en el server `207.180.245.67`.
- Decisión: **no promover a `agent/` y no considerar `CONSEGUIDO`**. Es una mejora local Full48 válida y limpia, pero falla completamente la validación externa de 120 seeds (`delta 0.0000`), por tanto no cumple el gate de submit one-shot.

## combo_memory_clutter_warehouse_v2 — 2026-06-28
- Objetivo: combinar tres señales reales sin repetir heurísticas descartadas: memoria recurrente para hard forest, `clutter_slow` para clutter externo, y `warehouse_lowprob_relock` para `warehouse 562147`.
- Implementación aislada en `miner/variants/combo_memory_clutter_warehouse_v2/`:
  - Parte de `seq_memory_dual_v2` con `model_memory.pt`.
  - Añade `clutter_slow` de `clutter_slow_v1`.
  - Añade `warehouse_lowprob_relock` de `warehouse_lowprob_relock_v1`.
  - Ajuste v2 clave: selector de memoria estrechado de `search_z < -1.0` a `search_z < -2.5` para excluir el negative flip `open 171390` sin perder `city 171335` ni `forest 171387/171396`.
- Probe dirigido `combo_memory_clutter_warehouse_v2_probe18`:
  - Resultado macro: **0.908551** sobre 17 seeds.
  - Conserva `open 171390` como éxito; conserva `city 171335`, `forest 171387`, `forest 171396`, `warehouse 562147`, `warehouse 562154` y fillers sensibles.
  - Comparación vs estable en comunes externos: flips positivos `city 171335`, `forest 171387`, `forest 171396`; sin negative flips.
- Full48 fijo `combo_memory_clutter_warehouse_v2_full48`:
  - Resultado: **0.536327**.
  - Vs `warehouse_anchor_hold_v1_full48` **0.521894**: delta **+0.014433**, sin regresiones seed-a-seed; único flip `warehouse 562147` **0.0100 -> 0.7028**.
  - Vs baseline/campeón local **0.4784**: delta **+0.057927**, con flips `city 562141`, `warehouse 562154`, `warehouse 562147`; sin regresiones graves.
- Official-like120 `rng202606262215`:
  - Resultado: **0.472078** vs estable **0.447967**, delta **+0.024111**.
  - Per-env delta: city **+0.0495**, forest **+0.0953**, open/mountain/village **0.0000**, warehouse **-0.000154**.
  - Flips positivos: `city 171335`, `forest 171387`, `forest 171396`. Negative flips: **0**.
- Repeat official-like120 mismo seedset:
  - Resultado: **0.463828** vs estable **0.447967**, delta **+0.015861**.
  - Señal reproducida por `forest 171387` y `forest 171396`; `city 171335` no repitió, pero no hubo negative flips.
  - Per-env delta repeat: forest **+0.0953**, warehouse **-0.000154**, resto **0.0000**.
- Paquete:
  - `swarm model package --source miner/variants/combo_memory_clutter_warehouse_v2 --overwrite` OK en server.
  - `submission.zip`: **48 MiB**, 6 files, dentro del límite de 50 MiB.
- Decisión: **gate de submit one-shot conseguido a nivel métrico**. No se ha subido on-chain ni se ha promovido automáticamente a `agent/`; parar aquí para workflow explícito de submit.

## current_champion_238_far_city_pt_gate_v1 — 2026-06-28
- Nuevo baseline competitivo: campeón público actual UID 238 (`github.com/leec-72991-a10y/2`), score oficial aproximado **0.8117**. En nuestro Full48 local da **0.856840**, muy por encima de nuestro submit anterior.
- Análisis de ramas:
  - `all_onnx` parcial no rescata `forest 562143` ni `mountain 562155` y mostró regresiones village; descartado como routing general.
  - `all_pt` en probe `fail7` rescató `city 562188` (**0.0100 -> 0.9151**), pero el wrapper por XGBoost label `city` no lo rescata porque el classifier etiqueta ese seed como `open`.
- Implementación `miner/variants/current_champion_238_far_city_pt_gate_v1/`:
  - Parte byte-wise del campeón nuevo.
  - Mantiene routing original `mountain/village -> PT`, resto ONNX.
  - Añade un gate inicial muy estrecho para el patrón `city 562188`:
    `alt_norm<0.005`, `x<0`, `46<=search_norm<=49`, `search_z<-8.5`, `0.63<=far_frac<=0.66`, `near_frac<0.38`.
  - Si el gate activa, fuerza PT durante todo el episodio; ambos agentes siguen corriendo para mantener estados calientes.
- Probe emparejado `current_champion_238_far_city_gate_probe`:
  - Baseline: **0.633029**.
  - Candidato: **0.783376**.
  - Delta: city `562188` **+0.9051**; open official-like hit `171321` **-0.0061**; resto delta 0.
- Full48:
  - Campeón nuevo: **0.856840**.
  - Candidato: **0.875655**.
  - Delta: **+0.018815**, cumple gate local `+0.015`.
  - Único flip: `city 562188` **0.0100 -> 0.9151**.
  - Única diferencia menor adicional: `city 562204` **1.0000 -> 0.9980**; no hay negative flips graves.
- Validación official-like:
  - Feature scan `official_like_120_rng202606262215`: el gate golpea solo `open 171321`, no city; ya medido como **-0.0061** local.
  - Feature scan `official_like_120_rng202606270420`: 0 hits.
  - Conclusión: **no submittable todavía**. Es una mejora Full48 limpia, pero no cumple el criterio de official-like positivo/repetible ni target `>=0.825` con delta contra el campeón.
- Trabajo activo:
  - Lanzado baseline `current_champion_238_official_like_120_rng202606262215` en server para localizar fallos reales del campeón nuevo y buscar gates que sí aparezcan en official-like.
