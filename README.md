# swarm — Subnet 124 mining workspace

Repo de trabajo para minar **Bittensor Subnet 124 (Swarm)** — navegación autónoma de drones.

## 👉 Empieza por [`AGENTS.md`](AGENTS.md)
Es el **documento maestro autocontenido**: objetivo y scoring, el campeón a batir, **accesos/credenciales (server, GPUs RunPod, wallets, git)**, todo lo analizado y probado (3 rondas de experimentos con métricas), insights, gotchas de infra, **cómo reproducir (comandos)** y conclusiones. Cualquier agente que retome esto debe leerlo entero primero.

## Estructura
```
subnet/    submódulo upstream (el juez, no tocar)
agent/     nuestro modelo (se empaqueta y submitea) — ahora = fork del campeón
champion/  campeón original descargado (referencia)
miner/     ralph/ (loop) · training/ (gen+train detector) · state/ (journal, results, seeds) · reports/ (research)
venv/      entorno (gitignored)
```

## Research detallado
- [`miner/reports/`](miner/reports/) — qué es la subnet, análisis del campeón, estado competitivo, arquitectura del código, estrategia de minado.
- [`miner/state/PROGRESS.md`](miner/state/PROGRESS.md) — journal por iteración.

## Estado actual (2026-06-25)
Fork del campeón (~0.51) como mejor miner funcional. 3 rondas de mejora probadas (heurísticas, reentrenar detector, híbrido) — ninguna bate al campeón por el +0.012 necesario. Nada pusheado on-chain. Detalle y conclusiones en `AGENTS.md`.
