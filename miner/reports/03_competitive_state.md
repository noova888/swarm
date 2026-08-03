# 03 — Live Competitive State

> Captured 2026-06-24 from https://swarm124.com/benchmark — Epoch **#13**, code version **v4.0.3**.
> (Local repo checkout is slightly ahead at v4.0.3.2.0.)

## King of the Hill window

Only **1 of 10** king seats filled → the sole king takes **100%** of emissions.

| Rank | UID | Score | Share |
|------|-----|-------|-------|
| 00 (reigning) | **69** | 0.5108 | **100%** |

- **Score to beat:** 0.5258 (champion + dynamic floor).

## Champion (UID 69, model #420)

- Repo: `github.com/nightmare5831/bs-33`
- Benchmark: **0.5108** · Submitted 14 Jun 2026 · Evaluated 24 Jun 2026
- Per-env: city 0.6073 · open 0.5975 · mountain 0.5082 · village 0.3958 · warehouse 0.4705 · forest 0.4897
- Consensus: benchmark confirmed by 2/5 validators = **84.6% stake** (Owner 0.5108, OTF 0.5107);
  Yuma/RT21/Rizzo "did not evaluate · consensus reached".

## ⚠️ Incoming threat — UID 48

A challenger is **mid-benchmark and outscoring the champion**:

| | |
|---|---|
| UID | 48 (model #440) |
| Status | **Benchmarking, 580/800 seeds**, 4 validators evaluating |
| Running score | **0.5759** (~+12.7% over the champion) |

If this holds through consensus, **UID 48 dethrones UID 69** within hours/days and becomes king 00,
pushing the real bar to ~0.58. Plan against **0.58+**, not 0.51.

## Validators

3/5 active at capture. Stake shown is alpha (𑀁):

| Validator | Stake | State (at capture) |
|-----------|-------|--------------------|
| Owner | 1,598K | Benchmarking UID 48 — 580/800 (73%) |
| Yuma-Validator | 195K | Benchmarking UID 48 — 440/800 (55%) |
| OTF | 102K | Benchmarking UID 48 — 400/800 (50%) |
| validator-Rizzo | 36K | Benchmarking UID 48 — 270/800 (34%) |
| rt21 | 77K | Idle |

Queue: **14 screening · 1 benchmark · 0 re-eval** (15 models waiting). 16 models total this epoch.

## Pending pipeline (screening queue, top of board)

UID 39, 184, 33, 170, 164, 29, 56, 86, … — all "Pending Screening". Several challengers are lined up,
so the king window will start filling and emissions will begin splitting across multiple kings soon.

## Recent epochs

| Epoch | Window | Version | Seeds |
|-------|--------|---------|-------|
| #13 | Jun 22 → ends ~Jun 29 (active) | 4.0.2/4.0.3 | 1000 |
| #12 | Jun 15 → Jun 22 | 4.0.2 | 1000 |
| #11 | Jun 8 → Jun 15 | 4.0.2 | 1000 |
| … | weekly back to #1 | | 1000 |

12 epochs total recorded.

## On-chain market data — NOT captured

The bittensor MCP tools failed (`No module named 'bittensor'`) and taostats returned auth errors, so
TAO price, alpha price, market cap, and chain-level emission rates for SN124 were unavailable during
research. Re-pull via taostats.io/subnets/124 or a working metagraph tool when needed.
