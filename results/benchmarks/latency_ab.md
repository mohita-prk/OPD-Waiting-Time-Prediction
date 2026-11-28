# Latency: original v2 code vs current v3 code, same machine, interleaved

Three runs of each (400 sequential requests, then 400 requests from 8 concurrent clients, local uvicorn, throwaway SQLite database), alternating v2, v3, v2, v3... within one hour. Each cell: median (min-max). The machine was a busy desktop (browser and chat apps running), so compare the columns, not the absolute numbers.

| Measure | v2 (before) | v3 (now) |
|---|---|---|
| Startup to ready (s) | 8.8 (3.5-11.4) | 8.3 (6.4-10.2) |
| One client: median (ms) | 92 (44-121) | 117 (100-124) |
| One client: p95 (ms) | 175 (66-182) | 152 (147-200) |
| 8 clients: median (ms) | 711 (154-999) | 849 (231-1053) |
| 8 clients: p95 (ms) | 1754 (945-1860) | 1616 (1346-2200) |
| 8 clients: throughput (req/s) | 9.2 (7.4-15.7) | 9.1 (6.7-14.2) |
| Server memory (MB) | 211 (211-212) | 212 (210-213) |

Failed requests: v2 0, v3 0 (over 3 and 3 runs).
