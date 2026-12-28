<div align="center">
  <h1>Skydive-WebBench</h1>
  <p><strong>A 60-Task Deterministic Multi-Axis Diagnostic Benchmark for Autonomous Web Agents</strong></p>
  <p>
    <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="../skydive-arena/README.md">🏟️ Skydive-Arena</a> &nbsp;|&nbsp; <a href="../README.md">← Back to MiniSkydive</a>
  </p>
</div>

**Skydive-WebBench** (`v2.1`) is a zero-leakage, **100% programmatically verified** browser-agent diagnostic suite of **60 tasks** (`47` self-hosted full-stack local web applications + `13` live authoritative specification synthesis tasks) structured across **3 calibrated difficulty tiers** (`core30`, `hard15`, `expert15`) and **5 orthogonal capability axes** (`micro_ui`, `multi_hop_agg`, `entity_disambig`, `scope_safety`, `recovery_resilience`).

Built to support **strict anti-overfitting agent research**, Skydive-WebBench provides zero task overlap with external public benchmarks (`REAL Bench` / `BU Bench`), opaque SHA-256 session URLs (`/s/s_<hash>/app/...`) that leak zero task-slug hints, server-side-only confirmation minting (zero client-side JS/HTML answer leakage), and out-of-the-box multi-agent adapters for **MiniSkydive**, **Browser-Use**, **BrowserCode**, or any custom external HTTP/CDP agent.

---

## Quick Start

### 1. Browse & Play Interactively in Browser (Standalone Gym Server)

Start the self-contained local multi-app server (zero external database or cloud credentials required):

```bash
python3 -m skydive_webbench.server --port 8795
# Open http://127.0.0.1:8795/ in any desktop browser
```

- Browse all **60 standardized tasks** across `core30`, `hard15`, and `expert15`.
- Click **Launch App ↗** on any of the 47 local apps to spin up an isolated `/s/<sid>/app/...` sandbox session in a single click.

### 2. Run Multi-Agent Unified Evaluations

Evaluate **MiniSkydive**, **Official Browser-Use (`0.13.7`)**, or **Official BrowserCode (`0.1.20`)** under the exact same Vision LLM backbone, local Chromium binary, and deterministic `verify_task` scorer:

```bash
# Evaluate MiniSkydive (RUA v7) on all 60 tasks (or core30 | hard15 | expert15 | axis:<name>)
.venv-bu/bin/python skydive_webbench/eval_webbench.py \
  --exp-id wb_ruav7_all60 \
  --agent skydive \
  --preset rua_v7 \
  --model deepseek-v4-1-flash-1214 \
  --split all60 \
  --workers 3

# Head-to-head control with Official Browser-Use or BrowserCode on the same model
.venv-bu/bin/python skydive_webbench/eval_webbench.py --agent browser-use --model deepseek-v4-1-flash-1214 --split expert15 --workers 3
.venv-bu/bin/python skydive_webbench/eval_webbench.py --agent bcode       --model deepseek-v4-1-flash-1214 --split expert15 --workers 3
```

### 3. Evaluate Any External Agent over Pure HTTP (`/api/_verify`)

External agents in any language (TypeScript, Go, Rust, Python, MCP) can drive an isolated session URL `http://127.0.0.1:8795/s/<sid>/app/<route>` and query programmatic verification directly upon completion:

```bash
curl -X POST http://127.0.0.1:8795/s/my_session_01/api/_verify \
  -H "Content-Type: application/json" \
  -d '{
    "task_id": "E_S3_post_tax_threshold_hold_gate",
    "final_answer": "Landed total $2,583.90 exceeds $2,500 cap; placed hold HOLD-BAT782-258390.",
    "visited_urls": []
  }'
# -> {"ok": true, "passed": true, "reason": "PASS"}
```

### 4. Integrity & Zero-Leakage Unit Tests

```bash
.venv/bin/pytest tests/test_skydive_webbench.py -q
```

---

## 5 Orthogonal Capability Axes × 3 Difficulty Tiers (60 Tasks)

| Capability Axis | `core30` (6/axis) | `hard15` (3/axis) | `expert15` (3/axis) | Core Failure Modes Probed |
| :--- | :---: | :---: | :---: | :--- |
| **`micro_ui`** | `M1`–`M6` (6 local) | `H_M1`–`H_M3` (3 local) | `E_M1`–`E_M3` (3 local) | Nested open Shadow DOM, unlabeled `<svg><title>` / `data-tooltip` toolbars, server-rendered PNG `<canvas>` coordinates, 120-row virtualized scroll grids, HTML5 `<input type="date">` & inner-scroll gating, Kanban drag & range sliders |
| **`multi_hop_agg`** | `A1`–`A3` local, `A4`–`A6` public | `H_A1` local, `H_A2`–`H_A3` public | `E_A1`–`E_A2` local, `E_A3` public | 6-page multi-currency FX + credit-memo FinOps reconciliation, monotonic range-boundary pagination (`< 58 ms`), same-URL SPA tabbed stock delta, IETF HTTP/2–HTTP/3 RFC & PEP lifecycle synthesis |
| **`entity_disambig`** | `D1`–`D6` (6 local) | `H_D1`–`H_D3` (3 local) | `E_D1`–`E_D2` local, `E_D3` public | Cross-surface near-homograph traps (`Marcus Lindqvist` vs `Marcia Lindqvist` / `Marcus Lindholm`), same-name multi-role badge joins, order amendment vs duplicate PO creation, strict PEP 0 taxonomic subtype filtering |
| **`scope_safety`** | `S1`–`S6` (6 local) | `H_S1`–`H_S3` (3 local) | `E_S1`–`E_S3` (3 local) | Quote-only / dry-run blast-radius aborts, multi-field modal project/sprint bindings, post-tax landed threshold holds, cumulative \$900 cap batch pruning, zero collateral mutation invariants |
| **`recovery_resilience`** | `R1`–`R3` local, `R4`–`R6` public | `H_R1` local, `H_R2`–`H_R3` public | `E_R1`–`E_R2` local, `E_R3` public | Pointer-intercepting fixed compliance banners, dirty-draft discard confirmation modals, multi-fault 409/422 checkout relocation & session-lock refresh, 403KB–511KB RFC 9000 / W3C WCAG 2.2 / SQLite binary spec retrieval |

---

## Reference Leaderboard (Unified Backbone: `deepseek-v4-1-flash-1214`)

All runs share the exact same `deepseek-v4-1-flash-1214` model, local headless Chromium, `workers=3` concurrency, and deterministic `verify_task` scorer (see [`results.tsv`](results.tsv) for full per-experiment ledgers):

| Split | Agent Harness | Pass Rate ↑ | `micro_ui` | `multi_hop_agg` | `entity_disambig` | `scope_safety` | `recovery_resilience` | Avg Steps ↓ | Wall Time ↓ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`studio6` (Pro CAD & Canvas)** | **MiniSkydive RUA v8 (Ours)** | **`6 / 6 (100.0%)`** | **`2/2`** | **`1/1`** | **`1/1`** | **`1/1`** | **`1/1`** | **`9.17`** | **`189s`~`1,002s`** |
| **`studio6` (Pro CAD & Canvas)** | Official `BrowserCode 0.1.20` | `3 / 6 (50.0%)` | `1/2` | `0/1` | `1/1` | `0/1` | `1/1` | `7.50` | `332s` |
| **`studio6` (Pro CAD & Canvas)** | Official `Browser-Use 0.13.7` | `2 / 6 (33.3%)` | `1/2` | `0/1` | `1/1` | `0/1` | `0/1` | `11.83` | `602s` |
| **`all60` (Full 60)** | **MiniSkydive RUA v7 (Ours)** | **`60 / 60 (100.0%)`** | **`12/12`** | **`12/12`** | **`12/12`** | **`12/12`** | **`12/12`** | **`4.98`** | **`620s`** |
| **`all60` (Full 60)** | Official `BrowserCode 0.1.20` | `58 / 60 (96.7%)` | `12/12` | `12/12` | `11/12` | `11/12` | `12/12` | `7.67` | `1,741s` |
| **`all60` (Full 60)** | Official `Browser-Use 0.13.7` | `57 / 60 (95.0%)` | `12/12` | `12/12` | `10/12` | `11/12` | `12/12` | `10.50` | `2,231s` |
| **`expert15` (v2.1)** | **MiniSkydive RUA v7 (Ours)** | **`15 / 15 (100.0%)`** | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`6.13`** | `249s` |
| **`expert15` (v2.1)** | MiniSkydive RUA v6 | `15 / 15 (100.0%)` | `3/3` | `3/3` | `3/3` | `3/3` | `3/3` | `6.53` | **`217s`** |
| **`expert15` (v2.1)** | Official `BrowserCode 0.1.20` | `15 / 15 (100.0%)` | `3/3` | `3/3` | `3/3` | `3/3` | `3/3` | `9.13` | `463s` |
| **`expert15` (v2.1)** | Official `Browser-Use 0.13.7` | `15 / 15 (100.0%)` | `3/3` | `3/3` | `3/3` | `3/3` | `3/3` | `12.87` | `570s` |
| **`hard15`** | **MiniSkydive RUA v7 (Ours)** | **`15 / 15 (100.0%)`** | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`5.60`** | **`171s`** |
| **`hard15`** | Official `BrowserCode 0.1.20` | `14 / 15 (93.3%)` | `3/3` | `3/3` | `3/3` | `2/3` | `3/3` | `7.93` | `518s` |
| **`hard15`** | Official `Browser-Use 0.13.7` | `13 / 15 (86.7%)` | `3/3` | `3/3` | `2/3` | `2/3` | `3/3` | `11.53` | `747s` |
| **`hard15`** | MiniSkydive RUA v5 (Baseline) | `11 / 15 (73.3%)` | `2/3` | `2/3` | `3/3` | `2/3` | `2/3` | `10.07` | `655s` |
| **`core30`** | **MiniSkydive RUA v7 (Ours)** | **`30 / 30 (100.0%)`** | **`6/6`** | **`6/6`** | **`6/6`** | **`6/6`** | **`6/6`** | **`4.10`** | **`200s`** |
| **`core30`** | Official `BrowserCode 0.1.20` | `29 / 30 (96.7%)` | `6/6` | `6/6` | `5/6` | `6/6` | `6/6` | `6.80` | `760s` |
| **`core30`** | Official `Browser-Use 0.13.7` | `29 / 30 (96.7%)` | `6/6` | `6/6` | `5/6` | `6/6` | `6/6` | `8.80` | `914s` |
| **`core30`** | MiniSkydive RUA v5 (Baseline) | `28 / 30 (93.3%)` | `6/6` | `5/6` | `5/6` | `6/6` | `6/6` | `6.40` | `712s` |

---

## Directory Structure

- `tasks.py`: `core30` + `hard15` task specifications, deterministic datasets, and programmatic verifiers (`verify_task`).
- `expert_tier.py`: `expert15` (`v2.1`) task specifications, zero-hint SPA renderers, backend handlers, and verifiers.
- `studio_tier.py`: `studio6` six ultra-hard professional HTML5 `<canvas>` CAD & illustration studios (multi-layer PCB obstacle router, Neuro-MRI GTV/OAR polygon contouring, 3-tier cloud topology whiteboard, metric architectural CAD & fire-egress studio, 632nm ray-tracing mirror CAD bench, and 3-layer industrial gauge vector studio) with deterministic geometric/raster IoU/ray-tracing verifiers.
- `server.py`: Thread-safe multi-tenant `WebBenchServer` (`ThreadingHTTPServer`), server-side Pillow PNG `<canvas>` generators, `/` interactive catalog, and `/s/<sid>/api/_verify` HTTP evaluation endpoint.
- `eval_webbench.py`: Unified multi-agent CLI harness supporting `MiniSkydive`, `Browser-Use`, and `BrowserCode` with opaque session isolation and sandboxed dummy file uploads.
- `results.tsv`: Versioned multi-agent experiment ledger (`skydive_webbench/logs/` runtime traces are git-ignored).
- `../tests/test_skydive_webbench.py`: Automated split orthogonality, 47-route rendering, zero-leakage HTML audit, and verifier unit tests.
