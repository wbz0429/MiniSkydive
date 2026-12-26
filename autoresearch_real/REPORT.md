# MiniSkydive RUA Browser-CUA — REAL Bench v2 Trace Autopsy & 2026 External Benchmark Roadmap

- **Branch**: `autoresearch/real-bench-sota`
- **Live Web Replay Visualizer**: https://wbz0429.github.io/MiniSkydive/ (158 programmatic tasks across 12 commercial web apps + MP4 replays)
- **Evaluated Engine**: `src/skydive_agent/browser_cua/` (`MiniSkydive RUA v4`, `S1=deepseek-v4-flash(low)`, `S2=deepseek-v4-flash(high)`, 80K Wide-Context AX-Tree, non-occluding SoM, raw prev-frame visual diff, multiaction, AST call guard, S2 pre-completion verifier)

## 1. Executive Summary

- **REAL Bench v2 Live 111 Tasks**: **79 / 111 (71.2%)** (`Dev-20 = 17/20 = 85.0%`, **Unseen `HeldOut-91` = 62/91 = 68.1%**, `0` crashes, avg `12.59` steps).
- **Standing on Live Official `realevals.xyz` v2 API (exact same 111 live tasks)**: **#3 overall**, decisively ahead of `google/gemini-2.5-flash` (`58.6%`), `anthropic/claude-sonnet-4.5` (`56.8%`), `google/gemini-2.5-pro` (`50.5%`), `anthropic/claude-sonnet-4` (`48.6%`), and `openai/gpt-5` (`46.8%`), trailing only GUI-RL trained **`anthropic-computer_use` (`84/111 = 75.7%`, -5 tasks)** and **`amazon/nova-act-v1.0` (`82/111 = 73.9%`, -3 tasks)**.
- **Cross-Benchmark OOD Verification (`v1det47`)**: **22 / 47 (46.8%)** on the hardest pure-action `v1` subset across 10 websites including unseen `fly-unified` & `zilloft` (`zilloft` 50% zero-shot, `udriver` 100%, `networkin` 83.3%).

## 2. Head-to-Head Analysis: MiniSkydive RUA v4 (79/111) vs Anthropic Computer Use (84/111)

- **Both PASS**: `72 / 111` (64.9%)
- **Both FAIL**: `20 / 111` (18.0%)
- **ONLY MiniSkydive PASS (7 tasks)**: `v2.dashdish-8`, `v2.gocalendar-10`, `v2.gomail-1`, `v2.gomail-5`, `v2.gomail-11`, `v2.gomail-23`, `v2.networkin-6`
- **ONLY Anthropic CUA PASS (12 tasks)**: `v2.gocalendar-13`, `v2.gomail-17`, `v2.networkin-26`, `v2.staynb-6`, `v2.staynb-19`, `v2.topwork-2`, `v2.topwork-7`, `v2.topwork-8`, `v2.topwork-10`, `v2.topwork-11`, `v2.topwork-12`, `v2.udriver-9`

### Per-Site Apples-to-Apples Breakdown (Live 111 Tasks)

| Website | Tasks | MiniSkydive RUA v4 | Anthropic CUA (#1) | Amazon Nova Act (#2) | Claude Sonnet 4.5 | GPT-5 | Delta vs #1 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| OpenDining | 11 | **11 (100.0%)** | 11 (100.0%) | 9 (81.8%) | 7 (63.6%) | 5 (45.5%) | 0 |
| MarriSuite | 1 | **1 (100.0%)** | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 0 |
| UDriver | 14 | **13 (92.9%)** | 14 (100.0%) | 11 (78.6%) | 11 (78.6%) | 9 (64.3%) | -1 |
| DashDish | 11 | **10 (90.9%)** | 9 (81.8%) | 11 (100.0%) | 7 (63.6%) | 9 (81.8%) | **+1** |
| NetworkIn | 10 | **8 (80.0%)** | 8 (80.0%) | 9 (90.0%) | 4 (40.0%) | 6 (60.0%) | 0 |
| Omnizon | 10 | **8 (80.0%)** | 8 (80.0%) | 7 (70.0%) | 8 (80.0%) | 5 (50.0%) | 0 |
| GoMail | 21 | **15 (71.4%)** | 12 (57.1%) | 17 (81.0%) | 6 (28.6%) | 3 (14.3%) | **+3** |
| GoCalendar | 10 | **5 (50.0%)** | 5 (50.0%) | 5 (50.0%) | 7 (70.0%) | 3 (30.0%) | 0 |
| TopWork | 12 | **5 (41.7%)** | **11 (91.7%)** | 7 (58.3%) | 8 (66.7%) | 8 (66.7%) | **-6** |
| StaynB | 11 | **3 (27.3%)** | **5 (45.5%)** | 5 (45.5%) | 4 (36.4%) | 3 (27.3%) | **-2** |
| **Total** | **111** | **79 (71.2%)** | **84 (75.7%)** | **82 (73.9%)** | **63 (56.8%)** | **52 (46.8%)** | **-5** |

## 3. Failure Taxonomy Across All 32 Failures

1. **Correlated Same-Model S2 Self-Confirmation Bias — `15 / 32 (46.9%)`** (4/12 ONLY-Anthropic tasks: `topwork-2`, `topwork-10`, `topwork-11`, `networkin-26`):
   - Because S1 and S2 both run `deepseek-v4-flash` and S2 reads S1's `working_memory`, S2 repeatedly rubber-stamped flawed completions (e.g., messaging `Alexa Richardson` instead of `Alex Rodriguez` on `topwork-10`; sending a chat message instead of an actual Job Invite on `topwork-2`; unsolicited booking on `staynb-13`).
2. **Non-Semantic Custom React Widgets & Pixel Grounding Blindness — `7 / 32 (21.9%)`** (4/12 ONLY-Anthropic tasks: `topwork-8`, `udriver-9`, `staynb-19`, `gocalendar-13`):
   - `topwork-8` spent 21 steps failing to open/confirm the custom `...` Remove Posting control; `udriver-9` spent 20 steps unable to click the non-button custom Payment Method row to switch from Credits to Cash; `staynb-19` failed to trigger the custom Share modal.
3. **Inefficient Multi-Entity / Cross-Page Traversal Exhausting 25 Steps — `6 / 32 (18.8%)`** (3/12 ONLY-Anthropic tasks: `topwork-7`, `topwork-12`, `staynb-6`):
   - Exhausted the 25-step budget on sequential inspection or searching `/messages/` instead of taking direct shortcuts (filters first, or messaging directly from profile/offer pages).
4. **Irreversible Side-Effects & Destructive Verification Clicks — `4 / 32 (12.5%)`** (1/12 ONLY-Anthropic tasks: `gomail-17`):
   - Archiving wrong dates (`gomail-17`) or S2 clicking open a Guests popup (`staynb-5`, `staynb-17`) that altered final filter state.

## 4. Audited 2026 External CUA Benchmark Matrix

`agi-inc/agisdk` (REAL Bench) stopped receiving updates on `2025-12-05`. The active 2026 benchmarks with current frontier leaderboards are:

| Benchmark | Latest Commit | 2026 Official Leaderboard Reference | Local macOS Runnability |
| --- | :---: | --- | --- |
| **BU Bench V1 / V2.1** (`browser-use/benchmark`) | **`2026-12-25`** | `bu-v4-opus-4-8` (**85%**), `bu-v4-luna` (**78%**), `claude-opus-4-7` (**74%**), `bu-2-0` (**68%**), `gpt-5.5` (**66%**), `gemini-3.5-flash` (**65%**), `qwen3.6-plus` (**45%**), **`BrowserUse 0.13.7 + deepseek-v4-flash` (`37%`)** | **High** (`--browser local_headless`, pluggable `frameworks/` adapters, zero Browser-Use Cloud key required) |
| **OSWorld-Verified / 2.0** (`xlang-ai/OSWorld`) | **`2026-12-22`** | Frontier desktop agents `55%–73%` (OSWorld 2.0 `44%–77.9%`) | Medium (requires Ubuntu VM / Docker) |
| **WebArena-Verified** (`ServiceNow/webarena-verified`) | `2026-03-08` | `64%–69%` | Medium (requires ~60 GB self-hosted Docker containers) |
| **Online-Mind2Web** (`OSU-NLP-Group/Online-Mind2Web`) | `2026-11-04` | Approaching saturation (`90%–99%`) | Medium (live site CAPTCHA/anti-bot variance) |

## 5. RUA v5 Architectural Upgrade Plan (For BU Bench 2026 & REAL v2 #1)

1. **Zero-Trust Adversarial Heterogeneous S2 Verifier**: Strip S1's `working_memory` from S2 verification input, require explicit visual/DOM evidence quotes per atomic goal constraint, and pair `S1=deepseek-v4-flash` with an independent heterogeneous S2 model to eliminate correlated false approvals.
2. **Crop-Zoom Pixel Fallback + DOM/JS Pointer Fallback**: When 2 clicks on a bid yield zero visual diff, crop-zoom around the target control for precise coordinate clicking or inspect parent/sibling clickable ancestors.
3. **Read-Only Verification Discipline & Pre-Commit Gate**: Prevent S2 from altering already-satisfied filter pages and require a strict pre-commit check before irreversible actions (delete, archive, order, book).
4. **Migrate Primary External Benchmark to `browser-use/benchmark` (BU Bench V1/V2.1)**: Plug `MiniSkydive RUA` directly into `frameworks/`, beat official `BrowserUse 0.13.7 + deepseek-v4-flash (37%)` on the exact same model, and climb against 2026 frontier baselines (`GPT-5.5 66%`, `Claude Opus 4.7 74%`, `GPT-6 Luna 78%`, `Claude Opus 4.8 85%`).
