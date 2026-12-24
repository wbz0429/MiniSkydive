# AutoResearch Program: Pushing MiniSkydive Higher on Skydive-Arena (RUA Dual-Brain Track)

> Inspired by Andrej Karpathy's `autoresearch` paradigm (`program.md` + immutable benchmark + `results.tsv` + strict keep-or-revert git loop).

## 1. Mission & Target
- **Repository Fork**: `wbz0429/MiniSkydive` (branch `autoresearch/rua-dual-brain`)
- **North-Star Metric**: **Skydive-Arena 0–1000 Programmatic Score** (primary: `dev5_avg` across `A1 Cups`, `B1 That`, `B3 Foley`, `C1 Stop`, `E3 Mask`; verification gate: `full13_avg` across all 13 tasks).
- **Secondary Metrics**: Fast-action `p50_ttft_ms` (lower is better), `kv_hit_pct` (higher is better), zero `voided` rounds, and 100% pass rate on upstream `pytest` suite.
- **Reference Numbers (Official Paper, `skydive-arena/README.zh-CN.md`)**:
  - Upstream `MiniSkydive` overall: **453.0** (`A1=355, B1=330, B3=52, C1=680, E3=277` -> Dev-5 avg = **338.8**)
  - Closed-source `OpenAI Skydive`: **814.7** (`A1=768, B1=994, B3=938, C1=972, E3=799` -> Dev-5 avg = **894.2**)
- **Model Policy**: Heterogeneous Dual-Brain allowed:
  - Fast System 1 (`S1`): default `deepseek-v4-flash` (`reasoning_effort="none"`, ~800ms TTFT)
  - Slow System 2 (`S2`): `deepseek-v4-flash` (`reasoning_effort="low"`) OR `gpt-6.1-terra` (`reasoning_effort="low"`)
  - Always record exact `models` string in `results.tsv` so pure-architecture deltas and heterogeneous-model deltas stay 100% transparent.

## 2. Immutable Rules (Zero Cheating)
1. **NEVER modify `skydive-arena/`** or **`autoresearch/eval_arena.py`** during hypothesis experiments.
2. **100% Black-Box Interface**: The agent receives ONLY raw rendered viewport pixels and raw rendered Web Audio 16 kHz PCM16 audio, and acts ONLY via mouse & keyboard. Never inspect DOM/JS internals, never enable `allow_slow_bash` in Arena, never hardcode game seeds, game coordinates, or game-specific scripts.
3. **General Desktop Architecture Only**: Every change in `src/skydive_agent/` MUST be a general-purpose real-time computer-use architecture improvement (timing, dual-brain concurrency, audiovisual alignment, state blackboard, coordinate grounding, KV-cache hygiene) that also makes the user's real macOS `MiniSkydive.app` faster and smarter.
4. **Secret Hygiene**: NEVER commit `.env.local`, API keys, or private IP addresses into git.
5. **Regression Gate**: Before committing any `KEEP` experiment, run:
   ```bash
   .venv/bin/pytest -q tests/test_llm_and_asr.py tests/test_platform_prompts_and_aliases.py tests/test_vad_fallback.py
   ```
   All tests MUST pass.

## 3. Two-Stage Evaluation Funnel
1. **Stage A — Fast Targeted Screening (~2–4 min)**:
   - Run affected task(s) on `--mode single --level 1` or `--mode ladder` to validate mechanism and inspect live telemetry (`--verbose`).
2. **Stage B — Fast Dev 5-Task Suite (`--tasks dev5 --mode ladder`, ~10–14 min)**:
   - Tasks: `cups, that, foley, stop, mask` (official `zh`, `advanced`, `ladder` L1–L5, `official` seed).
   - **KEEP Criterion**: `dev5_avg` strictly improves (or matches within noise while cutting `p50_ttft_ms` ≥ 20% with zero regressions across core tasks), `voided == False`, and `pytest` passes.
   - **REVERT Criterion**: No gain, score regression, or broken invariants -> `git checkout -- src/ config.toml` (still log the failed experiment row in `results.tsv` as `REVERT` so we never repeat dead ends!).
3. **Stage C — Full 13-Task Checkpoint (`--tasks all --mode ladder`)**:
   - Run whenever `dev5_avg` improves by ≥ +80 points cumulatively or before finalizing a 10-hour session milestone.

## 4. Prioritized Architectural Hypothesis Queue
- **`H1` — RUA True Asynchronous Non-Blocking Dual-Brain + Symbolic World-State Blackboard + Frame-ID/Epoch CAS**:
  - Decouple System 2 reflection from blocking System 1! Run System 2 asynchronously in a background task on an immutable `(base_frame_seq, plan_epoch)` snapshot (supporting heterogeneous `reflect_model` such as `gpt-6.1-terra`).
  - System 2 writes a compact **Symbolic World-State Blackboard** (`constraints`, `entity_bindings`, `active_subgoal`, `correction`, `confidence`, `base_frame_seq`).
  - System 1 runs continuously without 2–4s freeze pauses, reading the latest blackboard with **Epoch/Frame CAS** (drop stale pixel coordinates if `current_frame_seq - base_frame_seq > delta`, preserve valid symbolic constraints).
  - Never kill an ongoing continuous task on mid-task voice input: inject live speech non-destructively into the running fast loop while keeping the active goal + blackboard intact!
- **`H2` — Audio-Onset Millisecond Frame Ring Buffer (Audiovisual Temporal Grounding)**:
  - Keep a rolling 8-second ring buffer of timestamped viewport frames in `SkyDiveRuntime`.
  - Capture exact VAD `t_onset_ts` (`speech_start - pre_roll_ms`).
  - When a voice utterance arrives while the screen is changing dynamically, automatically attach key frames anchored around `t_onset_ts` (`[frame(t_onset - ~1.5s), frame(t_onset), frame(t_now)]` deduplicated by visual change) with explicit relative millisecond labels (`-1.5s`, `AT VOICE ONSET 0.0s`, `NOW +0.9s`). Directly targets `B1 That` (+400–600 pts potential!) and general video/live-screen reference tasks.
- **`H3` — Legitimate-Repetition-Aware Cycle Detector + Adaptive Fast-Loop Cadence**:
  - Upstream `_detect_cycle` falsely fires after just 2 identical actions (`press enter`, `press enter`), triggering a 2s System 2 freeze + "abandon this sequence" warning!
  - Fix cycle detection to require **visual stagnation** (`visual_diff_ratio < 0.015` across consecutive identical actions) before flagging a stuck loop! If the screen IS advancing (e.g., printing progress bar advancing, cup tracking, continuous hold-drag tracking), NEVER interrupt System 1!
- **`H4` — Speech-Intent Guard (Selective Speech Inhibition for Partial & Final Audio)**:
  - Prevent `partial_speech` speculative actions from firing on negated/quoted/third-party commands, and inject explicit speaker/addressee awareness into live voice notes (`C1 Stop`, `C2 Studio`, `E2 Desk`).
- **`H5` — Continuous Drag/Tracking Motion-Lead & Low-Latency Action Pipeline**:
  - Eliminate unnecessary `post_action_settle_ms` and `post_action_fresh_timeout_ms` overhead during continuous `mouse_down`/`move` tracking or fast single-key rhythm/foley hits; support multi-point predictive `move` velocity lead when visual motion is detected (`E3 Mask`, `B3 Foley`, `A1 Cups`, `A2 Penguin`).
- **`H6` — High-Frequency Visual Trajectory Compression (Optical Diff / Multi-Frame Filmstrip)**:
  - For fast visual tracking (`A1 Cups`, `B3 Foley`), stitch compact timestamped 2×2 / 1×4 motion keyframe grids or attach high-FPS keyframes captured during `wait` windows so System 1 sees smooth sub-second trajectories in a single token-efficient image (`+kv_hit_pct`, lower latency).

## 5. Exact Loop Protocol (Per Iteration)
1. Inspect `autoresearch/results.tsv` and latest failure logs in `autoresearch/logs/` to diagnose the single biggest point-loss root cause.
2. Formulate ONE clean, general architectural hypothesis (`expNNN`).
3. Implement minimal, clean code changes in `src/skydive_agent/` (and add/update unit tests in `tests/`).
4. Run `pytest` regression check.
5. Run Stage A quick sanity test, then Stage B `dev5` benchmark (`--append-tsv`).
6. Compare against best `KEEP` in `results.tsv`:
   - If **KEEP**: `git add src/ config.toml tests/ autoresearch/results.tsv && git commit -m "expNNN: <hypothesis> (dev5: X -> Y)" && export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 && git push origin autoresearch/rua-dual-brain`.
   - If **REVERT**: `git checkout -- src/ config.toml tests/` (keep `results.tsv` row logged as `REVERT` and commit ledger periodically).
7. Repeat until time budget expires or full 13-task target is achieved!
