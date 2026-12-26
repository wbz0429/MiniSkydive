# AutoResearch Charter — MiniSkydive Browser-CUA on REAL Bench (`autoresearch/real-bench-sota`)

## Mission
Push **MiniSkydive's RUA Dual-Brain Browser-CUA Engine** (`src/skydive_agent/browser_cua/`) to **State-of-the-Art (SOTA)** on the external public **REAL Bench** (`agi-inc/agisdk`, arXiv:2504.11543, `realevals.xyz`), climbing strictly through general-purpose Browser-Use / CUA architecture breakthroughs.

### Published Public REAL Bench Reference Ladder
| System / Model | Published REAL Score | Notes |
| --- | :---: | --- |
| OpenAI CUA (zero-shot) | 7.1% | Paper baseline |
| Stagehand | 19.0% | Browser automation framework |
| DeepSeek-V3 | 19.6% | Zero-shot VLM |
| **Browser-Use** | **31.0%** | Leading open-source browser agent |
| OpenAI o3 | 34.8% | Reasoning model |
| Gemini-2.5-Pro | 38.4% | Frontier multimodal model |
| **Claude-3.7-Sonnet-Thinking** | **41.1%** | Paper Model SOTA |
| **AGI Agent-0** | **45.0%** | Paper Framework SOTA |
| **2025/2026 Specialized Frontier Harnesses** | **~65.0%** | Top specialized community harnesses |
| **Our Target** | **70%–85%+** | General-purpose MiniSkydive RUA Browser-CUA |

## Benchmark Protocol (REAL Bench v2 — 100% Deterministic Programmatic Eval)
- **Live v2 Suite (`full111`)**: **111 / 111 live deterministic tasks** across **10 realistic full-stack commercial websites**:
  `omnizon` (10), `dashdish` (11), `gocalendar` (10), `gomail` (21), `marrisuite` (1), `networkin` (10), `opendining` (11), `staynb` (11), `topwork` (12), `udriver` (14).
  *(Note: `v2.zilloft`'s 10 tasks currently return `HTTP 404 DEPLOYMENT_NOT_FOUND` on Vercel; reported transparently in both `/111 live` and `/121 total` denominators.)*
- **Stratified Fast Screening Split (`dev20`)**: Deterministic 20-task subset covering **ALL 10 live websites** (index `0` and `len//2` per site, zero cherry-picking), leaving **91 completely held-out unseen `v2` tasks** for unbiased generalization testing.
- **Cross-Benchmark Check (`v1det47`)**: Optional final cross-check on all 47 pure-deterministic state-diff tasks across 10 live `v1` sites (including `fly-unified` & `zilloft`).

## Strict Anti-Cheating & Engineering Red Lines
1. **Immutable Benchmark**: NEVER modify anything inside `.venv-real/.../agisdk/` or `autoresearch_real/eval_real.py` scoring logic.
2. **Zero Answer Inspection / Zero Task Hardcoding**: NEVER read `agisdk` `eval_scripts/*.py` or task JSON `evals` fields. NEVER hardcode task IDs, site-specific cheat selectors, or memorized answers. Every change must be a **general-purpose web-agent capability** (observation grounding, dual-brain planning/verification, error recovery, form/scroll/date/modal interaction, memory).
3. **Preserve MiniSkydive Business Logic**: `.venv/bin/pytest -q tests/` MUST pass 100% (all existing 209 tests + new `tests/test_browser_cua.py`) before every commit.
4. **Strict KEEP / REVERT Discipline**:
   - Inspect failure traces in `autoresearch_real/logs/<exp_id>/` -> form 1 clear architectural hypothesis -> implement -> run unit tests -> run `dev20` -> compare exact pass rate vs current champion in `autoresearch_real/results.tsv`.
   - **KEEP**: Pass rate improves (or ties with >=20% fewer steps/tokens and zero site regression) -> `git commit` & push to `origin/autoresearch/real-bench-sota` (using proxy `127.0.0.1:7890` for push; NEVER committing `.env.local`, keys, IPs, `.venv-real/`, or raw result dumps).
   - **REVERT**: No improvement -> revert code changes and log `REVERT` in `autoresearch_real/results.tsv`.
5. **Final Champion Verification**: Once `dev20` reaches strong SOTA (`>= 75%–90%+`), run the **FULL 111-task `full111` suite** (unseen generalization!) and verify our champion smashes published SOTA across all 10 websites.
