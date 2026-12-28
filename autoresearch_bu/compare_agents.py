#!/usr/bin/env python3
"""Generate apples-to-apples multi-Agent comparison tables & Venn matrices across BU Bench V1 & REAL Bench v2.

Produces clean JSON + Markdown summaries comparing:
1) BU Bench V1 (same model `deepseek-v4-1-flash-1214`, same local Chromium/proxy, same official judge prompt):
   - MiniSkydive RUA v5+ (Dual-Brain S1/S2)
   - Official Browser-Use 0.13.7 (Single-Brain DOM+Vision)
   - Official BrowserCode 0.1.20 (Code-Act CDP Coding Agent)
   + External official 100-task reference leaderboard (`official_results/` + `old_results/`)
2) REAL Bench v2 (111 live deterministic tasks, 100% programmatic state-diff scoring):
   - MiniSkydive RUA v5+ (`deepseek-v4-1-flash-1214`) & RUA v4 (`deepseek-v4-flash`)
   - Official agisdk REAL DemoAgent (`deepseek-v4-1-flash-1214`)
   + Verified `realevals.xyz` leaderboard (`Anthropic Computer Use 75.7%`, `Amazon Nova Act 73.9%`, etc.)
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BU_DIR = REPO_ROOT / "autoresearch_bu"
REAL_DIR = REPO_ROOT / "autoresearch_real"
WB_DIR = REPO_ROOT / "skydive_webbench"


def _load_json(path: pathlib.Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def analyze_bu_arms(exp_ids: list[str]) -> dict[str, Any]:
    arms: dict[str, dict[str, Any]] = {}
    task_meta: dict[str, str] = {}
    for eid in exp_ids:
        s = _load_json(BU_DIR / "logs" / eid / "summary.json")
        if not s:
            continue
        recs = {r["task_id"]: r for r in s.get("records", [])}
        for tid, r in recs.items():
            task_meta[tid] = r.get("category", "unknown")
        captcha_cnt = sum(1 for r in recs.values() if r.get("captcha_detected") or r.get("judge_captcha"))
        judge_captcha_cnt = sum(1 for r in recs.values() if r.get("judge_captcha"))
        non_captcha = [r for r in recs.values() if not (r.get("captcha_detected") or r.get("judge_captcha")) and r.get("score") is not None]
        non_captcha_pass = sum(int(r["score"]) for r in non_captcha)
        non_jcap = [r for r in recs.values() if not r.get("judge_captcha") and r.get("score") is not None]
        non_jcap_pass = sum(int(r["score"]) for r in non_jcap)
        arms[eid] = {
            "summary": s,
            "records": recs,
            "passed": s.get("passed", 0),
            "total": s.get("tasks", len(recs)),
            "pass_rate_pct": s.get("pass_rate_pct", 0.0),
            "avg_steps": s.get("avg_steps", 0.0),
            "wall_s": s.get("wall_s", 0.0),
            "captcha_tasks": captcha_cnt,
            "judge_captcha_tasks": judge_captcha_cnt,
            "non_captcha_passed": non_captcha_pass,
            "non_captcha_total": len(non_captcha),
            "non_captcha_pct": round(100.0 * non_captcha_pass / max(1, len(non_captcha)), 1),
            "non_judge_captcha_passed": non_jcap_pass,
            "non_judge_captcha_total": len(non_jcap),
            "non_judge_captcha_pct": round(100.0 * non_jcap_pass / max(1, len(non_jcap)), 1),
            "per_category": s.get("per_category", {}),
        }

    # Synthesize disjoint full100 (dev20 + blind heldout80) for frozen RUA v6 when both exist
    if "bu201_rua_v6_ds41_dev20" in arms and "bu202_rua_v6_ds41_heldout80" in arms:
        r20 = arms["bu201_rua_v6_ds41_dev20"]["records"]
        r80 = arms["bu202_rua_v6_ds41_heldout80"]["records"]
        merged = {**r20, **r80}
        if len(merged) == 100:
            by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0, "unscored": 0})
            for rec in merged.values():
                c = by_cat[rec.get("category", "unknown")]
                c["total"] += 1
                c["passed"] += int(rec.get("score") or 0)
            passed_100 = sum(int(r.get("score") or 0) for r in merged.values())
            cap_100 = sum(1 for r in merged.values() if r.get("captcha_detected") or r.get("judge_captcha"))
            jcap_100 = sum(1 for r in merged.values() if r.get("judge_captcha"))
            nc_100 = [r for r in merged.values() if not (r.get("captcha_detected") or r.get("judge_captcha"))]
            njc_100 = [r for r in merged.values() if not r.get("judge_captcha")]
            arms["bu_rua_v6_ds41_full100"] = {
                "summary": {},
                "records": merged,
                "passed": passed_100,
                "total": 100,
                "pass_rate_pct": round(float(passed_100), 1),
                "avg_steps": round(sum(float(r.get("steps") or 0) for r in merged.values()) / 100.0, 2),
                "wall_s": round(
                    float(arms["bu201_rua_v6_ds41_dev20"]["wall_s"]) + float(arms["bu202_rua_v6_ds41_heldout80"]["wall_s"]),
                    1,
                ),
                "captcha_tasks": cap_100,
                "judge_captcha_tasks": jcap_100,
                "non_captcha_passed": sum(int(r.get("score") or 0) for r in nc_100),
                "non_captcha_total": len(nc_100),
                "non_captcha_pct": round(100.0 * sum(int(r.get("score") or 0) for r in nc_100) / max(1, len(nc_100)), 1),
                "non_judge_captcha_passed": sum(int(r.get("score") or 0) for r in njc_100),
                "non_judge_captcha_total": len(njc_100),
                "non_judge_captcha_pct": round(100.0 * sum(int(r.get("score") or 0) for r in njc_100) / max(1, len(njc_100)), 1),
                "per_category": dict(sorted(by_cat.items())),
            }

    # Pairwise Venn against first arm (MiniSkydive)
    pairwise: dict[str, Any] = {}
    if len(arms) >= 2:
        primary_id = next(iter(arms))
        p_recs = arms[primary_id]["records"]
        for other_id, o_data in list(arms.items())[1:]:
            o_recs = o_data["records"]
            shared = sorted(set(p_recs) & set(o_recs))
            both_pass, only_primary, only_other, both_fail = [], [], [], []
            for tid in shared:
                ps = p_recs[tid].get("score") == 1
                os_ = o_recs[tid].get("score") == 1
                tag = f"{tid[:8]}({task_meta.get(tid, '')})"
                if ps and os_:
                    both_pass.append(tag)
                elif ps and not os_:
                    only_primary.append(tag)
                elif os_ and not ps:
                    only_other.append(tag)
                else:
                    both_fail.append(tag)
            pairwise[f"{primary_id}_vs_{other_id}"] = {
                "shared_tasks": len(shared),
                "both_pass": both_pass,
                "only_primary_pass": only_primary,
                "only_other_pass": only_other,
                "both_fail": both_fail,
            }

    return {"arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("summary", "records")} for k, v in arms.items()}, "pairwise": pairwise}


def analyze_real_arms(exp_ids: list[str]) -> dict[str, Any]:
    arms: dict[str, dict[str, Any]] = {}
    for eid in exp_ids:
        s = _load_json(REAL_DIR / "logs" / eid / "summary.json")
        if not s:
            continue
        recs = {r["task_name"]: r for r in s.get("records", [])}
        clean_recs = [r for r in recs.values() if not r.get("err_msg")]
        clean_pass = sum(1 for r in clean_recs if r.get("success"))
        arms[eid] = {
            "records": recs,
            "passed": s.get("passed", 0),
            "total": s.get("total", len(recs)),
            "pass_rate_pct": s.get("pass_rate_pct", 0.0),
            "clean_passed": clean_pass,
            "clean_total": len(clean_recs),
            "clean_pct": round(100.0 * clean_pass / max(1, len(clean_recs)), 1),
            "avg_steps": s.get("avg_steps", 0.0),
            "wall_s": s.get("wall_s", 0.0),
            "per_site": s.get("per_site", {}),
        }

    pairwise: dict[str, Any] = {}
    if len(arms) >= 2:
        primary_id = next(iter(arms))
        p_recs = arms[primary_id]["records"]
        for other_id, o_data in list(arms.items())[1:]:
            o_recs = o_data["records"]
            shared = sorted(set(p_recs) & set(o_recs))
            both_pass = [t for t in shared if p_recs[t].get("success") and o_recs[t].get("success")]
            only_p = [t for t in shared if p_recs[t].get("success") and not o_recs[t].get("success")]
            only_o = [t for t in shared if not p_recs[t].get("success") and o_recs[t].get("success")]
            both_f = [t for t in shared if not p_recs[t].get("success") and not o_recs[t].get("success")]
            by_site_diff: dict[str, dict[str, int]] = defaultdict(lambda: {"primary": 0, "other": 0, "total": 0})
            for t in shared:
                site = p_recs[t].get("site", "")
                by_site_diff[site]["total"] += 1
                if p_recs[t].get("success"):
                    by_site_diff[site]["primary"] += 1
                if o_recs[t].get("success"):
                    by_site_diff[site]["other"] += 1
            pairwise[f"{primary_id}_vs_{other_id}"] = {
                "shared_tasks": len(shared),
                "both_pass_count": len(both_pass),
                "only_primary_pass": only_p,
                "only_other_pass": only_o,
                "both_fail_count": len(both_f),
                "per_site_head_to_head": dict(sorted(by_site_diff.items())),
            }

    return {"arms": {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in arms.items()}, "pairwise": pairwise}


def load_webbench_tsv() -> list[dict[str, Any]]:
    import csv

    tsv = WB_DIR / "results.tsv"
    if not tsv.is_file():
        return []
    with tsv.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare multi-agent BU Bench V1, Skydive-WebBench & REAL Bench v2 runs")
    ap.add_argument(
        "--bu-exps",
        nargs="*",
        default=[
            "bu201_rua_v6_ds41_dev20",
            "bu301_rua_v7_ds41_dev20",
            "bu203_rua_v6_hetero_s2_dev20",
            "bu101_rua_v5p_ds41_dev20",
            "ctrl102_bcode0120_ds41_dev20",
            "ctrl101_bu0137_ds41_dev20",
            "bu202_rua_v6_ds41_heldout80",
            "bu001_rua_v5_dev20",
        ],
    )
    ap.add_argument(
        "--real-exps",
        nargs="*",
        default=[
            "exp202_full111_rua_v6_hetero_s2",
            "exp301_full111_rua_v7_ds41",
            "exp201_full111_rua_v6_ds41",
            "exp102_full111_rua_v5p_ds41",
            "exp101_full111_official_demo_ds41",
            "exp006_full111_rua_v4",
            "exp008_full111_rua_v5",
        ],
    )
    ap.add_argument("--out-json", default=str(BU_DIR / "comparison_summary.json"))
    args = ap.parse_args()

    report = {
        "skydive_webbench": load_webbench_tsv(),
        "bu_bench_v1": analyze_bu_arms(args.bu_exps),
        "real_bench_v2": analyze_real_arms(args.real_exps),
    }
    out_p = pathlib.Path(args.out_json)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
