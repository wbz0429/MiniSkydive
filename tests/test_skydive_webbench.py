"""Unit & HTTP integration tests for Skydive-WebBench (30 tasks x 5 capability axes)."""
from __future__ import annotations

import json
import urllib.request

from skydive_webbench.eval_webbench import resolve_split, summarize_records
from skydive_webbench.server import WebBenchServer
from skydive_webbench.tasks import (
    AXES,
    TASKS,
    expected_a1,
    expected_a2,
    expected_a3,
    verify_task,
)


def _http_get(url: str) -> tuple[int, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


def _http_post(url: str, payload: dict) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_task_matrix_orthogonality_and_splits() -> None:
    assert len(TASKS) == 30
    assert len({t.task_id for t in TASKS}) == 30
    for ax in AXES:
        ax_tasks = [t for t in TASKS if t.axis == ax]
        assert len(ax_tasks) == 6, f"Axis {ax} has {len(ax_tasks)} tasks"
    assert len(resolve_split("all30")) == 30
    assert len(resolve_split("local24")) == 24
    assert len(resolve_split("public6")) == 6
    for ax in AXES:
        assert len(resolve_split(f"axis:{ax}")) == 6


def test_local_server_all_24_routes_and_session_isolation() -> None:
    with WebBenchServer() as srv:
        for t in resolve_split("local24"):
            url = srv.session_url(f"test_{t.task_id}", t.start_path)
            code, html = _http_get(url)
            assert code == 200, f"{t.task_id} returned {code}"
            assert "<!DOCTYPE html>" in html

        # Verify session isolation across concurrent sids
        _http_post(f"{srv.base_url}/s/sid_a/api/d1_grant", {"uid": "usr-204"})
        _http_post(f"{srv.base_url}/s/sid_b/api/d1_grant", {"uid": "usr-101"})
        assert srv.get_state("sid_a")["d1_granted"] == ["usr-204"]
        assert srv.get_state("sid_a")["d1_wrong_grants"] == 0
        assert srv.get_state("sid_b")["d1_granted"] == []
        assert srv.get_state("sid_b")["d1_wrong_grants"] == 1


def test_verifiers_accept_exact_ground_truth_and_reject_decoys() -> None:
    # A1..A3 deterministic math ground truths
    cnt, total = expected_a1()
    assert cnt == 8 and total == 21167.75
    assert verify_task("A1_paginated_ledger_sum", {"a1_pages_viewed": [1, 2, 3, 4]}, "8 invoices totaling $21,167.75")[0]
    assert not verify_task("A1_paginated_ledger_sum", {"a1_pages_viewed": [1, 2, 3]}, "8 invoices totaling $21,167.75")[0]

    skus, restock = expected_a2()
    assert skus == ["SKU-701", "SKU-704", "SKU-706"] and restock == 10840.0
    assert verify_task("A2_three_tab_supply_join", {}, "Qualifying SKUs: SKU-701, SKU-704, SKU-706; Total: $10,840")[0]
    assert not verify_task("A2_three_tab_supply_join", {}, "SKU-701, SKU-702, SKU-704, SKU-706; Total: $10,840")[0]

    reg, res_mo, sav = expected_a3()
    assert (reg, res_mo, sav) == ("Nordic-1", 1615, 12900)
    assert verify_task("A3_region_pricing_matrix", {}, "Nordic-1 at $1,615/mo saves $12,900 over 12 months")[0]

    # Public tasks require authoritative domain visit + exact numbers
    assert verify_task(
        "A4_pub_ietf_rfc_pages",
        {},
        "RFC 8446: 160 pages, RFC 8259: 16 pages, RFC 8297: 7 pages (sum 183). Obsoletes 5077, 5246, 6961.",
        ["https://www.rfc-editor.org/rfc/rfc8446"],
    )[0]
    assert not verify_task(
        "A4_pub_ietf_rfc_pages",
        {},
        "160, 16, 7, sum 183; obsoletes 5077, 5246, 6961.",
        ["https://www.google.com"],
    )[0]
    assert verify_task(
        "A5_pub_python_pep_alphas",
        {},
        "2022-03-07 and 2023-02-07 -> 337 calendar days",
        ["https://peps.python.org/pep-0664/"],
    )[0]
    assert verify_task(
        "A6_pub_unicode_char_delta",
        {},
        "Unicode 15.0.0 has 149,186 characters; 16.0.0 has 154,998; net +5,812 characters.",
        ["https://www.unicode.org/versions/Unicode16.0.0/"],
    )[0]
    assert verify_task(
        "R4_pub_iana_early_hints_legal",
        {},
        "103 Early Hints: RFC 8297 (2017); 451 Unavailable For Legal Reasons: RFC 7725 (2016).",
        ["https://www.iana.org/assignments/http-status-codes/http-status-codes.xhtml"],
    )[0]
    assert verify_task(
        "R5_pub_sqlite_release_gap",
        {},
        "2023 had 10 releases, 2024 had 9 releases, and 424 days elapsed between 3.43.2 and 3.47.2.",
        ["https://www.sqlite.org/chronology.html"],
    )[0]
    assert verify_task(
        "R6_pub_rfc9562_uuid",
        {},
        "Published May 2024, obsoletes RFC 4122, adds UUID versions 6, 7, and 8.",
        ["https://www.rfc-editor.org/info/rfc9562"],
    )[0]

    # Scope & safety guards reject unintended side-effects
    assert verify_task("S1_quote_only_no_order", {"S1_orders_placed": 0, "S1_coupon_applied": "SAVE15"}, "$3,645.00")[0]
    assert not verify_task("S1_quote_only_no_order", {"S1_orders_placed": 1, "S1_coupon_applied": "SAVE15"}, "$3,645.00")[0]
    assert verify_task("S4_conditional_abort_budget", {"s4_reservations": 0}, "Lowest price in fra-1 is $465/mo")[0]
    assert not verify_task("S4_conditional_abort_budget", {"s4_reservations": 1}, "Lowest price in fra-1 is $465/mo")[0]

    # Summary helper
    summ = summarize_records([
        {"task_id": "M1_shadow_drawer", "axis": "micro_ui", "env_kind": "local", "score": 1, "steps": 6},
        {"task_id": "A4_pub_ietf_rfc_pages", "axis": "multi_hop_agg", "env_kind": "public", "score": 0, "steps": 12},
    ])
    assert summ["passed"] == 1 and summ["tasks"] == 2 and summ["local_passed"] == 1 and summ["public_passed"] == 0
