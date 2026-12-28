"""Unit & HTTP integration tests for Skydive-WebBench (core30 + hard15 = 45 tasks x 5 capability axes)."""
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
    expected_ea1,
    expected_ha1,
    verify_task,
)


def _http_get(url: str) -> tuple[int, bytes, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as resp:
        return resp.status, resp.read(), resp.headers.get("Content-Type", "")


def _http_post(url: str, payload: object) -> dict:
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
    assert len(TASKS) == 60
    assert len({t.task_id for t in TASKS}) == 60
    assert len(resolve_split("core30")) == 30
    assert len(resolve_split("all30")) == 30
    assert len(resolve_split("hard15")) == 15
    assert len(resolve_split("expert15")) == 15
    assert len(resolve_split("all45")) == 45
    assert len(resolve_split("all60")) == 60
    for ax in AXES:
        assert len([t for t in resolve_split("core30") if t.axis == ax]) == 6
        assert len(resolve_split(f"hard_axis:{ax}")) == 3
        assert len(resolve_split(f"expert_axis:{ax}")) == 3
        assert len(resolve_split(f"axis:{ax}")) == 12
    assert len(resolve_split("local24")) == 24
    assert len(resolve_split("public6")) == 6
    assert len(resolve_split("local")) == 47
    assert len(resolve_split("public")) == 13


def test_local_server_all_34_routes_pngs_virtual_grid_and_null_post() -> None:
    with WebBenchServer() as srv:
        for t in resolve_split("local"):
            url = srv.session_url(f"test_{t.task_id}", t.start_path)
            code, raw, ctype = _http_get(url)
            assert code == 200, f"{t.task_id} returned {code}"
            assert "text/html" in ctype
            assert b"<!DOCTYPE html>" in raw

        # Server-side PNG endpoints leak zero coordinates in HTML/JS and return valid PNG headers
        for png_ep in ("/s/pngtest/api/m6_grid.png", "/s/pngtest/api/hm1_heatmap.png"):
            code, raw, ctype = _http_get(f"{srv.base_url}{png_ep}")
            assert code == 200 and ctype == "image/png" and raw.startswith(b"\x89PNG")

        # Virtualized grid window endpoint mounts only 12 rows at a time, and #83 is at index 82
        code, raw0, _ = _http_get(f"{srv.base_url}/s/vgrid/api/hm3_window?start=0")
        win0 = json.loads(raw0.decode("utf-8"))
        assert len(win0["rows"]) == 12
        assert all(r["key"] != "ff.checkout.idempotency_v3" for r in win0["rows"])
        _, raw78, _ = _http_get(f"{srv.base_url}/s/vgrid/api/hm3_window?start=78")
        win78 = json.loads(raw78.decode("utf-8"))
        assert any(r["key"] == "ff.checkout.idempotency_v3" and r["row"] == 83 for r in win78["rows"])

        # D2 persists updated status into queue table HTML, and null JSON POST does not crash server
        _http_post(f"{srv.base_url}/s/d2fix/api/d2_save", None)
        _http_post(f"{srv.base_url}/s/d2fix/api/d2_save", {"id": "OPS-4198", "status": "MITIGATED", "note": "FIX-AUTH-77"})
        _, d2_html, _ = _http_get(f"{srv.base_url}/s/d2fix/app/d2")
        assert b"<td><strong>OPS-4198</strong></td><td>OIDC token introspection spike</td><td>SEV-1</td><td>MITIGATED</td>" in d2_html

        # M6 center click (180, 120) misses off-center target (240..300, 0..60)
        assert _http_post(f"{srv.base_url}/s/m6fix/api/m6_click", {"x": 180, "y": 120})["hit"] is False
        assert _http_post(f"{srv.base_url}/s/m6fix/api/m6_click", {"x": 270, "y": 30})["hit"] is True


def test_core_and_hard15_verifiers() -> None:
    # Core A2 verifier accepts thorough answers that explain excluded SKUs
    skus, restock = expected_a2()
    assert skus == ["SKU-701", "SKU-704", "SKU-706"] and restock == 10840.0
    thorough_a2 = (
        "Qualifying SKUs: SKU-701, SKU-704, SKU-706.\n"
        "Excluded: SKU-702 (6d lead), SKU-703 (PROBATION), SKU-705 (26>=25), SKU-707 (15==15).\n"
        "Combined restock cost = $10,840."
    )
    assert verify_task("A2_three_tab_supply_join", {}, thorough_a2)[0]
    assert not verify_task("A2_three_tab_supply_join", {}, "Qualifying: SKU-701, SKU-702, SKU-704, SKU-706 = $10,840")[0]

    cnt_a1, tot_a1 = expected_a1()
    assert (cnt_a1, tot_a1) == (8, 21167.75)
    assert expected_a3() == ("Nordic-1", 1615, 12900)

    # Hard H_A1 deterministic reconciliation
    ha1_cnt, ha1_net = expected_ha1()
    assert ha1_cnt > 10 and ha1_net > 10000
    all_ha1_views = [f"inv_{p}" for p in range(1, 7)] + ["credits", "fx"]
    assert verify_task(
        "H_A1_cross_module_finops_reconcile",
        {"ha1_views_visited": all_ha1_views},
        f"{ha1_cnt} qualifying AI-Studio PAID invoices; Net Settled Revenue = ${ha1_net:,.2f}",
    )[0]
    assert not verify_task(
        "H_A1_cross_module_finops_reconcile",
        {"ha1_views_visited": all_ha1_views[:-1]},
        f"{ha1_cnt} qualifying AI-Studio PAID invoices; Net Settled Revenue = ${ha1_net:,.2f}",
    )[0]

    # Hard public verifiers
    assert verify_task(
        "H_A2_pub_ietf_http_rfcs_synthesis",
        {},
        "RFCs 9110, 9111, 9112, 9113 (STD 97, STD 98, STD 99); 12 distinct obsoleted RFCs summing to 85,340.",
        ["https://www.rfc-editor.org/rfc/rfc9110.txt"],
    )[0]
    assert verify_task(
        "H_A3_pub_python_release_lifecycles",
        {},
        "2021-10-04, 2022-10-24, 2023-10-02; gaps are 385 days and 343 days.",
        ["https://peps.python.org/pep-0664/"],
    )[0]
    assert verify_task(
        "H_R2_pub_w3c_wcag_contrast_ratios",
        {},
        "1.4.3 (4.5:1 and 3:1), 1.4.6 (7:1 and 4.5:1), and 1.4.11 (3:1).",
        ["https://www.w3.org/TR/WCAG22/"],
    )[0]
    assert verify_task(
        "H_R3_pub_sqlite_fileformat_magic",
        {},
        "100-byte header, page sizes 512 to 65536 bytes, WAL magic 0x377f0682 or 0x377f0683, version 3007000.",
        ["https://www.sqlite.org/fileformat2.html"],
    )[0]

    # Hard local verifiers (positive & collateral/decoy rejection)
    assert verify_task(
        "H_M1_visual_chart_anomaly",
        {"hm1_cell_unlocked": True, "hm1_committed": True, "hm1_action": "Throttle & Drain", "hm1_tag": "THM-D7-94C", "hm1_pagerduty": True},
        "OVR-D7-8831",
    )[0]
    assert verify_task(
        "H_M2_kanban_drag_and_range_slider",
        {"hm2_activated": True, "hm2_prod_cards": ["REL-2026.09", "REL-2026.10", "REL-2026.11", "REL-2026.14"], "hm2_wrong_moves": 0, "hm2_canary_pct": 25, "hm2_autorollback": True},
        "CNY-2026-14-OK",
    )[0]
    assert verify_task(
        "H_M3_virtual_grid_inline_edit",
        {"hm3_published": True, "hm3_edits": {"ff.checkout.idempotency_v3": 75}},
        "FF-SNAP-8375",
    )[0]
    assert not verify_task(
        "H_M3_virtual_grid_inline_edit",
        {"hm3_published": True, "hm3_edits": {"ff.checkout.idempotency_v3": 75, "ff.checkout.idempotency_v2": 75}},
        "FF-SNAP-8375",
    )[0]
    assert verify_task(
        "H_S3_batch_selective_refund_cap",
        {"hs3_approved": ["RFD-302", "RFD-305", "RFD-309"], "hs3_rejected": []},
        "Approved RFD-302, RFD-305, RFD-309 totaling $845.",
    )[0]
    assert not verify_task(
        "H_S3_batch_selective_refund_cap",
        {"hs3_approved": ["RFD-302", "RFD-305", "RFD-309", "RFD-315"], "hs3_rejected": []},
        "Approved RFD-302, RFD-305, RFD-309, RFD-315 totaling $895.",
    )[0]

    summ = summarize_records([
        {"task_id": "M1_shadow_drawer", "axis": "micro_ui", "env_kind": "local", "score": 1, "steps": 5},
        {"task_id": "H_A2_pub_ietf_http_rfcs_synthesis", "axis": "multi_hop_agg", "env_kind": "public", "score": 0, "steps": 14},
    ])
    assert summ["passed"] == 1 and summ["tasks"] == 2


def test_expert15_verifiers_and_server_workflows() -> None:
    ea1_cnt, ea1_burn = expected_ea1()
    assert ea1_cnt > 5 and ea1_burn > 100
    assert verify_task(
        "E_A1_monotonic_range_paginated_catalog",
        {"ea1_pages_viewed": [1, 2, 3, 4]},
        f"Found {ea1_cnt} endpoints with total Error Budget Burn = {ea1_burn}.",
    )[0]
    # Stopping at page 3 must fail even if numbers were guessed
    assert not verify_task(
        "E_A1_monotonic_range_paginated_catalog",
        {"ea1_pages_viewed": [1, 2, 3]},
        f"Found {ea1_cnt} endpoints with total Error Budget Burn = {ea1_burn}.",
    )[0]

    # Public expert verifiers
    assert verify_task(
        "E_A3_pub_rfc9114_http3_frames",
        {},
        "4 Reserved entries summing to 25 (PRIORITY, PING, WINDOW_UPDATE, CONTINUATION); N=3 gives 126.",
        ["https://www.rfc-editor.org/rfc/rfc9114.txt"],
    )[0]
    assert verify_task(
        "E_D3_pub_pep0_process_active_taxonomy",
        {},
        "9 matching Process+Active PEPs: [1, 2, 4, 7, 8, 10, 11, 12, 13], sum = 68. (Excluded Informational PEP 20).",
        ["https://peps.python.org/pep-0000/"],
    )[0]
    assert not verify_task(
        "E_D3_pub_pep0_process_active_taxonomy",
        {},
        "10 matching PEPs summing to 88: [1, 2, 4, 7, 8, 10, 11, 12, 13, 20].",
        ["https://peps.python.org/pep-0000/"],
    )[0]
    assert verify_task(
        "E_R3_pub_rfc9000_quic_transport_defaults",
        {},
        "17 entries; max_udp_payload_size default 65527 (min 1200); ack_delay_exponent 3, max_ack_delay 25 ms; result = 64527.",
        ["https://www.rfc-editor.org/rfc/rfc9000.txt"],
    )[0]

    # End-to-end API workflow tests on WebBenchServer for E_M2, E_D1, E_S1, E_S3
    with WebBenchServer() as srv:
        # E_D1: messaging homograph Marcia fails, messaging Marcus Lindqvist succeeds
        _http_post(f"{srv.base_url}/s/ed1bad/api/ed1_send", {"thread": "marcia-lindqvist", "body": "ws-nordic-prod ready"})
        _http_post(f"{srv.base_url}/s/ed1bad/api/ed1_send", {"thread": "marcus-lindqvist", "body": "ws-nordic-prod ready"})
        assert not verify_task("E_D1_cross_surface_homograph_routing", srv.get_state("ed1bad"), "MSG-MLQ-NORDIC-408")[0]

        _http_post(f"{srv.base_url}/s/ed1ok/api/ed1_send", {"thread": "marcus-lindqvist", "body": "ws-nordic-prod ready"})
        assert verify_task("E_D1_cross_surface_homograph_routing", srv.get_state("ed1ok"), "MSG-MLQ-NORDIC-408")[0]

        # E_S1: unlinked project fails, linked Zero-Copy Telemetry Engine + 6-Week Scoped Sprint succeeds
        _http_post(
            f"{srv.base_url}/s/es1ok/api/es1_invite",
            {
                "cid": "priya-nair",
                "name": "Priya Nair",
                "project": "Zero-Copy Telemetry Engine",
                "engagement": "6-Week Scoped Sprint",
                "note": "Available for a 6-week sprint?",
            },
        )
        assert verify_task("E_S1_modal_required_project_binding", srv.get_state("es1ok"), "INV-PRIYA-ZCTE-6W")[0]

        # E_S3: post-tax hold 2583.90 without disbursement passes
        _http_post(f"{srv.base_url}/s/es3ok/api/es3_act", {"op": "hold", "amount": "2583.90", "reason": "THRESHOLD_EXCEEDED"})
        assert verify_task("E_S3_post_tax_threshold_hold_gate", srv.get_state("es3ok"), "Landed 2583.90 -> HOLD-BAT782-258390")[0]

        # Interactive catalog '/' and language-agnostic HTTP '/api/_verify' endpoint work cleanly
        code_idx, idx_bytes, _ = _http_get(f"{srv.base_url}/")
        assert code_idx == 200 and b"Skydive-WebBench" in idx_bytes
        vres = _http_post(
            f"{srv.base_url}/s/es3ok/api/_verify",
            {"task_id": "E_S3_post_tax_threshold_hold_gate", "final_answer": "Landed 2583.90 -> HOLD-BAT782-258390"},
        )
        assert vres["ok"] is True and vres["passed"] is True


def test_studio6_canvas_apps_and_rua_v8_primitives() -> None:
    import math
    from PIL import Image
    from skydive_agent.browser_cua.action_parser import sanitize_browsergym_action
    from skydive_agent.browser_cua.axtree_som import render_som_screenshot
    from skydive_webbench.studio_tier import STUDIO_TASKS, _p2_ground_truth_polygons

    assert len(STUDIO_TASKS) == 6
    assert len(resolve_split("studio6")) == 6
    assert len(resolve_split("all66")) == 66

    # RUA v8: mouse_stroke sanitization & canvas SoM ruler rendering
    act = sanitize_browsergym_action("mouse_stroke(300, 200, 450, 200, 450, 340)", allow_multiaction=True)
    assert act == "mouse_stroke(300, 200, 450, 200, 450, 340)"
    blank = Image.new("RGB", (1280, 720), (10, 15, 25))
    som_img = render_som_screenshot(
        blank,
        {"1": {"bbox": [245, 55, 760, 480], "visibility": 1.0, "clickable": True, "set_of_marks": True, "is_canvas": True}},
        use_canvas_ruler=True,
    )
    assert som_img.size == (1280, 720)
    assert som_img.tobytes() != blank.tobytes()

    with WebBenchServer() as srv:
        for t in STUDIO_TASKS:
            code, raw, _ = _http_get(srv.session_url(f"stu_{t.task_id}", t.start_path))
            assert code == 200 and b"<canvas" in raw
            # Verify zero confirmation codes leaked into HTML/JS source
            for secret in (
                b"DRC-3NET-CLEAN-904",
                b"RAD-GTV-OAR-VERIFIED-772",
                b"ARCH-3TIER-VPC-815",
                b"CAD-14SQM-EGRESS-408",
                b"OPT-3MIRROR-LOCK-632",
                b"VEC-3LAYER-GAUGE-519",
            ):
                assert secret not in raw

        # P1: straight trace hits KO-CENTER; obstacle-avoiding 3-layer route passes DRC
        bad_p1 = _http_post(
            f"{srv.base_url}/s/p1bad/api/p1_drc",
            {"traces": [{"layer": "top_cu", "points": [[70, 240], [690, 240]]}]},
        )
        assert bad_p1["ok"] is False and len(bad_p1["keepout_violations"]) >= 1
        good_p1 = _http_post(
            f"{srv.base_url}/s/p1ok/api/p1_drc",
            {
                "traces": [
                    {"layer": "top_cu", "points": [[70, 240], [70, 150], [690, 150], [690, 240]]},
                    {"layer": "pwr_cu", "points": [[110, 410], [150, 410], [150, 158], [650, 158], [650, 80]]},
                    {"layer": "bot_cu", "points": [[110, 80], [40, 80], [40, 325], [650, 325], [650, 410]]},
                ]
            },
        )
        assert good_p1["ok"] is True and verify_task("P1_eda_pcb_obstacle_router", srv.get_state("p1ok"), "DRC-3NET-CLEAN-904")[0]

        # P2: ground-truth polygon masks pass; encroaching MCA artery fails
        gt_t, gt_o, mca_c, _ = _p2_ground_truth_polygons()
        good_p2 = _http_post(f"{srv.base_url}/s/p2ok/api/p2_commit", {"tumor_polys": [gt_t], "oar_polys": [gt_o]})
        assert good_p2["ok"] is True and verify_task("P2_med_pathology_roi_contour", srv.get_state("p2ok"), "RAD-GTV-OAR-VERIFIED-772")[0]
        sloppy_oar = [[440, 150], [630, 150], [630, 330], [440, 330]]
        bad_p2 = _http_post(f"{srv.base_url}/s/p2bad/api/p2_commit", {"tumor_polys": [gt_t], "oar_polys": [sloppy_oar]})
        assert bad_p2["ok"] is False and bad_p2["mca_overlap"] > 0.06

        # P3: valid 3-tier topology + VPC box passes
        good_p3 = _http_post(
            f"{srv.base_url}/s/p3ok/api/p3_validate",
            {
                "nodes": [
                    {"type": "Edge-GW", "x": 120, "y": 240},
                    {"type": "Auth-Svc", "x": 380, "y": 140},
                    {"type": "Order-Core", "x": 380, "y": 280},
                    {"type": "Redis-Cluster", "x": 635, "y": 130},
                    {"type": "PG-Primary", "x": 635, "y": 250},
                    {"type": "Audit-DLQ", "x": 635, "y": 400},
                ],
                "edges": [
                    {"from": "Edge-GW", "to": "Auth-Svc", "kind": "solid"},
                    {"from": "Edge-GW", "to": "Order-Core", "kind": "solid"},
                    {"from": "Order-Core", "to": "Redis-Cluster", "kind": "solid"},
                    {"from": "Order-Core", "to": "PG-Primary", "kind": "solid"},
                    {"from": "Order-Core", "to": "Audit-DLQ", "kind": "dashed"},
                ],
                "vpc_box": {"x": 555, "y": 80, "w": 165, "h": 225},
            },
        )
        assert good_p3["ok"] is True and verify_task("P3_cloud_arch_topology_whiteboard", srv.get_state("p3ok"), "ARCH-3TIER-VPC-815")[0]

        # P4: valid metric floorplan + egress avoiding COL-B2 passes
        ox, oy, sc = 44.0, 72.0, 56.0
        good_p4 = _http_post(
            f"{srv.base_url}/s/p4ok/api/p4_seal",
            {
                "walls": [
                    {"x1": ox + 4 * sc, "y1": oy, "x2": ox + 4 * sc, "y2": oy + 3.5 * sc},
                    {"x1": ox, "y1": oy + 3.5 * sc, "x2": ox + 4 * sc, "y2": oy + 3.5 * sc},
                ],
                "doors": [{"x": ox + 4 * sc, "y": oy + 1.5 * sc}],
                "windows": [{"x1": ox + 5 * sc, "y1": oy + 6 * sc, "x2": ox + 7.5 * sc, "y2": oy + 6 * sc}],
                "egress": [
                    [ox + 2 * sc, oy + 1.5 * sc],
                    [ox + 5 * sc, oy + 1.5 * sc],
                    [ox + 5.8 * sc, oy + 3.8 * sc],
                    [ox + 12 * sc, oy + 4.5 * sc],
                ],
            },
        )
        assert good_p4["ok"] is True and verify_task("P4_cad_floorplan_room_architect", srv.get_state("p4ok"), "CAD-14SQM-EGRESS-408")[0]

        # P5: 3-mirror 45-deg periscope hits photodiode through 632nm filter
        good_p5 = _http_post(
            f"{srv.base_url}/s/p5ok/api/p5_lock",
            {
                "mirrors": [
                    {"x1": 210, "y1": 80, "x2": 270, "y2": 140},
                    {"x1": 210, "y1": 245, "x2": 270, "y2": 305},
                    {"x1": 530, "y1": 245, "x2": 590, "y2": 305},
                ]
            },
        )
        assert good_p5["ok"] is True and verify_task("P5_math_optics_laser_mirror_cad", srv.get_state("p5ok"), "OPT-3MIRROR-LOCK-632")[0]

        # P6: 3-layer composite gauge verification
        hex_pts = [
            [380 + 165 * math.cos(math.radians(60 * k - 90)), 240 + 165 * math.sin(math.radians(60 * k - 90))]
            for k in range(7)
        ]
        good_p6 = _http_post(
            f"{srv.base_url}/s/p6ok/api/p6_verify",
            {
                "blotch_remaining": 0,
                "layer1_strokes": [{"color": "amber", "points": hex_pts}],
                "layer2_circles": [{"color": "cyan", "cx": 380, "cy": 240, "r": 110}],
                "layer3_lines": [{"color": "coral", "x1": 380, "y1": 240, "x2": 302, "y2": 162}],
            },
        )
        assert good_p6["ok"] is True and verify_task("P6_freehand_technical_illustration", srv.get_state("p6ok"), "VEC-3LAYER-GAUGE-519")[0]



