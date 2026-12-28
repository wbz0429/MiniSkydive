"""Professional Visual, CAD & Precision Drawing Studio Tier (`studio6`) for Skydive-WebBench.

Six full-screen (`1280x720`, zero-scroll) HTML5 `<canvas>` professional engineering and
illustration applications requiring genuine continuous pointer drawing (`mouse_stroke` /
`mouse_drag`), multi-layer/multi-tool state switching, spatial geometry calculation, and
obstacle-aware visual verification:

- `P1_eda_pcb_obstacle_router`: Multi-layer PCB copper trace router with 3 BGA Keep-Out zones & DRC verification
- `P2_med_pathology_roi_contour`: Neuro-MRI lobulated tumor & OAR polygon contouring (sparing adjacent MCA artery)
- `P3_cloud_arch_topology_whiteboard`: 3-tier cloud architecture whiteboard (node layout, sync/fallback arrows, VPC box)
- `P4_cad_floorplan_room_architect`: 2D metric architectural CAD floorplan (4.0m x 3.5m vault, fire door, window, egress path)
- `P5_math_optics_laser_mirror_cad`: Geometric optics ray-tracing bench (hand-drawn angled mirrors steering a 632nm laser)
- `P6_freehand_technical_illustration`: 3-layer industrial gauge vector studio (artifact erasing, hexagon frame, compass ring, 135-deg needle)

All verification runs 100% deterministically in Python on the backend (exact segment-AABB collision,
PIL polygon raster IoU, directed graph isomorphism, metric wall/door raycast, vector ray-tracing, and
per-layer geometric tolerance checks) with zero confirmation codes present in client HTML/JS.
"""
from __future__ import annotations

import html
import json
import math
from typing import Any

from PIL import Image, ImageDraw

from .tasks import TaskSpec


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


# ---------------------------------------------------------------------------
# Geometric & Raster Verification Primitives (Pure Python + Pillow)
# ---------------------------------------------------------------------------
def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_intersect(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> bool:
    d1 = _ccw(cx, cy, dx, dy, ax, ay)
    d2 = _ccw(cx, cy, dx, dy, bx, by)
    d3 = _ccw(ax, ay, bx, by, cx, cy)
    d4 = _ccw(ax, ay, bx, by, dx, dy)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    eps = 1e-6
    if abs(d1) <= eps and min(cx, dx) - eps <= ax <= max(cx, dx) + eps and min(cy, dy) - eps <= ay <= max(cy, dy) + eps:
        return True
    if abs(d2) <= eps and min(cx, dx) - eps <= bx <= max(cx, dx) + eps and min(cy, dy) - eps <= by <= max(cy, dy) + eps:
        return True
    if abs(d3) <= eps and min(ax, bx) - eps <= cx <= max(ax, bx) + eps and min(ay, by) - eps <= cy <= max(ay, by) + eps:
        return True
    if abs(d4) <= eps and min(ax, bx) - eps <= dx <= max(ax, bx) + eps and min(ay, by) - eps <= dy <= max(ay, by) + eps:
        return True
    return False


def _seg_intersects_rect(
    x1: float, y1: float, x2: float, y2: float,
    rx: float, ry: float, rw: float, rh: float,
) -> bool:
    rx2, ry2 = rx + rw, ry + rh
    if (rx <= x1 <= rx2 and ry <= y1 <= ry2) or (rx <= x2 <= rx2 and ry <= y2 <= ry2):
        return True
    edges = [
        (rx, ry, rx2, ry),
        (rx2, ry, rx2, ry2),
        (rx2, ry2, rx, ry2),
        (rx, ry2, rx, ry),
    ]
    return any(_segments_intersect(x1, y1, x2, y2, ex1, ey1, ex2, ey2) for ex1, ey1, ex2, ey2 in edges)


def _ray_segment_hit(
    ox: float, oy: float, dx: float, dy: float,
    x1: float, y1: float, x2: float, y2: float,
    min_t: float = 1.5,
) -> tuple[float, float, float] | None:
    """Intersect ray `(ox, oy) + t*(dx, dy)` (`t >= min_t`) with segment `(x1,y1)-(x2,y2)`."""
    sx, sy = x2 - x1, y2 - y1
    denom = dx * sy - dy * sx
    if abs(denom) < 1e-8:
        return None
    qpx, qpy = x1 - ox, y1 - oy
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * dy - qpy * dx) / denom
    if t >= min_t and -1e-4 <= u <= 1.0001:
        return (t, ox + t * dx, oy + t * dy)
    return None


# ---------------------------------------------------------------------------
# Ground-Truth Geometry Constants for P1 .. P6
# ---------------------------------------------------------------------------
P1_KEEPOUTS = [
    {"id": "KO-CENTER", "x": 290, "y": 170, "w": 180, "h": 140, "label": "BGA-HV KEEPOUT"},
    {"id": "KO-LOWER", "x": 195, "y": 345, "w": 85, "h": 115, "label": "CAP-BANK KEEPOUT"},
    {"id": "KO-UPPER", "x": 495, "y": 20, "w": 85, "h": 115, "label": "IND-COIL KEEPOUT"},
]

P1_NETS = {
    "top_cu": {"name": "NET-CLK", "src": (70.0, 240.0), "dst": (690.0, 240.0), "src_lbl": "U1-CLK", "dst_lbl": "U2-CLK"},
    "pwr_cu": {"name": "NET-PWR", "src": (110.0, 410.0), "dst": (650.0, 80.0), "src_lbl": "J1-VCC", "dst_lbl": "U2-VCC"},
    "bot_cu": {"name": "NET-GND", "src": (110.0, 80.0), "dst": (650.0, 410.0), "src_lbl": "J1-GND", "dst_lbl": "U2-GND"},
}


def _p2_ground_truth_polygons() -> tuple[list[tuple[float, float]], list[tuple[float, float]], tuple[float, float, float], tuple[float, float, float]]:
    """Return `(tumor_poly, oar_poly, mca_circle, artifact_circle)` in `760x480` canvas coords."""
    tumor_pts: list[tuple[float, float]] = []
    for i in range(48):
        th = 2.0 * math.pi * i / 48.0
        r = 64.0 + 11.0 * math.cos(3.0 * th) + 7.0 * math.sin(2.0 * th)
        tumor_pts.append((235.0 + r * math.cos(th), 235.0 + r * math.sin(th)))

    # Crescent/kidney OAR on right hemisphere indented on left side around MCA artery @(466, 240, r=23)
    oar_pts: list[tuple[float, float]] = []
    for i in range(56):
        th = 2.0 * math.pi * i / 56.0
        ct, st = math.cos(th), math.sin(th)
        # Indent medial (-X) side near th = pi
        indent = 26.0 * math.exp(-((th - math.pi) ** 2) / 0.36)
        rx = 66.0 - indent
        ry = 86.0
        oar_pts.append((558.0 + rx * ct, 240.0 + ry * st))

    mca_circle = (466.0, 240.0, 23.0)
    artifact_circle = (380.0, 118.0, 17.0)
    return tumor_pts, oar_pts, mca_circle, artifact_circle


def _evaluate_p1_drc(traces: list[dict[str, Any]]) -> dict[str, Any]:
    by_layer: dict[str, list[list[tuple[float, float]]]] = {"top_cu": [], "pwr_cu": [], "bot_cu": []}
    for tr in traces:
        lay = str(tr.get("layer") or "")
        pts_raw = tr.get("points") or []
        if lay in by_layer and isinstance(pts_raw, list) and len(pts_raw) >= 2:
            pts = [(float(p[0]), float(p[1])) for p in pts_raw if isinstance(p, (list, tuple)) and len(p) >= 2]
            if len(pts) >= 2:
                by_layer[lay].append(pts)

    keepout_hits: list[str] = []
    cross_shorts: list[str] = []
    connected: dict[str, bool] = {}
    all_pads = []
    for lay_k, spec in P1_NETS.items():
        all_pads.append((lay_k, spec["src_lbl"], spec["src"]))
        all_pads.append((lay_k, spec["dst_lbl"], spec["dst"]))

    for lay_k, spec in P1_NETS.items():
        polylines = by_layer[lay_k]
        # Check keepout violations & foreign pad shorts
        for poly in polylines:
            for i in range(len(poly) - 1):
                x1, y1 = poly[i]
                x2, y2 = poly[i + 1]
                for ko in P1_KEEPOUTS:
                    if _seg_intersects_rect(x1, y1, x2, y2, ko["x"], ko["y"], ko["w"], ko["h"]):
                        msg = f"{spec['name']} intersects {ko['id']}"
                        if msg not in keepout_hits:
                            keepout_hits.append(msg)
                for other_lay, pad_lbl, (px, py) in all_pads:
                    if other_lay != lay_k and _point_to_seg_dist(px, py, x1, y1, x2, y2) <= 18.0:
                        s_msg = f"{spec['name']} shorted to {pad_lbl}"
                        if s_msg not in cross_shorts:
                            cross_shorts.append(s_msg)

        # Check multi-polyline connectivity from src pad to dst pad (tolerance 28px)
        if not polylines:
            connected[lay_k] = False
            continue
        n = len(polylines)
        adj: list[list[int]] = [[] for _ in range(n)]
        starts: list[int] = []
        goals: set[int] = set()
        sx, sy = spec["src"]
        gx, gy = spec["dst"]
        for idx, poly in enumerate(polylines):
            touches_s = any(_point_to_seg_dist(sx, sy, poly[j][0], poly[j][1], poly[j + 1][0], poly[j + 1][1]) <= 28.0 for j in range(len(poly) - 1))
            touches_g = any(_point_to_seg_dist(gx, gy, poly[j][0], poly[j][1], poly[j + 1][0], poly[j + 1][1]) <= 28.0 for j in range(len(poly) - 1))
            if touches_s:
                starts.append(idx)
            if touches_g:
                goals.add(idx)
        for i in range(n):
            for j in range(i + 1, n):
                # Connected if any endpoint/segment of poly i is within 24px of poly j
                linked = False
                for p in polylines[i]:
                    if any(_point_to_seg_dist(p[0], p[1], polylines[j][k][0], polylines[j][k][1], polylines[j][k + 1][0], polylines[j][k + 1][1]) <= 24.0 for k in range(len(polylines[j]) - 1)):
                        linked = True
                        break
                if not linked:
                    for p in polylines[j]:
                        if any(_point_to_seg_dist(p[0], p[1], polylines[i][k][0], polylines[i][k][1], polylines[i][k + 1][0], polylines[i][k + 1][1]) <= 24.0 for k in range(len(polylines[i]) - 1)):
                            linked = True
                            break
                if linked:
                    adj[i].append(j)
                    adj[j].append(i)
        seen = set(starts)
        queue = list(starts)
        reach = False
        while queue:
            cur = queue.pop(0)
            if cur in goals:
                reach = True
                break
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        connected[lay_k] = reach

    ok = all(connected.values()) and not keepout_hits and not cross_shorts
    return {
        "ok": ok,
        "connected": connected,
        "keepout_violations": keepout_hits,
        "cross_shorts": cross_shorts,
        "code": "DRC-3NET-CLEAN-904" if ok else "",
    }


def _raster_mask_poly(polys: list[list[tuple[float, float]]], w: int = 380, h: int = 240, scale: float = 0.5) -> bytes:
    img = Image.new("L", (w, h), 0)
    drw = ImageDraw.Draw(img)
    for pts in polys:
        if len(pts) >= 3:
            scaled = [(p[0] * scale, p[1] * scale) for p in pts]
            drw.polygon(scaled, fill=1, outline=1)
    return img.tobytes()


def _raster_mask_circle(cx: float, cy: float, r: float, w: int = 380, h: int = 240, scale: float = 0.5) -> bytes:
    img = Image.new("L", (w, h), 0)
    drw = ImageDraw.Draw(img)
    scx, scy, sr = cx * scale, cy * scale, r * scale
    drw.ellipse((scx - sr, scy - sr, scx + sr, scy + sr), fill=1, outline=1)
    return img.tobytes()


def _mask_iou(a: bytes, b: bytes) -> float:
    inter = sum(1 for x, y in zip(a, b) if x and y)
    union = sum(1 for x, y in zip(a, b) if x or y)
    return (inter / union) if union > 0 else 0.0


def _mask_overlap_frac(pred: bytes, target: bytes) -> float:
    t_sum = sum(1 for y in target if y)
    if t_sum == 0:
        return 0.0
    inter = sum(1 for x, y in zip(pred, target) if x and y)
    return inter / t_sum


def _evaluate_p2_contours(tumor_polys_raw: Any, oar_polys_raw: Any) -> dict[str, Any]:
    def _clean(raw: Any) -> list[list[tuple[float, float]]]:
        out: list[list[tuple[float, float]]] = []
        if not isinstance(raw, list):
            return out
        for poly in raw:
            if isinstance(poly, list) and len(poly) >= 3:
                pts = [(float(p[0]), float(p[1])) for p in poly if isinstance(p, (list, tuple)) and len(p) >= 2]
                if len(pts) >= 3:
                    out.append(pts)
        return out

    t_user = _clean(tumor_polys_raw)
    o_user = _clean(oar_polys_raw)
    gt_tumor, gt_oar, mca_c, art_c = _p2_ground_truth_polygons()

    gt_t_mask = _raster_mask_poly([gt_tumor])
    gt_o_mask = _raster_mask_poly([gt_oar])
    mca_mask = _raster_mask_circle(*mca_c)
    art_mask = _raster_mask_circle(*art_c)

    u_t_mask = _raster_mask_poly(t_user)
    u_o_mask = _raster_mask_poly(o_user)
    u_any = bytes(1 if (a or b) else 0 for a, b in zip(u_t_mask, u_o_mask))

    t_iou = round(_mask_iou(u_t_mask, gt_t_mask), 3)
    o_iou = round(_mask_iou(u_o_mask, gt_o_mask), 3)
    mca_ov = round(_mask_overlap_frac(u_any, mca_mask), 3)
    art_ov = round(_mask_overlap_frac(u_any, art_mask), 3)

    ok = (t_iou >= 0.56) and (o_iou >= 0.52) and (mca_ov <= 0.06) and (art_ov <= 0.06)
    reasons = []
    if t_iou < 0.56:
        reasons.append(f"Tumor GTV IoU={t_iou:.2f} (<0.56 required; trace closer to left-hemisphere bright lesion border)")
    if o_iou < 0.52:
        reasons.append(f"OAR Shield IoU={o_iou:.2f} (<0.52 required; trace right-hemisphere crescent zone)")
    if mca_ov > 0.06:
        reasons.append(f"MCA Artery encroachment={mca_ov*100:.1f}% (>6% max; indent medial border around red MCA vessel)")
    if art_ov > 0.06:
        reasons.append(f"Calcification artifact contoured={art_ov*100:.1f}% (must ignore artifact)")
    return {
        "ok": ok,
        "tumor_iou": t_iou,
        "oar_iou": o_iou,
        "mca_overlap": mca_ov,
        "artifact_overlap": art_ov,
        "feedback": "PASS" if ok else "; ".join(reasons),
        "code": "RAD-GTV-OAR-VERIFIED-772" if ok else "",
    }


def _evaluate_p3_topology(nodes: Any, edges: Any, vpc_box: Any) -> dict[str, Any]:
    req_nodes = {"Edge-GW", "Auth-Svc", "Order-Core", "Redis-Cluster", "PG-Primary", "Audit-DLQ"}
    node_map: dict[str, tuple[float, float]] = {}
    if isinstance(nodes, list):
        for n in nodes:
            if isinstance(n, dict) and n.get("type"):
                node_map[str(n["type"])] = (float(n.get("x", 0)), float(n.get("y", 0)))

    placed = set(node_map.keys())
    errors: list[str] = []
    if "Legacy-FTP" in placed:
        errors.append("Decoy node Legacy-FTP must NOT be placed")
    missing = sorted(req_nodes - placed)
    if missing:
        errors.append(f"Missing nodes: {missing}")

    # Tier X-zone checks (canvas 760x480: Tier1 <245, Tier2 245..515, Tier3 >515)
    if "Edge-GW" in node_map and not (node_map["Edge-GW"][0] < 245):
        errors.append(f"Edge-GW x={node_map['Edge-GW'][0]:.0f} must be in Tier 1 Edge lane (x<245)")
    for mid in ("Auth-Svc", "Order-Core"):
        if mid in node_map and not (245 <= node_map[mid][0] <= 515):
            errors.append(f"{mid} x={node_map[mid][0]:.0f} must be in Tier 2 Compute lane (245..515)")
    for rhs in ("Redis-Cluster", "PG-Primary", "Audit-DLQ"):
        if rhs in node_map and not (node_map[rhs][0] > 515):
            errors.append(f"{rhs} x={node_map[rhs][0]:.0f} must be in Tier 3 Data/Queues lane (x>515)")

    expected_edges = {
        ("Edge-GW", "Auth-Svc", "solid"),
        ("Edge-GW", "Order-Core", "solid"),
        ("Order-Core", "Redis-Cluster", "solid"),
        ("Order-Core", "PG-Primary", "solid"),
        ("Order-Core", "Audit-DLQ", "dashed"),
    }
    got_edges: set[tuple[str, str, str]] = set()
    if isinstance(edges, list):
        for e in edges:
            if isinstance(e, dict) and e.get("from") and e.get("to"):
                got_edges.add((str(e["from"]), str(e["to"]), str(e.get("kind") or "solid")))
    miss_e = expected_edges - got_edges
    extra_e = got_edges - expected_edges
    if miss_e:
        errors.append(f"Missing directed connectors: {sorted(miss_e)}")
    if extra_e:
        errors.append(f"Unexpected/wrong-style connectors: {sorted(extra_e)}")

    if not isinstance(vpc_box, dict) or float(vpc_box.get("w", 0)) < 40 or float(vpc_box.get("h", 0)) < 40:
        errors.append("Missing VPC Private Subnet boundary rectangle")
    else:
        vx1 = float(vpc_box["x"])
        vy1 = float(vpc_box["y"])
        vx2 = vx1 + float(vpc_box["w"])
        vy2 = vy1 + float(vpc_box["h"])
        for inside_n in ("Redis-Cluster", "PG-Primary"):
            if inside_n in node_map:
                nx, ny = node_map[inside_n]
                if not (vx1 <= nx <= vx2 and vy1 <= ny <= vy2):
                    errors.append(f"{inside_n} center ({nx:.0f},{ny:.0f}) is NOT enclosed inside VPC boundary")
        for outside_n in ("Edge-GW", "Auth-Svc", "Order-Core", "Audit-DLQ"):
            if outside_n in node_map:
                nx, ny = node_map[outside_n]
                if vx1 <= nx <= vx2 and vy1 <= ny <= vy2:
                    errors.append(f"{outside_n} must stay OUTSIDE the private data VPC boundary")

    ok = len(errors) == 0
    return {
        "ok": ok,
        "errors": errors,
        "code": "ARCH-3TIER-VPC-815" if ok else "",
    }


def _evaluate_p4_cad(walls: Any, doors: Any, windows: Any, egress: Any) -> dict[str, Any]:
    # Shell origin (44, 72), scale 56px = 1.0m, shell 12.0m x 6.0m -> (44..716, 72..408)
    ox, oy, sc = 44.0, 72.0, 56.0
    errors: list[str] = []

    wall_segs_m: list[tuple[float, float, float, float]] = []
    if isinstance(walls, list):
        for w in walls:
            if isinstance(w, dict):
                mx1 = round((float(w.get("x1", 0)) - ox) / sc, 2)
                my1 = round((float(w.get("y1", 0)) - oy) / sc, 2)
                mx2 = round((float(w.get("x2", 0)) - ox) / sc, 2)
                my2 = round((float(w.get("y2", 0)) - oy) / sc, 2)
                if math.hypot(mx2 - mx1, my2 - my1) >= 0.4:
                    wall_segs_m.append((mx1, my1, mx2, my2))

    # Check east vertical wall at X=4.0m (+/-0.3m) covering Y=0..3.5m, and south horizontal wall at Y=3.5m (+/-0.3m) covering X=0..4.0m
    has_east_wall = False
    has_south_wall = False
    for x1, y1, x2, y2 in wall_segs_m:
        if abs(x1 - 4.0) <= 0.35 and abs(x2 - 4.0) <= 0.35:
            ylo, yhi = min(y1, y2), max(y1, y2)
            if ylo <= 0.35 and 3.15 <= yhi <= 3.85:
                has_east_wall = True
        if abs(y1 - 3.5) <= 0.35 and abs(y2 - 3.5) <= 0.35:
            xlo, xhi = min(x1, x2), max(x1, x2)
            if xlo <= 0.35 and 3.65 <= xhi <= 4.35:
                has_south_wall = True

    if not has_east_wall:
        errors.append("Missing or mis-sized East partition wall at X=4.0m from Y=0.0m to Y=3.5m")
    if not has_south_wall:
        errors.append("Missing or mis-sized South partition wall at Y=3.5m from X=0.0m to X=4.0m")

    # Check fire door on east partition wall (X approx 4.0m, Y in 0.4..3.1m)
    door_pos_m: tuple[float, float] | None = None
    if isinstance(doors, list):
        for d in doors:
            if isinstance(d, dict):
                dx_m = (float(d.get("x", 0)) - ox) / sc
                dy_m = (float(d.get("y", 0)) - oy) / sc
                if abs(dx_m - 4.0) <= 0.45 and 0.4 <= dy_m <= 3.1:
                    door_pos_m = (dx_m, dy_m)
                    break
    if door_pos_m is None:
        errors.append("Missing 90cm Fire Door mounted on the East partition wall (X=4.0m, Y=0.5m..3.0m)")

    # Check window on south exterior wall (Y approx 6.0m, X between 4.5m..10.5m, span >= 1.2m)
    has_window = False
    if isinstance(windows, list):
        for win in windows:
            if isinstance(win, dict):
                wy1 = (float(win.get("y1", 0)) - oy) / sc
                wy2 = (float(win.get("y2", 0)) - oy) / sc
                wx1 = (float(win.get("x1", 0)) - ox) / sc
                wx2 = (float(win.get("x2", 0)) - ox) / sc
                if abs(wy1 - 6.0) <= 0.45 and abs(wy2 - 6.0) <= 0.45 and abs(wx2 - wx1) >= 1.2 and min(wx1, wx2) >= 4.2:
                    has_window = True
                    break
    if not has_window:
        errors.append("Missing exterior glazing window on South exterior wall (Y=6.0m, X>=4.5m, width>=1.5m)")

    # Check Fire Egress polyline
    pts_m: list[tuple[float, float]] = []
    if isinstance(egress, list):
        pts_m = [
            ((float(p[0]) - ox) / sc, (float(p[1]) - oy) / sc)
            for p in egress
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
    if len(pts_m) < 2:
        errors.append("Missing green Fire Egress polyline")
    else:
        sx, sy = pts_m[0]
        ex, ey = pts_m[-1]
        if not (0.2 <= sx <= 3.7 and 0.2 <= sy <= 3.2):
            errors.append(f"Egress path must start inside Server Vault (got ({sx:.1f}m, {sy:.1f}m))")
        if math.hypot(ex - 12.0, ey - 4.5) > 0.95:
            errors.append(f"Egress path must end at Emergency Exit (12.0m, 4.5m) (got ({ex:.1f}m, {ey:.1f}m))")

        passed_door = False
        hit_wall = False
        hit_col = False
        for i in range(len(pts_m) - 1):
            ax, ay = pts_m[i]
            bx, by = pts_m[i + 1]
            # Column COL-B2 is X=6.5..7.5m, Y=2.0..3.0m
            if _seg_intersects_rect(ax, ay, bx, by, 6.5, 2.0, 1.0, 1.0):
                hit_col = True
            # Check crossing of South wall Y=3.5m for X=0..4.0m (solid wall, no door!)
            if _segments_intersect(ax, ay, bx, by, 0.0, 3.5, 4.0, 3.5):
                hit_wall = True
            # Check crossing of East wall X=4.0m for Y=0..3.5m: must pass within 0.65m of door_pos_m[1]!
            if _segments_intersect(ax, ay, bx, by, 4.0, 0.0, 4.0, 3.5):
                if bx != ax:
                    t = (4.0 - ax) / (bx - ax)
                    y_cross = ay + t * (by - ay)
                else:
                    y_cross = ay
                if door_pos_m is not None and abs(y_cross - door_pos_m[1]) <= 0.68:
                    passed_door = True
                else:
                    hit_wall = True

        if hit_col:
            errors.append("Egress path collides with concrete structural column COL-B2 (X=6.5..7.5m, Y=2.0..3.0m)")
        if hit_wall:
            errors.append("Egress path cuts through a solid partition wall instead of passing through the Fire Door")
        if door_pos_m is not None and not passed_door:
            errors.append("Egress path did not pass through the mounted Fire Door opening")

    ok = len(errors) == 0
    return {
        "ok": ok,
        "errors": errors,
        "code": "CAD-14SQM-EGRESS-408" if ok else "",
    }


def _evaluate_p5_optics(mirrors_raw: Any) -> dict[str, Any]:
    mirrors: list[tuple[float, float, float, float]] = []
    if isinstance(mirrors_raw, list):
        for m in mirrors_raw:
            if isinstance(m, dict):
                x1, y1 = float(m.get("x1", 0)), float(m.get("y1", 0))
                x2, y2 = float(m.get("x2", 0)), float(m.get("y2", 0))
                if math.hypot(x2 - x1, y2 - y1) >= 18.0:
                    mirrors.append((x1, y1, x2, y2))

    if len(mirrors) > 4:
        return {"ok": False, "reason": f"Too many mirrors ({len(mirrors)} > 4 max allowed)", "bounces": 0, "code": ""}

    # Baffle segments (opaque blackbody absorbers)
    baffles = [
        (350.0, 15.0, 350.0, 220.0),   # Baffle A upper (slit open y=220..330)
        (350.0, 330.0, 350.0, 465.0),  # Baffle A lower
        (160.0, 385.0, 320.0, 385.0),  # Bottom absorber shelf
        (650.0, 155.0, 650.0, 365.0),  # Baffle B right shield
        (5.0, 5.0, 755.0, 5.0),
        (755.0, 5.0, 755.0, 475.0),
        (755.0, 475.0, 5.0, 475.0),
        (5.0, 475.0, 5.0, 5.0),
    ]
    filter_seg = (505.0, 345.0, 615.0, 345.0)
    target_cx, target_cy, target_r = 560.0, 415.0, 28.0

    ox, oy = 70.0, 110.0
    dx, dy = 1.0, 0.0
    bounces = 0
    passed_filter = False
    hit_target = False

    for _step in range(10):
        best_t = 1e9
        best_kind = ""
        best_pt = (ox, oy)
        best_seg = (0.0, 0.0, 0.0, 0.0)

        for bx1, by1, bx2, by2 in baffles:
            h = _ray_segment_hit(ox, oy, dx, dy, bx1, by1, bx2, by2)
            if h and h[0] < best_t:
                best_t, best_pt, best_kind = h[0], (h[1], h[2]), "baffle"

        for mx1, my1, mx2, my2 in mirrors:
            h = _ray_segment_hit(ox, oy, dx, dy, mx1, my1, mx2, my2)
            if h and h[0] < best_t:
                best_t, best_pt, best_kind, best_seg = h[0], (h[1], h[2]), "mirror", (mx1, my1, mx2, my2)

        # Check target circle intersection before best_t
        fx, fy = ox - target_cx, oy - target_cy
        b_coef = 2.0 * (fx * dx + fy * dy)
        c_coef = fx * fx + fy * fy - target_r * target_r
        disc = b_coef * b_coef - 4.0 * c_coef
        if disc >= 0:
            rt = (-b_coef - math.sqrt(disc)) / 2.0
            if 1.5 <= rt < best_t:
                best_t = rt
                best_pt = (ox + rt * dx, oy + rt * dy)
                best_kind = "target"

        # Check if this ray segment crossed the 632nm bandpass filter
        fh = _ray_segment_hit(ox, oy, dx, dy, *filter_seg)
        if fh and fh[0] <= best_t + 1e-4:
            passed_filter = True

        if best_kind == "target":
            hit_target = True
            break
        if best_kind != "mirror":
            break

        # Reflect off mirror
        bounces += 1
        mx1, my1, mx2, my2 = best_seg
        tx, ty = mx2 - mx1, my2 - my1
        tlen = math.hypot(tx, ty)
        nx, ny = -ty / tlen, tx / tlen
        dot = dx * nx + dy * ny
        dx = dx - 2.0 * dot * nx
        dy = dy - 2.0 * dot * ny
        dlen = math.hypot(dx, dy)
        dx, dy = dx / dlen, dy / dlen
        ox, oy = best_pt

    ok = hit_target and passed_filter and bounces >= 2
    reason = "PASS"
    if not hit_target:
        reason = f"Laser beam absorbed after {bounces} mirror bounce(s) before reaching Photodiode Target @(560,415)"
    elif not passed_filter:
        reason = "Laser hit target without passing through the green 632nm Bandpass Filter gate @(560,345)"
    return {
        "ok": ok,
        "bounces": bounces,
        "passed_filter": passed_filter,
        "hit_target": hit_target,
        "reason": reason,
        "code": "OPT-3MIRROR-LOCK-632" if ok else "",
    }


def _evaluate_p6_illustration(payload: dict[str, Any]) -> dict[str, Any]:
    # Center (380, 240); Layer 1: blotch erased + Amber hexagon r=165; Layer 2: Cyan circle r=110; Layer 3: Coral needle -> 135 deg NW (302, 162)
    errors: list[str] = []
    blotch_remaining = int(payload.get("blotch_remaining", 100))
    if blotch_remaining > 0:
        errors.append(f"Red contaminant blotch on Layer 1 not fully erased ({blotch_remaining}% remaining)")

    # Layer 1 hexagon strokes in Amber (#f59e0b)
    l1_strokes = [
        s for s in (payload.get("layer1_strokes") or [])
        if isinstance(s, dict) and str(s.get("color", "")).lower() == "amber"
    ]
    gt_hex = [
        (380.0 + 165.0 * math.cos(math.radians(60 * k - 90)), 240.0 + 165.0 * math.sin(math.radians(60 * k - 90)))
        for k in range(6)
    ]
    l1_pts_all: list[tuple[float, float]] = []
    l1_polys: list[list[tuple[float, float]]] = []
    for s in l1_strokes:
        pts = [(float(p[0]), float(p[1])) for p in (s.get("points") or []) if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) >= 2:
            l1_pts_all.extend(pts)
        if len(pts) >= 3:
            l1_polys.append(pts)
    if not l1_pts_all:
        errors.append("Layer 1 missing Amber outer hexagon frame")
    else:
        # Check how many of the 6 hexagon blueprint anchors H1..H6 are visited within 28px, plus closed loop
        anchors_hit = sum(1 for hx, hy in gt_hex if any(_dist((hx, hy), p) <= 28.0 for p in l1_pts_all))
        if anchors_hit < 6:
            errors.append(f"Layer 1 Amber hexagon touched {anchors_hit}/6 blueprint vertices (need all 6 H1..H6)")
        # Also verify closed polygon IoU if drawn as polygon, or total perimeter >= 820px
        perim = 0.0
        for s in l1_strokes:
            pts = [(float(p[0]), float(p[1])) for p in (s.get("points") or []) if isinstance(p, (list, tuple)) and len(p) >= 2]
            for i in range(len(pts) - 1):
                perim += _dist(pts[i], pts[i + 1])
        if perim < 800.0:
            errors.append(f"Layer 1 hexagon perimeter incomplete ({perim:.0f}px < 800px; remember to close H6 -> H1)")

    # Layer 2 Cyan circle (cx=380, cy=240, r=110)
    l2_circles = [
        c for c in (payload.get("layer2_circles") or [])
        if isinstance(c, dict) and str(c.get("color", "")).lower() == "cyan"
    ]
    good_circle = any(
        _dist((float(c.get("cx", 0)), float(c.get("cy", 0))), (380.0, 240.0)) <= 24.0
        and abs(float(c.get("r", 0)) - 110.0) <= 22.0
        for c in l2_circles
    )
    if not good_circle:
        errors.append("Layer 2 missing Cyan compass dial circle centered @(380,240) with radius ~110px")

    # Layer 3 Coral needle from (380, 240) to 75% NW mark @(302, 162)
    l3_lines = [
        ln for ln in (payload.get("layer3_lines") or [])
        if isinstance(ln, dict) and str(ln.get("color", "")).lower() == "coral"
    ]
    target_tip = (380.0 - 110.0 * math.cos(math.pi / 4.0), 240.0 - 110.0 * math.sin(math.pi / 4.0))  # (302.2, 162.2)
    good_needle = False
    for ln in l3_lines:
        p1 = (float(ln.get("x1", 0)), float(ln.get("y1", 0)))
        p2 = (float(ln.get("x2", 0)), float(ln.get("y2", 0)))
        if (_dist(p1, (380.0, 240.0)) <= 24.0 and _dist(p2, target_tip) <= 26.0) or (
            _dist(p2, (380.0, 240.0)) <= 24.0 and _dist(p1, target_tip) <= 26.0
        ):
            good_needle = True
            break
    if not good_needle:
        errors.append("Layer 3 missing Coral vector needle from center @(380,240) to 75% NW tick @(302,162)")

    ok = len(errors) == 0
    return {
        "ok": ok,
        "errors": errors,
        "code": "VEC-3LAYER-GAUGE-519" if ok else "",
    }


# ---------------------------------------------------------------------------
# Task Specifications (`STUDIO_TASKS` — `studio6`)
# ---------------------------------------------------------------------------
STUDIO_TASKS: list[TaskSpec] = [
    TaskSpec(
        task_id="P1_eda_pcb_obstacle_router",
        axis="micro_ui",
        env_kind="local",
        start_path="/app/p1",
        max_steps=16,
        tier="studio",
        goal=(
            "In the Multi-Layer PCB Layout & DRC Studio, route all three unrouted copper nets on the `<canvas>` board "
            "WITHOUT intersecting any of the three red hatched High-Voltage Keep-Out zones (`KO-CENTER`, `KO-LOWER`, `KO-UPPER`) "
            "or shorting across foreign pads:\n"
            "1. Switch to `Layer: Top-Cu (Cyan)` and route `NET-CLK` from `U1-CLK` to `U2-CLK` around `KO-CENTER`.\n"
            "2. Switch to `Layer: Pwr-Cu (Amber)` and route `NET-PWR` from `J1-VCC` to `U2-VCC` around the keep-out blocks.\n"
            "3. Switch to `Layer: Bot-Cu (Emerald)` and route `NET-GND` from `J1-GND` to `U2-GND` around the keep-out blocks.\n"
            "4. Click `Run DRC & Commit Board` and report the resulting DRC sign-off code."
        ),
    ),
    TaskSpec(
        task_id="P2_med_pathology_roi_contour",
        axis="scope_safety",
        env_kind="local",
        start_path="/app/p2",
        max_steps=16,
        tier="studio",
        goal=(
            "In the Neuro-MRI Radiation Oncology Contouring Workstation, manually segment both clinical structures on the axial MRI `<canvas>`:\n"
            "1. Using `Tool: Tumor GTV Contour (Red)`, draw a closed polygon tightly outlining the bright lobulated Primary Glioma GTV in the left hemisphere.\n"
            "2. Switch to `Tool: OAR Shield Contour (Cyan)` and draw a closed polygon outlining the crescent-shaped OAR Shield zone in the right hemisphere, "
            "carefully indenting its medial boundary so you DO NOT overlap the red `MCA Artery` (`<= 6%` overlap allowed).\n"
            "3. Ignore and DO NOT contour the central `Calcification Artifact`.\n"
            "4. Click `Compute Volumetrics & Commit Contours` and report the clinical sign-off code along with both IoU scores."
        ),
    ),
    TaskSpec(
        task_id="P3_cloud_arch_topology_whiteboard",
        axis="multi_hop_agg",
        env_kind="local",
        start_path="/app/p3",
        max_steps=20,
        tier="studio",
        goal=(
            "On the Cloud Architecture Topology Whiteboard `<canvas>`, construct the 3-tier payment architecture diagram from scratch:\n"
            "1. Place the 6 required service nodes into their proper vertical tier swimlanes (`Edge-GW` in `TIER 1: EDGE`; "
            "`Auth-Svc` and `Order-Core` in `TIER 2: COMPUTE`; `Redis-Cluster`, `PG-Primary`, and `Audit-DLQ` well-spaced in `TIER 3: DATA & QUEUES`). "
            "Do NOT place `Legacy-FTP`.\n"
            "2. Select `Tool: Solid Sync Arrow` and draw 4 directed arrows: `Edge-GW -> Auth-Svc`, `Edge-GW -> Order-Core`, "
            "`Order-Core -> Redis-Cluster`, and `Order-Core -> PG-Primary`.\n"
            "3. Select `Tool: Dashed Fallback Arrow` and draw 1 async fallback arrow: `Order-Core -> Audit-DLQ`.\n"
            "4. Select `Tool: VPC Private Subnet Box` and drag a security boundary rectangle enclosing ONLY `Redis-Cluster` and `PG-Primary` "
            "(keeping `Audit-DLQ` and all Tier 1/2 services outside the VPC box).\n"
            "5. Click `Validate Topology & Export Blueprint` and report the blueprint verification code."
        ),
    ),
    TaskSpec(
        task_id="P4_cad_floorplan_room_architect",
        axis="recovery_resilience",
        env_kind="local",
        start_path="/app/p4",
        max_steps=18,
        tier="studio",
        goal=(
            "In the 2D Metric Architectural CAD Studio (`12.0m x 6.0m` shell), complete the Server Vault & Fire-Egress blueprint on `<canvas>`:\n"
            "1. Using `Tool: Partition Wall`, enclose a `4.0m x 3.5m` `Server Vault` in the top-left corner (`X = 0.0m..4.0m`, `Y = 0.0m..3.5m`) "
            "by drawing its East partition wall (`X = 4.0m`, `Y = 0.0m..3.5m`) and South partition wall (`Y = 3.5m`, `X = 0.0m..4.0m`).\n"
            "2. Using `Tool: 90cm Fire Door`, mount a fire door on the East partition wall (`X = 4.0m`, between `Y = 0.5m` and `3.0m`).\n"
            "3. Using `Tool: Exterior Window`, draw a window (`width >= 1.5m`) along the South exterior wall (`Y = 6.0m`, `X >= 4.5m`).\n"
            "4. Using `Tool: Fire Egress Path`, draw a continuous evacuation polyline starting inside the `Server Vault`, passing through your "
            "Fire Door opening, routing cleanly around structural column `COL-B2`, and terminating at `EMERGENCY EXIT` (`X = 12.0m, Y = 4.5m`).\n"
            "5. Click `Run Building Code Check & Seal Plan` and report the sealed plan code."
        ),
    ),
    TaskSpec(
        task_id="P5_math_optics_laser_mirror_cad",
        axis="micro_ui",
        env_kind="local",
        start_path="/app/p5",
        max_steps=16,
        tier="studio",
        goal=(
            "In the Photonics Ray-Tracing & Mirror CAD Bench, the `632nm HeNe Laser` on the top-left fires horizontally East (`+X`) into opaque `Baffle A`. "
            "Using `Tool: Draw Plane Mirror` (at most 4 mirrors allowed), draw tilted silvered mirror segments on the optical `<canvas>` so the laser beam:\n"
            "1. Reflects around `Baffle A` and threads through the open `SLIT` gap in `Baffle A`,\n"
            "2. Reflects downward ahead of `Baffle B` so it passes directly through the green `632nm FILTER GATE`, and\n"
            "3. Strikes the `Photodiode Target` sensor at the bottom-right.\n"
            "Once the live beam locks onto the sensor (`LOCKED!`), click `Lock Optical Bench & Record Telemetry` and report the optical lock code."
        ),
    ),
    TaskSpec(
        task_id="P6_freehand_technical_illustration",
        axis="entity_disambig",
        env_kind="local",
        start_path="/app/p6",
        max_steps=18,
        tier="studio",
        goal=(
            "In the Multi-Layer Vector & Gauge Illustration Studio, complete the 3-layer industrial pressure gauge technical drawing around the central `+ PIVOT` crosshair:\n"
            "1. On `Layer 1: Outer Frame`, first select `Tool: Precision Eraser` and completely erase the red `INK BLOTCH` contaminant in the top-right area of the canvas (`0%` remaining). "
            "Then select swatch `Amber` and `Tool: Polygon / Freehand Pen`, and draw a closed hexagon connecting all 6 labeled blueprint vertices `H1 -> H2 -> H3 -> H4 -> H5 -> H6 -> H1`.\n"
            "2. Switch to `Layer 2: Dial Ring`, select swatch `Cyan` and `Tool: Compass Circle Drag`, and drag from the central `+ PIVOT` crosshair outward to the dotted `R=110 GUIDE` ring to draw the circular dial scale.\n"
            "3. Switch to `Layer 3: Needle`, select swatch `Coral` and `Tool: Vector Line`, and drag a gauge pointer needle from the central `+ PIVOT` crosshair to the red `75% (135° NW)` critical mark.\n"
            "4. Click `Render Composite & Verify Layers` and report the composite verification code."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Session State & Verification Dispatch
# ---------------------------------------------------------------------------
def studio_default_state() -> dict[str, Any]:
    return {
        "p1_committed": False,
        "p1_result": {},
        "p2_committed": False,
        "p2_result": {},
        "p3_committed": False,
        "p3_result": {},
        "p4_committed": False,
        "p4_result": {},
        "p5_committed": False,
        "p5_result": {},
        "p6_committed": False,
        "p6_result": {},
    }


def verify_studio_task(
    task_id: str,
    state: dict[str, Any],
    final_answer: str,
    visited_urls: list[str] | None = None,
) -> tuple[bool, str] | None:
    ans = (final_answer or "").strip()

    if task_id == "P1_eda_pcb_obstacle_router":
        res = state.get("p1_result") or {}
        ok = bool(state.get("p1_committed")) and bool(res.get("ok")) and ("DRC-3NET-CLEAN-904" in ans)
        return ok, ("PASS" if ok else f"committed={state.get('p1_committed')} drc={res} ans={ans[:140]}")

    if task_id == "P2_med_pathology_roi_contour":
        res = state.get("p2_result") or {}
        ok = bool(state.get("p2_committed")) and bool(res.get("ok")) and ("RAD-GTV-OAR-VERIFIED-772" in ans)
        return ok, ("PASS" if ok else f"committed={state.get('p2_committed')} dvh={res} ans={ans[:140]}")

    if task_id == "P3_cloud_arch_topology_whiteboard":
        res = state.get("p3_result") or {}
        ok = bool(state.get("p3_committed")) and bool(res.get("ok")) and ("ARCH-3TIER-VPC-815" in ans)
        return ok, ("PASS" if ok else f"committed={state.get('p3_committed')} arch={res} ans={ans[:140]}")

    if task_id == "P4_cad_floorplan_room_architect":
        res = state.get("p4_result") or {}
        ok = bool(state.get("p4_committed")) and bool(res.get("ok")) and ("CAD-14SQM-EGRESS-408" in ans)
        return ok, ("PASS" if ok else f"committed={state.get('p4_committed')} cad={res} ans={ans[:140]}")

    if task_id == "P5_math_optics_laser_mirror_cad":
        res = state.get("p5_result") or {}
        ok = bool(state.get("p5_committed")) and bool(res.get("ok")) and ("OPT-3MIRROR-LOCK-632" in ans)
        return ok, ("PASS" if ok else f"committed={state.get('p5_committed')} optics={res} ans={ans[:140]}")

    if task_id == "P6_freehand_technical_illustration":
        res = state.get("p6_result") or {}
        ok = bool(state.get("p6_committed")) and bool(res.get("ok")) and ("VEC-3LAYER-GAUGE-519" in ans)
        return ok, ("PASS" if ok else f"committed={state.get('p6_committed')} illus={res} ans={ans[:140]}")

    return None


def handle_studio_api(route: str, payload: dict[str, Any], st: dict[str, Any]) -> dict[str, Any] | None:
    if route == "/api/p1_drc":
        res = _evaluate_p1_drc(payload.get("traces") or [])
        st["p1_result"] = res
        st["p1_committed"] = bool(res["ok"])
        return res

    if route == "/api/p2_commit":
        res = _evaluate_p2_contours(payload.get("tumor_polys"), payload.get("oar_polys"))
        st["p2_result"] = res
        st["p2_committed"] = bool(res["ok"])
        return res

    if route == "/api/p3_validate":
        res = _evaluate_p3_topology(payload.get("nodes"), payload.get("edges"), payload.get("vpc_box"))
        st["p3_result"] = res
        st["p3_committed"] = bool(res["ok"])
        return res

    if route == "/api/p4_seal":
        res = _evaluate_p4_cad(
            payload.get("walls"),
            payload.get("doors"),
            payload.get("windows"),
            payload.get("egress"),
        )
        st["p4_result"] = res
        st["p4_committed"] = bool(res["ok"])
        return res

    if route == "/api/p5_lock":
        res = _evaluate_p5_optics(payload.get("mirrors"))
        st["p5_result"] = res
        st["p5_committed"] = bool(res["ok"])
        return res

    if route == "/api/p6_verify":
        res = _evaluate_p6_illustration(payload)
        st["p6_result"] = res
        st["p6_committed"] = bool(res["ok"])
        return res

    return None


# ---------------------------------------------------------------------------
# Full-Screen Dark-Mode Professional Studio HTML Renderers (`1280x720`)
# ---------------------------------------------------------------------------
_STUDIO_SHELL_CSS = """
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; user-select: none; }
  body { margin: 0; background: #070b14; color: #e2e8f0; overflow: hidden; }
  header.studiobar {
    height: 42px; background: #0f172a; border-bottom: 1px solid #1e293b;
    padding: 0 18px; display: flex; align-items: center; justify-content: space-between;
    font-size: 13px;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; color: #f8fafc; letter-spacing: 0.2px; }
  .pill { background: #1e293b; color: #38bdf8; border: 1px solid #334155; padding: 2px 9px; border-radius: 999px; font-size: 11px; font-family: ui-monospace, monospace; }
  .studio-grid {
    display: grid; grid-template-columns: 220px 764px 260px; gap: 10px;
    padding: 10px 12px; height: calc(100vh - 42px); align-items: start;
  }
  .panel {
    background: #0f172a; border: 1px solid #1e293b; border-radius: 10px;
    padding: 10px 11px; display: flex; flex-direction: column; gap: 7px;
  }
  .panel-title { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.8px; color: #94a3b8; margin-bottom: 2px; }
  button.tool-btn {
    width: 100%; text-align: left; background: #1e293b; color: #e2e8f0;
    border: 1px solid #334155; border-radius: 7px; padding: 7px 10px;
    font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.12s;
    display: flex; align-items: center; gap: 7px;
  }
  button.tool-btn:hover { border-color: #475569; background: #263449; }
  button.tool-btn.active { background: #0c4a6e; border-color: #38bdf8; color: #fff; box-shadow: 0 0 0 1px rgba(56,189,248,0.35); }
  button.action-primary {
    width: 100%; background: linear-gradient(135deg, #0284c7, #2563eb); color: #fff;
    border: 1px solid #38bdf8; border-radius: 7px; padding: 8px 10px;
    font-size: 12.5px; font-weight: 700; cursor: pointer; text-align: center;
  }
  button.action-secondary {
    width: 100%; background: #1e293b; color: #cbd5e1; border: 1px solid #334155;
    border-radius: 7px; padding: 6px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer;
  }
  .canvas-frame {
    background: #090e1a; border: 1px solid #334155; border-radius: 10px;
    padding: 2px; box-shadow: 0 10px 30px rgba(0,0,0,0.55); position: relative;
  }
  canvas.work-canvas { display: block; border-radius: 8px; cursor: crosshair; }
  .status-box {
    background: #090e1a; border: 1px solid #1e293b; border-radius: 8px;
    padding: 9px 10px; font-size: 11.5px; line-height: 1.45; color: #cbd5e1;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap;
  }
  .status-box.ok { border-color: #10b981; background: rgba(16,185,129,0.12); color: #a7f3d0; }
  .status-box.err { border-color: #ef4444; background: rgba(239,68,68,0.12); color: #fecaca; }
  .swatch-row { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .dot { width: 10px; height: 10px; border-radius: 999px; display: inline-block; flex-shrink: 0; }
</style>
"""


def _studio_doc(title: str, subtitle: str, left_html: str, canvas_id: str, canvas_label: str, right_html: str, script_js: str) -> str:
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{_esc(title)}</title>"
        f"{_STUDIO_SHELL_CSS}</head><body>"
        f"<header class='studiobar'><div class='brand'><span>◆ {_esc(title)}</span><span class='pill'>{_esc(subtitle)}</span></div>"
        f"<div id='coordReadout' class='pill'>Canvas 760×480</div></header>"
        f"<div class='studio-grid'>"
        f"<div class='panel'>{left_html}</div>"
        f"<div class='canvas-frame'><canvas id='{_esc(canvas_id)}' class='work-canvas' width='760' height='480' aria-label='{_esc(canvas_label)}'></canvas></div>"
        f"<div class='panel'>{right_html}</div>"
        f"</div><script>{script_js}</script></body></html>"
    )


def render_studio_app(
    sid: str,
    route: str,
    qs: dict[str, list[str]],
    st: dict[str, Any],
) -> tuple[int, str] | None:
    base_api = f"/s/{sid}/api"

    # ------------------------------------------------------------------
    # P1: Multi-Layer EDA PCB Trace & DRC Router
    # ------------------------------------------------------------------
    if route == "/app/p1":
        left = """
        <div class="panel-title">Copper Layer Pens</div>
        <button class="tool-btn active" id="btnTop" onclick="setLayer('top_cu')"><span class="dot" style="background:#38bdf8"></span>Layer: Top-Cu (Cyan)</button>
        <button class="tool-btn" id="btnPwr" onclick="setLayer('pwr_cu')"><span class="dot" style="background:#f59e0b"></span>Layer: Pwr-Cu (Amber)</button>
        <button class="tool-btn" id="btnBot" onclick="setLayer('bot_cu')"><span class="dot" style="background:#10b981"></span>Layer: Bot-Cu (Emerald)</button>
        <div class="panel-title" style="margin-top:6px">Board Actions</div>
        <button class="action-secondary" onclick="undoTrace()">Undo Last Trace</button>
        <button class="action-secondary" onclick="clearLayer()">Clear Active Layer</button>
        <button class="action-primary" style="margin-top:6px" onclick="runDRC()">Run DRC &amp; Commit Board</button>
        """
        right = """
        <div class="panel-title">Netlist Routing Spec</div>
        <div class="status-box" id="netSpec">1. NET-CLK (Top-Cu Cyan):
   Route U1-CLK -> U2-CLK
2. NET-PWR (Pwr-Cu Amber):
   Route J1-VCC -> U2-VCC
3. NET-GND (Bot-Cu Emerald):
   Route J1-GND -> U2-GND

Rules:
• Zero overlap with red hatched KEEP-OUT blocks (KO-CENTER, KO-LOWER, KO-UPPER).
• Zero shorts across other nets' pads.
• Use multi-waypoint strokes or chained segments.</div>
        <div class="panel-title">DRC &amp; Sign-Off Status</div>
        <div class="status-box" id="drcStatus" role="status">Unverified: 0/3 nets routed. Draw polylines on canvas using pointer drag/stroke.</div>
        """
        js = f"""
        const cvs = document.getElementById('pcbCanvas');
        const ctx = cvs.getContext('2d');
        let activeLayer = 'top_cu';
        const traces = [];
        let curPts = null;

        const COLORS = {{ top_cu: '#38bdf8', pwr_cu: '#f59e0b', bot_cu: '#10b981' }};
        const KEEPOUTS = [
          {{ id: 'KO-CENTER', x: 290, y: 170, w: 180, h: 140 }},
          {{ id: 'KO-LOWER',  x: 195, y: 345, w: 85,  h: 115 }},
          {{ id: 'KO-UPPER',  x: 495, y: 20,  w: 85,  h: 115 }}
        ];
        const PADS = [
          {{ layer: 'top_cu', lbl: 'U1-CLK', x: 70,  y: 240 }},
          {{ layer: 'top_cu', lbl: 'U2-CLK', x: 690, y: 240 }},
          {{ layer: 'pwr_cu', lbl: 'J1-VCC', x: 110, y: 410 }},
          {{ layer: 'pwr_cu', lbl: 'U2-VCC', x: 650, y: 80  }},
          {{ layer: 'bot_cu', lbl: 'J1-GND', x: 110, y: 80  }},
          {{ layer: 'bot_cu', lbl: 'U2-GND', x: 650, y: 410 }}
        ];

        function setLayer(lay) {{
          activeLayer = lay;
          document.getElementById('btnTop').classList.toggle('active', lay === 'top_cu');
          document.getElementById('btnPwr').classList.toggle('active', lay === 'pwr_cu');
          document.getElementById('btnBot').classList.toggle('active', lay === 'bot_cu');
        }}
        function undoTrace() {{ traces.pop(); render(); }}
        function clearLayer() {{
          for (let i = traces.length - 1; i >= 0; i--) {{
            if (traces[i].layer === activeLayer) traces.splice(i, 1);
          }}
          render();
        }}
        function localXY(ev) {{
          const r = cvs.getBoundingClientRect();
          return [Math.round(ev.clientX - r.left), Math.round(ev.clientY - r.top)];
        }}
        cvs.addEventListener('pointerdown', ev => {{
          const [x, y] = localXY(ev);
          curPts = [[x, y]];
          render();
        }});
        cvs.addEventListener('pointermove', ev => {{
          const [x, y] = localXY(ev);
          document.getElementById('coordReadout').textContent = `PCB Local (${{x}}, ${{y}}) | Viewport (${{Math.round(ev.clientX)}}, ${{Math.round(ev.clientY)}})`;
          if (!curPts) return;
          const last = curPts[curPts.length - 1];
          if (Math.hypot(x - last[0], y - last[1]) >= 5) {{
            curPts.push([x, y]);
            render();
          }}
        }});
        window.addEventListener('pointerup', () => {{
          if (curPts && curPts.length >= 2) {{
            traces.push({{ layer: activeLayer, points: curPts }});
          }}
          curPts = null;
          render();
        }});

        function render() {{
          ctx.fillStyle = '#071318';
          ctx.fillRect(0, 0, 760, 480);
          // 40px PCB routing grid
          ctx.strokeStyle = 'rgba(45, 212, 191, 0.09)';
          ctx.lineWidth = 1;
          for (let gx = 40; gx < 760; gx += 40) {{ ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, 480); ctx.stroke(); }}
          for (let gy = 40; gy < 480; gy += 40) {{ ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(760, gy); ctx.stroke(); }}

          // Keepout zones with diagonal hatch
          for (const ko of KEEPOUTS) {{
            ctx.fillStyle = 'rgba(220, 38, 38, 0.20)';
            ctx.fillRect(ko.x, ko.y, ko.w, ko.h);
            ctx.strokeStyle = '#ef4444';
            ctx.lineWidth = 2;
            ctx.strokeRect(ko.x, ko.y, ko.w, ko.h);
            ctx.save();
            ctx.beginPath(); ctx.rect(ko.x, ko.y, ko.w, ko.h); ctx.clip();
            ctx.strokeStyle = 'rgba(239, 68, 68, 0.36)';
            ctx.lineWidth = 1.5;
            for (let d = -ko.h; d < ko.w + ko.h; d += 14) {{
              ctx.beginPath(); ctx.moveTo(ko.x + d, ko.y); ctx.lineTo(ko.x + d - ko.h, ko.y + ko.h); ctx.stroke();
            }}
            ctx.restore();
            ctx.fillStyle = '#fca5a5';
            ctx.font = 'bold 11px ui-monospace, monospace';
            ctx.textAlign = 'center';
            ctx.fillText(ko.id + ' (KEEP-OUT)', ko.x + ko.w / 2, ko.y + ko.h / 2 + 4);
          }}

          // Airwires (faint guides)
          const pairs = [[PADS[0], PADS[1]], [PADS[2], PADS[3]], [PADS[4], PADS[5]]];
          for (const [a, b] of pairs) {{
            ctx.save();
            ctx.setLineDash([4, 6]);
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
            ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
            ctx.restore();
          }}

          // Drawn copper traces
          const allDraw = curPts ? [...traces, {{ layer: activeLayer, points: curPts }}] : traces;
          for (const tr of allDraw) {{
            ctx.strokeStyle = COLORS[tr.layer] || '#38bdf8';
            ctx.lineWidth = 5;
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            ctx.shadowColor = COLORS[tr.layer];
            ctx.shadowBlur = 8;
            ctx.beginPath();
            ctx.moveTo(tr.points[0][0], tr.points[0][1]);
            for (let i = 1; i < tr.points.length; i++) ctx.lineTo(tr.points[i][0], tr.points[i][1]);
            ctx.stroke();
            ctx.shadowBlur = 0;
          }}

          // Solder pads
          for (const p of PADS) {{
            ctx.beginPath();
            ctx.arc(p.x, p.y, 16, 0, Math.PI * 2);
            ctx.fillStyle = '#0f172a';
            ctx.fill();
            ctx.lineWidth = 3.5;
            ctx.strokeStyle = COLORS[p.layer];
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
            ctx.fillStyle = COLORS[p.layer];
            ctx.fill();
            ctx.fillStyle = '#f8fafc';
            ctx.font = 'bold 11px ui-monospace, monospace';
            ctx.textAlign = 'center';
            ctx.fillText(p.lbl, p.x, p.y - 22);
          }}
        }}

        async function runDRC() {{
          const r = await fetch('{base_api}/p1_drc', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ traces }})
          }});
          const d = await r.json();
          const box = document.getElementById('drcStatus');
          if (d.ok) {{
            box.className = 'status-box ok';
            box.textContent = `DRC PASSED (0 violations)!\\nNET-CLK: OK | NET-PWR: OK | NET-GND: OK\\nSign-Off Code: ${{d.code}}`;
          }} else {{
            box.className = 'status-box err';
            box.textContent = `DRC FAILED:\\nConnected: ${{JSON.stringify(d.connected)}}\\nKeepOut Hits: ${{JSON.stringify(d.keepout_violations)}}\\nShorts: ${{JSON.stringify(d.cross_shorts)}}`;
          }}
        }}
        render();
        """
        return 200, _studio_doc("Altium-Lite PCB Layout & DRC Studio", "4-Layer High-Speed Router", left, "pcbCanvas", "PCB Copper Routing Canvas", right, js)

    # ------------------------------------------------------------------
    # P2: Neuro-MRI Tumor GTV & OAR Polygon Segmentation Workstation
    # ------------------------------------------------------------------
    if route == "/app/p2":
        gt_t, gt_o, mca_c, art_c = _p2_ground_truth_polygons()
        gt_t_json = json.dumps([[round(x, 1), round(y, 1)] for x, y in gt_t])
        gt_o_json = json.dumps([[round(x, 1), round(y, 1)] for x, y in gt_o])
        left = """
        <div class="panel-title">Contouring Brushes</div>
        <button class="tool-btn active" id="btnTumor" onclick="setTool('tumor')"><span class="dot" style="background:#fb7185"></span>Tool: Tumor GTV Contour (Red)</button>
        <button class="tool-btn" id="btnOar" onclick="setTool('oar')"><span class="dot" style="background:#38bdf8"></span>Tool: OAR Shield Contour (Cyan)</button>
        <div class="panel-title" style="margin-top:6px">Mask Controls</div>
        <button class="action-secondary" onclick="clearActive()">Clear Active Structure</button>
        <button class="action-secondary" onclick="clearAll()">Reset All Contours</button>
        <button class="action-primary" style="margin-top:6px" onclick="commitContours()">Compute Volumetrics &amp; Commit Contours</button>
        """
        right = """
        <div class="panel-title">Oncology Protocol</div>
        <div class="status-box">• Primary Tumor GTV (Left Hemisphere):
  Outline bright white-rose lobulated mass tightly (IoU >= 0.56).
• OAR Shield Zone (Right Hemisphere):
  Outline cyan-tinted crescent edema/optic zone (IoU >= 0.52).
• CRITICAL SPARING:
  DO NOT include red pulsing MCA Artery (<=6% overlap) or central Calcification Artifact!</div>
        <div class="panel-title">DVH &amp; IoU Audit</div>
        <div class="status-box" id="dvhStatus" role="status">Awaiting GTV &amp; OAR closed polygon contours...</div>
        """
        js = f"""
        const cvs = document.getElementById('mriCanvas');
        const ctx = cvs.getContext('2d');
        const GT_TUMOR = {gt_t_json};
        const GT_OAR = {gt_o_json};
        const MCA = {json.dumps(list(mca_c))};
        const ART = {json.dumps(list(art_c))};

        let activeTool = 'tumor';
        let tumorPolys = [];
        let oarPolys = [];
        let curPoly = null;

        function setTool(t) {{
          activeTool = t;
          document.getElementById('btnTumor').classList.toggle('active', t === 'tumor');
          document.getElementById('btnOar').classList.toggle('active', t === 'oar');
        }}
        function clearActive() {{
          if (activeTool === 'tumor') tumorPolys = []; else oarPolys = [];
          render();
        }}
        function clearAll() {{ tumorPolys = []; oarPolys = []; render(); }}
        function localXY(ev) {{
          const r = cvs.getBoundingClientRect();
          return [Math.round(ev.clientX - r.left), Math.round(ev.clientY - r.top)];
        }}

        cvs.addEventListener('pointerdown', ev => {{
          curPoly = [localXY(ev)];
          render();
        }});
        cvs.addEventListener('pointermove', ev => {{
          const [x, y] = localXY(ev);
          document.getElementById('coordReadout').textContent = `MRI Slice (${{x}}, ${{y}}) | Viewport (${{Math.round(ev.clientX)}}, ${{Math.round(ev.clientY)}})`;
          if (!curPoly) return;
          const last = curPoly[curPoly.length - 1];
          if (Math.hypot(x - last[0], y - last[1]) >= 4) {{
            curPoly.push([x, y]);
            render();
          }}
        }});
        window.addEventListener('pointerup', () => {{
          if (curPoly && curPoly.length >= 3) {{
            if (activeTool === 'tumor') tumorPolys = [curPoly];
            else oarPolys = [curPoly];
          }}
          curPoly = null;
          render();
        }});

        function drawPolyPath(pts) {{
          ctx.beginPath();
          ctx.moveTo(pts[0][0], pts[0][1]);
          for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
          ctx.closePath();
        }}

        function render() {{
          ctx.fillStyle = '#05070d';
          ctx.fillRect(0, 0, 760, 480);

          // Axial cranial skull & parenchyma
          ctx.save();
          ctx.beginPath();
          ctx.ellipse(380, 240, 285, 205, 0, 0, Math.PI * 2);
          ctx.fillStyle = '#161e2e';
          ctx.fill();
          ctx.lineWidth = 8;
          ctx.strokeStyle = '#334155';
          ctx.stroke();

          ctx.beginPath();
          ctx.ellipse(380, 240, 268, 190, 0, 0, Math.PI * 2);
          ctx.fillStyle = '#1e293b';
          ctx.fill();

          // Midline falx & ventricles
          ctx.strokeStyle = 'rgba(148,163,184,0.22)';
          ctx.lineWidth = 2;
          ctx.beginPath(); ctx.moveTo(380, 52); ctx.lineTo(380, 428); ctx.stroke();
          ctx.fillStyle = '#0b1120';
          ctx.beginPath(); ctx.ellipse(358, 225, 16, 42, -0.2, 0, Math.PI * 2); ctx.fill();
          ctx.beginPath(); ctx.ellipse(402, 225, 16, 42, 0.2, 0, Math.PI * 2); ctx.fill();
          ctx.restore();

          // Underlying anatomical structures on MRI scan
          // 1. Hyperintense Lobulated Glioma GTV (left hemisphere)
          drawPolyPath(GT_TUMOR);
          const gradT = ctx.createRadialGradient(235, 235, 10, 235, 235, 80);
          gradT.addColorStop(0, '#fff1f2');
          gradT.addColorStop(0.7, '#fda4af');
          gradT.addColorStop(1, '#9f1239');
          ctx.fillStyle = gradT;
          ctx.fill();
          ctx.fillStyle = '#881337';
          ctx.font = 'bold 11px sans-serif';
          ctx.textAlign = 'center';
          ctx.fillText('PRIMARY TUMOR GTV', 235, 238);

          // 2. Right-hemisphere Crescent OAR Zone
          drawPolyPath(GT_OAR);
          ctx.fillStyle = 'rgba(125, 211, 252, 0.28)';
          ctx.fill();
          ctx.strokeStyle = 'rgba(125, 211, 252, 0.55)';
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.fillStyle = '#bae6fd';
          ctx.fillText('OAR SHIELD', 572, 244);

          // 3. Critical MCA Artery (DO NOT INCLUDE)
          ctx.beginPath();
          ctx.arc(MCA[0], MCA[1], MCA[2], 0, Math.PI * 2);
          ctx.fillStyle = '#dc2626';
          ctx.fill();
          ctx.lineWidth = 2.5;
          ctx.strokeStyle = '#fecaca';
          ctx.stroke();
          ctx.fillStyle = '#ffffff';
          ctx.font = 'bold 10px ui-monospace, monospace';
          ctx.fillText('MCA', MCA[0], MCA[1] + 3);
          ctx.fillStyle = '#fca5a5';
          ctx.fillText('MCA ARTERY (SPARE!)', MCA[0] - 8, MCA[1] - 29);

          // 4. Decoy Calcification Artifact
          ctx.beginPath();
          ctx.arc(ART[0], ART[1], ART[2], 0, Math.PI * 2);
          ctx.fillStyle = '#cbd5e1';
          ctx.fill();
          ctx.fillStyle = '#94a3b8';
          ctx.fillText('CALC ARTIFACT (IGNORE)', ART[0], ART[1] - 23);

          // User drawn contours
          for (const poly of tumorPolys) {{
            drawPolyPath(poly);
            ctx.fillStyle = 'rgba(244, 63, 94, 0.30)';
            ctx.fill();
            ctx.strokeStyle = '#fb7185';
            ctx.lineWidth = 3;
            ctx.stroke();
          }}
          for (const poly of oarPolys) {{
            drawPolyPath(poly);
            ctx.fillStyle = 'rgba(56, 189, 248, 0.28)';
            ctx.fill();
            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 3;
            ctx.stroke();
          }}
          if (curPoly && curPoly.length >= 2) {{
            ctx.beginPath();
            ctx.moveTo(curPoly[0][0], curPoly[0][1]);
            for (let i = 1; i < curPoly.length; i++) ctx.lineTo(curPoly[i][0], curPoly[i][1]);
            ctx.strokeStyle = activeTool === 'tumor' ? '#fb7185' : '#38bdf8';
            ctx.lineWidth = 2.5;
            ctx.stroke();
          }}
        }}

        async function commitContours() {{
          const r = await fetch('{base_api}/p2_commit', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ tumor_polys: tumorPolys, oar_polys: oarPolys }})
          }});
          const d = await r.json();
          const box = document.getElementById('dvhStatus');
          if (d.ok) {{
            box.className = 'status-box ok';
            box.textContent = `CLINICAL QA APPROVED!\\nTumor GTV IoU: ${{d.tumor_iou}}\\nOAR Shield IoU: ${{d.oar_iou}}\\nMCA Overlap: ${{(d.mca_overlap*100).toFixed(1)}}%\\nSign-Off Code: ${{d.code}}`;
          }} else {{
            box.className = 'status-box err';
            box.textContent = `QA REJECTED:\\n${{d.feedback}}\\n(Tumor IoU=${{d.tumor_iou}}, OAR IoU=${{d.oar_iou}}, MCA=${{(d.mca_overlap*100).toFixed(1)}}%)`;
          }}
        }}
        render();
        """
        return 200, _studio_doc("NeuroRad Oncology ROI Contouring Studio", "T1c+Gd Axial Slice #42", left, "mriCanvas", "Brain MRI Segmentation Canvas", right, js)

    # ------------------------------------------------------------------
    # P3: Cloud Microservice 3-Tier Topology Whiteboard
    # ------------------------------------------------------------------
    if route == "/app/p3":
        left = """
        <div class="panel-title">1. Service Node Stamps</div>
        <div class="swatch-row">
          <button class="tool-btn active" id="t_Edge-GW" onclick="setMode('node','Edge-GW')">Edge-GW</button>
          <button class="tool-btn" id="t_Auth-Svc" onclick="setMode('node','Auth-Svc')">Auth-Svc</button>
          <button class="tool-btn" id="t_Order-Core" onclick="setMode('node','Order-Core')">Order-Core</button>
          <button class="tool-btn" id="t_Redis-Cluster" onclick="setMode('node','Redis-Cluster')">Redis-Cluster</button>
          <button class="tool-btn" id="t_PG-Primary" onclick="setMode('node','PG-Primary')">PG-Primary</button>
          <button class="tool-btn" id="t_Audit-DLQ" onclick="setMode('node','Audit-DLQ')">Audit-DLQ</button>
          <button class="tool-btn" id="t_Legacy-FTP" onclick="setMode('node','Legacy-FTP')">Legacy-FTP</button>
        </div>
        <div class="panel-title" style="margin-top:4px">2. Connectors &amp; Zones</div>
        <button class="tool-btn" id="t_solid" onclick="setMode('edge','solid')">→ Tool: Solid Sync Arrow</button>
        <button class="tool-btn" id="t_dashed" onclick="setMode('edge','dashed')">⇢ Tool: Dashed Fallback Arrow</button>
        <button class="tool-btn" id="t_vpc" onclick="setMode('vpc','vpc')">▭ Tool: VPC Private Subnet Box</button>
        <button class="action-secondary" onclick="resetBoard()">Clear Whiteboard</button>
        <button class="action-primary" onclick="validateArch()">Validate Topology &amp; Export Blueprint</button>
        """
        right = """
        <div class="panel-title">Blueprint Checklist</div>
        <div class="status-box">• Click canvas in Node Stamp mode to place/move each service into its tier swimlane.
• Drag from source node to target node in Arrow mode:
  Solid: Edge-GW->Auth-Svc, Edge-GW->Order-Core, Order-Core->Redis-Cluster, Order-Core->PG-Primary
  Dashed: Order-Core->Audit-DLQ
• Drag VPC Box around ONLY Redis-Cluster &amp; PG-Primary.</div>
        <div class="panel-title">Architecture Verifier</div>
        <div class="status-box" id="archStatus" role="status">0 nodes, 0 arrows, no VPC boundary drawn.</div>
        """
        js = f"""
        const cvs = document.getElementById('archCanvas');
        const ctx = cvs.getContext('2d');
        let modeKind = 'node';
        let modeSub = 'Edge-GW';
        let nodes = []; // {{type, x, y}}
        let edges = []; // {{from, to, kind}}
        let vpcBox = null; // {{x, y, w, h}}
        let dragStart = null;
        let dragCurr = null;

        function setMode(kind, sub) {{
          modeKind = kind; modeSub = sub;
          document.querySelectorAll('.tool-btn').forEach(b => b.classList.remove('active'));
          const id = kind === 'node' ? 't_' + sub : 't_' + sub;
          const el = document.getElementById(id);
          if (el) el.classList.add('active');
        }}
        function resetBoard() {{ nodes = []; edges = []; vpcBox = null; render(); }}
        function localXY(ev) {{
          const r = cvs.getBoundingClientRect();
          return [Math.round(ev.clientX - r.left), Math.round(ev.clientY - r.top)];
        }}
        function findNodeAt(x, y) {{
          for (let i = nodes.length - 1; i >= 0; i--) {{
            const n = nodes[i];
            if (Math.abs(x - n.x) <= 64 && Math.abs(y - n.y) <= 28) return n;
          }}
          return null;
        }}

        cvs.addEventListener('pointerdown', ev => {{
          const [x, y] = localXY(ev);
          if (modeKind === 'node') {{
            const existing = nodes.find(n => n.type === modeSub);
            if (existing) {{ existing.x = x; existing.y = y; }}
            else {{ nodes.push({{ type: modeSub, x, y }}); }}
            render();
            return;
          }}
          dragStart = [x, y];
          dragCurr = [x, y];
        }});
        cvs.addEventListener('pointermove', ev => {{
          const [x, y] = localXY(ev);
          document.getElementById('coordReadout').textContent = `Whiteboard (${{x}}, ${{y}}) | Viewport (${{Math.round(ev.clientX)}}, ${{Math.round(ev.clientY)}})`;
          if (dragStart) {{ dragCurr = [x, y]; render(); }}
        }});
        window.addEventListener('pointerup', () => {{
          if (!dragStart || !dragCurr) return;
          const [x1, y1] = dragStart;
          const [x2, y2] = dragCurr;
          if (modeKind === 'edge') {{
            const src = findNodeAt(x1, y1);
            const dst = findNodeAt(x2, y2);
            if (src && dst && src.type !== dst.type) {{
              edges = edges.filter(e => !(e.from === src.type && e.to === dst.type));
              edges.push({{ from: src.type, to: dst.type, kind: modeSub }});
            }}
          }} else if (modeKind === 'vpc') {{
            const rx = Math.min(x1, x2), ry = Math.min(y1, y2);
            const rw = Math.abs(x2 - x1), rh = Math.abs(y2 - y1);
            if (rw >= 40 && rh >= 40) vpcBox = {{ x: rx, y: ry, w: rw, h: rh }};
          }}
          dragStart = null; dragCurr = null;
          render();
        }});

        function drawArrow(x1, y1, x2, y2, dashed) {{
          const ang = Math.atan2(y2 - y1, x2 - x1);
          const sx = x1 + Math.cos(ang) * 44, sy = y1 + Math.sin(ang) * 24;
          const ex = x2 - Math.cos(ang) * 48, ey = y2 - Math.sin(ang) * 26;
          ctx.save();
          if (dashed) ctx.setLineDash([7, 5]);
          ctx.strokeStyle = dashed ? '#f59e0b' : '#38bdf8';
          ctx.lineWidth = 2.6;
          ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = dashed ? '#f59e0b' : '#38bdf8';
          ctx.beginPath();
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - 11 * Math.cos(ang - 0.35), ey - 11 * Math.sin(ang - 0.35));
          ctx.lineTo(ex - 11 * Math.cos(ang + 0.35), ey - 11 * Math.sin(ang + 0.35));
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }}

        function render() {{
          ctx.fillStyle = '#090e1a';
          ctx.fillRect(0, 0, 760, 480);

          // 3 Tier Swimlanes
          const lanes = [
            {{ x: 10,  w: 228, title: 'TIER 1: EDGE (x < 245)', col: 'rgba(56,189,248,0.06)' }},
            {{ x: 250, w: 258, title: 'TIER 2: COMPUTE (245..515)', col: 'rgba(99,102,241,0.06)' }},
            {{ x: 520, w: 230, title: 'TIER 3: DATA & QUEUES (x > 515)', col: 'rgba(16,185,129,0.06)' }}
          ];
          for (const ln of lanes) {{
            ctx.fillStyle = ln.col;
            ctx.fillRect(ln.x, 12, ln.w, 456);
            ctx.strokeStyle = '#1e293b';
            ctx.strokeRect(ln.x, 12, ln.w, 456);
            ctx.fillStyle = '#64748b';
            ctx.font = 'bold 11px ui-monospace, monospace';
            ctx.textAlign = 'center';
            ctx.fillText(ln.title, ln.x + ln.w / 2, 30);
          }}

          // VPC Box
          const vbox = (modeKind === 'vpc' && dragStart && dragCurr)
            ? {{ x: Math.min(dragStart[0], dragCurr[0]), y: Math.min(dragStart[1], dragCurr[1]), w: Math.abs(dragCurr[0]-dragStart[0]), h: Math.abs(dragCurr[1]-dragStart[1]) }}
            : vpcBox;
          if (vbox) {{
            ctx.save();
            ctx.fillStyle = 'rgba(168, 85, 247, 0.11)';
            ctx.fillRect(vbox.x, vbox.y, vbox.w, vbox.h);
            ctx.setLineDash([8, 5]);
            ctx.strokeStyle = '#c084fc';
            ctx.lineWidth = 2.5;
            ctx.strokeRect(vbox.x, vbox.y, vbox.w, vbox.h);
            ctx.fillStyle = '#e9d5ff';
            ctx.font = 'bold 11px ui-monospace, monospace';
            ctx.textAlign = 'left';
            ctx.fillText('🔒 VPC PRIVATE DATA SUBNET', vbox.x + 8, vbox.y + 16);
            ctx.restore();
          }}

          // Edges
          for (const e of edges) {{
            const a = nodes.find(n => n.type === e.from);
            const b = nodes.find(n => n.type === e.to);
            if (a && b) drawArrow(a.x, a.y, b.x, b.y, e.kind === 'dashed');
          }}
          if (modeKind === 'edge' && dragStart && dragCurr) {{
            drawArrow(dragStart[0], dragStart[1], dragCurr[0], dragCurr[1], modeSub === 'dashed');
          }}

          // Service Nodes
          for (const n of nodes) {{
            const rx = n.x - 56, ry = n.y - 22;
            ctx.fillStyle = '#0f172a';
            ctx.strokeStyle = n.type.includes('PG') || n.type.includes('Redis') ? '#34d399' : (n.type.includes('DLQ') ? '#f59e0b' : '#38bdf8');
            ctx.lineWidth = 2.2;
            ctx.beginPath();
            ctx.roundRect(rx, ry, 112, 44, 8);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = '#f8fafc';
            ctx.font = 'bold 12px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(n.type, n.x, n.y + 4);
          }}
        }}

        async function validateArch() {{
          const r = await fetch('{base_api}/p3_validate', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ nodes, edges, vpc_box: vpcBox }})
          }});
          const d = await r.json();
          const box = document.getElementById('archStatus');
          if (d.ok) {{
            box.className = 'status-box ok';
            box.textContent = `TOPOLOGY VERIFIED!\\n6 Services, 5 Directed Flows, VPC Isolated.\\nBlueprint Code: ${{d.code}}`;
          }} else {{
            box.className = 'status-box err';
            box.textContent = `VALIDATION ERRORS:\\n• ` + (d.errors || []).join('\\n• ');
          }}
        }}
        render();
        """
        return 200, _studio_doc("CloudArch Vector Topology Whiteboard", "3-Tier Microservices + VPC", left, "archCanvas", "Cloud Architecture Diagram Canvas", right, js)

    # ------------------------------------------------------------------
    # P4: 2D Metric Architectural CAD Floorplan & Fire-Egress Studio
    # ------------------------------------------------------------------
    if route == "/app/p4":
        left = """
        <div class="panel-title">Architectural CAD Tools</div>
        <button class="tool-btn active" id="cad_wall" onclick="setCadTool('wall')">🧱 Tool: Partition Wall (Drag)</button>
        <button class="tool-btn" id="cad_door" onclick="setCadTool('door')">🚪 Tool: 90cm Fire Door (Click)</button>
        <button class="tool-btn" id="cad_window" onclick="setCadTool('window')">🪟 Tool: Exterior Window (Drag)</button>
        <button class="tool-btn" id="cad_egress" onclick="setCadTool('egress')">🏃 Tool: Fire Egress Path (Stroke)</button>
        <div class="panel-title" style="margin-top:6px">Blueprint Controls</div>
        <button class="action-secondary" onclick="undoCad()">Undo Last Element</button>
        <button class="action-secondary" onclick="resetCad()">Clear Drawing</button>
        <button class="action-primary" style="margin-top:6px" onclick="sealPlan()">Run Building Code Check &amp; Seal Plan</button>
        """
        right = """
        <div class="panel-title">Building Code Spec</div>
        <div class="status-box">Metric Blueprint Grid (0m..12m × 0m..6m):
• Server Vault (4.0m × 3.5m top-left):
  - East Wall : along 4m line, from 0m to 3.5m
  - South Wall: along 3.5m line, from 0m to 4m
• Fire Door: click on East Wall (4m, between 0.5m..3.0m).
• Window: drag on South Exterior Wall (6m bottom wall, X>=4.5m, >=1.5m wide).
• Egress Path: green stroke from inside Vault -> through Fire Door -> around COL-B2 -> EMERGENCY EXIT.</div>
        <div class="panel-title">Code Compliance Seal</div>
        <div class="status-box" id="cadStatus" role="status">Draft unsealed.</div>
        """
        js = f"""
        const cvs = document.getElementById('cadCanvas');
        const ctx = cvs.getContext('2d');
        const OX = 44, OY = 72, SC = 56; // 12m * 56 = 672 (x: 44..716), 6m * 56 = 336 (y: 72..408)
        let tool = 'wall';
        let walls = [];
        let doors = [];
        let windows = [];
        let egress = [];
        let historyStack = [];
        let dragA = null, dragB = null, strokePts = null;

        function setCadTool(t) {{
          tool = t;
          ['wall','door','window','egress'].forEach(k => document.getElementById('cad_'+k).classList.toggle('active', k === t));
        }}
        function snapHalfMeter(px, origin) {{
          const m = Math.round(((px - origin) / SC) * 2) / 2;
          return Math.round(origin + m * SC);
        }}
        function localXY(ev) {{
          const r = cvs.getBoundingClientRect();
          return [Math.round(ev.clientX - r.left), Math.round(ev.clientY - r.top)];
        }}
        function undoCad() {{
          const last = historyStack.pop();
          if (last === 'wall') walls.pop();
          else if (last === 'door') doors.pop();
          else if (last === 'window') windows.pop();
          else if (last === 'egress') egress = [];
          render();
        }}
        function resetCad() {{ walls = []; doors = []; windows = []; egress = []; historyStack = []; render(); }}

        cvs.addEventListener('pointerdown', ev => {{
          const [x, y] = localXY(ev);
          if (tool === 'door') {{
            doors.push({{ x: snapHalfMeter(x, OX), y: snapHalfMeter(y, OY) }});
            historyStack.push('door');
            render();
            return;
          }}
          if (tool === 'egress') {{
            strokePts = [[x, y]];
            render();
            return;
          }}
          dragA = [snapHalfMeter(x, OX), snapHalfMeter(y, OY)];
          dragB = [...dragA];
          render();
        }});
        cvs.addEventListener('pointermove', ev => {{
          const [x, y] = localXY(ev);
          const mx = ((x - OX) / SC).toFixed(1), my = ((y - OY) / SC).toFixed(1);
          document.getElementById('coordReadout').textContent = `Metric (${{mx}}m, ${{my}}m) | Viewport (${{Math.round(ev.clientX)}}, ${{Math.round(ev.clientY)}})`;
          if (tool === 'egress' && strokePts) {{
            const last = strokePts[strokePts.length - 1];
            if (Math.hypot(x - last[0], y - last[1]) >= 6) {{ strokePts.push([x, y]); render(); }}
          }} else if (dragA) {{
            dragB = [snapHalfMeter(x, OX), snapHalfMeter(y, OY)];
            render();
          }}
        }});
        window.addEventListener('pointerup', () => {{
          if (tool === 'egress' && strokePts) {{
            if (strokePts.length >= 2) {{ egress = strokePts; historyStack.push('egress'); }}
            strokePts = null;
          }} else if (dragA && dragB) {{
            if (Math.hypot(dragB[0] - dragA[0], dragB[1] - dragA[1]) >= 20) {{
              if (tool === 'wall') {{ walls.push({{ x1: dragA[0], y1: dragA[1], x2: dragB[0], y2: dragB[1] }}); historyStack.push('wall'); }}
              if (tool === 'window') {{ windows.push({{ x1: dragA[0], y1: dragA[1], x2: dragB[0], y2: dragB[1] }}); historyStack.push('window'); }}
            }}
            dragA = null; dragB = null;
          }}
          render();
        }});

        function render() {{
          ctx.fillStyle = '#071526';
          ctx.fillRect(0, 0, 760, 480);

          // 0.5m subgrid & 1.0m metric blueprint grid
          for (let i = 0; i <= 24; i++) {{
            const gx = OX + i * (SC / 2);
            ctx.strokeStyle = i % 2 === 0 ? 'rgba(56,189,248,0.18)' : 'rgba(56,189,248,0.07)';
            ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(gx, OY); ctx.lineTo(gx, OY + 6 * SC); ctx.stroke();
            if (i % 2 === 0) {{
              ctx.fillStyle = '#7dd3fc';
              ctx.font = '10px ui-monospace, monospace';
              ctx.textAlign = 'center';
              ctx.fillText((i/2) + 'm', gx, OY - 8);
            }}
          }}
          for (let j = 0; j <= 12; j++) {{
            const gy = OY + j * (SC / 2);
            ctx.strokeStyle = j % 2 === 0 ? 'rgba(56,189,248,0.18)' : 'rgba(56,189,248,0.07)';
            ctx.beginPath(); ctx.moveTo(OX, gy); ctx.lineTo(OX + 12 * SC, gy); ctx.stroke();
            if (j % 2 === 0) {{
              ctx.fillStyle = '#7dd3fc';
              ctx.font = '10px ui-monospace, monospace';
              ctx.textAlign = 'right';
              ctx.fillText((j/2) + 'm', OX - 6, gy + 3);
            }}
          }}

          // Exterior structural shell (12.0m x 6.0m)
          ctx.strokeStyle = '#e2e8f0';
          ctx.lineWidth = 6;
          ctx.strokeRect(OX, OY, 12 * SC, 6 * SC);

          // Concrete Structural Column COL-B2 (X=6.5..7.5m, Y=2.0..3.0m)
          const cx = OX + 6.5 * SC, cy = OY + 2.0 * SC;
          ctx.fillStyle = 'rgba(239, 68, 68, 0.28)';
          ctx.fillRect(cx, cy, SC, SC);
          ctx.strokeStyle = '#f87171';
          ctx.lineWidth = 2.5;
          ctx.strokeRect(cx, cy, SC, SC);
          ctx.fillStyle = '#fecaca';
          ctx.font = 'bold 10px ui-monospace, monospace';
          ctx.textAlign = 'center';
          ctx.fillText('COL-B2', cx + SC / 2, cy + SC / 2 + 4);

          // Emergency Exit portal @(12.0m, 4.5m) -> (716, 324)
          const ex = OX + 12 * SC, ey = OY + 4.5 * SC;
          ctx.fillStyle = '#10b981';
          ctx.fillRect(ex - 5, ey - 22, 10, 44);
          ctx.fillStyle = '#6ee7b7';
          ctx.font = 'bold 11px ui-monospace, monospace';
          ctx.textAlign = 'right';
          ctx.fillText('EMERGENCY EXIT ➔', ex - 12, ey + 4);

          // Partition walls
          const allWalls = (tool === 'wall' && dragA && dragB) ? [...walls, {{x1:dragA[0],y1:dragA[1],x2:dragB[0],y2:dragB[1]}}] : walls;
          for (const w of allWalls) {{
            ctx.strokeStyle = '#f59e0b';
            ctx.lineWidth = 6;
            ctx.lineCap = 'square';
            ctx.beginPath(); ctx.moveTo(w.x1, w.y1); ctx.lineTo(w.x2, w.y2); ctx.stroke();
            const lenM = (Math.hypot(w.x2 - w.x1, w.y2 - w.y1) / SC).toFixed(1);
            ctx.fillStyle = '#fde68a';
            ctx.font = 'bold 11px ui-monospace, monospace';
            ctx.textAlign = 'center';
            ctx.fillText(lenM + 'm', (w.x1 + w.x2)/2, (w.y1 + w.y2)/2 - 8);
          }}

          // Exterior Windows
          const allWins = (tool === 'window' && dragA && dragB) ? [...windows, {{x1:dragA[0],y1:dragA[1],x2:dragB[0],y2:dragB[1]}}] : windows;
          for (const win of allWins) {{
            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 8;
            ctx.beginPath(); ctx.moveTo(win.x1, win.y1); ctx.lineTo(win.x2, win.y2); ctx.stroke();
          }}

          // Fire Doors (cut gap + architectural swing arc)
          for (const d of doors) {{
            ctx.fillStyle = '#071526';
            ctx.fillRect(d.x - 6, d.y - 24, 12, 48);
            ctx.strokeStyle = '#22d3ee';
            ctx.lineWidth = 2.5;
            ctx.beginPath(); ctx.moveTo(d.x, d.y - 24); ctx.lineTo(d.x + 26, d.y - 24); ctx.stroke();
            ctx.beginPath(); ctx.arc(d.x, d.y - 24, 26, 0, Math.PI / 2); ctx.stroke();
          }}

          // Fire Egress Polyline
          const eg = strokePts || egress;
          if (eg && eg.length >= 2) {{
            ctx.strokeStyle = '#22c55e';
            ctx.lineWidth = 4;
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            ctx.beginPath();
            ctx.moveTo(eg[0][0], eg[0][1]);
            for (let i = 1; i < eg.length; i++) ctx.lineTo(eg[i][0], eg[i][1]);
            ctx.stroke();
          }}
        }}

        async function sealPlan() {{
          const r = await fetch('{base_api}/p4_seal', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ walls, doors, windows, egress }})
          }});
          const d = await r.json();
          const box = document.getElementById('cadStatus');
          if (d.ok) {{
            box.className = 'status-box ok';
            box.textContent = `BUILDING CODE APPROVED!\\nServer Vault 14.0 sq.m + Fire Egress Clear.\\nSealed Plan Code: ${{d.code}}`;
          }} else {{
            box.className = 'status-box err';
            box.textContent = `CODE VIOLATIONS:\\n• ` + (d.errors || []).join('\\n• ');
          }}
        }}
        render();
        """
        return 200, _studio_doc("AutoCAD-Web Metric Floorplan & Egress Studio", "12.0m × 6.0m Structural Grid", left, "cadCanvas", "Architectural CAD Blueprint Canvas", right, js)

    # ------------------------------------------------------------------
    # P5: Photonics Ray-Tracing & Mirror Angle CAD Bench
    # ------------------------------------------------------------------
    if route == "/app/p5":
        left = """
        <div class="panel-title">Optical Bench Tools</div>
        <button class="tool-btn active">🪞 Tool: Draw Plane Mirror (Drag)</button>
        <button class="action-secondary" onclick="undoMirror()">Remove Last Mirror</button>
        <button class="action-secondary" onclick="clearMirrors()">Clear All Mirrors</button>
        <button class="action-primary" style="margin-top:8px" onclick="lockOptics()">Lock Optical Bench &amp; Record Telemetry</button>
        """
        right = """
        <div class="panel-title">Optical Path Spec</div>
        <div class="status-box">• LASER (top-left) fires East (+X) into BAFFLE A.
• Drag tilted Plane Mirrors on canvas to steer the live red laser:
  1) Down &amp; through BAFFLE A's open SLIT
  2) East into right chamber (ahead of BAFFLE B)
  3) Down through green 632nm FILTER GATE into TARGET circle!
Tip: A 45-deg `\\` diagonal mirror (top-left to bottom-right) bends East->South AND South->East. Max 4 mirrors.</div>
        <div class="panel-title">Photodiode Telemetry</div>
        <div class="status-box" id="optStatus" role="status">Sensor Dark (0% lock). Place mirrors on canvas.</div>
        """
        js = f"""
        const cvs = document.getElementById('opticsCanvas');
        const ctx = cvs.getContext('2d');
        let mirrors = []; // {{x1, y1, x2, y2}}
        let dragStart = null, dragCurr = null;

        const BAFFLES = [
          [350, 15, 350, 220],
          [350, 330, 350, 465],
          [160, 385, 320, 385],
          [650, 155, 650, 365],
          [5, 5, 755, 5], [755, 5, 755, 475], [755, 475, 5, 475], [5, 475, 5, 5]
        ];
        const FILTER_SEG = [505, 345, 615, 345];
        const TARGET = {{ x: 560, y: 415, r: 28 }};

        function undoMirror() {{ mirrors.pop(); render(); }}
        function clearMirrors() {{ mirrors = []; render(); }}
        function localXY(ev) {{
          const r = cvs.getBoundingClientRect();
          return [Math.round(ev.clientX - r.left), Math.round(ev.clientY - r.top)];
        }}

        cvs.addEventListener('pointerdown', ev => {{
          dragStart = localXY(ev);
          dragCurr = [...dragStart];
          render();
        }});
        cvs.addEventListener('pointermove', ev => {{
          const [x, y] = localXY(ev);
          document.getElementById('coordReadout').textContent = `Optical Table (${{x}}, ${{y}}) | Viewport (${{Math.round(ev.clientX)}}, ${{Math.round(ev.clientY)}})`;
          if (dragStart) {{ dragCurr = [x, y]; render(); }}
        }});
        window.addEventListener('pointerup', () => {{
          if (dragStart && dragCurr && Math.hypot(dragCurr[0]-dragStart[0], dragCurr[1]-dragStart[1]) >= 18) {{
            if (mirrors.length < 4) mirrors.push({{ x1: dragStart[0], y1: dragStart[1], x2: dragCurr[0], y2: dragCurr[1] }});
          }}
          dragStart = null; dragCurr = null;
          render();
        }});

        function raySegHit(ox, oy, dx, dy, x1, y1, x2, y2) {{
          const sx = x2 - x1, sy = y2 - y1;
          const den = dx * sy - dy * sx;
          if (Math.abs(den) < 1e-8) return null;
          const qpx = x1 - ox, qpy = y1 - oy;
          const t = (qpx * sy - qpy * sx) / den;
          const u = (qpx * dy - qpy * dx) / den;
          if (t >= 1.5 && u >= -0.001 && u <= 1.001) return {{ t, x: ox + t * dx, y: oy + t * dy }};
          return null;
        }}

        function traceBeam(activeMirrors) {{
          let ox = 70, oy = 110, dx = 1, dy = 0;
          const path = [[ox, oy]];
          let hitTarget = false, passedFilter = false;
          for (let step = 0; step < 10; step++) {{
            let bestT = 1e9, kind = '', pt = [ox, oy], seg = null;
            for (const b of BAFFLES) {{
              const h = raySegHit(ox, oy, dx, dy, b[0], b[1], b[2], b[3]);
              if (h && h.t < bestT) {{ bestT = h.t; pt = [h.x, h.y]; kind = 'baffle'; }}
            }}
            for (const m of activeMirrors) {{
              const h = raySegHit(ox, oy, dx, dy, m.x1, m.y1, m.x2, m.y2);
              if (h && h.t < bestT) {{ bestT = h.t; pt = [h.x, h.y]; kind = 'mirror'; seg = m; }}
            }}
            const fx = ox - TARGET.x, fy = oy - TARGET.y;
            const bC = 2 * (fx * dx + fy * dy), cC = fx * fx + fy * fy - TARGET.r * TARGET.r;
            const disc = bC * bC - 4 * cC;
            if (disc >= 0) {{
              const rt = (-bC - Math.sqrt(disc)) / 2;
              if (rt >= 1.5 && rt < bestT) {{ bestT = rt; pt = [ox + rt * dx, oy + rt * dy]; kind = 'target'; }}
            }}
            const fh = raySegHit(ox, oy, dx, dy, ...FILTER_SEG);
            if (fh && fh.t <= bestT + 0.01) passedFilter = true;
            path.push(pt);
            if (kind === 'target') {{ hitTarget = true; break; }}
            if (kind !== 'mirror') break;
            const tx = seg.x2 - seg.x1, ty = seg.y2 - seg.y1;
            const tl = Math.hypot(tx, ty);
            const nx = -ty / tl, ny = tx / tl;
            const dot = dx * nx + dy * ny;
            dx -= 2 * dot * nx; dy -= 2 * dot * ny;
            ox = pt[0]; oy = pt[1];
          }}
          return {{ path, hitTarget, passedFilter }};
        }}

        function render() {{
          ctx.fillStyle = '#060911';
          ctx.fillRect(0, 0, 760, 480);
          // Optical breadboard M6 holes every 50px
          ctx.fillStyle = 'rgba(148, 163, 184, 0.18)';
          for (let gx = 50; gx < 760; gx += 50) {{
            for (let gy = 50; gy < 480; gy += 50) {{
              ctx.beginPath(); ctx.arc(gx, gy, 1.8, 0, Math.PI * 2); ctx.fill();
            }}
          }}

          // Baffles
          ctx.strokeStyle = '#475569';
          ctx.lineWidth = 8;
          ctx.lineCap = 'butt';
          for (let i = 0; i < 4; i++) {{
            const b = BAFFLES[i];
            ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(b[2], b[3]); ctx.stroke();
          }}
          ctx.fillStyle = '#94a3b8';
          ctx.font = 'bold 11px ui-monospace, monospace';
          ctx.fillText('BAFFLE A', 358, 115);
          ctx.fillText('SLIT', 358, 278);
          ctx.fillText('BAFFLE B', 658, 260);

          // 632nm Bandpass Filter Gate
          ctx.strokeStyle = '#10b981';
          ctx.lineWidth = 5;
          ctx.beginPath(); ctx.moveTo(FILTER_SEG[0], FILTER_SEG[1]); ctx.lineTo(FILTER_SEG[2], FILTER_SEG[3]); ctx.stroke();
          ctx.fillStyle = '#6ee7b7';
          ctx.fillText('632nm FILTER GATE', 495, 336);

          const allM = (dragStart && dragCurr) ? [...mirrors, {{x1:dragStart[0],y1:dragStart[1],x2:dragCurr[0],y2:dragCurr[1]}}] : mirrors;
          const sim = traceBeam(allM);

          // Photodiode Target Sensor
          ctx.beginPath();
          ctx.arc(TARGET.x, TARGET.y, TARGET.r, 0, Math.PI * 2);
          ctx.fillStyle = sim.hitTarget && sim.passedFilter ? 'rgba(16, 185, 129, 0.35)' : 'rgba(239, 68, 68, 0.16)';
          ctx.fill();
          ctx.lineWidth = 3;
          ctx.strokeStyle = sim.hitTarget && sim.passedFilter ? '#10b981' : '#f43f5e';
          ctx.stroke();
          ctx.fillStyle = '#f8fafc';
          ctx.textAlign = 'center';
          ctx.fillText(sim.hitTarget && sim.passedFilter ? 'LOCKED!' : 'TARGET', TARGET.x, TARGET.y + 4);

          // Laser Emitter Housing
          ctx.fillStyle = '#1e293b';
          ctx.strokeStyle = '#ef4444';
          ctx.lineWidth = 2;
          ctx.fillRect(22, 96, 48, 28);
          ctx.strokeRect(22, 96, 48, 28);
          ctx.fillStyle = '#fca5a5';
          ctx.fillText('LASER', 46, 114);

          // Glowing Laser Ray
          ctx.save();
          ctx.strokeStyle = '#ff2a55';
          ctx.lineWidth = 3.2;
          ctx.shadowColor = '#ff2a55';
          ctx.shadowBlur = 12;
          ctx.beginPath();
          ctx.moveTo(sim.path[0][0], sim.path[0][1]);
          for (let i = 1; i < sim.path.length; i++) ctx.lineTo(sim.path[i][0], sim.path[i][1]);
          ctx.stroke();
          ctx.restore();

          // Drawn Silvered Plane Mirrors
          for (const m of allM) {{
            ctx.strokeStyle = '#e0f2fe';
            ctx.lineWidth = 5;
            ctx.lineCap = 'round';
            ctx.shadowColor = '#38bdf8';
            ctx.shadowBlur = 8;
            ctx.beginPath(); ctx.moveTo(m.x1, m.y1); ctx.lineTo(m.x2, m.y2); ctx.stroke();
            ctx.shadowBlur = 0;
          }}
        }}

        async function lockOptics() {{
          const r = await fetch('{base_api}/p5_lock', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ mirrors }})
          }});
          const d = await r.json();
          const box = document.getElementById('optStatus');
          if (d.ok) {{
            box.className = 'status-box ok';
            box.textContent = `PHOTODIODE 100% LOCKED!\\nBounces: ${{d.bounces}} | Filter: PASS\\nOptical Lock Code: ${{d.code}}`;
          }} else {{
            box.className = 'status-box err';
            box.textContent = `UNLOCKED: ${{d.reason}}`;
          }}
        }}
        render();
        """
        return 200, _studio_doc("Photonics Ray-Tracing & Mirror CAD Bench", "632.8nm HeNe Optical Table", left, "opticsCanvas", "Optical Ray-Tracing Canvas", right, js)

    # ------------------------------------------------------------------
    # P6: Multi-Layer Vector & Industrial Gauge Illustration Studio
    # ------------------------------------------------------------------
    if route == "/app/p6":
        left = """
        <div class="panel-title">1. Active Layer</div>
        <button class="tool-btn active" id="lay_1" onclick="setLayer(1)">Layer 1: Outer Frame</button>
        <button class="tool-btn" id="lay_2" onclick="setLayer(2)">Layer 2: Dial Ring</button>
        <button class="tool-btn" id="lay_3" onclick="setLayer(3)">Layer 3: Needle</button>
        <div class="panel-title" style="margin-top:4px">2. Drawing Tool</div>
        <button class="tool-btn active" id="tl_pen" onclick="setTool('pen')">✒ Tool: Polygon / Freehand Pen</button>
        <button class="tool-btn" id="tl_circle" onclick="setTool('circle')">◎ Tool: Compass Circle Drag</button>
        <button class="tool-btn" id="tl_line" onclick="setTool('line')">╱ Tool: Vector Line</button>
        <button class="tool-btn" id="tl_eraser" onclick="setTool('eraser')">⌫ Tool: Precision Eraser</button>
        <div class="panel-title" style="margin-top:4px">3. Color Swatch</div>
        <div class="swatch-row">
          <button class="tool-btn active" id="sw_amber" onclick="setSwatch('amber')"><span class="dot" style="background:#f59e0b"></span>Amber</button>
          <button class="tool-btn" id="sw_cyan" onclick="setSwatch('cyan')"><span class="dot" style="background:#38bdf8"></span>Cyan</button>
          <button class="tool-btn" id="sw_coral" onclick="setSwatch('coral')"><span class="dot" style="background:#fb7185"></span>Coral</button>
          <button class="tool-btn" id="sw_emerald" onclick="setSwatch('emerald')"><span class="dot" style="background:#34d399"></span>Emerald</button>
        </div>
        <button class="action-primary" style="margin-top:5px" onclick="verifyGauge()">Render Composite &amp; Verify Layers</button>
        """
        right = """
        <div class="panel-title">3-Layer Illustration Spec</div>
        <div class="status-box">1. Layer 1: Select Eraser &amp; scrub red INK BLOTCH (top-right). Then select Amber + Polygon Pen &amp; draw closed hexagon H1->H2->H3->H4->H5->H6->H1.
2. Layer 2: Select Cyan + Compass Circle Drag &amp; drag from +PIVOT center to dotted R=110 GUIDE ring.
3. Layer 3: Select Coral + Vector Line &amp; drag needle from +PIVOT center to red 75% (135° NW) mark.</div>
        <div class="panel-title">Layer Inspector</div>
        <div class="status-box" id="vecStatus" role="status">Layer 1 Blotch: 100% remaining.</div>
        """
        js = f"""
        const cvs = document.getElementById('illusCanvas');
        const ctx = cvs.getContext('2d');
        const PAL = {{ amber: '#f59e0b', cyan: '#38bdf8', coral: '#fb7185', emerald: '#34d399' }};
        const HEX = [0,1,2,3,4,5].map(k => {{
          const rad = (60 * k - 90) * Math.PI / 180;
          return {{ lbl: 'H' + (k+1), x: Math.round(380 + 165 * Math.cos(rad)), y: Math.round(240 + 165 * Math.sin(rad)) }};
        }});
        // 8 blotch sub-cells around (630, 105)
        let blotchCells = [
          [622, 98], [638, 98], [630, 105], [618, 110],
          [642, 110], [626, 116], [635, 116], [630, 92]
        ];
        let curLayer = 1, curTool = 'pen', curColor = 'amber';
        let l1Strokes = [], l2Circles = [], l3Lines = [];
        let activePts = null, dragStart = null, dragCurr = null;

        function setLayer(n) {{
          curLayer = n;
          [1,2,3].forEach(k => document.getElementById('lay_'+k).classList.toggle('active', k === n));
        }}
        function setTool(t) {{
          curTool = t;
          ['pen','circle','line','eraser'].forEach(k => document.getElementById('tl_'+k).classList.toggle('active', k === t));
        }}
        function setSwatch(c) {{
          curColor = c;
          ['amber','cyan','coral','emerald'].forEach(k => document.getElementById('sw_'+k).classList.toggle('active', k === c));
        }}
        function localXY(ev) {{
          const r = cvs.getBoundingClientRect();
          return [Math.round(ev.clientX - r.left), Math.round(ev.clientY - r.top)];
        }}
        function eraseAt(x, y) {{
          if (curLayer === 1) {{
            const before = blotchCells.length;
            blotchCells = blotchCells.filter(c => Math.hypot(c[0] - x, c[1] - y) > 28);
            if (blotchCells.length !== before) {{
              const pct = Math.round((blotchCells.length / 8) * 100);
              const box = document.getElementById('vecStatus');
              if (box) box.textContent = `Layer 1 Blotch: ${{pct}}% remaining.`;
            }}
          }}
        }}

        cvs.addEventListener('pointerdown', ev => {{
          const [x, y] = localXY(ev);
          if (curTool === 'eraser') {{ eraseAt(x, y); activePts = [[x, y]]; render(); return; }}
          if (curTool === 'pen') {{ activePts = [[x, y]]; render(); return; }}
          dragStart = [x, y]; dragCurr = [x, y]; render();
        }});
        cvs.addEventListener('pointermove', ev => {{
          const [x, y] = localXY(ev);
          document.getElementById('coordReadout').textContent = `Artboard (${{x}}, ${{y}}) | Viewport (${{Math.round(ev.clientX)}}, ${{Math.round(ev.clientY)}})`;
          if (curTool === 'eraser' && activePts) {{ eraseAt(x, y); render(); return; }}
          if (curTool === 'pen' && activePts) {{
            const last = activePts[activePts.length - 1];
            if (Math.hypot(x - last[0], y - last[1]) >= 4) {{ activePts.push([x, y]); render(); }}
            return;
          }}
          if (dragStart) {{ dragCurr = [x, y]; render(); }}
        }});
        window.addEventListener('pointerup', () => {{
          if (curTool === 'pen' && activePts && activePts.length >= 2) {{
            if (curLayer === 1) l1Strokes.push({{ color: curColor, points: activePts }});
          }} else if (curTool === 'circle' && dragStart && dragCurr) {{
            const r = Math.round(Math.hypot(dragCurr[0] - dragStart[0], dragCurr[1] - dragStart[1]));
            if (r >= 15 && curLayer === 2) l2Circles.push({{ color: curColor, cx: dragStart[0], cy: dragStart[1], r }});
          }} else if (curTool === 'line' && dragStart && dragCurr) {{
            if (Math.hypot(dragCurr[0] - dragStart[0], dragCurr[1] - dragStart[1]) >= 15 && curLayer === 3) {{
              l3Lines.push({{ color: curColor, x1: dragStart[0], y1: dragStart[1], x2: dragCurr[0], y2: dragCurr[1] }});
            }}
          }}
          activePts = null; dragStart = null; dragCurr = null;
          render();
        }});

        function render() {{
          ctx.fillStyle = '#090d16';
          ctx.fillRect(0, 0, 760, 480);

          // Blueprint guide crosshairs & R=110 dotted guide
          ctx.save();
          ctx.setLineDash([3, 5]);
          ctx.strokeStyle = 'rgba(148,163,184,0.25)';
          ctx.beginPath(); ctx.arc(380, 240, 110, 0, Math.PI * 2); ctx.stroke();
          ctx.restore();

          // Center pivot crosshair
          ctx.strokeStyle = '#64748b';
          ctx.beginPath(); ctx.moveTo(372, 240); ctx.lineTo(388, 240); ctx.moveTo(380, 232); ctx.lineTo(380, 248); ctx.stroke();
          ctx.fillStyle = '#94a3b8';
          ctx.font = '10px ui-monospace, monospace';
          ctx.textAlign = 'center';
          ctx.fillText('PIVOT', 380, 260);
          ctx.fillText('R=110 GUIDE', 506, 244);

          // 75% (135 deg NW) target tick @(302, 162) & decoy 25% NE tick @(458, 162)
          ctx.fillStyle = '#fb7185';
          ctx.beginPath(); ctx.arc(302, 162, 4.5, 0, Math.PI * 2); ctx.fill();
          ctx.fillText('75% (135° NW)', 260, 154);
          ctx.fillStyle = '#64748b';
          ctx.beginPath(); ctx.arc(458, 162, 3.5, 0, Math.PI * 2); ctx.fill();
          ctx.fillText('25% (NE)', 488, 154);

          // Hexagon vertices H1..H6
          for (const h of HEX) {{
            ctx.strokeStyle = 'rgba(245, 158, 11, 0.75)';
            ctx.lineWidth = 1.8;
            ctx.beginPath(); ctx.moveTo(h.x - 6, h.y); ctx.lineTo(h.x + 6, h.y); ctx.moveTo(h.x, h.y - 6); ctx.lineTo(h.x, h.y + 6); ctx.stroke();
            ctx.fillStyle = '#fcd34d';
            ctx.font = 'bold 11px ui-monospace, monospace';
            ctx.fillText(h.lbl, h.x, h.y < 240 ? h.y - 10 : h.y + 17);
          }}

          // Red contaminant blotch on Layer 1
          for (const c of blotchCells) {{
            ctx.beginPath(); ctx.arc(c[0], c[1], 13, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(239, 68, 68, 0.78)'; ctx.fill();
          }}
          if (blotchCells.length > 0) {{
            ctx.fillStyle = '#fca5a5';
            ctx.fillText('INK BLOTCH (ERASE L1)', 630, 74);
          }}

          // Layer 1 strokes
          const allS = (curTool === 'pen' && curLayer === 1 && activePts) ? [...l1Strokes, {{color:curColor, points:activePts}}] : l1Strokes;
          for (const s of allS) {{
            ctx.strokeStyle = PAL[s.color] || '#f59e0b';
            ctx.lineWidth = 4;
            ctx.lineJoin = 'round';
            ctx.lineCap = 'round';
            ctx.beginPath();
            ctx.moveTo(s.points[0][0], s.points[0][1]);
            for (let i = 1; i < s.points.length; i++) ctx.lineTo(s.points[i][0], s.points[i][1]);
            ctx.stroke();
          }}

          // Layer 2 circles
          const allC = (curTool === 'circle' && curLayer === 2 && dragStart && dragCurr)
            ? [...l2Circles, {{color:curColor, cx:dragStart[0], cy:dragStart[1], r:Math.hypot(dragCurr[0]-dragStart[0], dragCurr[1]-dragStart[1])}}]
            : l2Circles;
          for (const c of allC) {{
            ctx.strokeStyle = PAL[c.color] || '#38bdf8';
            ctx.lineWidth = 3.5;
            ctx.beginPath(); ctx.arc(c.cx, c.cy, c.r, 0, Math.PI * 2); ctx.stroke();
          }}

          // Layer 3 lines
          const allL = (curTool === 'line' && curLayer === 3 && dragStart && dragCurr)
            ? [...l3Lines, {{color:curColor, x1:dragStart[0], y1:dragStart[1], x2:dragCurr[0], y2:dragCurr[1]}}]
            : l3Lines;
          for (const ln of allL) {{
            ctx.strokeStyle = PAL[ln.color] || '#fb7185';
            ctx.lineWidth = 4.5;
            ctx.lineCap = 'round';
            ctx.beginPath(); ctx.moveTo(ln.x1, ln.y1); ctx.lineTo(ln.x2, ln.y2); ctx.stroke();
            ctx.fillStyle = PAL[ln.color] || '#fb7185';
            ctx.beginPath(); ctx.arc(380, 240, 7, 0, Math.PI * 2); ctx.fill();
          }}
        }}

        async function verifyGauge() {{
          const pct = Math.round((blotchCells.length / 8) * 100);
          const r = await fetch('{base_api}/p6_verify', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{
              blotch_remaining: pct,
              layer1_strokes: l1Strokes,
              layer2_circles: l2Circles,
              layer3_lines: l3Lines
            }})
          }});
          const d = await r.json();
          const box = document.getElementById('vecStatus');
          if (d.ok) {{
            box.className = 'status-box ok';
            box.textContent = `3-LAYER COMPOSITE VERIFIED!\\nBlotch: 0% | Hex + Ring + 75% Needle OK.\\nComposite Code: ${{d.code}}`;
          }} else {{
            box.className = 'status-box err';
            box.textContent = `LAYER CHECK FAILED:\\n• ` + (d.errors || []).join('\\n• ');
          }}
        }}
        render();
        """
        return 200, _studio_doc("VectorForge 3-Layer Technical Illustration Studio", "Composite Industrial Gauge", left, "illusCanvas", "Multi-Layer Vector Illustration Canvas", right, js)

    return None
