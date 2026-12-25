"""System-0 Cerebellar Visual Servoing Tracker (pure NumPy, raw-pixel black-box, ~12ms/frame).

Sits beneath System 1 (1 Hz fast LLM) and System 2 (0.2 Hz async slow planner) to provide
smooth 8 Hz closed-loop tracking of moving on-screen targets while a pointer hold is active.

Design invariants:
- 100% raw rendered pixel input only (zero DOM/AX/game-internal knowledge).
- Activates ONLY when a pointer hold (`mouse_down`) lands on a visually structured region
  that is actively moving before the hold (never interferes with static desktop dragging).
- Occlusion-robust context-ring weighting downweights the cursor center (in case a drag preview,
  tooltip, or overlay appears under the pointer) while tracking the unoccluded outer frame/edges.
- Disengages in <1ms on `mouse_up`, `click`, `drag`, `stop`, or loss of match confidence.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image


@dataclass
class ServoUpdate:
    x: float
    y: float
    lead_x: float
    lead_y: float
    vx: float
    vy: float
    score: float


class VisualServoTracker:
    """Occlusion-robust pure-NumPy visual patch tracker with linear velocity lead."""

    def __init__(self, *, scale: int = 4, lead_s: float = 0.09, min_score: float = 0.40) -> None:
        self.scale = max(2, int(scale))
        self.lead_s = float(lead_s)
        self.min_score = float(min_score)
        self.active: bool = False
        self._template: np.ndarray | None = None
        self._mask: np.ndarray | None = None
        self._cx_off: int = 0
        self._cy_off: int = 0
        self.x: float = 0.0
        self.y: float = 0.0
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.last_ts: float = 0.0
        self.last_score: float = 0.0
        self.frame_w: int = 800
        self.frame_h: int = 475
        self._consecutive_low: int = 0

    def disengage(self) -> None:
        self.active = False
        self._template = None
        self._mask = None
        self.vx = 0.0
        self.vy = 0.0
        self.last_score = 0.0
        self._consecutive_low = 0

    def _decode_small(self, jpeg_bytes: bytes) -> tuple[np.ndarray, int, int]:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            sw = max(16, w // self.scale)
            sh = max(16, h // self.scale)
            arr = np.asarray(rgb.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
            return arr, w, h

    @staticmethod
    def _search_patch(
        img: np.ndarray,
        tmpl: np.ndarray,
        mask: np.ndarray,
        cx: int,
        cy: int,
        cx_off: int,
        cy_off: int,
        *,
        search_rx: int = 24,
        search_ry: int = 18,
    ) -> tuple[float, float, float]:
        sh, sw, _ = img.shape
        th, tw, _ = tmpl.shape
        x_min = max(0, cx - cx_off - search_rx)
        x_max = min(sw - tw, cx - cx_off + search_rx)
        y_min = max(0, cy - cy_off - search_ry)
        y_max = min(sh - th, cy - cy_off + search_ry)
        if x_max < x_min or y_max < y_min:
            return float(cx), float(cy), 0.0
        roi = img[y_min : y_max + th, x_min : x_max + tw]
        nx = x_max - x_min + 1
        wins = sliding_window_view(roi, (th, tw, 3))[:, :, 0]
        diff = np.abs(wins - tmpl[None, None, :, :, :]) * mask[None, None, :, :, :]
        wsum = float(np.sum(mask) * 3.0)
        mae = np.sum(diff, axis=(2, 3, 4)) / max(1.0, wsum)
        best_idx = int(np.argmin(mae))
        by, bx = divmod(best_idx, nx)
        best_mae = float(mae[by, bx])
        score = max(0.0, 1.0 - best_mae / 80.0)
        return float(x_min + bx + cx_off), float(y_min + by + cy_off), score

    def lock(
        self,
        pre_jpeg: bytes,
        x: float,
        y: float,
        ts: float,
        *,
        prev_jpeg: bytes | None = None,
        prev_ts: float | None = None,
        require_local_motion: bool = True,
    ) -> bool:
        """Lock onto a moving visual object centered near `(x, y)` using a pre-occlusion frame."""
        try:
            arr, w, h = self._decode_small(pre_jpeg)
        except Exception:
            return False
        self.frame_w, self.frame_h = w, h
        sh, sw, _ = arr.shape
        cx = int(round(max(0.0, min(float(w - 1), float(x))) / self.scale))
        cy = int(round(max(0.0, min(float(h - 1), float(y))) / self.scale))

        # Capture object + outer unoccluded context ring (~22% W x ~22% H)
        rx = max(12, int(round(sw * 0.11)))
        ry = max(8, int(round(sh * 0.11)))
        x0, x1 = max(0, cx - rx), min(sw, cx + rx + 1)
        y0, y1 = max(0, cy - ry), min(sh, cy + ry + 1)
        if (x1 - x0) < 10 or (y1 - y0) < 8:
            return False
        patch = arr[y0:y1, x0:x1].copy()
        if float(np.std(patch)) < 8.0:
            return False

        # Verify local motion so static desktop UI selections/drags never activate servo tracking
        vx, vy = 0.0, 0.0
        if prev_jpeg is not None and prev_ts is not None and (ts - prev_ts) >= 0.06:
            try:
                prev_arr, _, _ = self._decode_small(prev_jpeg)
            except Exception:
                prev_arr = None
            if prev_arr is not None and prev_arr.shape == arr.shape:
                local_mae = float(np.mean(np.abs(arr[y0:y1, x0:x1] - prev_arr[y0:y1, x0:x1])))
                if require_local_motion and local_mae < 3.0:
                    return False
                px, py, sc = self._search_patch(
                    prev_arr,
                    patch,
                    np.ones((patch.shape[0], patch.shape[1], 1), dtype=np.float32),
                    cx,
                    cy,
                    cx - x0,
                    cy - y0,
                    search_rx=24,
                    search_ry=14,
                )
                if sc >= 0.45:
                    dt = ts - prev_ts
                    vx = (cx - px) * self.scale / dt
                    vy = (cy - py) * self.scale / dt

        ph, pw, _ = patch.shape
        yy, xx = np.mgrid[0:ph, 0:pw]
        cy_p, cx_p = cy - y0, cx - x0
        # Downweight central pointer-overlay zone; prioritize outer border/header ring
        in_center = (np.abs(xx - cx_p) <= int(rx * 0.72)) & (np.abs(yy - cy_p) <= int(ry * 0.50))
        mask = np.where(in_center, 0.12, 1.0).astype(np.float32)[:, :, None]

        self._template = patch
        self._mask = mask
        self._cx_off = cx_p
        self._cy_off = cy_p
        self.x = float(x)
        self.y = float(y)
        self.vx = float(np.clip(vx, -550.0, 550.0))
        self.vy = float(np.clip(vy, -350.0, 350.0))
        self.last_ts = ts
        self.last_score = 1.0
        self._consecutive_low = 0
        self.active = True
        return True

    def update(self, jpeg_bytes: bytes, ts: float) -> ServoUpdate | None:
        """Track the locked target in a new live frame and return velocity-compensated coordinates."""
        if not self.active or self._template is None or self._mask is None:
            return None
        dt = max(0.015, min(0.6, ts - self.last_ts))
        try:
            arr, w, h = self._decode_small(jpeg_bytes)
        except Exception:
            return None
        self.frame_w, self.frame_h = w, h
        pred_x = float(np.clip(self.x + self.vx * dt, 0.0, float(w - 1)))
        pred_y = float(np.clip(self.y + self.vy * dt, 0.0, float(h - 1)))
        pcx = int(round(pred_x / self.scale))
        pcy = int(round(pred_y / self.scale))

        nx, ny, score = self._search_patch(
            arr,
            self._template,
            self._mask,
            pcx,
            pcy,
            self._cx_off,
            self._cy_off,
            search_rx=24,
            search_ry=11,
        )
        self.last_score = score
        if score < self.min_score:
            self._consecutive_low += 1
            if self._consecutive_low >= 5:
                self.disengage()
            return None
        self._consecutive_low = 0

        new_x = float(np.clip(nx * self.scale, 0.0, float(w - 1)))
        new_y = float(np.clip(ny * self.scale, 0.0, float(h - 1)))
        inst_vx = (new_x - self.x) / dt
        inst_vy = (new_y - self.y) / dt
        self.vx = float(np.clip(0.55 * self.vx + 0.45 * inst_vx, -600.0, 600.0))
        self.vy = float(np.clip(0.55 * self.vy + 0.45 * inst_vy, -400.0, 400.0))
        self.x, self.y, self.last_ts = new_x, new_y, ts

        lead_x = float(np.clip(new_x + self.vx * self.lead_s, 0.0, float(w - 1)))
        lead_y = float(np.clip(new_y + self.vy * self.lead_s, 0.0, float(h - 1)))
        return ServoUpdate(
            x=new_x,
            y=new_y,
            lead_x=lead_x,
            lead_y=lead_y,
            vx=self.vx,
            vy=self.vy,
            score=score,
        )

    def fast_forward(self, intermediate_frames: list[tuple[bytes, float]]) -> ServoUpdate | None:
        """Fast-forward a freshly locked template from `t_seen` through buffered frames up to `t_now`.

        Eliminates 1.0–1.5s VLM inference latency when locking onto a fast-moving target!
        """
        if not self.active or not intermediate_frames:
            return None
        last_upd: ServoUpdate | None = None
        # Sample at most 6 evenly spaced steps from `t_seen` -> `t_now` (~60ms total CPU)
        if len(intermediate_frames) > 6:
            idxs = [round(i * (len(intermediate_frames) - 1) / 5) for i in range(6)]
            picked = [intermediate_frames[i] for i in dict.fromkeys(idxs)]
        else:
            picked = intermediate_frames
        for jpg, ts in picked:
            if ts <= self.last_ts + 0.02:
                continue
            upd = self.update(jpg, ts)
            if upd is not None:
                last_upd = upd
            elif not self.active:
                return None
        return last_upd


def _hungarian_min_cost(cost: np.ndarray) -> list[tuple[int, int]]:
    """Exact O(n^3) Hungarian linear sum assignment in pure NumPy (zero SciPy dependency)."""
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return []
    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)
    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    res: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            r, c = int(p[j] - 1), int(j - 1)
            res.append((c, r) if transposed else (r, c))
    return res


@dataclass
class HoverServoUpdate:
    state: str  # "tracking" | "completed"
    x: float
    y: float
    lead_x: float
    lead_y: float
    slot_index: int  # 1-based left-to-right rank among tracked objects
    total_objects: int


class MultiObjectHoverTracker:
    """System-0 8 Hz pure-pixel multi-object hover visual tracker (anisotropic kinematic Hungarian).

    Arms silently on `move X Y` (zero mouse moves and zero wake suppression while armed).
    Automatically extracts the foreground object template from quiet-vs-moving pixel diffs once
    lateral motion begins, discovers all K identical foreground instances, tracks every crossing
    trajectory at 8 Hz with anisotropic transverse gating + stationary inertia + occlusion memory,
    and reports the exact final resting coordinate & left-to-right slot the instant motion settles.

    Desktop safety invariants:
    - Completely dormant while armed; auto-disarms after `arm_timeout_s` if no matching lateral motion starts.
    - Activates ONLY when localized motion occurs (0.3%..20% scene diff), a visually structured foreground
      object sits near the armed point, AND an instance matching that template actually translates laterally.
    - Ignores unrelated background spinners/videos and full-screen window switches.
    """

    def __init__(
        self,
        *,
        scale: int = 4,
        lead_s: float = 0.06,
        arm_timeout_s: float = 6.0,
        settle_still_s: float = 0.35,
    ) -> None:
        self.scale = max(2, int(scale))
        self.lead_s = float(lead_s)
        self.arm_timeout_s = float(arm_timeout_s)
        self.settle_still_s = float(settle_still_s)
        self.state: str = "idle"  # idle | armed | tracking | completed
        self.arm_x: float = 0.0
        self.arm_y: float = 0.0
        self.arm_ts: float = 0.0
        self._last_quiet_arr: np.ndarray | None = None
        self._last_quiet_ts: float = 0.0
        self._prev_arr: np.ndarray | None = None
        self._prev_ts: float = 0.0
        self._motion_streak: int = 0
        self._motion_frames: list[tuple[np.ndarray, float]] = []
        # Active tracking fields
        self._tmpl: np.ndarray | None = None
        self._fg_mask: np.ndarray | None = None
        self._wsum: float = 1.0
        self._nms_rx: int = 4
        self._nms_ry: int = 3
        self._y_band: tuple[int, int] = (0, 0)
        self._y_rest: float = 0.0
        self._x_min: float = 0.0
        self._x_max: float = 800.0
        # Resting slot topology for occlusion-proof multi-object permutation tracking
        self._slots: list[tuple[float, float]] = []
        self._slot_owner: list[int] = []  # slot_idx -> track_id currently occupying that slot
        self._in_flight_slots: set[int] = set()
        self._slot_guard_valid: bool = False
        self._vac_thresh: float = 20.0
        self._quietest_pair: tuple[float, np.ndarray, float] | None = None
        # Track tuple: [x, y, vx, vy, miss, lane, home_x, home_y, is_moving]
        self._tracks: list[list[Any]] = []
        self._target_id: int = 0
        self._total_scene_travel: float = 0.0
        self._still_since_ts: float | None = None
        self.last_ts: float = 0.0
        self.frame_w: int = 800
        self.frame_h: int = 475
        self.target_x: float = 0.0
        self.target_y: float = 0.0
        self.target_slot: int = 1
        self.total_objects: int = 0

    @property
    def is_armed(self) -> bool:
        return self.state == "armed"

    @property
    def is_tracking(self) -> bool:
        return self.state == "tracking"

    @property
    def is_completed(self) -> bool:
        return self.state == "completed"

    def disarm(self) -> None:
        self.state = "idle"
        self._last_quiet_arr = None
        self._prev_arr = None
        self._motion_streak = 0
        self._motion_frames.clear()
        self._tmpl = None
        self._fg_mask = None
        self._tracks.clear()
        self._slots.clear()
        self._slot_owner.clear()
        self._in_flight_slots.clear()
        self._slot_guard_valid = False
        self._quietest_pair = None
        self._total_scene_travel = 0.0
        self._still_since_ts = None

    def _decode_small(self, jpeg_bytes: bytes) -> tuple[np.ndarray, int, int]:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            sw = max(16, w // self.scale)
            sh = max(16, h // self.scale)
            arr = np.asarray(rgb.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
            return arr, w, h

    @staticmethod
    def _scene_change_ratio(a: np.ndarray, b: np.ndarray) -> float:
        if a.shape != b.shape:
            return 1.0
        sh = a.shape[0]
        # Focus on the central playfield band (exclude top header/banner chrome and bottom footer)
        y0, y1 = int(sh * 0.28), int(sh * 0.84)
        if y1 <= y0:
            y0, y1 = 0, sh
        diff = np.max(np.abs(a[y0:y1] - b[y0:y1]), axis=2)
        return float(np.mean(diff > 22.0))

    def _extract_object_from_motion(
        self,
        quiet_arr: np.ndarray,
        moving_arr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, tuple[int, int], tuple[float, float], int, int, int] | None:
        sh, sw, _ = quiet_arr.shape
        y_top, y_bot = int(sh * 0.18), int(sh * 0.88)
        diff = np.max(np.abs(moving_arr[y_top:y_bot] - quiet_arr[y_top:y_bot]), axis=2)
        mask = diff > 24.0
        if int(mask.sum()) < 20:
            return None

        acx = int(round(max(0.0, min(float(self.frame_w - 1), self.arm_x)) / self.scale))
        acy = int(round(max(0.0, min(float(self.frame_h - 1), self.arm_y)) / self.scale))

        my_idx, _ = np.where(mask)
        y_med = y_top + int(np.median(my_idx))
        band_y0 = max(y_top, y_med - 22)
        band_y1 = min(y_bot, y_med + 22)
        if band_y1 <= band_y0 + 10:
            return None
        band = quiet_arr[band_y0:band_y1]
        # Per-column local background from top & bottom border strips of the active band
        # (completely invariant to lighting vignettes, spotlights, and horizontal gradients!)
        strip_h = max(2, min(4, (band_y1 - band_y0) // 6))
        border_strips = np.concatenate([band[:strip_h, :, :], band[-strip_h:, :, :]], axis=0)
        local_bg = np.median(border_strips, axis=0)  # shape (sw, 3)

        fg_dist = np.linalg.norm(band - local_bg[None, :, :], axis=2)
        fg_bin = fg_dist > 32.0
        if int(fg_bin.sum()) < 16:
            return None

        col_has_fg = np.sum(fg_bin, axis=0) >= 3
        clusters: list[tuple[float, float, int, int]] = []
        in_c = False
        c_start = 0
        for x in range(sw + 1):
            active_col = bool(col_has_fg[x]) if x < sw else False
            if active_col and not in_c:
                in_c = True
                c_start = x
            elif not active_col and in_c:
                in_c = False
                if x - c_start >= 5:
                    sub = fg_bin[:, c_start:x]
                    ys_fg = np.where(np.any(sub, axis=1))[0]
                    if len(ys_fg) >= 5:
                        cy_c = band_y0 + 0.5 * (float(ys_fg[0]) + float(ys_fg[-1]))
                        cx_c = 0.5 * float(c_start + x - 1)
                        bw = x - c_start
                        bh = int(ys_fg[-1] - ys_fg[0] + 1)
                        clusters.append((cx_c, cy_c, bw, bh))
        if not clusters:
            return None

        # Snap armed (acx, acy) to the nearest foreground object (allowing slight vertical offset if cover lowered)
        best_c = min(clusters, key=lambda c: float(np.hypot(c[0] - acx, 0.55 * (c[1] - acy))))
        dist_px = float(np.hypot((best_c[0] - acx) * self.scale, (best_c[1] - acy) * self.scale))
        if dist_px > 105.0:
            return None

        # If multiple foreground objects exist and the armed one is currently lifted/distorted (taller or
        # vertically displaced from the rest), wait for it to finish settling before capturing the template!
        tmpl_c = best_c
        if len(clusters) >= 2:
            med_cy = float(np.median([c[1] for c in clusters]))
            med_bh_all = float(np.median([c[3] for c in clusters]))
            if abs(best_c[1] - med_cy) > 4.0 or best_c[3] > med_bh_all * 1.38:
                return None
            # Extract the prototype template from the cleanest median-aligned cluster
            tmpl_c = min(clusters, key=lambda c: abs(c[1] - med_cy) + abs(c[3] - med_bh_all))

        med_w = int(np.clip(round(float(np.median([c[2] for c in clusters]))), 7, 22))
        med_h = int(np.clip(round(float(np.median([c[3] for c in clusters]))), 7, 22))
        rx = max(4, med_w // 2 + 1)
        ry = max(4, med_h // 2 + 1)
        tcx, tcy = int(round(tmpl_c[0])), int(round(tmpl_c[1]))
        tx0, tx1 = max(0, tcx - rx), min(sw, tcx + rx + 1)
        ty0, ty1 = max(0, tcy - ry), min(sh, tcy + ry + 1)
        tmpl = quiet_arr[ty0:ty1, tx0:tx1].copy()
        if tmpl.shape[0] < 6 or tmpl.shape[1] < 6 or float(np.std(tmpl)) < 12.0:
            return None

        th, tw, _ = tmpl.shape
        t_bg = local_bg[tx0:tx1][None, :, :]
        t_fg = np.linalg.norm(tmpl - t_bg, axis=2)
        fg_ratio = float(np.mean(t_fg > 28.0))
        if fg_ratio < 0.14 or fg_ratio > 0.92:
            return None
        # Pure foreground-only weighting (0.0 on background pixels) so identical objects match equally well
        # across dark edges and bright center spotlights!
        fg_mask = np.where(t_fg > 28.0, 1.0, 0.0).astype(np.float32)
        yy, _ = np.mgrid[0:th, 0:tw]
        # Slightly emphasize upper core which stays unoccluded when crossing behind foreground objects
        fg_mask *= np.where(yy < th * 0.6, 1.25, 0.85)
        fg_mask = fg_mask[:, :, None]
        wsum = float(np.sum(fg_mask) * 3.0)
        if wsum < 30.0:
            return None
        nms_rx = max(3, int(round(tw * 0.30)))
        nms_ry = max(2, int(round(th * 0.25)))
        y_band = (max(0, tcy - max(28, med_h * 2)), min(sh - th, tcy + max(24, med_h * 2)))
        return tmpl, fg_mask, wsum, y_band, (best_c[0] * self.scale, best_c[1] * self.scale), nms_rx, nms_ry, len(clusters)

    def _detect_all(
        self,
        arr: np.ndarray,
        *,
        thresh: float = 0.58,
        nms_rx: int | None = None,
        nms_ry: int | None = None,
        max_k: int = 12,
    ) -> list[tuple[float, float, float]]:
        if self._tmpl is None or self._fg_mask is None:
            return []
        sh, _, _ = arr.shape
        th, tw, _ = self._tmpl.shape
        y_lo, y_hi = self._y_band
        y_lo = max(0, min(y_lo, sh - th))
        y_hi = max(y_lo, min(y_hi, sh - th))
        roi = arr[y_lo : y_hi + th, :]
        if roi.shape[0] < th or roi.shape[1] < tw:
            return []
        wins = sliding_window_view(roi, (th, tw, 3))[:, :, 0]
        diff = np.abs(wins - self._tmpl[None, None, :, :, :]) * self._fg_mask[None, None, :, :, :]
        mae = np.sum(diff, axis=(2, 3, 4)) / max(1.0, self._wsum)
        score_map = np.clip(1.0 - mae / 65.0, 0.0, 1.0)
        work = score_map.copy()
        rx = self._nms_rx if nms_rx is None else nms_rx
        ry = self._nms_ry if nms_ry is None else nms_ry
        dets: list[tuple[float, float, float]] = []
        for _ in range(max_k):
            idx = int(np.argmax(work))
            py, px = divmod(idx, work.shape[1])
            sc = float(work[py, px])
            if sc < thresh:
                break
            dx_sub, dy_sub = 0.0, 0.0
            if 0 < px < work.shape[1] - 1:
                l_v, c_v, r_v = float(score_map[py, px - 1]), sc, float(score_map[py, px + 1])
                den = l_v - 2.0 * c_v + r_v
                if den < -1e-6:
                    dx_sub = float(np.clip(0.5 * (l_v - r_v) / den, -0.5, 0.5))
            if 0 < py < work.shape[0] - 1:
                u_v, c_v, d_v = float(score_map[py - 1, px]), sc, float(score_map[py + 1, px])
                den = u_v - 2.0 * c_v + d_v
                if den < -1e-6:
                    dy_sub = float(np.clip(0.5 * (u_v - d_v) / den, -0.5, 0.5))
            dets.append(
                (
                    (px + dx_sub + tw / 2.0) * self.scale,
                    (y_lo + py + dy_sub + th / 2.0) * self.scale,
                    sc,
                )
            )
            work[
                max(0, py - ry) : min(work.shape[0], py + ry + 1),
                max(0, px - rx) : min(work.shape[1], px + rx + 1),
            ] = 0.0
        return dets

    def _try_lock_from_quiet(
        self,
        quiet_arr: np.ndarray,
        quiet_ts: float,
        moving_frames: list[tuple[np.ndarray, float]],
    ) -> bool:
        ext = self._extract_object_from_motion(quiet_arr, moving_frames[-1][0])
        if ext is None:
            return False
        tmpl, fg_mask, wsum, y_band, snap_xy, nms_rx, nms_ry, n_clusters = ext
        self._tmpl = tmpl
        self._fg_mask = fg_mask
        self._wsum = wsum
        self._y_band = y_band
        self._nms_rx = nms_rx
        self._nms_ry = nms_ry

        init_dets = self._detect_all(quiet_arr, thresh=0.65, nms_rx=nms_rx, nms_ry=nms_ry, max_k=12)
        # Reject background-matching templates (K >= 11) or single-match on a multi-object lifted/distorted frame
        if not init_dets or len(init_dets) >= 11 or (n_clusters >= 2 and len(init_dets) < 2):
            self._tmpl = None
            return False
        init_dets.sort(key=lambda d: d[0])
        mov_dets = self._detect_all(moving_frames[-1][0], thresh=0.58, max_k=len(init_dets) + 3)
        if not mov_dets:
            self._tmpl = None
            return False

        # Desktop safety & cover-lowering gate: require actual LATERAL displacement (|dx| >= 12px) of at least
        # one object matching this template (skips in-place vertical cover lowering AND unrelated desktop animations!).
        vacated_lat = any(min(abs(d[0] - m[0]) for m in mov_dets) >= 12.0 for d in init_dets)
        arrived_lat = any(min(abs(m[0] - d[0]) for d in init_dets) >= 12.0 for m in mov_dets)
        if not (vacated_lat and arrived_lat):
            self._tmpl = None
            return False

        # Snap target directly against the exact template-matched `init_dets` using `(arm_x, arm_y)`
        # (avoids coarse cluster-merge shift when 6-7 objects sit closely spaced!)
        self._target_id = int(
            np.argmin([np.hypot(d[0] - self.arm_x, 0.55 * (d[1] - self.arm_y)) for d in init_dets])
        )
        self._y_rest = float(np.median([d[1] for d in init_dets]))
        self._x_min = float(min(d[0] for d in init_dets))
        self._x_max = float(max(d[0] for d in init_dets))
        self._tracks = [[d[0], d[1], 0.0, 0.0, 0, 0, d[0], d[1], False] for d in init_dets]
        # Record resting slot topology for topological permutation consistency across 100%-occluded crossings
        self._slots = [(float(d[0]), float(d[1])) for d in init_dets]
        self._slot_owner = list(range(len(init_dets)))
        self._in_flight_slots.clear()
        if len(init_dets) >= 2:
            gaps = [init_dets[i + 1][0] - init_dets[i][0] for i in range(len(init_dets) - 1)]
            min_gap = float(min(gaps)) if gaps else 80.0
            self._vac_thresh = float(np.clip(min_gap * 0.28, 16.0, 34.0))
            self._slot_guard_valid = min_gap >= 36.0
        else:
            self._slot_guard_valid = False
        self.total_objects = len(self._tracks)
        self.last_ts = quiet_ts
        self._total_scene_travel = 0.0
        self._still_since_ts = None
        self.state = "tracking"
        for m_arr, m_ts in moving_frames:
            if m_ts > self.last_ts + 0.015:
                self._step_track(m_arr, m_ts)
                if self.state == "completed":
                    break
        return True

    def _commit_slot_pair_swap(self, s_a: int, s_b: int) -> None:
        """Commit an observed atomic 2-slot vacancy swap and reconcile continuous tracks if occlusion caused bounce-back."""
        t_a, t_b = self._slot_owner[s_a], self._slot_owner[s_b]
        self._slot_owner[s_a], self._slot_owner[s_b] = t_b, t_a
        # Sync the two continuous tracks directly onto their true topological slots so drift never accumulates!
        sx_a, sy_a = self._slots[s_a]
        sx_b, sy_b = self._slots[s_b]
        # Track t_b now owns slot s_a; track t_a now owns slot s_b
        for tid, (gx, gy) in ((t_b, (sx_a, sy_a)), (t_a, (sx_b, sy_b))):
            if 0 <= tid < len(self._tracks):
                self._tracks[tid][0] = gx
                self._tracks[tid][1] = gy
                self._tracks[tid][2] = 0.0
                self._tracks[tid][3] = 0.0
                self._tracks[tid][4] = 0
                self._tracks[tid][5] = 0
                self._tracks[tid][6] = gx
                self._tracks[tid][7] = gy
                self._tracks[tid][8] = False

    def _update_slot_topology(self, dets: list[tuple[float, float, float]]) -> None:
        """Maintain occlusion-proof discrete slot permutation state alongside continuous 8 Hz tracking."""
        if not self._slot_guard_valid or not self._slots or not dets:
            return
        # A resting slot is occupied iff a detection sits within `_vac_thresh` in x AND within 14px of baseline y
        vacant_now: set[int] = set()
        for s_idx, (sx, sy) in enumerate(self._slots):
            occupied = any(
                abs(d[0] - sx) <= self._vac_thresh and abs(d[1] - sy) <= 14.0
                for d in dets
            )
            if not occupied:
                vacant_now.add(s_idx)

        n_vac = len(vacant_now)
        k_cnt = len(self._slots)
        if n_vac == 2:
            if not self._in_flight_slots:
                self._in_flight_slots = set(vacant_now)
            elif vacant_now != self._in_flight_slots:
                # Back-to-back swap with 0ms inter-swap pause! Commit previous pair, start new pair.
                if len(self._in_flight_slots) == 2:
                    sa, sb = sorted(self._in_flight_slots)
                    self._commit_slot_pair_swap(sa, sb)
                self._in_flight_slots = set(vacant_now)
        elif n_vac == 0:
            if len(self._in_flight_slots) == 2:
                sa, sb = sorted(self._in_flight_slots)
                self._commit_slot_pair_swap(sa, sb)
                self._in_flight_slots.clear()
        elif n_vac >= 4 and len(dets) >= k_cnt:
            # Genuine multi-pair concurrent motion (4+ slots vacant with all objects visible): defer to continuous tracker
            self._slot_guard_valid = False
            self._in_flight_slots.clear()
        # Note: n_vac == 1 or n_vac == 3 during partial crossing/occlusion leaves `_in_flight_slots` safely intact!

    def _compute_slot_rank(self) -> int:
        if not self._tracks:
            return 1
        xs_sorted = sorted([(tr[0], idx) for idx, tr in enumerate(self._tracks)])
        for rank, (_, tid) in enumerate(xs_sorted, start=1):
            if tid == self._target_id:
                return rank
        return 1

    def _step_track(self, arr: np.ndarray, ts: float) -> HoverServoUpdate | None:
        dt = max(0.03, min(0.35, ts - self.last_ts))
        self.last_ts = ts
        k_cnt = len(self._tracks)
        dets = self._detect_all(arr, thresh=0.58, max_k=k_cnt + 2)
        m_cnt = len(dets)
        max_disp = 0.0
        max_gate = max(360.0, float(self.frame_w) * 0.85)
        if m_cnt > 0:
            # When all K objects are detected, enforce strong conservation so no track stays orphaned off-table
            big = 1800.0 if m_cnt >= k_cnt else 680.0
            cost = np.full((k_cnt, m_cnt + k_cnt), big, dtype=np.float64)
            for i in range(k_cnt):
                tx, ty, vx, vy, miss, lane, _, _, is_mov = self._tracks[i]
                speed = float(np.hypot(vx, vy))
                eff_dt = dt * (1.0 + 0.50 * min(miss, 2))
                pred_x = float(np.clip(tx + vx * eff_dt, self._x_min - 24.0, self._x_max + 24.0))
                pred_y = float(np.clip(ty + vy * eff_dt * 0.35, self._y_rest - 45.0, self._y_rest + 45.0))
                for j in range(m_cnt):
                    dx_raw = dets[j][0] - tx
                    dy_raw = dets[j][1] - ty
                    raw_dist = float(np.hypot(dx_raw, dy_raw))
                    if miss < 2 and raw_dist > max_gate:
                        continue
                    ex = dets[j][0] - pred_x
                    ey = dets[j][1] - pred_y
                    if miss >= 2:
                        # Re-acquire cleanly after multi-frame occlusion without rigid velocity lock
                        c = float(np.hypot(ex, 2.5 * ey))
                    elif is_mov and speed > 45.0:
                        ux, uy = vx / speed, vy / speed
                        along = ex * ux + ey * uy
                        perp = abs(-ex * uy + ey * ux)
                        along_w = 0.45 if miss > 0 else 0.72
                        c = float(np.hypot(along_w * along, 4.5 * perp)) + 2.8 * abs(dets[j][1] - ty)
                        proj_step = dx_raw * ux + dy_raw * uy
                        # Reversal penalty (420) > arc-lane penalty (220) so fast 300ms mid-swap never bounces back!
                        if proj_step < -14.0:
                            c += 420.0
                    else:
                        c = float(np.hypot(ex, 4.0 * ey))
                    det_lane = -1 if (dets[j][1] < self._y_rest - 3.5) else (1 if (dets[j][1] > self._y_rest + 3.5) else 0)
                    if miss < 2 and lane != 0 and det_lane != 0 and lane != det_lane:
                        c += 220.0
                    cost[i, j] = c - 10.0 * dets[j][2]

            pairs = _hungarian_min_cost(cost)
            assigned: set[int] = set()
            for r, c_idx in pairs:
                if c_idx < m_cnt and cost[r, c_idx] < big:
                    nx, ny, _ = dets[c_idx]
                    dx_s = nx - self._tracks[r][0]
                    dy_s = ny - self._tracks[r][1]
                    disp = float(np.hypot(dx_s, dy_s))
                    max_disp = max(max_disp, disp)
                    self._total_scene_travel += disp
                    was_mov = bool(self._tracks[r][8])
                    if not was_mov and disp < 10.5 and abs(ny - self._y_rest) < 4.5:
                        # Stationary inertia: absorb minor overlap bleed without inventing phantom velocity
                        self._tracks[r][0] = 0.5 * self._tracks[r][0] + 0.5 * nx
                        self._tracks[r][1] = 0.5 * self._tracks[r][1] + 0.5 * ny
                        self._tracks[r][2] = 0.0
                        self._tracks[r][3] = 0.0
                        self._tracks[r][4] = 0
                        self._tracks[r][5] = 0
                        self._tracks[r][8] = False
                    elif was_mov and disp < 3.5 and abs(ny - self._y_rest) < 8.0:
                        self._tracks[r][0], self._tracks[r][1] = nx, ny
                        self._tracks[r][2], self._tracks[r][3] = 0.0, 0.0
                        self._tracks[r][4], self._tracks[r][5] = 0, 0
                        self._tracks[r][6], self._tracks[r][7] = nx, ny
                        self._tracks[r][8] = False
                    else:
                        eff_dt = dt * (1 + int(self._tracks[r][4]))
                        self._tracks[r][2] = float(np.clip(dx_s / eff_dt, -2800.0, 2800.0))
                        self._tracks[r][3] = float(np.clip(dy_s / eff_dt, -800.0, 800.0))
                        self._tracks[r][0], self._tracks[r][1] = nx, ny
                        self._tracks[r][4] = 0
                        self._tracks[r][5] = -1 if ny < self._y_rest - 3.5 else (1 if ny > self._y_rest + 3.5 else 0)
                        self._tracks[r][8] = True
                    assigned.add(r)
            for i in range(k_cnt):
                if i not in assigned:
                    if self._tracks[i][8]:
                        self._tracks[i][0] = float(
                            np.clip(self._tracks[i][0] + self._tracks[i][2] * dt * 0.65, self._x_min - 24.0, self._x_max + 24.0)
                        )
                        self._tracks[i][1] = float(
                            np.clip(self._tracks[i][1] + self._tracks[i][3] * dt * 0.25, self._y_rest - 45.0, self._y_rest + 45.0)
                        )
                        # Damp velocity on occluded frames so missed tracks never rocket off-screen
                        self._tracks[i][2] *= 0.45
                        self._tracks[i][3] *= 0.25
                    self._tracks[i][4] += 1

            # Topological slot-pair conservation guard: reconciles any 1-frame midpoint occlusion bounce-back
            self._update_slot_topology(dets)

        tgt = self._tracks[self._target_id]
        self.target_x = float(tgt[0])
        self.target_y = float(tgt[1])
        self.target_slot = self._compute_slot_rank()
        lead_x = float(np.clip(tgt[0] + tgt[2] * self.lead_s, 0.0, float(self.frame_w - 1)))
        lead_y = float(np.clip(tgt[1] + tgt[3] * self.lead_s * 0.4, 0.0, float(self.frame_h - 1)))

        if self._total_scene_travel >= 90.0 and max_disp < 3.5:
            if self._still_since_ts is None:
                self._still_since_ts = ts
            elif (ts - self._still_since_ts) >= self.settle_still_s:
                if self._slot_guard_valid and self._slot_owner:
                    # Final topological verification: snap target cleanly to its exact resting slot center
                    for s_idx, owner_tid in enumerate(self._slot_owner):
                        if owner_tid == self._target_id:
                            self.target_x, self.target_y = self._slots[s_idx]
                            self.target_slot = s_idx + 1
                            break
                self.state = "completed"
                return HoverServoUpdate(
                    state="completed",
                    x=self.target_x,
                    y=self.target_y,
                    lead_x=self.target_x,
                    lead_y=self.target_y,
                    slot_index=self.target_slot,
                    total_objects=k_cnt,
                )
        else:
            self._still_since_ts = None

        return HoverServoUpdate(
            state="tracking",
            x=self.target_x,
            y=self.target_y,
            lead_x=lead_x,
            lead_y=lead_y,
            slot_index=self.target_slot,
            total_objects=k_cnt,
        )

    def arm(
        self,
        x: float,
        y: float,
        seen_ts: float,
        ring_frames: list[tuple[bytes, float]],
    ) -> HoverServoUpdate | None:
        """Arm silently on `(x, y)` and replay any buffered frames since `seen_ts` to eliminate VLM lag."""
        self.disarm()
        self.state = "armed"
        self.arm_x = float(x)
        self.arm_y = float(y)
        self.arm_ts = float(seen_ts)
        self.target_x = float(x)
        self.target_y = float(y)
        last_upd: HoverServoUpdate | None = None
        for jpg, ts in ring_frames:
            if ts >= seen_ts - 0.20:
                upd = self.on_frame(jpg, ts)
                if upd is not None:
                    last_upd = upd
                if self.state in ("completed", "idle"):
                    break
        return last_upd

    def on_frame(self, jpeg_bytes: bytes, ts: float) -> HoverServoUpdate | None:
        """Process one live 8 Hz frame while armed or actively tracking."""
        if self.state not in ("armed", "tracking"):
            return None
        try:
            arr, w, h = self._decode_small(jpeg_bytes)
        except Exception:
            return None
        self.frame_w, self.frame_h = w, h

        if self.state == "armed":
            if ts - self.arm_ts > self.arm_timeout_s:
                self.disarm()
                return None
            if self._prev_arr is None:
                self._prev_arr, self._prev_ts = arr, ts
                self._last_quiet_arr, self._last_quiet_ts = arr, ts
                return None
            chg = self._scene_change_ratio(arr, self._prev_arr)
            self._prev_arr, self._prev_ts = arr, ts
            if chg < 0.005:
                self._last_quiet_arr, self._last_quiet_ts = arr, ts
                self._quietest_pair = (chg, arr, ts)
                self._motion_streak = 0
                self._motion_frames.clear()
                return None
            if 0.005 <= chg <= 0.22:
                self._motion_streak += 1
                self._motion_frames.append((arr, ts))
                if self._quietest_pair is None or chg < self._quietest_pair[0]:
                    self._quietest_pair = (chg, arr, ts)
                if len(self._motion_frames) > 12:
                    self._motion_frames = self._motion_frames[-12:]
                if self._motion_streak >= 2 and self._last_quiet_arr is not None:
                    locked = self._try_lock_from_quiet(self._last_quiet_arr, self._last_quiet_ts, self._motion_frames)
                    if not locked and self._motion_streak >= 3 and self._quietest_pair is not None:
                        # Use the quietest settled frame seen since arming (catches zero-gap settle -> swap!)
                        _, q_arr, q_ts = self._quietest_pair
                        after_q = [(fa, ft) for fa, ft in self._motion_frames if ft > q_ts + 0.015]
                        if after_q:
                            locked = self._try_lock_from_quiet(q_arr, q_ts, after_q)
                    if locked:
                        self._motion_frames.clear()
                        self._quietest_pair = None
                        if self.state == "completed":
                            return HoverServoUpdate(
                                state="completed",
                                x=self.target_x,
                                y=self.target_y,
                                lead_x=self.target_x,
                                lead_y=self.target_y,
                                slot_index=self.target_slot,
                                total_objects=self.total_objects,
                            )
                        return HoverServoUpdate(
                            state="tracking",
                            x=self.target_x,
                            y=self.target_y,
                            lead_x=self.target_x,
                            lead_y=self.target_y,
                            slot_index=self.target_slot,
                            total_objects=self.total_objects,
                        )
                return None
            # Full-screen transition (>20% change) -> disarm cleanly
            self.disarm()
            return None

        return self._step_track(arr, ts)
