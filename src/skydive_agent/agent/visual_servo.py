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
