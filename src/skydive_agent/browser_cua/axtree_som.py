"""AX-tree pruning, Set-of-Mark (SoM) visual overlay, and page telemetry utilities.

Pure Python + Pillow + NumPy (zero dependency on agisdk) so it stays cleanly
unit-testable inside MiniSkydive's core virtualenv as well as BrowserGym/REAL Bench.
"""
from __future__ import annotations

import base64
import hashlib
import io
import re
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# Interactive AXTree roles that users click, type into, or toggle.
INTERACTIVE_ROLES = frozenset(
    {
        "button",
        "link",
        "textbox",
        "searchbox",
        "combobox",
        "listbox",
        "option",
        "checkbox",
        "radio",
        "switch",
        "tab",
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "slider",
        "spinbutton",
        "treeitem",
        "gridcell",
        "columnheader",
        "rowheader",
    }
)

# High-value structural/content roles worth retaining for semantic context.
CONTENT_ROLES = frozenset(
    {
        "heading",
        "StaticText",
        "paragraph",
        "status",
        "alert",
        "dialog",
        "alertdialog",
        "navigation",
        "main",
        "form",
        "table",
        "row",
        "cell",
        "list",
        "listitem",
        "img",
        "canvas",
        "figure",
        "region",
        "banner",
        "contentinfo",
        "complementary",
        "article",
        "section",
        "label",
        "LabelText",
        "time",
        "definition",
        "term",
    }
)

_BID_LINE_RE = re.compile(r"^(\s*)\[([^\]]+)\]\s+(\S+)(.*)$")


@dataclass
class PageTelemetry:
    """Compact structural summary of the current browser viewport."""

    url: str
    active_tab_index: int
    open_tabs: list[str]
    total_elements: int
    visible_elements: int
    visible_interactive: int
    offscreen_below_count: int
    offscreen_above_count: int
    focused_bid: str | None
    fingerprint: str

    def to_prompt_header(self) -> str:
        lines = [f"URL: {self.url}"]
        if len(self.open_tabs) > 1:
            tab_parts = []
            for idx, tab_url in enumerate(self.open_tabs):
                # Hide internal /finish background tab if present
                if tab_url.rstrip("/").endswith("/finish"):
                    continue
                marker = "*" if idx == self.active_tab_index else ""
                tab_parts.append(f"[{idx}{marker}] {tab_url}")
            if len(tab_parts) > 1:
                lines.append("Tabs: " + " | ".join(tab_parts))
        if self.focused_bid:
            lines.append(f"Focused bid: [{self.focused_bid}]")
        scroll_hints: list[str] = []
        if self.offscreen_above_count > 0:
            scroll_hints.append(f"{self.offscreen_above_count} interactive elements ABOVE viewport")
        if self.offscreen_below_count > 0:
            scroll_hints.append(f"{self.offscreen_below_count} interactive elements BELOW viewport")
        if scroll_hints:
            lines.append("Viewport Scroll Telemetry: " + "; ".join(scroll_hints))
        else:
            lines.append("Viewport Scroll Telemetry: all detected interactive elements in viewport")
        return "\n".join(lines)


def _normalize_bbox(raw_bbox: Any) -> tuple[float, float, float, float] | None:
    if not raw_bbox or len(raw_bbox) != 4:
        return None
    try:
        x, y, w, h = float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3])
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def extract_page_telemetry(
    *,
    url: str,
    open_pages_urls: list[str] | None = None,
    active_page_index: Any = 0,
    focused_element_bid: str | None = None,
    extra_element_properties: dict[str, dict[str, Any]] | None = None,
    axtree_txt: str = "",
    viewport_height: int = 720,
    viewport_width: int = 1280,
) -> PageTelemetry:
    """Compute viewport scroll telemetry and structural fingerprint."""
    ep = extra_element_properties or {}
    open_tabs = list(open_pages_urls or [url])
    if isinstance(active_page_index, (list, tuple)) and active_page_index:
        active_idx = int(active_page_index[0])
    elif hasattr(active_page_index, "item"):
        active_idx = int(active_page_index.item())
    else:
        try:
            active_idx = int(active_page_index)
        except (TypeError, ValueError):
            active_idx = 0

    visible_elements = 0
    visible_interactive = 0
    offscreen_above = 0
    offscreen_below = 0

    for props in ep.values():
        vis = float(props.get("visibility", 0.0) or 0.0)
        clickable = bool(props.get("clickable", False))
        som = bool(props.get("set_of_marks", False))
        bbox = _normalize_bbox(props.get("bbox"))
        if vis >= 0.5:
            visible_elements += 1
            if clickable or som:
                visible_interactive += 1
        elif (clickable or som) and bbox is not None:
            x, y, w, h = bbox
            if x + w > 0 and x < viewport_width:
                if y + h <= 0:
                    offscreen_above += 1
                elif y >= viewport_height:
                    offscreen_below += 1

    fp = compute_page_fingerprint(url=url, axtree_txt=axtree_txt, focused_bid=focused_element_bid)
    return PageTelemetry(
        url=url,
        active_tab_index=active_idx,
        open_tabs=open_tabs,
        total_elements=len(ep),
        visible_elements=visible_elements,
        visible_interactive=visible_interactive,
        offscreen_below_count=offscreen_below,
        offscreen_above_count=offscreen_above,
        focused_bid=str(focused_element_bid) if focused_element_bid else None,
        fingerprint=fp,
    )


def compute_page_fingerprint(
    *,
    url: str,
    axtree_txt: str,
    focused_bid: str | None = None,
    screenshot: Any = None,
) -> str:
    """Fast deterministic fingerprint to detect zero-effect / stuck states."""
    h = hashlib.sha256()
    h.update((url or "").encode("utf-8", errors="ignore"))
    h.update(b"|")
    h.update((focused_bid or "").encode("utf-8", errors="ignore"))
    h.update(b"|")
    # Hash normalized text lines (ignoring minor whitespace shifts)
    norm_ax = re.sub(r"\s+", " ", (axtree_txt or "")[:30000]).strip()
    h.update(norm_ax.encode("utf-8", errors="ignore"))
    if screenshot is not None:
        try:
            img = screenshot if isinstance(screenshot, Image.Image) else Image.fromarray(screenshot)
            tiny = img.convert("L").resize((16, 9), Image.Resampling.BILINEAR)
            h.update(b"|")
            h.update(tiny.tobytes())
        except Exception:
            pass
    return h.hexdigest()[:16]


def format_compact_axtree(
    axtree_txt: str,
    extra_element_properties: dict[str, dict[str, Any]] | None = None,
    *,
    max_chars: int = 80000,
    visible_only_interactive: bool = False,
    include_center_coords: bool = False,
    viewport_width: int = 1280,
    viewport_height: int = 720,
) -> str:
    """Prune bloated 80KB+ AX-trees into a high-signal, token-efficient representation.

    Strategy:
    1. Always preserve lines with interactive roles, values, checked/selected/expanded/focused states,
       headings, dialogs, alerts, and meaningful visible StaticText.
    2. Annotate visible vs off-screen bids (and optionally center `(x, y)` for coordinate fallback).
    3. Drop noisy empty `generic` / `none` / `presentation` wrappers and deeply redundant invisible subtrees
       when total length exceeds `max_chars`.
    """
    if not axtree_txt:
        return "(empty accessibility tree)"

    ep = extra_element_properties or {}
    raw_lines = axtree_txt.splitlines()

    if not ep and len(axtree_txt) <= max_chars:
        return axtree_txt

    kept_visible: list[str] = []
    kept_offscreen: list[str] = []

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue

        m = _BID_LINE_RE.match(line)
        if not m:
            # Lines without a bid (e.g., RootWebArea or StaticText)
            if "StaticText ''" in stripped or stripped in ("generic", "none", "presentation"):
                continue
            kept_visible.append(line)
            continue

        indent, bid, role, rest = m.group(1), m.group(2), m.group(3), m.group(4)
        props = ep.get(bid)

        # Skip pure empty generic/none wrappers with no useful text or state
        if role in ("generic", "none", "presentation", "Section", "Group") and (
            rest.strip() in ("", "''", '""')
        ):
            continue

        is_interactive = role in INTERACTIVE_ROLES or bool(props and props.get("clickable"))
        has_state = any(
            tok in rest
            for tok in ("value=", "checked=", "selected=", "expanded=", "focused", "required", "disabled")
        )

        vis = float(props.get("visibility", 0.0) or 0.0) if props else 1.0
        bbox = _normalize_bbox(props.get("bbox")) if props else None

        in_viewport = vis >= 0.5
        if not in_viewport and bbox is not None:
            x, y, w, h = bbox
            cx, cy = x + w / 2.0, y + h / 2.0
            in_viewport = (0 <= cx <= viewport_width) and (0 <= cy <= viewport_height) and vis > 0.0

        # Build compact annotation suffix
        ann_parts: list[str] = []
        if include_center_coords and is_interactive and in_viewport and bbox is not None:
            cx = int(round(bbox[0] + bbox[2] / 2.0))
            cy = int(round(bbox[1] + bbox[3] / 2.0))
            ann_parts.append(f"@({cx},{cy})")

        # Compress deep indentation to save tokens (tabs -> 1 space per level, capped at 6)
        depth = min(len(indent), 6)
        compact_indent = " " * depth
        clean_rest = rest
        # Strip noisy verbose defaults like `clickable`, `visible` if already obvious
        ann_str = (" " + " ".join(ann_parts)) if ann_parts else ""
        formatted = f"{compact_indent}[{bid}] {role}{clean_rest}{ann_str}"

        if in_viewport:
            kept_visible.append(formatted)
        elif role in ("option", "menuitem", "menuitemradio", "menuitemcheckbox") and rest.strip():
            # Playwright click(bid) auto-scrolls inner dropdown/listbox menus, so keep menu options directly clickable!
            kept_visible.append(f"{compact_indent}[{bid}] {role}{clean_rest} [in-menu]")
        elif not visible_only_interactive:
            # Keep off-screen interactive controls, headings, stateful inputs, and (in wide-context mode)
            # scrollable list/table rows so emails, messages, and search results are readable without blind scrolling!
            keep_wide = max_chars >= 30000 and role in (
                "listitem",
                "row",
                "cell",
                "article",
                "StaticText",
                "paragraph",
                "time",
                "label",
                "LabelText",
                "generic",
            ) and bool(rest.strip())
            if is_interactive or has_state or keep_wide or role in ("heading", "dialog", "alertdialog", "option"):
                # Tag direction relative to viewport
                pos_tag = ""
                if bbox is not None:
                    if bbox[1] >= viewport_height:
                        pos_tag = " [below]"
                    elif bbox[1] + bbox[3] <= 0:
                        pos_tag = " [above]"
                kept_offscreen.append(f"[{bid}] {role}{clean_rest}{pos_tag}")

    visible_text = "\n".join(kept_visible)
    if len(visible_text) > max_chars:
        # Preserve BOTH top navigation/context AND bottom React portals/modals/dropdowns!
        budget_head = int(max_chars * 0.55)
        budget_tail = max_chars - budget_head - 90
        visible_text = (
            visible_text[:budget_head]
            + "\n... [middle AX-tree omitted; header & bottom overlays/modals preserved] ...\n"
            + (visible_text[-budget_tail:] if budget_tail > 0 else "")
        )
        return visible_text

    remaining = max_chars - len(visible_text) - 80
    if kept_offscreen and remaining > 300:
        off_text = "\n".join(kept_offscreen)
        if len(off_text) > remaining:
            off_text = off_text[:remaining] + "\n... [more off-screen elements; scroll to reveal]"
        return visible_text + "\n\n# Off-screen Interactive Elements (scroll to interact if needed)\n" + off_text

    return visible_text


def build_element_index(
    axtree_txt: str,
    extra_element_properties: dict[str, dict[str, Any]] | None = None,
    *,
    max_items: int = 250,
    viewport_width: int = 1280,
    viewport_height: int = 720,
) -> str:
    """Build a crisp flat table of visible interactive elements with bids and center coordinates."""
    if not axtree_txt or not extra_element_properties:
        return ""
    items: list[str] = []
    for line in axtree_txt.splitlines():
        m = _BID_LINE_RE.match(line)
        if not m:
            continue
        bid, role, rest = m.group(2), m.group(3), m.group(4).strip()
        props = extra_element_properties.get(bid)
        if not props:
            continue
        vis = float(props.get("visibility", 0.0) or 0.0)
        if vis < 0.5:
            continue
        is_interactive = role in INTERACTIVE_ROLES or bool(props.get("clickable")) or bool(props.get("set_of_marks"))
        if not is_interactive:
            continue
        bbox = _normalize_bbox(props.get("bbox"))
        if bbox is None:
            continue
        x, y, w, h = bbox
        if w * h < 16:
            continue
        cx, cy = int(round(x + w / 2.0)), int(round(y + h / 2.0))
        if not (0 <= cx <= viewport_width and 0 <= cy <= viewport_height):
            continue
        short_rest = rest[:90] + ("..." if len(rest) > 90 else "")
        items.append(f"[{bid}] {role} {short_rest} @({cx},{cy})")
        if len(items) >= max_items:
            break
    return "\n".join(items)


# Distinct high-contrast color palette (RGB) for Set-of-Mark boxes
_SOM_PALETTE = [
    (220, 38, 38),   # red
    (37, 99, 235),   # blue
    (22, 163, 74),   # green
    (217, 119, 6),   # amber
    (147, 51, 234),  # purple
    (13, 148, 136),  # teal
    (219, 39, 119),  # pink
]


def render_som_screenshot(
    screenshot: Any,
    extra_element_properties: dict[str, dict[str, Any]] | None = None,
    *,
    max_marks: int = 120,
    font_size: int = 12,
    use_canvas_ruler: bool = False,
) -> Image.Image:
    """Draw clean, color-coded Set-of-Mark `[bid]` badges on visible interactive elements.

    When `use_canvas_ruler=True`, also draws non-occluding 100px viewport-coordinate ticks
    along the borders of large `<canvas>` surfaces so VLMs can pinpoint exact pixel coordinates.
    """
    img = screenshot.copy() if isinstance(screenshot, Image.Image) else Image.fromarray(screenshot).copy()
    if img.mode != "RGB":
        img = img.convert("RGB")
    if not extra_element_properties:
        return img

    width_img, height_img = img.size
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()

    # Collect visible interactive boxes, prioritizing smaller/more specific controls first
    candidates: list[tuple[float, str, tuple[float, float, float, float]]] = []
    for bid, props in extra_element_properties.items():
        if not (props.get("set_of_marks") or props.get("clickable")):
            continue
        vis = float(props.get("visibility", 0.0) or 0.0)
        if vis < 0.5:
            continue
        bbox = _normalize_bbox(props.get("bbox"))
        if bbox is None:
            continue
        x, y, w, h = bbox
        area = w * h
        # Skip tiny invisible dots or full-page wrappers
        if area < 36 or area > (width_img * height_img * 0.72):
            continue
        if x + w <= 0 or y + h <= 0 or x >= width_img or y >= height_img:
            continue
        candidates.append((area, str(bid), (x, y, w, h)))

    # Draw smaller controls last (so their tags win on top of larger cards), cap at max_marks
    candidates.sort(key=lambda item: item[0])
    candidates = candidates[:max_marks]

    placed_labels: list[tuple[int, int, int, int]] = []

    def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    for idx, (_area, bid, (x, y, w, h)) in enumerate(reversed(candidates)):
        color = _SOM_PALETTE[idx % len(_SOM_PALETTE)]
        x0 = max(0, min(width_img - 1, int(round(x))))
        y0 = max(0, min(height_img - 1, int(round(y))))
        x1 = max(x0 + 1, min(width_img - 1, int(round(x + w))))
        y1 = max(y0 + 1, min(height_img - 1, int(round(y + h))))

        is_small_icon = (w <= 44 and h <= 44)
        draw.rectangle((x0, y0, x1, y1), outline=color, width=1 if is_small_icon else 2)

        label = bid
        tb = font.getbbox(label)
        tw = (tb[2] - tb[0]) + 6
        th = (tb[3] - tb[1]) + 4

        # For small icon buttons (e.g. Gmail toolbar icons), NEVER cover the icon interior!
        if is_small_icon:
            anchors = [
                (x0, max(0, y0 - th - 1)),
                (x0, min(height_img - th, y1 + 1)),
                (min(width_img - tw, x1 + 1), y0),
                (max(0, x0 - tw - 1), y0),
            ]
        else:
            anchors = [
                (x0, max(0, y0 - th + 2)),
                (max(0, x1 - tw), max(0, y0 - th + 2)),
                (x0, min(height_img - th, y1 - 2)),
                (x0, y0),
            ]
        chosen = anchors[0]
        for ax, ay in anchors:
            ax = max(0, min(width_img - tw, ax))
            ay = max(0, min(height_img - th, ay))
            rect = (ax, ay, ax + tw, ay + th)
            if not any(_overlaps(rect, prev) for prev in placed_labels):
                chosen = (ax, ay)
                break
        lx, ly = chosen
        lx = max(0, min(width_img - tw, lx))
        ly = max(0, min(height_img - th, ly))
        placed_labels.append((lx, ly, lx + tw, ly + th))

        draw.rectangle((lx, ly, lx + tw, ly + th), fill=color, outline=(255, 255, 255), width=1)
        draw.text((lx + 3 - tb[0], ly + 2 - tb[1]), label, font=font, fill=(255, 255, 255))

    if use_canvas_ruler:
        try:
            ruler_font = ImageFont.load_default(size=10)
        except TypeError:
            ruler_font = font
        for _bid, props in extra_element_properties.items():
            if not props.get("is_canvas"):
                continue
            if float(props.get("visibility", 0.0) or 0.0) < 0.5:
                continue
            bbox = _normalize_bbox(props.get("bbox"))
            if bbox is None:
                continue
            cx0, cy0, cw, ch = bbox
            if cw < 200 or ch < 150:
                continue
            rx0 = max(0, min(width_img - 1, int(round(cx0))))
            ry0 = max(0, min(height_img - 1, int(round(cy0))))
            rx1 = max(rx0 + 1, min(width_img - 1, int(round(cx0 + cw))))
            ry1 = max(ry0 + 1, min(height_img - 1, int(round(cy0 + ch))))

            # Top X-axis viewport ticks every 50px (labelled every 100px)
            first_x = ((rx0 + 49) // 50) * 50
            for gx in range(first_x, rx1 + 1, 50):
                is_major = (gx % 100 == 0)
                tick_h = 6 if is_major else 3
                draw.line((gx, ry0, gx, min(ry1, ry0 + tick_h)), fill=(56, 189, 248), width=1)
                if is_major:
                    lbl = str(gx)
                    ltb = ruler_font.getbbox(lbl)
                    lw = (ltb[2] - ltb[0]) + 4
                    lh = (ltb[3] - ltb[1]) + 2
                    tx = max(0, min(width_img - lw, gx - lw // 2))
                    ty = ry0 + 6 if ry0 < lh + 4 else ry0 - lh - 1
                    draw.rectangle((tx, ty, tx + lw, ty + lh), fill=(15, 23, 42), outline=(56, 189, 248), width=1)
                    draw.text((tx + 2 - ltb[0], ty + 1 - ltb[1]), lbl, font=ruler_font, fill=(186, 230, 253))

            # Left Y-axis viewport ticks every 50px (labelled every 100px)
            first_y = ((ry0 + 49) // 50) * 50
            for gy in range(first_y, ry1 + 1, 50):
                is_major = (gy % 100 == 0)
                tick_w = 6 if is_major else 3
                draw.line((rx0, gy, min(rx1, rx0 + tick_w), gy), fill=(56, 189, 248), width=1)
                if is_major:
                    lbl = str(gy)
                    ltb = ruler_font.getbbox(lbl)
                    lw = (ltb[2] - ltb[0]) + 4
                    lh = (ltb[3] - ltb[1]) + 2
                    tx = rx0 + 6 if rx0 < lw + 4 else rx0 - lw - 1
                    ty = max(0, min(height_img - lh, gy - lh // 2))
                    draw.rectangle((tx, ty, tx + lw, ty + lh), fill=(15, 23, 42), outline=(56, 189, 248), width=1)
                    draw.text((tx + 2 - ltb[0], ty + 1 - ltb[1]), lbl, font=ruler_font, fill=(186, 230, 253))

            # Subtle 2px crosshair ticks at interior 100px grid intersections
            start_ix = ((rx0 + 99) // 100) * 100
            start_iy = ((ry0 + 99) // 100) * 100
            for gx in range(start_ix, rx1, 100):
                if gx <= rx0 + 12:
                    continue
                for gy in range(start_iy, ry1, 100):
                    if gy <= ry0 + 12:
                        continue
                    draw.line((gx - 2, gy, gx + 2, gy), fill=(56, 189, 248), width=1)
                    draw.line((gx, gy - 2, gx, gy + 2), fill=(56, 189, 248), width=1)

    return img


def image_to_data_url(image: Any, *, max_width: int = 1280, quality: int = 85) -> str:
    """Encode a PIL Image or NumPy RGB array to a compact JPEG data URL."""
    img = image if isinstance(image, Image.Image) else Image.fromarray(image)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max_width and img.width > max_width:
        scale = max_width / float(img.width)
        img = img.resize((max_width, max(1, int(round(img.height * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
