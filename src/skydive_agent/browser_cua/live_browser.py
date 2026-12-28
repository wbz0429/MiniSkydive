"""Live-web Playwright driver for MiniSkydive RUA Browser-CUA.

Runs MiniSkydiveBrowserCUAAgent directly against live 2026 websites (e.g., BU Bench V1)
with zero dependency on `agisdk` or BrowserGym. Provides:
- Open-Shadow-DOM-aware interactive element tagging (`data-skydive-bid`)
- BrowserGym-compatible `axtree_txt` + `extra_element_properties` so existing SoM,
  compact AX-tree pruning, Crop-Zoom, and telemetry work identically
- Full action execution (click, fill, select_option, search_web, scroll_element,
  extract_content, multi-tab management, multiaction batches)
- Honest passive CAPTCHA / anti-bot gate detection (NEVER bypasses CAPTCHAs!)
"""
from __future__ import annotations

import ast
import base64
import io
import os
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .agent import BrowserCUAConfig, MiniSkydiveBrowserCUAAgent
from .safe_calc import safe_eval_calc

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/134.0.0.0 Safari/537.36"
)

# Extracts BrowserGym-compatible axtree_txt, extra_element_properties, focused bid,
# and passive CAPTCHA gate signal from the live page + open Shadow DOMs.
_DOM_EXTRACT_JS = r"""
() => {
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 720;

  // Clear previous bids cleanly across Light DOM and all nested open Shadow DOMs
  function clearPrevBids(root) {
    if (!root || !root.querySelectorAll) return;
    for (const el of root.querySelectorAll('[data-skydive-bid]')) {
      el.removeAttribute('data-skydive-bid');
    }
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) clearPrevBids(el.shadowRoot);
    }
  }
  clearPrevBids(document);

  let nextBid = 1;
  const props = {};
  const lines = [];
  let focusedBid = null;

  const INTERACTIVE_TAGS = new Set([
    'A', 'BUTTON', 'INPUT', 'TEXTAREA', 'SELECT', 'OPTION', 'SUMMARY', 'DETAILS'
  ]);
  const INTERACTIVE_ROLES = new Set([
    'button', 'link', 'textbox', 'searchbox', 'combobox', 'listbox', 'option',
    'checkbox', 'radio', 'switch', 'tab', 'menuitem', 'menuitemcheckbox',
    'menuitemradio', 'slider', 'spinbutton', 'treeitem', 'gridcell'
  ]);
  const SKIP_TAGS = new Set([
    'SCRIPT', 'STYLE', 'NOSCRIPT', 'META', 'LINK', 'HEAD', 'BR', 'HR', 'SVG', 'PATH', 'TEMPLATE'
  ]);
  const HEADING_TAGS = new Set(['H1', 'H2', 'H3', 'H4', 'H5', 'H6']);

  function cleanText(s, maxLen = 140) {
    if (!s) return '';
    const t = String(s).replace(/\s+/g, ' ').trim();
    return t.length > maxLen ? t.slice(0, maxLen - 3) + '...' : t;
  }

  function isHidden(el, style) {
    if (!style) return true;
    if (style.display === 'none' || style.visibility === 'hidden') return true;
    if (parseFloat(style.opacity || '1') === 0) return true;
    if (el.hasAttribute && el.hasAttribute('hidden')) return true;
    if (el.getAttribute && el.getAttribute('aria-hidden') === 'true') {
      // Still allow dialog children if they aren't genuinely invisible, otherwise skip
      return true;
    }
    return false;
  }

  function inferRole(el) {
    const ariaRole = (el.getAttribute && el.getAttribute('role') || '').trim().toLowerCase();
    if (ariaRole) return ariaRole;
    const tag = el.tagName;
    if (tag === 'A' && el.hasAttribute('href')) return 'link';
    if (tag === 'BUTTON' || tag === 'SUMMARY') return 'button';
    if (tag === 'SELECT') return 'combobox';
    if (tag === 'OPTION') return 'option';
    if (tag === 'TEXTAREA') return 'textbox';
    if (tag === 'INPUT') {
      const t = (el.getAttribute('type') || 'text').toLowerCase();
      if (t === 'checkbox') return 'checkbox';
      if (t === 'radio') return 'radio';
      if (t === 'submit' || t === 'button' || t === 'reset') return 'button';
      if (t === 'search') return 'searchbox';
      if (t === 'range') return 'slider';
      if (t === 'number') return 'spinbutton';
      return 'textbox';
    }
    if (HEADING_TAGS.has(tag)) return 'heading';
    if (tag === 'NAV') return 'navigation';
    if (tag === 'MAIN') return 'main';
    if (tag === 'DIALOG') return 'dialog';
    if (tag === 'TABLE') return 'table';
    if (tag === 'TR') return 'row';
    if (tag === 'TH') return 'columnheader';
    if (tag === 'TD') return 'cell';
    if (tag === 'LI') return 'listitem';
    if (tag === 'P') return 'paragraph';
    if (tag === 'IMG') return 'img';
    if (tag === 'CANVAS') return 'canvas';
    if (tag === 'ARTICLE') return 'article';
    if (tag === 'LABEL') return 'label';
    return 'generic';
  }

  const INTERACTIVE_CURSORS = new Set([
    'pointer', 'grab', 'grabbing', 'move', 'ew-resize', 'ns-resize', 'col-resize', 'row-resize'
  ]);

  function isInteractive(el, style, rect, hasInteractiveAncestor) {
    const tag = el.tagName;
    if (tag === 'INPUT' && (el.getAttribute('type') || '').toLowerCase() === 'hidden') return false;
    if (INTERACTIVE_TAGS.has(tag)) {
      if (tag === 'A' && !el.hasAttribute('href') && !el.onclick && style.cursor !== 'pointer') return false;
      return true;
    }
    const role = (el.getAttribute && el.getAttribute('role') || '').trim().toLowerCase();
    if (INTERACTIVE_ROLES.has(role)) return true;
    if (el.isContentEditable) return true;
    if (el.draggable === true || (el.getAttribute && el.getAttribute('draggable') === 'true')) {
      return rect.width > 4 && rect.height > 4 && rect.width * rect.height < vw * vh * 0.65;
    }
    if (el.hasAttribute && (el.hasAttribute('onclick') || el.hasAttribute('jsaction'))) {
      return rect.width > 4 && rect.height > 4 && rect.width * rect.height < vw * vh * 0.65;
    }
    const tabIdx = el.getAttribute && el.getAttribute('tabindex');
    if (tabIdx !== null && tabIdx !== '' && parseInt(tabIdx, 10) >= 0) {
      return rect.width > 4 && rect.height > 4 && rect.width * rect.height < vw * vh * 0.65;
    }
    if (!hasInteractiveAncestor && INTERACTIVE_CURSORS.has(style.cursor)) {
      const area = rect.width * rect.height;
      // Avoid tagging gigantic page wrappers or tiny invisible dots
      if (area >= 40 && area < vw * vh * 0.45 && rect.width <= vw * 0.92 && rect.height <= 420) {
        return true;
      }
    }
    return false;
  }

  function getAccessibleName(el) {
    const ariaLabel = el.getAttribute && el.getAttribute('aria-label');
    if (ariaLabel && ariaLabel.trim()) return cleanText(ariaLabel);
    const title = el.getAttribute && el.getAttribute('title');
    const dataTip = el.getAttribute && (
      el.getAttribute('data-tooltip') ||
      el.getAttribute('data-title') ||
      el.getAttribute('data-original-title') ||
      el.getAttribute('data-tip') ||
      el.getAttribute('aria-description')
    );
    const placeholder = el.getAttribute && el.getAttribute('placeholder');
    const alt = el.getAttribute && el.getAttribute('alt');
    const tag = el.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
      // Check associated <label for="id">
      if (el.id) {
        try {
          const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
          if (lbl && lbl.innerText) return cleanText(lbl.innerText);
        } catch (e) {}
      }
      if (placeholder) return cleanText(placeholder);
      if (title) return cleanText(title);
      if (dataTip) return cleanText(dataTip);
      if (el.getAttribute('name')) return cleanText(el.getAttribute('name'));
      if (tag === 'INPUT' && (el.type === 'submit' || el.type === 'button')) return cleanText(el.value);
      return '';
    }
    if (tag === 'IMG') return cleanText(alt || title || dataTip || '');
    const txt = cleanText(el.innerText || '');
    if (txt) return txt;
    if (title || dataTip || alt || placeholder) return cleanText(title || dataTip || alt || placeholder || '');
    // Fallback for unlabeled SVG icon buttons: inspect <svg><title> or labelled child node
    if (el.querySelector) {
      const svgTitle = el.querySelector('svg title');
      if (svgTitle && svgTitle.textContent && svgTitle.textContent.trim()) {
        return cleanText(svgTitle.textContent);
      }
      const childTip = el.querySelector('[aria-label],[title],[data-tooltip],[alt]');
      if (childTip) {
        const cVal = childTip.getAttribute('aria-label') || childTip.getAttribute('title') || childTip.getAttribute('data-tooltip') || childTip.getAttribute('alt') || '';
        if (cVal.trim()) return cleanText(cVal);
      }
    }
    return cleanText(el.textContent || '');
  }

  // Passive CAPTCHA / Anti-Bot Detection (read-only signal, NEVER interacts with CAPTCHA)
  function detectCaptcha() {
    const bodyText = ((document.body && document.body.innerText) || '').slice(0, 4000).toLowerCase();
    const titleText = (document.title || '').toLowerCase();
    const textPatterns = [
      'verify you are human',
      'are you a human',
      'are you a robot',
      'i am not a robot',
      'complete the captcha',
      'security check to access',
      'unusual traffic from your computer',
      'just a moment...',
      'checking if the site connection is secure',
      'press & hold',
      'press and hold to confirm',
      'access to this page has been denied',
      'please verify you are a human',
      'bot detection',
    ];
    for (const pat of textPatterns) {
      if (bodyText.includes(pat) || titleText.includes(pat)) {
        return { detected: true, reason: `Visible challenge text: "${pat}"` };
      }
    }
    const iframes = document.querySelectorAll('iframe');
    for (const f of iframes) {
      const src = (f.getAttribute('src') || '').toLowerCase();
      const ft = (f.getAttribute('title') || '').toLowerCase();
      const r = f.getBoundingClientRect();
      if (r.width > 40 && r.height > 40 && (
        src.includes('recaptcha') || src.includes('hcaptcha') ||
        src.includes('challenges.cloudflare.com') || src.includes('arkoselabs') ||
        src.includes('captcha-delivery.com') || ft.includes('recaptcha') ||
        ft.includes('hcaptcha') || ft.includes('cloudflare')
      )) {
        return { detected: true, reason: `Visible anti-bot iframe: ${src.slice(0, 80) || ft}` };
      }
    }
    return { detected: false, reason: '' };
  }

  const titleClean = cleanText(document.title || location.href, 120);
  lines.push(`RootWebArea '${titleClean}'`);

  const activeEl = document.activeElement;
  const MAX_NODES = 1600;
  let nodeCount = 0;

  function walk(node, depth, hasInteractiveAncestor) {
    if (nodeCount >= MAX_NODES) return;
    if (!node) return;

    if (node.nodeType === Node.TEXT_NODE) {
      if (hasInteractiveAncestor) return;
      const t = cleanText(node.nodeValue, 180);
      if (t && (t.length >= 2 || /[0-9A-Za-z%$€£¥]/.test(t))) {
        const pad = ' '.repeat(Math.min(depth, 6));
        lines.push(`${pad}StaticText '${t.replace(/'/g, "\\'")}'`);
        nodeCount++;
      }
      return;
    }

    if (node.nodeType !== Node.ELEMENT_NODE) return;
    if (node.hasAttribute && node.hasAttribute('data-skydive-hud')) return;
    const tag = node.tagName;
    if (SKIP_TAGS.has(tag)) return;

    let style;
    try {
      style = window.getComputedStyle(node);
    } catch (e) {
      return;
    }
    if (isHidden(node, style)) return;

    const rect = node.getBoundingClientRect();
    const hasSize = rect.width > 0 && rect.height > 0;
    const inViewport = hasSize && rect.bottom > 0 && rect.top < vh && rect.right > 0 && rect.left < vw;
    const interactive = hasSize && isInteractive(node, style, rect, hasInteractiveAncestor);
    const role = inferRole(node);
    const pad = ' '.repeat(Math.min(depth, 6));

    let emittedInteractive = false;
    if (interactive && tag !== 'OPTION') {
      const bid = String(nextBid++);
      node.setAttribute('data-skydive-bid', bid);
      if (node === activeEl) focusedBid = bid;

      const vis = inViewport ? 1.0 : 0.0;
      props[bid] = {
        bbox: [Math.round(rect.x), Math.round(rect.y), Math.round(rect.width), Math.round(rect.height)],
        visibility: vis,
        clickable: true,
        set_of_marks: inViewport,
        is_canvas: tag === 'CANVAS',
      };

      const name = getAccessibleName(node).replace(/'/g, "\\'");
      const extras = [];
      if (tag === 'INPUT' || tag === 'TEXTAREA') {
        const val = cleanText(node.value || '', 80).replace(/'/g, "\\'");
        if (val) extras.push(`value='${val}'`);
        if (node.type === 'checkbox' || node.type === 'radio') {
          extras.push(`checked=${node.checked ? 'True' : 'False'}`);
        }
      } else if (tag === 'SELECT') {
        const selectedOpt = node.options && node.selectedIndex >= 0 ? node.options[node.selectedIndex] : null;
        if (selectedOpt) {
          extras.push(`value='${cleanText(selectedOpt.text, 60).replace(/'/g, "\\'")}'`);
        }
        if (node.options && node.options.length > 0) {
          const optLabels = Array.from(node.options)
            .slice(0, 20)
            .map(o => cleanText(o.text, 40))
            .filter(Boolean);
          if (optLabels.length) extras.push(`options=[${optLabels.join(' | ')}]`);
        }
      }
      const ariaChecked = node.getAttribute('aria-checked');
      if (ariaChecked === 'true' || ariaChecked === 'false') extras.push(`checked=${ariaChecked}`);
      const ariaExpanded = node.getAttribute('aria-expanded');
      if (ariaExpanded === 'true' || ariaExpanded === 'false') extras.push(`expanded=${ariaExpanded}`);
      const ariaSelected = node.getAttribute('aria-selected');
      if (ariaSelected === 'true') extras.push(`selected=True`);
      const ariaValNow = node.getAttribute('aria-valuenow');
      if (ariaValNow !== null && ariaValNow !== '') {
        extras.push(`value='${cleanText(ariaValNow, 30).replace(/'/g, "\\'")}'`);
      }
      if (node.draggable === true || node.getAttribute('draggable') === 'true') {
        extras.push('draggable=True');
      }
      if ((role === 'slider' || tag === 'CANVAS') && rect.width > 0) {
        extras.push(`rect=(${Math.round(rect.x)},${Math.round(rect.y)},${Math.round(rect.width)}x${Math.round(rect.height)})`);
      }
      if (node.disabled || node.getAttribute('aria-disabled') === 'true') extras.push('disabled');
      if (node === activeEl) extras.push('focused');
      if (tag === 'A') {
        const href = node.getAttribute('href') || '';
        if (href && !href.startsWith('javascript:') && !href.startsWith('#')) {
          extras.push(`href='${cleanText(href, 70).replace(/'/g, "\\'")}'`);
        }
      }

      const extraStr = extras.length ? ' ' + extras.join(' ') : '';
      lines.push(`${pad}[${bid}] ${role} '${name}'${extraStr}`);
      nodeCount++;
      emittedInteractive = true;
    } else if (
      hasSize && (
        HEADING_TAGS.has(tag) || tag === 'CANVAS' ||
        role === 'dialog' || role === 'alertdialog' || role === 'alert' || role === 'table' || role === 'region' ||
        (node.scrollHeight > node.clientHeight + 24 && /(auto|scroll)/.test(style.overflowY || '') && rect.height >= 40 && rect.height < vh * 0.92)
      )
    ) {
      const isScrollBox = (node.scrollHeight > node.clientHeight + 24 && /(auto|scroll)/.test(style.overflowY || '') && rect.height >= 40 && rect.height < vh * 0.92);
      const effRole = (role === 'generic' && isScrollBox) ? 'region' : role;
      const bid = String(nextBid++);
      node.setAttribute('data-skydive-bid', bid);
      const isGeomTarget = (tag === 'CANVAS' || effRole === 'region' || isScrollBox);
      props[bid] = {
        bbox: [Math.round(rect.x), Math.round(rect.y), Math.round(rect.width), Math.round(rect.height)],
        visibility: inViewport ? 1.0 : 0.0,
        clickable: isGeomTarget,
        set_of_marks: isGeomTarget && inViewport,
        is_canvas: tag === 'CANVAS',
      };
      const name = (HEADING_TAGS.has(tag) || effRole === 'region' || tag === 'CANVAS')
        ? getAccessibleName(node).replace(/'/g, "\\'")
        : '';
      const scrollSuffix = isScrollBox ? ' scrollable=True' : '';
      const rectSuffix = isGeomTarget
        ? ` rect=(${Math.round(rect.x)},${Math.round(rect.y)},${Math.round(rect.width)}x${Math.round(rect.height)})`
        : '';
      lines.push(`${pad}[${bid}] ${effRole} '${name}'${scrollSuffix}${rectSuffix}`);
      nodeCount++;
      if (HEADING_TAGS.has(tag)) return; // Already emitted heading text
    }

    // For leaf interactive tags (button, link without child controls, input, select), avoid duplicating their inner text nodes
    if (emittedInteractive && (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON' || tag === 'A')) {
      return;
    }

    if (node.shadowRoot) {
      for (const child of node.shadowRoot.childNodes) {
        walk(child, depth + 1, hasInteractiveAncestor || emittedInteractive);
      }
    }
    for (const child of node.childNodes) {
      walk(child, depth + 1, hasInteractiveAncestor || emittedInteractive);
    }
  }

  if (document.body) {
    walk(document.body, 1, false);
  }

  const captcha = detectCaptcha();
  return {
    axtree_txt: lines.join('\n'),
    extra_element_properties: props,
    focused_element_bid: focusedBid,
    captcha_detected: captcha.detected,
    captcha_reason: captcha.reason,
  };
}
"""

# Extracts clean readable full-page structured text, tables, and key links for research/data tasks.
_EXTRACT_CONTENT_JS = r"""
() => {
  const parts = [];
  parts.push(`Title: ${document.title || ''}`);
  parts.push(`URL: ${location.href}`);

  // Extract structured markdown-style tables first so pricing/spec comparisons stay crisp
  const tables = Array.from(document.querySelectorAll('table')).slice(0, 6);
  if (tables.length) {
    parts.push('\n## Extracted Tables');
    for (let ti = 0; ti < tables.length; ti++) {
      const rows = Array.from(tables[ti].querySelectorAll('tr')).slice(0, 40);
      const rowLines = [];
      for (const r of rows) {
        const cells = Array.from(r.querySelectorAll('th, td'))
          .slice(0, 12)
          .map(c => (c.innerText || '').replace(/\s+/g, ' ').trim());
        if (cells.some(Boolean)) {
          rowLines.push('| ' + cells.join(' | ') + ' |');
        }
      }
      if (rowLines.length >= 2) {
        parts.push(`\nTable ${ti + 1}:\n` + rowLines.join('\n'));
      }
    }
  }

  // Extract main article / body text
  const mainEl = document.querySelector('main, article, [role="main"]') || document.body;
  const rawText = (mainEl && mainEl.innerText) ? mainEl.innerText : '';
  const cleanedLines = rawText
    .split('\n')
    .map(l => l.trim())
    .filter(l => l.length > 0);
  parts.push('\n## Page Text\n' + cleanedLines.join('\n').slice(0, 18000));
  return parts.join('\n');
}
"""

_FIND_IN_PAGE_JS = r"""
(query) => {
  const qRaw = String(query || '').trim();
  if (!qRaw) return '[FIND_IN_PAGE] Empty query.';
  const fullText = ((document.body && document.body.innerText) || '').replace(/\r/g, '');
  const terms = qRaw.split('|').map(s => s.trim().toLowerCase()).filter(Boolean);
  if (!terms.length) return '[FIND_IN_PAGE] Empty query.';
  const low = fullText.toLowerCase();
  const perTermCap = Math.max(3, Math.ceil(15 / terms.length));
  const selectedHits = [];
  let totalMatches = 0;

  for (const term of terms) {
    const termHits = [];
    let idx = 0;
    while (idx < low.length) {
      const found = low.indexOf(term, idx);
      if (found === -1) break;
      termHits.push([found, term.length]);
      idx = found + Math.max(1, term.length);
      if (termHits.length >= 240) break;
    }
    totalMatches += termHits.length;
    if (termHits.length <= perTermCap) {
      for (const h of termHits) selectedHits.push(h);
    } else {
      // Sample evenly across first, middle, and late normative sections so TOC never starves body definitions
      for (let k = 0; k < perTermCap; k++) {
        const pickIdx = Math.min(termHits.length - 1, Math.round((k * (termHits.length - 1)) / Math.max(1, perTermCap - 1)));
        selectedHits.push(termHits[pickIdx]);
      }
    }
  }
  selectedHits.sort((a, b) => a[0] - b[0]);
  const snippets = [];
  let lastEnd = -1000;
  for (const [pos, tlen] of selectedHits) {
    if (pos < lastEnd - 60) continue;
    const s = Math.max(0, pos - 240);
    const e = Math.min(fullText.length, pos + tlen + 320);
    lastEnd = e;
    const excerpt = fullText.slice(s, e).replace(/\s+/g, ' ').trim();
    snippets.push(`[Match ${snippets.length + 1} @char ${pos}] ...${excerpt}...`);
    if (snippets.length >= 16) break;
  }
  return `[FIND_IN_PAGE query=${JSON.stringify(qRaw)} total_matches=${totalMatches} doc_chars=${fullText.length}]\n` +
    (snippets.length ? snippets.join('\n\n') : '(No matches found on current page.)');
}
"""


@dataclass
class LiveEpisodeResult:
    """Result of executing a single live-web task via LiveBrowserRunner."""

    task_id: str
    goal: str
    final_result: str
    steps: list[str]
    screenshots_b64: list[str]
    num_steps: int
    duration_seconds: float
    captcha_detected: bool = False
    captcha_reason: str = ""
    s2_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    video_path: str = ""
    error: str = ""
    step_traces: list[dict[str, Any]] = field(default_factory=list)
    visited_urls: list[str] = field(default_factory=list)


def _parse_single_action_call(call_str: str) -> tuple[str, list[Any], dict[str, Any]]:
    """Safely parse a Python-style BrowserGym action call via AST without eval()."""
    tree = ast.parse(call_str.strip(), mode="eval")
    if not isinstance(tree.body, ast.Call) or not isinstance(tree.body.func, ast.Name):
        raise ValueError(f"Invalid action call: {call_str!r}")
    fn_name = tree.body.func.id
    args = [ast.literal_eval(a) for a in tree.body.args]
    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in tree.body.keywords if kw.arg}
    return fn_name, args, kwargs


_SANDBOX_DUMMY_CONTENT = {
    ".txt": b"MiniSkydive sandbox test upload file. Contains no personal data.\n",
    ".csv": b"name,value\nsample,1\n",
    ".json": b'{"sample": true}\n',
    ".md": b"# Sample\nMiniSkydive sandbox test upload.\n",
    ".html": b"<html><body><p>MiniSkydive sandbox test upload.</p></body></html>\n",
    # Minimal valid 1x1 PNG
    ".png": base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    ),
    # Minimal valid one-page PDF
    ".pdf": (
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n"
    ),
}


def make_sandbox_upload_file(sandbox_dir: str | Path, requested: str) -> Path:
    """Create a harmless dummy file inside `sandbox_dir` for an upload request.

    Only the BASENAME of `requested` is honored, so real local/system files (e.g. `/etc/passwd`,
    `~/.ssh/id_rsa`) can never be read or uploaded to third-party websites.
    """
    base = Path(str(requested or "").replace("\\", "/")).name.strip() or "sample.txt"
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).lstrip(".") or "sample.txt"
    suffix = Path(base).suffix.lower()
    if suffix not in _SANDBOX_DUMMY_CONTENT:
        base = f"{Path(base).stem or 'sample'}.txt"
        suffix = ".txt"
    out_dir = Path(sandbox_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / base
    out.write_bytes(_SANDBOX_DUMMY_CONTENT[suffix])
    return out


def _encode_screenshot_b64(img: Image.Image, *, max_width: int = 960, quality: int = 80) -> str:
    """Encode screenshot to compact base64 JPEG for trace & judge efficiency."""
    out = img.convert("RGB")
    if max_width and out.width > max_width:
        scale = max_width / float(out.width)
        out = out.resize((max_width, max(1, int(round(out.height * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class LiveBrowserRunner:
    """Executes MiniSkydiveBrowserCUAAgent in a live Playwright Chromium browser."""

    def __init__(
        self,
        cfg: BrowserCUAConfig,
        *,
        headless: bool = True,
        proxy_url: str | None = None,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        record_video_dir: str | None = None,
        show_virtual_cursor: bool = False,
        user_data_dir: str | None = None,
        cdp_url: str | None = None,
        keep_open_on_finish: bool = False,
        initial_url: str = "about:blank",
        search_engine: str = "brave",
        agent_factory: Any = None,
    ):
        self.cfg = cfg
        self.headless = headless
        self.proxy_url = (
            proxy_url
            if proxy_url is not None
            else (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy") or "")
        )
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.record_video_dir = record_video_dir
        self.show_virtual_cursor = show_virtual_cursor
        self.user_data_dir = user_data_dir
        self.cdp_url = (cdp_url or "").strip()
        self.keep_open_on_finish = keep_open_on_finish
        self.initial_url = initial_url
        self.search_engine = search_engine
        self.agent_factory = agent_factory

    def _build_search_url(self, query: str) -> str:
        q = urllib.parse.quote_plus(str(query).strip())
        if self.search_engine == "duckduckgo":
            return f"https://duckduckgo.com/?q={q}"
        if self.search_engine == "bing":
            return f"https://www.bing.com/search?q={q}&setlang=en-US&cc=US"
        # Brave Search renders full server-side organic results (Bing headless often renders a near-empty body)
        return f"https://search.brave.com/search?q={q}"

    def run_task(
        self,
        *,
        task_id: str,
        goal: str,
        max_steps: int | None = None,
        max_wall_seconds: float | None = None,
        cancel_check: Any = None,
        on_event: Any = None,
    ) -> LiveEpisodeResult:
        """Run one complete live-web episode synchronously (safe for ThreadPool/ProcessPool)."""
        from playwright.sync_api import sync_playwright

        t0 = time.perf_counter()
        step_limit = max_steps or self.cfg.max_steps
        agent = self.agent_factory(self.cfg) if self.agent_factory else MiniSkydiveBrowserCUAAgent(self.cfg)
        agent.task_id = task_id
        agent.goal_text = goal

        steps_log: list[str] = []
        screenshots_b64: list[str] = []
        visited_urls: list[str] = []
        final_result = ""
        last_error = ""
        pending_page_text = ""
        captcha_ever_detected = False
        captcha_reason_ever = ""
        video_path = ""

        pages: list[Any] = []
        active_idx = 0
        cursor_pos = [float(self.viewport_width) * 0.5, float(self.viewport_height) * 0.5]
        import tempfile

        upload_sandbox = Path(tempfile.mkdtemp(prefix="skydive_upload_sandbox_"))

        def _ensure_virtual_hud(page: Any) -> None:
            if not self.show_virtual_cursor:
                return
            try:
                page.evaluate(
                    """([vw, vh, cx, cy]) => {
                        if (document.getElementById('__skydive_hud_root')) return;
                        const root = document.createElement('div');
                        root.id = '__skydive_hud_root';
                        root.setAttribute('data-skydive-hud', '1');
                        root.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483647;overflow:hidden;';

                        const cvs = document.createElement('canvas');
                        cvs.id = '__skydive_hud_trail';
                        cvs.width = vw;
                        cvs.height = vh;
                        cvs.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;';
                        root.appendChild(cvs);

                        const cur = document.createElement('div');
                        cur.id = '__skydive_hud_cursor';
                        cur.style.cssText = `position:absolute;left:0;top:0;transform:translate(${cx}px,${cy}px);pointer-events:none;filter:drop-shadow(0 2px 8px rgba(14,165,233,0.85));`;
                        cur.innerHTML = `<svg width="26" height="26" viewBox="0 0 26 26" fill="none" style="display:block"><path d="M3 2L11.5 22.5L14.8 14.8L22.5 11.5L3 2Z" fill="#0ea5e9" stroke="#ffffff" stroke-width="2" stroke-linejoin="round"/></svg><div style="position:absolute;left:18px;top:16px;background:rgba(14,165,233,0.94);color:#fff;font:700 10px/1.2 system-ui,sans-serif;padding:2px 6px;border-radius:6px;white-space:nowrap;border:1px solid rgba(255,255,255,0.65);box-shadow:0 2px 6px rgba(0,0,0,0.4);">MiniSkydive AI</div>`;
                        root.appendChild(cur);

                        const badge = document.createElement('div');
                        badge.id = '__skydive_hud_badge';
                        badge.style.cssText = 'position:fixed;right:14px;bottom:14px;max-width:560px;background:rgba(15,23,42,0.88);backdrop-filter:blur(6px);border:1px solid rgba(56,189,248,0.55);border-radius:999px;padding:6px 14px;color:#f8fafc;font:600 12px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;box-shadow:0 8px 24px rgba(0,0,0,0.5);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;';
                        badge.textContent = 'MiniSkydive RUA Dual-Brain · Ready';
                        root.appendChild(badge);

                        document.documentElement.appendChild(root);
                        window.__skydiveTrailPts = [];
                        window.__skydiveRipples = [];
                        const ctx = cvs.getContext('2d');
                        function tick() {
                            if (!document.getElementById('__skydive_hud_root')) return;
                            ctx.clearRect(0, 0, cvs.width, cvs.height);
                            const now = performance.now();
                            window.__skydiveTrailPts = (window.__skydiveTrailPts || []).filter(p => now - p.t < 1100);
                            const pts = window.__skydiveTrailPts;
                            for (let i = 1; i < pts.length; i++) {
                                if (pts[i].seg !== pts[i - 1].seg) continue;
                                const age = 1 - (now - pts[i].t) / 1100;
                                ctx.beginPath();
                                ctx.moveTo(pts[i - 1].x, pts[i - 1].y);
                                ctx.lineTo(pts[i].x, pts[i].y);
                                ctx.strokeStyle = pts[i].draw
                                    ? `rgba(250, 204, 21, ${0.85 * age})`
                                    : `rgba(56, 189, 248, ${0.55 * age})`;
                                ctx.lineWidth = pts[i].draw ? 4.0 : 2.2;
                                ctx.lineCap = 'round';
                                ctx.stroke();
                            }
                            window.__skydiveRipples = (window.__skydiveRipples || []).filter(r => now - r.t < 520);
                            for (const r of window.__skydiveRipples) {
                                const p = (now - r.t) / 520;
                                ctx.beginPath();
                                ctx.arc(r.x, r.y, 4 + 22 * p, 0, Math.PI * 2);
                                ctx.strokeStyle = `rgba(56, 189, 248, ${0.9 * (1 - p)})`;
                                ctx.lineWidth = 2.5;
                                ctx.stroke();
                            }
                            requestAnimationFrame(tick);
                        }
                        requestAnimationFrame(tick);
                    }""",
                    [self.viewport_width, self.viewport_height, cursor_pos[0], cursor_pos[1]],
                )
            except Exception:
                pass

        def _hud_set_visible(page: Any, visible: bool) -> None:
            if not self.show_virtual_cursor:
                return
            try:
                page.evaluate(
                    """(vis) => {
                        const r = document.getElementById('__skydive_hud_root');
                        if (r) r.style.display = vis ? 'block' : 'none';
                    }""",
                    visible,
                )
            except Exception:
                pass

        def _hud_set_status(page: Any, text: str, accent: str = "#38bdf8") -> None:
            if not self.show_virtual_cursor:
                return
            _ensure_virtual_hud(page)
            try:
                page.evaluate(
                    """([txt, col]) => {
                        const b = document.getElementById('__skydive_hud_badge');
                        if (b) {
                            b.textContent = txt;
                            b.style.borderColor = col;
                        }
                    }""",
                    [text[:110], accent],
                )
            except Exception:
                pass

        hud_seg_counter = [0]

        def _hud_update_cursor(page: Any, x: float, y: float, *, drawing: bool = False, click_ripple: bool = False, new_seg: bool = False) -> None:
            cursor_pos[0], cursor_pos[1] = float(x), float(y)
            if not self.show_virtual_cursor:
                return
            if new_seg:
                hud_seg_counter[0] += 1
            try:
                page.evaluate(
                    """([x, y, draw, ripple, seg]) => {
                        const c = document.getElementById('__skydive_hud_cursor');
                        if (c) c.style.transform = `translate(${x}px,${y}px)`;
                        const now = performance.now();
                        if (window.__skydiveTrailPts) {
                            window.__skydiveTrailPts.push({x, y, t: now, draw, seg});
                        }
                        if (ripple && window.__skydiveRipples) {
                            window.__skydiveRipples.push({x, y, t: now});
                        }
                    }""",
                    [float(x), float(y), drawing, click_ripple, hud_seg_counter[0]],
                )
            except Exception:
                pass

        def _hud_glide_to(page: Any, tx: float, ty: float, *, steps: int = 8) -> None:
            if not self.show_virtual_cursor:
                return
            _ensure_virtual_hud(page)
            fx, fy = cursor_pos[0], cursor_pos[1]
            dist = ((tx - fx) ** 2 + (ty - fy) ** 2) ** 0.5
            n = max(2, min(steps, int(dist / 35) + 2))
            _hud_update_cursor(page, fx, fy, drawing=False, new_seg=True)
            for i in range(1, n + 1):
                a = i / float(n)
                ease = a * a * (3.0 - 2.0 * a)
                nx = fx + (tx - fx) * ease
                ny = fy + (ty - fy) * ease
                _hud_update_cursor(page, nx, ny, drawing=False)
                page.wait_for_timeout(14)

        def _prune_pages() -> Any:
            nonlocal active_idx
            alive = [p for p in pages if not p.is_closed()]
            pages[:] = alive
            if not pages:
                raise RuntimeError("All browser pages were closed unexpectedly.")
            active_idx = max(0, min(active_idx, len(pages) - 1))
            return pages[active_idx]

        def _capture_observation(page: Any) -> tuple[dict[str, Any], Image.Image | None, bool, str]:
            # Wait briefly if page is still mid-DOM load
            try:
                page.wait_for_load_state("domcontentloaded", timeout=5000)
            except Exception:
                pass

            url = page.url or "about:blank"
            _hud_set_visible(page, False)
            dom_data: dict[str, Any] = {
                "axtree_txt": "RootWebArea 'Blank Page'\n StaticText 'Start by calling search_web(\"...\") or goto(\"https://...\").'",
                "extra_element_properties": {},
                "focused_element_bid": None,
                "captcha_detected": False,
                "captcha_reason": "",
            }
            if url != "about:blank":
                try:
                    dom_data = page.evaluate(_DOM_EXTRACT_JS)
                except Exception as exc:
                    dom_data["axtree_txt"] = f"RootWebArea '{url}'\n StaticText '(DOM extraction error: {exc})'"

            shot_img: Image.Image | None = None
            try:
                png_bytes = page.screenshot(type="png", timeout=15000)
                shot_img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            except Exception:
                shot_img = Image.new("RGB", (self.viewport_width, self.viewport_height), (255, 255, 255))
            finally:
                _hud_set_visible(page, True)
                _ensure_virtual_hud(page)

            page_text_payload = pending_page_text
            cap_det = bool(dom_data.get("captcha_detected", False))
            cap_reason = str(dom_data.get("captcha_reason") or "")
            if cap_det:
                cap_banner = (
                    f"[CAPTCHA / ANTI-BOT GATE DETECTED: {cap_reason}]\n"
                    "STRICT RULE: DO NOT attempt to solve, click, or bypass this CAPTCHA/anti-bot check. "
                    "Immediately call report_infeasible('Blocked by CAPTCHA / anti-bot verification on this site')."
                )
                page_text_payload = f"{cap_banner}\n\n{page_text_payload}".strip()

            obs = {
                "task_id": task_id,
                "goal": goal,
                "goal_object": [{"type": "text", "text": goal}],
                "url": url,
                "open_pages_urls": [p.url for p in pages if not p.is_closed()],
                "active_page_index": [active_idx],
                "focused_element_bid": dom_data.get("focused_element_bid"),
                "axtree_txt": dom_data.get("axtree_txt") or "",
                "extra_element_properties": dom_data.get("extra_element_properties") or {},
                "screenshot": shot_img,
                "last_action_error": last_error,
                "page_text": page_text_payload,
            }
            return obs, shot_img, cap_det, cap_reason

        def _execute_single_action(page: Any, call_str: str, obs: dict[str, Any]) -> tuple[bool, str, str]:
            """Execute one parsed action. Returns `(is_terminal, terminal_text, extracted_text)`."""
            nonlocal active_idx
            fn, args, kwargs = _parse_single_action_call(call_str)

            if fn == "send_msg_to_user":
                msg = str(args[0]) if args else str(kwargs.get("text", ""))
                return True, msg, ""
            if fn == "report_infeasible":
                reason = str(args[0]) if args else str(kwargs.get("reason", "Task reported infeasible"))
                return True, f"INFEASIBLE: {reason}", ""

            if fn == "noop":
                wait_ms = float(args[0]) if args else float(kwargs.get("wait_ms", 1000))
                page.wait_for_timeout(min(max(wait_ms, 100), 5000))
                return False, "", ""

            if fn == "goto":
                target = str(args[0] if args else kwargs.get("url", "")).strip()
                if target and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", target):
                    target = "https://" + target
                page.goto(target, wait_until="domcontentloaded", timeout=25000)
                page.wait_for_timeout(800)
                return False, "", ""

            if fn == "search_web":
                query = str(args[0] if args else kwargs.get("query", "")).strip()
                search_url = self._build_search_url(query)
                page.goto(search_url, wait_until="domcontentloaded", timeout=25000)
                page.wait_for_timeout(900)
                return False, "", ""

            if fn == "go_back":
                page.go_back(wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(600)
                return False, "", ""

            if fn == "go_forward":
                page.go_forward(wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(600)
                return False, "", ""

            if fn == "new_tab":
                target = str(args[0] if args else kwargs.get("url", "about:blank")).strip()
                new_p = page.context.new_page()
                if new_p not in pages:
                    pages.append(new_p)
                active_idx = pages.index(new_p)
                if target and target != "about:blank":
                    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", target):
                        target = "https://" + target
                    new_p.goto(target, wait_until="domcontentloaded", timeout=25000)
                    new_p.wait_for_timeout(700)
                return False, "", ""

            if fn == "tab_focus":
                idx = int(args[0] if args else kwargs.get("index", 0))
                if 0 <= idx < len(pages) and not pages[idx].is_closed():
                    active_idx = idx
                    pages[active_idx].bring_to_front()
                    pages[active_idx].wait_for_timeout(300)
                else:
                    raise ValueError(f"Tab index {idx} out of range (open tabs: {len(pages)})")
                return False, "", ""

            if fn == "tab_close":
                if len(pages) > 1:
                    closing = pages.pop(active_idx)
                    try:
                        closing.close()
                    except Exception:
                        pass
                    active_idx = max(0, min(active_idx, len(pages) - 1))
                    pages[active_idx].bring_to_front()
                return False, "", ""

            if fn == "scroll":
                dx = float(args[0]) if len(args) > 0 else float(kwargs.get("delta_x", 0))
                dy = float(args[1]) if len(args) > 1 else float(kwargs.get("delta_y", 500))
                page.mouse.move(self.viewport_width / 2, self.viewport_height / 2)
                page.mouse.wheel(dx, dy)
                page.wait_for_timeout(450)
                return False, "", ""

            if fn == "scroll_to_top":
                page.evaluate("() => window.scrollTo({top: 0, behavior: 'instant'})")
                page.wait_for_timeout(300)
                return False, "", ""

            if fn == "scroll_to_bottom":
                page.evaluate("() => window.scrollTo({top: document.body.scrollHeight, behavior: 'instant'})")
                page.wait_for_timeout(450)
                return False, "", ""

            if fn == "extract_content":
                _hud_set_visible(page, False)
                try:
                    extracted = str(page.evaluate(_EXTRACT_CONTENT_JS) or "")
                finally:
                    _hud_set_visible(page, True)
                return False, "", extracted

            if fn == "find_in_page":
                q = str(args[0] if args else kwargs.get("query", "")).strip()
                _hud_set_visible(page, False)
                try:
                    found_txt = str(page.evaluate(_FIND_IN_PAGE_JS, q) or "")
                finally:
                    _hud_set_visible(page, True)
                return False, "", found_txt

            if fn == "run_calc":
                expr = str(args[0] if args else kwargs.get("expr", "")).strip()
                val = safe_eval_calc(expr)
                return False, "", f"[CALC VERIFIED] {expr} = {val}"

            def _smooth_drag(fx: float, fy: float, tx: float, ty: float) -> None:
                _hud_glide_to(page, fx, fy, steps=6)
                page.mouse.move(fx, fy)
                _hud_update_cursor(page, fx, fy, drawing=True, click_ripple=True, new_seg=True)
                page.wait_for_timeout(45)
                page.mouse.down()
                page.wait_for_timeout(45)
                dist = ((tx - fx) ** 2 + (ty - fy) ** 2) ** 0.5
                n_sub = max(12, min(28, int(dist / 16) + 8))
                for step_i in range(1, n_sub + 1):
                    alpha = step_i / float(n_sub)
                    nx = fx + (tx - fx) * alpha
                    ny = fy + (ty - fy) * alpha
                    page.mouse.move(nx, ny)
                    _hud_update_cursor(page, nx, ny, drawing=True)
                    page.wait_for_timeout(16)
                page.mouse.up()
                _hud_update_cursor(page, tx, ty, drawing=False, click_ripple=True)
                page.wait_for_timeout(420)

            def _smooth_stroke(waypoints: list[tuple[float, float]]) -> None:
                if len(waypoints) < 2:
                    return
                sx, sy = waypoints[0]
                _hud_glide_to(page, sx, sy, steps=7)
                page.mouse.move(sx, sy)
                _hud_update_cursor(page, sx, sy, drawing=True, click_ripple=True, new_seg=True)
                page.wait_for_timeout(40)
                page.mouse.down()
                page.wait_for_timeout(35)
                cx_p, cy_p = sx, sy
                for wx, wy in waypoints[1:]:
                    seg_len = ((wx - cx_p) ** 2 + (wy - cy_p) ** 2) ** 0.5
                    n_sub = max(5, min(22, int(seg_len / 14) + 3))
                    for step_i in range(1, n_sub + 1):
                        alpha = step_i / float(n_sub)
                        nx = cx_p + (wx - cx_p) * alpha
                        ny = cy_p + (wy - cy_p) * alpha
                        page.mouse.move(nx, ny)
                        _hud_update_cursor(page, nx, ny, drawing=True)
                        page.wait_for_timeout(14)
                    cx_p, cy_p = wx, wy
                page.mouse.up()
                _hud_update_cursor(page, cx_p, cy_p, drawing=False, click_ripple=True)
                page.wait_for_timeout(420)

            def _parse_xy_str(raw_target: str) -> tuple[float, float] | None:
                m = re.match(r"^@?\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?$", raw_target.strip())
                return (float(m.group(1)), float(m.group(2))) if m else None

            if fn == "mouse_stroke":
                pts: list[tuple[float, float]] = []
                if len(args) == 1 and isinstance(args[0], (list, tuple)):
                    seq = args[0]
                    if seq and isinstance(seq[0], (list, tuple)):
                        pts = [(float(p[0]), float(p[1])) for p in seq if len(p) >= 2]
                    else:
                        flat = [float(v) for v in seq]
                        pts = [(flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2)]
                elif args and isinstance(args[0], (list, tuple)):
                    pts = [(float(p[0]), float(p[1])) for p in args if isinstance(p, (list, tuple)) and len(p) >= 2]
                else:
                    flat_nums = [float(v) for v in args]
                    pts = [(flat_nums[i], flat_nums[i + 1]) for i in range(0, len(flat_nums) - 1, 2)]
                if len(pts) < 2:
                    raise ValueError("mouse_stroke requires at least 2 (x, y) waypoints (4 numbers).")
                _smooth_stroke(pts)
                return False, "", ""

            if fn in ("mouse_drag", "mouse_drag_and_drop"):
                _smooth_drag(float(args[0]), float(args[1]), float(args[2]), float(args[3]))
                return False, "", ""

            if fn == "drag_and_drop":
                src_raw = str(args[0] if len(args) > 0 else kwargs.get("from_bid", ""))
                dst_raw = str(args[1] if len(args) > 1 else kwargs.get("to_bid", ""))
                src_xy = _parse_xy_str(src_raw)
                dst_xy = _parse_xy_str(dst_raw)
                src_loc = None if src_xy else page.locator(f'[data-skydive-bid="{src_raw}"]').first
                dst_loc = None if dst_xy else page.locator(f'[data-skydive-bid="{dst_raw}"]').first
                if src_loc is not None and src_loc.count() == 0:
                    raise ValueError(f"Drag source bid [{src_raw}] not found on current page.")
                if dst_loc is not None and dst_loc.count() == 0:
                    raise ValueError(f"Drag destination bid [{dst_raw}] not found on current page.")

                def _center_of(loc_obj: Any, fallback_xy: tuple[float, float] | None) -> tuple[float, float]:
                    if fallback_xy is not None:
                        return fallback_xy
                    loc_obj.scroll_into_view_if_needed(timeout=3000)
                    bb = loc_obj.bounding_box(timeout=3000)
                    if not bb:
                        raise ValueError("Could not resolve bounding box for drag endpoint.")
                    return (bb["x"] + bb["width"] / 2.0, bb["y"] + bb["height"] / 2.0)

                fx, fy = _center_of(src_loc, src_xy)
                tx, ty = _center_of(dst_loc, dst_xy)
                if src_loc is not None and dst_loc is not None:
                    try:
                        src_loc.drag_to(dst_loc, timeout=4500)
                        page.wait_for_timeout(350)
                    except Exception:
                        pass
                    # If source remained stationary (pointer-event board rather than HTML5 DataTransfer), run smooth pointer drag
                    still_same = False
                    try:
                        if src_loc.count() > 0:
                            bb2 = src_loc.bounding_box(timeout=1000)
                            if bb2:
                                cx2, cy2 = bb2["x"] + bb2["width"] / 2.0, bb2["y"] + bb2["height"] / 2.0
                                still_same = abs(cx2 - fx) < 5.0 and abs(cy2 - fy) < 5.0
                    except Exception:
                        still_same = False
                    if still_same:
                        _smooth_drag(fx, fy, tx, ty)
                        # Final fallback for synthetic HTML5 DataTransfer drop handlers in headless Chromium
                        try:
                            if src_loc.count() > 0 and dst_loc.count() > 0:
                                bb3 = src_loc.bounding_box(timeout=800)
                                if bb3 and abs((bb3["x"] + bb3["width"] / 2.0) - fx) < 5.0:
                                    page.evaluate(
                                        """([sBid, dBid]) => {
                                            const s = document.querySelector(`[data-skydive-bid="${sBid}"]`);
                                            const d = document.querySelector(`[data-skydive-bid="${dBid}"]`);
                                            if (!s || !d) return;
                                            const dt = new DataTransfer();
                                            s.dispatchEvent(new DragEvent('dragstart', {bubbles: true, cancelable: true, dataTransfer: dt}));
                                            d.dispatchEvent(new DragEvent('dragenter', {bubbles: true, cancelable: true, dataTransfer: dt}));
                                            d.dispatchEvent(new DragEvent('dragover', {bubbles: true, cancelable: true, dataTransfer: dt}));
                                            d.dispatchEvent(new DragEvent('drop', {bubbles: true, cancelable: true, dataTransfer: dt}));
                                            s.dispatchEvent(new DragEvent('dragend', {bubbles: true, cancelable: true, dataTransfer: dt}));
                                        }""",
                                        [src_raw, dst_raw],
                                    )
                                    page.wait_for_timeout(400)
                        except Exception:
                            pass
                else:
                    _smooth_drag(fx, fy, tx, ty)
                return False, "", ""

            if fn == "mouse_click":
                x = float(args[0])
                y = float(args[1])
                _hud_glide_to(page, x, y, steps=7)
                _hud_update_cursor(page, x, y, click_ripple=True)
                page.mouse.click(x, y)
                page.wait_for_timeout(550)
                return False, "", ""

            if fn == "mouse_dblclick":
                x = float(args[0])
                y = float(args[1])
                _hud_glide_to(page, x, y, steps=7)
                _hud_update_cursor(page, x, y, click_ripple=True)
                page.mouse.dblclick(x, y)
                page.wait_for_timeout(500)
                return False, "", ""

            if fn == "mouse_move":
                mx, my = float(args[0]), float(args[1])
                _hud_glide_to(page, mx, my, steps=6)
                page.mouse.move(mx, my)
                page.wait_for_timeout(250)
                return False, "", ""

            if fn == "mouse_down":
                if len(args) >= 2:
                    page.mouse.move(float(args[0]), float(args[1]))
                page.mouse.down()
                return False, "", ""

            if fn == "mouse_up":
                if len(args) >= 2:
                    page.mouse.move(float(args[0]), float(args[1]))
                page.mouse.up()
                return False, "", ""

            if fn == "keyboard_press":
                key = str(args[0] if args else kwargs.get("key", "Enter"))
                page.keyboard.press(key)
                page.wait_for_timeout(500)
                return False, "", ""

            if fn in ("keyboard_type", "keyboard_insert_text"):
                txt = str(args[0] if args else kwargs.get("text", ""))
                page.keyboard.type(txt, delay=15)
                page.wait_for_timeout(350)
                return False, "", ""

            # Element-targeted actions (bid-based)
            bid = str(args[0]) if args else str(kwargs.get("bid", ""))
            loc = page.locator(f'[data-skydive-bid="{bid}"]').first
            if loc.count() == 0:
                raise ValueError(f"Element bid [{bid}] not found on current page.")

            if fn == "scroll_element":
                dy = float(args[1]) if len(args) > 1 else float(kwargs.get("delta_y", 500))
                loc.evaluate(
                    """(el, dy) => {
                        let cur = el;
                        while (cur && cur !== document.body) {
                            if (cur.scrollHeight > cur.clientHeight + 8) {
                                cur.scrollBy(0, dy);
                                return;
                            }
                            cur = cur.parentElement;
                        }
                        window.scrollBy(0, dy);
                    }""",
                    dy,
                )
                page.wait_for_timeout(450)
                return False, "", ""

            if fn == "click":
                ep = (obs.get("extra_element_properties") or {}).get(bid)
                if self.show_virtual_cursor and ep and ep.get("bbox"):
                    bx, by, bw, bh = ep["bbox"]
                    _hud_glide_to(page, bx + bw / 2.0, by + bh / 2.0, steps=7)
                    _hud_update_cursor(page, bx + bw / 2.0, by + bh / 2.0, click_ripple=True)
                try:
                    loc.scroll_into_view_if_needed(timeout=4000)
                    loc.click(timeout=6000)
                except Exception:
                    # Fallback for covered/custom React widgets: click bbox center or DOM click
                    if ep and ep.get("bbox"):
                        bx, by, bw, bh = ep["bbox"]
                        page.mouse.click(bx + bw / 2.0, by + bh / 2.0)
                    else:
                        loc.evaluate("el => el.click()")
                page.wait_for_timeout(650)
                return False, "", ""

            if fn == "dblclick":
                loc.scroll_into_view_if_needed(timeout=4000)
                loc.dblclick(timeout=6000)
                page.wait_for_timeout(500)
                return False, "", ""

            if fn == "hover":
                loc.scroll_into_view_if_needed(timeout=4000)
                loc.hover(timeout=5000)
                page.wait_for_timeout(350)
                return False, "", ""

            if fn == "focus":
                loc.scroll_into_view_if_needed(timeout=4000)
                loc.focus(timeout=5000)
                page.wait_for_timeout(200)
                return False, "", ""

            if fn == "clear":
                loc.scroll_into_view_if_needed(timeout=4000)
                loc.click(timeout=5000)
                loc.fill("", timeout=5000)
                page.wait_for_timeout(250)
                return False, "", ""

            is_file_input = False
            if fn in ("fill", "upload_file"):
                try:
                    is_file_input = bool(
                        loc.evaluate("el => el.tagName === 'INPUT' && (el.type || '').toLowerCase() === 'file'")
                    )
                except Exception:
                    is_file_input = False

            if fn == "upload_file" or (fn == "fill" and is_file_input):
                raw_name = args[1] if len(args) > 1 else kwargs.get("file", kwargs.get("value", "sample.txt"))
                names = raw_name if isinstance(raw_name, (list, tuple)) else [raw_name]
                files = [str(make_sandbox_upload_file(upload_sandbox, str(n))) for n in names]
                if is_file_input:
                    loc.set_input_files(files, timeout=6000)
                else:
                    with page.expect_file_chooser(timeout=6000) as fc_info:
                        loc.click(timeout=5000)
                    fc_info.value.set_files(files)
                page.wait_for_timeout(500)
                return False, "", ""

            if fn == "fill":
                val = str(args[1] if len(args) > 1 else kwargs.get("value", ""))
                # Normalize MM/DD/YYYY or YYYY/MM/DD to ISO YYYY-MM-DD when targeting HTML5 <input type="date">
                try:
                    is_date_input = bool(
                        loc.evaluate("el => el.tagName === 'INPUT' && (el.type || '').toLowerCase() === 'date'")
                    )
                    if is_date_input:
                        m_mdy = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$", val.strip())
                        m_ymd = re.match(r"^(\d{4})/(\d{1,2})/(\d{1,2})$", val.strip())
                        if m_mdy:
                            val = f"{int(m_mdy.group(3)):04d}-{int(m_mdy.group(1)):02d}-{int(m_mdy.group(2)):02d}"
                        elif m_ymd:
                            val = f"{int(m_ymd.group(1)):04d}-{int(m_ymd.group(2)):02d}-{int(m_ymd.group(3)):02d}"
                except Exception:
                    pass
                loc.scroll_into_view_if_needed(timeout=4000)
                try:
                    loc.fill(val, timeout=6000)
                except Exception:
                    loc.click(timeout=5000)
                    page.keyboard.press("Meta+a" if os.uname().sysname == "Darwin" else "Control+a")
                    page.keyboard.type(val, delay=15)
                page.wait_for_timeout(450)
                return False, "", ""

            if fn == "select_option":
                opt = str(args[1] if len(args) > 1 else kwargs.get("options", ""))
                loc.scroll_into_view_if_needed(timeout=4000)
                try:
                    loc.select_option(label=opt, timeout=5000)
                except Exception:
                    try:
                        loc.select_option(value=opt, timeout=3000)
                    except Exception:
                        # Fuzzy case-insensitive option label match
                        matched = loc.evaluate(
                            """(el, target) => {
                                const t = target.toLowerCase();
                                for (const o of el.options || []) {
                                    if ((o.text || '').toLowerCase().includes(t) || (o.value || '').toLowerCase() === t) {
                                        el.value = o.value;
                                        el.dispatchEvent(new Event('change', {bubbles: true}));
                                        return true;
                                    }
                                }
                                return false;
                            }""",
                            opt,
                        )
                        if not matched:
                            raise ValueError(f"Option {opt!r} not found in select [{bid}]")
                page.wait_for_timeout(450)
                return False, "", ""

            if fn == "press":
                key_comb = str(args[1] if len(args) > 1 else kwargs.get("key_comb", "Enter"))
                loc.scroll_into_view_if_needed(timeout=4000)
                loc.press(key_comb, timeout=5000)
                page.wait_for_timeout(600)
                return False, "", ""

            raise ValueError(f"Unsupported live-browser action: {fn!r}")

        try:
            with sync_playwright() as p:
                launch_kwargs: dict[str, Any] = {
                    "headless": self.headless,
                    "args": ["--no-sandbox", "--disable-dev-shm-usage"],
                }
                if self.proxy_url:
                    launch_kwargs["proxy"] = {
                        "server": self.proxy_url,
                        "bypass": "127.0.0.1,localhost",
                    }

                browser: Any = None
                context: Any = None
                attached_cdp = False
                if self.cdp_url:
                    browser = p.chromium.connect_over_cdp(self.cdp_url)
                    attached_cdp = True
                    context = browser.contexts[0] if browser.contexts else browser.new_context(
                        viewport={"width": self.viewport_width, "height": self.viewport_height}
                    )
                else:
                    matched_ua = (
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
                    )
                    ctx_kwargs: dict[str, Any] = {
                        "viewport": {"width": self.viewport_width, "height": self.viewport_height},
                        "user_agent": matched_ua,
                        "locale": "en-US",
                        "timezone_id": "America/Los_Angeles",
                        "ignore_https_errors": True,
                    }
                    if self.record_video_dir:
                        Path(self.record_video_dir).mkdir(parents=True, exist_ok=True)
                        ctx_kwargs["record_video_dir"] = self.record_video_dir
                        ctx_kwargs["record_video_size"] = {
                            "width": self.viewport_width,
                            "height": self.viewport_height,
                        }
                    if self.user_data_dir and not self.record_video_dir:
                        try:
                            Path(self.user_data_dir).mkdir(parents=True, exist_ok=True)
                            context = p.chromium.launch_persistent_context(
                                self.user_data_dir,
                                **launch_kwargs,
                                **ctx_kwargs,
                            )
                        except Exception:
                            context = None
                    if context is None:
                        browser = p.chromium.launch(**launch_kwargs)
                        ver = browser.version or "134.0.0.0"
                        ctx_kwargs["user_agent"] = (
                            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                            f"AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{ver} Safari/537.36"
                        )
                        context = browser.new_context(**ctx_kwargs)

                def _record_url(u: str) -> None:
                    if u and u != "about:blank" and (not visited_urls or visited_urls[-1] != u):
                        visited_urls.append(u)

                def _attach_nav_tracker(p_obj: Any) -> None:
                    def _on_nav(frame: Any) -> None:
                        try:
                            if frame == p_obj.main_frame:
                                _record_url(frame.url)
                        except Exception:
                            pass

                    p_obj.on("framenavigated", _on_nav)

                def _on_new_page(new_p: Any) -> None:
                    nonlocal active_idx
                    if new_p not in pages:
                        pages.append(new_p)
                        active_idx = len(pages) - 1
                        _attach_nav_tracker(new_p)

                context.on("page", _on_new_page)

                first_page = context.pages[0] if (self.user_data_dir and not attached_cdp and context.pages) else context.new_page()
                if first_page not in pages:
                    pages.append(first_page)
                    _attach_nav_tracker(first_page)
                active_idx = pages.index(first_page)

                if self.initial_url and self.initial_url != "about:blank":
                    try:
                        first_page.goto(self.initial_url, wait_until="domcontentloaded", timeout=25000)
                        first_page.wait_for_timeout(700)
                    except Exception as exc:
                        last_error = f"Initial navigation error: {exc}"

                def _is_cancelled() -> bool:
                    try:
                        return bool(callable(cancel_check) and cancel_check())
                    except Exception:
                        return False

                def _emit_cb(ev_type: str, payload: dict[str, Any]) -> None:
                    if callable(on_event):
                        try:
                            on_event(ev_type, payload)
                        except Exception:
                            pass

                wall_budget_hit = False
                cancelled_hit = False
                for step_num in range(1, step_limit + 1):
                    if _is_cancelled():
                        cancelled_hit = True
                        break
                    if max_wall_seconds and (time.perf_counter() - t0) > max_wall_seconds:
                        wall_budget_hit = True
                        break
                    page = _prune_pages()
                    obs, shot_img, cap_det, cap_reason = _capture_observation(page)
                    _record_url(str(obs.get("url") or ""))
                    if cap_det:
                        captcha_ever_detected = True
                        if not captcha_reason_ever:
                            captcha_reason_ever = cap_reason
                    if shot_img is not None:
                        b64_frame = _encode_screenshot_b64(shot_img)
                        screenshots_b64.append(b64_frame)
                        _emit_cb(
                            "observation",
                            {
                                "step": step_num,
                                "url": str(obs.get("url") or ""),
                                "jpeg_b64": b64_frame,
                                "width": shot_img.width,
                                "height": shot_img.height,
                            },
                        )

                    if _is_cancelled():
                        cancelled_hit = True
                        break

                    # Clear one-shot extracted text after feeding it into this observation
                    pending_page_text = ""

                    _hud_set_status(page, f"MiniSkydive RUA · Step {step_num}/{step_limit} · Reasoning...", "#38bdf8")
                    action_str, info = agent.act(obs)
                    if _is_cancelled():
                        cancelled_hit = True
                        break
                    last_trace = agent.traces[-1] if agent.traces else None
                    brain_tag = str(info.get("brain", "S1"))
                    act_short = action_str.replace("\n", " ; ")[:68]
                    badge_col = "#a855f7" if "S2" in brain_tag else "#22c55e"
                    _hud_set_status(page, f"[{brain_tag}] Step {step_num}: {act_short}", badge_col)
                    _emit_cb(
                        "step_action",
                        {
                            "step": step_num,
                            "brain": brain_tag,
                            "url": str(obs.get("url") or ""),
                            "action": action_str,
                            "thought": (last_trace.thought if last_trace else "")[:300],
                            "s2_verdict": str(info.get("s2_verdict") or ""),
                        },
                    )
                    steps_log.append(
                        f"Step {step_num} [{brain_tag}] URL={obs['url']} | "
                        f"Action: {action_str.replace(chr(10), ' ; ')} | "
                        f"Thought: {(last_trace.thought if last_trace else '')[:220]}"
                    )

                    # Execute action(s) sequentially
                    last_error = ""
                    terminated = False
                    sub_calls = [c.strip() for c in action_str.splitlines() if c.strip()]
                    for sub_idx, sub_call in enumerate(sub_calls):
                        if _is_cancelled():
                            cancelled_hit = True
                            break
                        page = _prune_pages()
                        pre_url = page.url or ""
                        pre_dialogs = 0
                        if len(sub_calls) > 1:
                            try:
                                pre_dialogs = int(
                                    page.evaluate(
                                        """() => Array.from(document.querySelectorAll('dialog,[role="dialog"],[role="alertdialog"]'))
                                            .filter(el => {
                                                const s = window.getComputedStyle(el);
                                                const r = el.getBoundingClientRect();
                                                return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 10 && r.height > 10;
                                            }).length"""
                                    )
                                    or 0
                                )
                            except Exception:
                                pre_dialogs = 0
                        try:
                            is_term, term_text, extracted = _execute_single_action(page, sub_call, obs)
                            if extracted:
                                pending_page_text = (
                                    f"{pending_page_text}\n\n{extracted}".strip()
                                    if pending_page_text
                                    else extracted
                                )
                            if is_term:
                                final_result = term_text
                                terminated = True
                                break
                            # If an intermediate action navigated or opened a new dialog/modal, stop batch so agent observes it
                            if sub_idx + 1 < len(sub_calls):
                                cur_page = _prune_pages()
                                post_url = cur_page.url or ""
                                if post_url != pre_url:
                                    break
                                try:
                                    post_dialogs = int(
                                        cur_page.evaluate(
                                            """() => Array.from(document.querySelectorAll('dialog,[role="dialog"],[role="alertdialog"]'))
                                                .filter(el => {
                                                    const s = window.getComputedStyle(el);
                                                    const r = el.getBoundingClientRect();
                                                    return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 10 && r.height > 10;
                                                }).length"""
                                        )
                                        or 0
                                    )
                                    if post_dialogs > pre_dialogs:
                                        break
                                except Exception:
                                    pass
                        except Exception as exc:
                            last_error = f"{sub_call} failed: {type(exc).__name__}: {str(exc)[:240]}"
                            break

                    if terminated:
                        _hud_set_status(page, f"Task Verified & Completed in {step_num} steps!", "#10b981")
                        if self.show_virtual_cursor:
                            page.wait_for_timeout(650)
                        # Capture final visual state for judge verification
                        try:
                            fin_page = _prune_pages()
                            _hud_set_visible(fin_page, False)
                            fin_png = fin_page.screenshot(type="png", timeout=10000)
                            _hud_set_visible(fin_page, True)
                            fin_img = Image.open(io.BytesIO(fin_png)).convert("RGB")
                            fin_b64 = _encode_screenshot_b64(fin_img)
                            screenshots_b64.append(fin_b64)
                            _emit_cb(
                                "observation",
                                {
                                    "step": step_num,
                                    "url": str(fin_page.url or ""),
                                    "jpeg_b64": fin_b64,
                                    "width": fin_img.width,
                                    "height": fin_img.height,
                                    "final": True,
                                },
                            )
                        except Exception:
                            pass
                        break

                if cancelled_hit and not final_result:
                    final_result = "Stopped by user (Esc / voice interrupt)."
                elif not final_result:
                    # Reached step/wall budget without calling send_msg_to_user — summarize verified memory
                    budget = f"wall-clock budget ({max_wall_seconds:.0f}s)" if wall_budget_hit else f"max_steps ({step_limit})"
                    final_result = (
                        f"Reached {budget} without explicit completion. "
                        f"Working memory: {agent.working_memory or '(empty)'}"
                    )

                if attached_cdp:
                    # Never close user's external Chrome when attached via CDP; only close temporary tab if we opened one
                    pass
                elif self.record_video_dir:
                    try:
                        vid = pages[0].video if pages else None
                        context.close()
                        if vid is not None:
                            video_path = str(vid.path())
                    except Exception:
                        try:
                            context.close()
                        except Exception:
                            pass
                    if browser is not None:
                        browser.close()
                elif not self.keep_open_on_finish:
                    try:
                        context.close()
                    except Exception:
                        pass
                    if browser is not None:
                        try:
                            browser.close()
                        except Exception:
                            pass

        except Exception as exc:
            return LiveEpisodeResult(
                task_id=task_id,
                goal=goal,
                final_result=final_result or f"Runner error: {type(exc).__name__}: {exc}",
                steps=steps_log,
                screenshots_b64=screenshots_b64,
                num_steps=len(steps_log),
                duration_seconds=round(time.perf_counter() - t0, 2),
                captcha_detected=captcha_ever_detected,
                captcha_reason=captcha_reason_ever,
                s2_calls=agent.s2_calls,
                total_prompt_tokens=agent.total_prompt_tokens,
                total_completion_tokens=agent.total_completion_tokens,
                video_path=video_path,
                error=f"{type(exc).__name__}: {exc}",
                visited_urls=visited_urls,
            )
        finally:
            agent.close()
            import shutil

            shutil.rmtree(upload_sandbox, ignore_errors=True)

        return LiveEpisodeResult(
            task_id=task_id,
            goal=goal,
            final_result=final_result,
            steps=steps_log,
            screenshots_b64=screenshots_b64,
            num_steps=len(steps_log),
            duration_seconds=round(time.perf_counter() - t0, 2),
            captcha_detected=captcha_ever_detected,
            captcha_reason=captcha_reason_ever,
            s2_calls=agent.s2_calls,
            total_prompt_tokens=agent.total_prompt_tokens,
            total_completion_tokens=agent.total_completion_tokens,
            video_path=video_path,
            step_traces=[
                {
                    "step": t.step,
                    "url": t.url,
                    "action": t.action,
                    "thought": t.thought,
                    "memory": t.memory,
                    "brain": t.brain,
                    "s2_verdict": t.s2_verdict,
                    "elapsed_ms": t.elapsed_ms,
                }
                for t in agent.traces
            ],
            visited_urls=visited_urls,
        )
