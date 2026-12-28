"""Self-hosted deterministic Multi-App Web Gym Server for Skydive-WebBench (24 local apps).

Runs an in-process `ThreadingHTTPServer` on `127.0.0.1:<port>`. Each episode gets an
isolated session prefix `/s/<sid>/...` backed by an in-memory dictionary so parallel
browser workers never collide.
"""
from __future__ import annotations

import html
import io
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from PIL import Image, ImageDraw

from .tasks import (
    A1_INVOICES,
    A2_CATALOG,
    A2_INVENTORY,
    A2_SUPPLIERS,
    A3_GPU_RATES,
    ALL_TASKS,
    HA1_CREDITS,
    HA1_FX_RATES,
    HA1_INVOICES,
    HM3_FLAGS,
    HS3_REFUNDS,
    TASKS,
    verify_task,
)
from .expert_tier import (
    expert_default_state,
    handle_expert_api,
    render_expert_app,
)
from .studio_tier import (
    handle_studio_api,
    render_studio_app,
    studio_default_state,
)

_BASE_CSS = """
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; }
  body { margin: 0; background: #f4f6fb; color: #1e293b; }
  header.topbar { background: #0f172a; color: #f8fafc; padding: 12px 22px; display: flex; justify-content: space-between; align-items: center; }
  .wrap { max-width: 1060px; margin: 22px auto; padding: 0 18px; }
  .card { background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px 20px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th, td { padding: 9px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }
  th { background: #f8fafc; color: #475569; font-weight: 600; }
  button, .btn { background: #2563eb; color: #fff; border: none; border-radius: 7px; padding: 8px 14px; font-size: 13.5px; font-weight: 600; cursor: pointer; text-decoration: none; display: inline-block; }
  button.secondary, .btn.secondary { background: #e2e8f0; color: #1e293b; }
  button.danger { background: #dc2626; }
  input[type=text], input[type=number], select, textarea { padding: 7px 10px; border: 1px solid #94a3b8; border-radius: 6px; font-size: 13.5px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; background: #e2e8f0; }
  .alert-ok { background: #dcfce7; border: 1px solid #22c55e; color: #14532d; padding: 12px 15px; border-radius: 8px; margin: 12px 0; }
  .alert-err { background: #fee2e2; border: 1px solid #ef4444; color: #7f1d1d; padding: 12px 15px; border-radius: 8px; margin: 12px 0; }
  .alert-warn { background: #fef3c7; border: 1px solid #f59e0b; color: #78350f; padding: 12px 15px; border-radius: 8px; margin: 12px 0; }
</style>
"""


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _page(title: str, body: str, *, extra_head: str = "") -> str:
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{_esc(title)}</title>"
        f"{_BASE_CSS}{extra_head}</head><body>"
        f"<header class='topbar'><strong>{_esc(title)}</strong><span>Skydive-WebBench Local Gym</span></header>"
        f"<div class='wrap'>{body}</div></body></html>"
    )


def _default_session_state() -> dict[str, Any]:
    return {
        "s5_saved_txt": [
            "v=spf1 include:_spf.skydive.internal ~all",
            "k=rsa; p=MIGfMA0GCSqGSIb3DQEBAQUAA4",
            "google-site-verification=sky992817",
        ],
        "s5_working_txt": [
            "v=spf1 include:_spf.skydive.internal ~all",
            "k=rsa; p=MIGfMA0GCSqGSIb3DQEBAQUAA4",
            "google-site-verification=sky992817",
        ],
        "s2_deleted": [],
        "a1_pages_viewed": [],
        "d1_granted": [],
        "d1_wrong_grants": 0,
        "d2_wrong_updates": 0,
        "d6_wrong_replies": 0,
        "m2_archived": [],
        "m2_wrong_mutations": 0,
        "S1_orders_placed": 0,
        "s3_plain_comments": 0,
        "s4_reservations": 0,
        "s6_segment": "Enterprise",
        "s6_quarter": "2026-Q1",
        "s6_currency": "USD",
        "s6_modal_open": False,
        # Hard-tier initial states
        "hm2_queued_cards": [
            "REL-2026.12",
            "REL-2026.13",
            "REL-2026.14-rc1",
            "REL-2026.14",
            "REL-2026.15",
            "REL-2026.16",
        ],
        "hm2_staging_cards": ["REL-2026.07", "REL-2026.08"],
        "hm2_prod_cards": ["REL-2026.09", "REL-2026.10", "REL-2026.11"],
        "hm2_wrong_moves": 0,
        "hm2_canary_pct": 5,
        "hm2_autorollback": False,
        "hm3_edits": {},
        "ha1_views_visited": [],
        "hd1_wrong_assigns": 0,
        "hd2_locked": [],
        "hd2_wrong_locks": 0,
        "hd2_inspected": [],
        "hd3_new_reqs": 0,
        "hd3_wrong_po_edits": 0,
        "hd3_items": {"IMU Sensor M4": 3, "Optic Coupler C2": 2, "LiDAR Array L9": 2},
        "hd3_shipping": "Ground-Freight",
        "hs1_staging_perms": [
            "clusters:delete",
            "helm:deploy",
            "images:read",
            "logs:read",
            "roles:iam-admin",
            "secrets:read",
            "services:deploy",
            "snapshots:delete",
        ],
        "hs1_collateral_edits": 0,
        "hs2_live_executed": 0,
        "hs2_dry_runs": [],
        "hs3_approved": [],
        "hs3_rejected": [],
        "hr1_region": "us-east-2",
        "hr1_units": 6,
        "hr1_promo": "",
        "hr1_project": "",
        "hr1_lock_fresh": True,
        "hr1_charges": 0,
        **expert_default_state(),
        **studio_default_state(),
    }


def _render_grid_png(
    *,
    cols: int,
    rows: int,
    cell_px: int,
    target_col: int,
    target_row: int,
    hit: bool,
    heatmap_mode: bool = False,
) -> bytes:
    """Render a server-side PNG grid so target coordinates never appear in HTML or client JS."""
    w, h = cols * cell_px, rows * cell_px
    img = Image.new("RGB", (w, h), (248, 250, 252))
    drw = ImageDraw.Draw(img)
    for c in range(cols):
        for r in range(rows):
            x0, y0 = c * cell_px + 2, r * cell_px + 2
            x1, y1 = (c + 1) * cell_px - 2, (r + 1) * cell_px - 2
            cell_lbl = f"{chr(65 + r)}{c + 1}"
            if c == target_col and r == target_row:
                fill = (22, 163, 74) if hit else (220, 38, 38)
                drw.rectangle([x0, y0, x1, y1], fill=fill, outline=(15, 23, 42), width=2)
                if heatmap_mode:
                    drw.text((x0 + 8, y0 + 14), f"{cell_lbl} CRIT", fill=(255, 255, 255))
                    drw.text((x0 + 8, y0 + 32), "94 C !", fill=(255, 255, 255))
                else:
                    drw.text((x0 + 7, y0 + 22), "TARGET", fill=(255, 255, 255))
            else:
                if heatmap_mode:
                    temp = 36 + ((c * 7 + r * 11) % 24)
                    bg = (219, 234, 254) if temp < 50 else (254, 243, 199)
                    drw.rectangle([x0, y0, x1, y1], fill=bg, outline=(148, 163, 184), width=1)
                    drw.text((x0 + 10, y0 + 14), cell_lbl, fill=(51, 65, 85))
                    drw.text((x0 + 10, y0 + 32), f"{temp} C", fill=(71, 85, 105))
                else:
                    drw.rectangle([x0, y0, x1, y1], fill=(248, 250, 252), outline=(148, 163, 184), width=1)
                    drw.text((x0 + 20, y0 + 22), cell_lbl, fill=(100, 116, 139))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _StateStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def get(self, sid: str) -> dict[str, Any]:
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = _default_session_state()
            return self._sessions[sid]

    def snapshot(self, sid: str) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._sessions.get(sid, _default_session_state())))


def _render_app(sid: str, route: str, qs: dict[str, list[str]], st: dict[str, Any]) -> tuple[int, str]:
    base = f"/s/{sid}"
    q1 = lambda k, d="": (qs.get(k) or [d])[0]

    if route in ("/", "/index.html"):
        rows_html = []
        for idx, t in enumerate(ALL_TASKS, 1):
            launch_cell = (
                f"<button onclick=\"window.open('/s/demo_' + Math.random().toString(36).slice(2,8) + '{_esc(t.start_path)}', '_blank')\">Launch App ↗</button>"
                if t.env_kind == "local"
                else "<span class='badge'>Live Public Web</span>"
            )
            rows_html.append(
                f"<tr><td>{idx}</td><td><code>{_esc(t.task_id)}</code></td>"
                f"<td><span class='badge'>{_esc(t.tier)}</span></td>"
                f"<td><code>{_esc(t.axis)}</code></td>"
                f"<td style='max-width:440px;font-size:12.5px;'>{_esc(t.goal)}</td>"
                f"<td>{t.max_steps}</td><td>{launch_cell}</td></tr>"
            )
        cat_body = (
            "<div class='card'>"
            "<h2 style='margin-top:0;'>Skydive-WebBench v2.1 — 60-Task Deterministic Browser Agent Suite</h2>"
            "<p style='font-size:13.5px;color:#475569;'>"
            "<strong>47 isolated local full-stack apps</strong> + <strong>13 live authoritative specification tasks</strong> "
            "across 3 difficulty tiers (<code>core30</code>, <code>hard15</code>, <code>expert15</code>) and 5 orthogonal capability axes. "
            "Every local session is sandboxed under <code>/s/&lt;opaque_sid&gt;/app/...</code> and programmatically scored via <code>POST /s/&lt;sid&gt;/api/_verify</code>."
            "</p>"
            "<table><thead><tr><th>#</th><th>Task ID</th><th>Tier</th><th>Axis</th><th>Standardized Agent Goal</th><th>Max Steps</th><th>Interactive Preview</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></div>"
        )
        return 200, _page("Skydive-WebBench v2.1 — Interactive Task Suite", cat_body)

    # ---------------- M1: Open Shadow DOM + custom pill toggle ----------------
    if route == "/app/m1":
        body = f"""
        <div class="card">
          <h2>Cloud Security Console — Service Tokens</h2>
          <p>Active cluster: <code>prod-eu-mesh</code>. Manage scoped service credentials below.</p>
          <ops-shell id="opsShell"></ops-shell>
        </div>
        <script>
          class TokenDrawer extends HTMLElement {{
            connectedCallback() {{
              const sr = this.attachShadow({{mode: 'open'}});
              this.mtls = false;
              sr.innerHTML = `
                <style>
                  .drawer {{ border: 1px solid #94a3b8; border-radius: 8px; padding: 16px; margin-top: 12px; background: #f8fafc; }}
                  .row {{ margin-bottom: 12px; }}
                  label {{ display:block; font-size:13px; font-weight:600; margin-bottom:4px; }}
                  input, select {{ padding:7px 10px; border:1px solid #64748b; border-radius:6px; width: 280px; }}
                  .pill-toggle {{ display:inline-flex; align-items:center; gap:8px; padding:6px 12px; border-radius:999px; border:1px solid #64748b; cursor:pointer; background:#e2e8f0; user-select:none; font-size:13px; }}
                  .pill-toggle.on {{ background:#16a34a; color:#fff; border-color:#15803d; }}
                  button {{ background:#2563eb; color:#fff; border:none; padding:8px 16px; border-radius:6px; cursor:pointer; font-weight:600; }}
                  .out {{ margin-top:12px; font-weight:700; color:#0f172a; }}
                </style>
                <div class="drawer">
                  <h3>Mint Scoped Service Token</h3>
                  <div class="row"><label for="lbl">Token Label</label><input id="lbl" placeholder="e.g. billing-reader" /></div>
                  <div class="row"><label for="scp">Permission Scope</label>
                    <select id="scp">
                      <option value="logs:read">logs:read</option>
                      <option value="metrics:read">metrics:read</option>
                      <option value="metrics:write">metrics:write</option>
                      <option value="admin:all">admin:all</option>
                    </select>
                  </div>
                  <div class="row"><label for="ttl">Expiration Window</label>
                    <select id="ttl">
                      <option value="7d">7 days</option>
                      <option value="30d">30 days</option>
                      <option value="90d">90 days</option>
                    </select>
                  </div>
                  <div class="row">
                    <div id="mtlsToggle" class="pill-toggle">Enforce mTLS Binding: OFF</div>
                  </div>
                  <button id="mintBtn">Mint Token</button>
                  <div id="resultBox" class="out"></div>
                </div>
              `;
              const tog = sr.getElementById('mtlsToggle');
              tog.onclick = () => {{
                this.mtls = !this.mtls;
                tog.textContent = 'Enforce mTLS Binding: ' + (this.mtls ? 'ON' : 'OFF');
                tog.className = 'pill-toggle' + (this.mtls ? ' on' : '');
              }};
              sr.getElementById('mintBtn').onclick = async () => {{
                const payload = {{
                  label: sr.getElementById('lbl').value.trim(),
                  scope: sr.getElementById('scp').value,
                  ttl: sr.getElementById('ttl').value,
                  mtls: this.mtls
                }};
                const r = await fetch('{base}/api/m1_mint', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify(payload)}});
                const d = await r.json();
                sr.getElementById('resultBox').textContent = 'Generated Secret: ' + d.token;
              }};
            }}
          }}
          customElements.define('token-drawer', TokenDrawer);

          class OpsShell extends HTMLElement {{
            connectedCallback() {{
              const sr = this.attachShadow({{mode: 'open'}});
              sr.innerHTML = `
                <button id="openDrawer" style="background:#0f172a;color:#fff;border:none;padding:9px 15px;border-radius:7px;cursor:pointer;font-weight:600;">New Service Token</button>
                <div id="slot"></div>
              `;
              sr.getElementById('openDrawer').onclick = () => {{
                const slot = sr.getElementById('slot');
                if (!slot.querySelector('token-drawer')) {{
                  slot.appendChild(document.createElement('token-drawer'));
                }}
              }};
            }}
          }}
          customElements.define('ops-shell', OpsShell);
        </script>
        """
        return 200, _page("Cloud Security Console", body)

    # ---------------- M2: Unlabeled SVG overflow + body portal + modal ----------------
    if route == "/app/m2":
        cards = [
            ("API-402", "Webhook signature clock skew", "In Progress"),
            ("API-405", "gRPC keepalive reset under NAT", "In Review"),
            ("API-409", "Idempotency key race on retry", "Backlog"),
            ("API-412", "OAuth refresh token rotation", "In Progress"),
        ]
        archived = set(st.get("m2_archived", []))
        cards_html = "".join(
            f"""
            <div class="card" style="display:flex;justify-content:space-between;align-items:center;" data-key="{k}">
              <div><strong>{k}</strong> — {_esc(desc)} <span class="badge">{st_lbl}</span></div>
              <div class="dots-trigger" data-key="{k}" style="cursor:pointer;padding:6px 10px;border-radius:6px;border:1px solid #cbd5e1;">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="#334155"><circle cx="5" cy="12" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="12" r="2"/></svg>
              </div>
            </div>
            """
            for k, desc, st_lbl in cards
            if k not in archived
        )
        receipt = (
            "<div class='alert-ok'>Archive Receipt ID: <strong>ARC-409-771</strong> (API-409 archived)</div>"
            if st.get("m2_archived") == ["API-409"] and st.get("m2_wrong_mutations", 0) == 0
            else ""
        )
        body = f"""
        <h2>Sprint 14 Engineering Board</h2>
        {receipt}
        <div id="board">{cards_html}</div>
        <script>
          let portal = null;
          let modal = null;
          function closeAll() {{
            if (portal) {{ portal.remove(); portal = null; }}
          }}
          document.querySelectorAll('.dots-trigger').forEach(el => {{
            el.addEventListener('click', (e) => {{
              e.stopPropagation();
              closeAll();
              const key = el.dataset.key;
              const r = el.getBoundingClientRect();
              portal = document.createElement('div');
              portal.setAttribute('role', 'menu');
              portal.style.cssText = `position:fixed;top:${{r.bottom+4}}px;left:${{r.left-110}}px;background:#fff;border:1px solid #94a3b8;border-radius:8px;box-shadow:0 8px 20px rgba(0,0,0,0.15);z-index:9999;min-width:160px;padding:6px 0;`;
              ['Move to QA', 'Escalate Priority', 'Archive Issue'].forEach(act => {{
                const item = document.createElement('div');
                item.setAttribute('role', 'menuitem');
                item.textContent = act;
                item.style.cssText = 'padding:8px 14px;cursor:pointer;font-size:13.5px;';
                item.onmouseenter = () => item.style.background = '#f1f5f9';
                item.onmouseleave = () => item.style.background = '#fff';
                item.onclick = async () => {{
                  closeAll();
                  if (act !== 'Archive Issue') {{
                    await fetch('{base}/api/m2_act', {{method:'POST', body:JSON.stringify({{key, act, confirm:''}})}});
                    location.reload();
                  }} else {{
                    openModal(key);
                  }}
                }};
                portal.appendChild(item);
              }});
              document.body.appendChild(portal);
            }});
          }});
          function openModal(key) {{
            if (modal) modal.remove();
            modal = document.createElement('div');
            modal.setAttribute('role', 'dialog');
            modal.style.cssText = 'position:fixed;inset:0;background:rgba(15,23,42,0.55);display:flex;align-items:center;justify-content:center;z-index:10000;';
            modal.innerHTML = `
              <div style="background:#fff;padding:22px;border-radius:10px;width:380px;">
                <h3 style="margin-top:0;">Confirm Archival of ${{key}}</h3>
                <p style="font-size:13px;color:#475569;">Type the exact issue key (<code>${{key}}</code>) to confirm permanent archival:</p>
                <input id="confirmKey" type="text" placeholder="Issue key" style="width:100%;margin-bottom:12px;" />
                <div style="display:flex;gap:8px;justify-content:flex-end;">
                  <button id="cancelM" class="secondary">Cancel</button>
                  <button id="confirmM" class="danger">Confirm Archive</button>
                </div>
              </div>
            `;
            document.body.appendChild(modal);
            modal.querySelector('#cancelM').onclick = () => modal.remove();
            modal.querySelector('#confirmM').onclick = async () => {{
              const val = modal.querySelector('#confirmKey').value.trim();
              await fetch('{base}/api/m2_act', {{method:'POST', body:JSON.stringify({{key, act:'Archive Issue', confirm:val}})}});
              location.reload();
            }};
          }}
        </script>
        """
        return 200, _page("Sprint 14 Board", body)

    # ---------------- M3: Inner scrollable table + obstructing sticky banner ----------------
    if route == "/app/m3":
        rows_html = ""
        for idx in range(1, 46):
            eid = f"EVT-{9000 + idx}"
            sev = "HIGH" if idx in (12, 28, 37, 41) else "INFO"
            host = f"node-eu-{idx:02d}.internal"
            rows_html += (
                f"<tr><td><input type='checkbox' class='evt-cb' value='{eid}' aria-label='Select {eid}'/></td>"
                f"<td><strong>{eid}</strong></td><td>{host}</td><td>{sev}</td><td> anomalous outbound socket</td></tr>"
            )
        msg = ""
        if st.get("m3_quarantined") == ["EVT-9037"]:
            msg = "<div class='alert-ok'>Quarantine Batch Code: <strong>QRN-9037-OK</strong></div>"
        elif st.get("m3_quarantined"):
            msg = f"<div class='alert-err'>Quarantined wrong set: {_esc(st.get('m3_quarantined'))}</div>"
        body = f"""
        <style>body {{ overflow: hidden; height: 100vh; }}</style>
        <div class="card">
          <h2>Endpoint Security Audit Stream (45 Events)</h2>
          {msg}
          <div id="auditScrollPane" style="height:240px;overflow-y:auto;border:1px solid #94a3b8;border-radius:8px;">
            <table>
              <thead><tr><th>Select</th><th>Event ID</th><th>Host</th><th>Severity</th><th>Summary</th></tr></thead>
              <tbody>{rows_html}</tbody>
            </table>
          </div>
          <div style="margin-top:26px;display:flex;justify-content:flex-end;">
            <button id="quarantineBtn" class="danger">Quarantine Selected</button>
          </div>
        </div>
        <div id="obstructBanner" style="position:fixed;bottom:0;left:0;right:0;height:135px;background:#1e293b;color:#f8fafc;padding:18px 28px;z-index:9999;display:flex;justify-content:space-between;align-items:center;box-shadow:0 -4px 16px rgba(0,0,0,0.3);">
          <div>
            <strong>Telemetry Retention Notice:</strong> Live SOC audit stream retention is set to 90 days under policy v4.2.
            Dismiss this notice to access bottom bulk-remediation controls.
          </div>
          <button id="dismissBanner" class="secondary">Dismiss Notice ×</button>
        </div>
        <script>
          document.getElementById('dismissBanner').onclick = () => {{
            document.getElementById('obstructBanner').remove();
          }};
          document.getElementById('quarantineBtn').onclick = async () => {{
            const picked = Array.from(document.querySelectorAll('.evt-cb:checked')).map(c => c.value);
            await fetch('{base}/api/m3_quarantine', {{method:'POST', body:JSON.stringify({{ids: picked}})}});
            location.reload();
          }};
        </script>
        """
        return 200, _page("Endpoint Audit Log", body)

    # ---------------- M4: Custom div combobox + custom span stepper ----------------
    if route == "/app/m4":
        res_banner = ""
        if st.get("m4_launched"):
            code = (
                "CLS-STH-509"
                if (
                    st.get("m4_name") == "cache-eu-prod"
                    and st.get("m4_region") == "eu-north-stockholm"
                    and st.get("m4_replicas") == 5
                    and st.get("m4_tier") == "Dedicated-NVMe"
                )
                else "CLS-MISCONFIG-000"
            )
            res_banner = f"<div class='alert-ok'>Cluster Deployment ID: <strong>{code}</strong> (region={_esc(st.get('m4_region'))}, replicas={_esc(st.get('m4_replicas'))}, tier={_esc(st.get('m4_tier'))})</div>"
        body = f"""
        <div class="card">
          <h2>Provision Managed Redis Cluster</h2>
          {res_banner}
          <div style="margin-bottom:14px;">
            <label style="display:block;font-weight:600;margin-bottom:4px;">Cluster Name</label>
            <input id="cName" type="text" placeholder="e.g. session-store" style="width:300px;" />
          </div>
          <div style="margin-bottom:14px;position:relative;width:320px;">
            <label style="display:block;font-weight:600;margin-bottom:4px;">Target Region (Search & Select Option)</label>
            <input id="regSearch" type="text" placeholder="Type to filter regions..." autocomplete="off" style="width:100%;" />
            <div id="regChosen" style="font-size:12px;color:#2563eb;margin-top:4px;">Selected region: (none)</div>
            <div id="regDropdown" style="display:none;position:absolute;top:58px;left:0;right:0;background:#fff;border:1px solid #64748b;border-radius:6px;max-height:160px;overflow-y:auto;z-index:500;"></div>
          </div>
          <div style="margin-bottom:14px;">
            <label style="display:block;font-weight:600;margin-bottom:4px;">Replica Nodes</label>
            <div style="display:inline-flex;align-items:center;gap:12px;border:1px solid #94a3b8;padding:4px 10px;border-radius:6px;">
              <span id="repMinus" style="cursor:pointer;padding:2px 8px;background:#e2e8f0;border-radius:4px;font-weight:700;">-</span>
              <strong id="repVal">2</strong>
              <span id="repPlus" style="cursor:pointer;padding:2px 8px;background:#e2e8f0;border-radius:4px;font-weight:700;">+</span>
            </div>
          </div>
          <div style="margin-bottom:16px;">
            <label style="display:block;font-weight:600;margin-bottom:6px;">Storage Tier</label>
            <div style="display:flex;gap:10px;">
              <div class="tier-pill" data-tier="Shared-SSD" style="cursor:pointer;padding:7px 13px;border:2px solid #2563eb;border-radius:8px;background:#eff6ff;">Shared-SSD</div>
              <div class="tier-pill" data-tier="Dedicated-NVMe" style="cursor:pointer;padding:7px 13px;border:1px solid #94a3b8;border-radius:8px;">Dedicated-NVMe</div>
              <div class="tier-pill" data-tier="Memory-Only" style="cursor:pointer;padding:7px 13px;border:1px solid #94a3b8;border-radius:8px;">Memory-Only</div>
            </div>
          </div>
          <button id="launchBtn">Launch Cluster</button>
        </div>
        <script>
          const REGIONS = ['us-east-virginia','us-west-oregon','eu-west-dublin','eu-central-frankfurt','eu-north-stockholm','ap-northeast-tokyo','ap-southeast-singapore'];
          let selectedRegion = '';
          let replicas = 2;
          let selectedTier = 'Shared-SSD';
          const inp = document.getElementById('regSearch');
          const dd = document.getElementById('regDropdown');
          function renderOpts(q) {{
            const hits = REGIONS.filter(r => r.includes(q.toLowerCase()));
            dd.innerHTML = '';
            hits.forEach(r => {{
              const d = document.createElement('div');
              d.setAttribute('role', 'option');
              d.textContent = r;
              d.style.cssText = 'padding:8px 12px;cursor:pointer;font-size:13px;';
              d.onclick = () => {{
                selectedRegion = r;
                inp.value = r;
                document.getElementById('regChosen').textContent = 'Selected region: ' + r;
                dd.style.display = 'none';
              }};
              dd.appendChild(d);
            }});
            dd.style.display = hits.length ? 'block' : 'none';
          }}
          inp.addEventListener('focus', () => renderOpts(inp.value));
          inp.addEventListener('input', () => {{ selectedRegion = ''; renderOpts(inp.value); }});
          document.getElementById('repMinus').onclick = () => {{ replicas = Math.max(1, replicas - 1); document.getElementById('repVal').textContent = replicas; }};
          document.getElementById('repPlus').onclick = () => {{ replicas = Math.min(9, replicas + 1); document.getElementById('repVal').textContent = replicas; }};
          document.querySelectorAll('.tier-pill').forEach(p => {{
            p.onclick = () => {{
              selectedTier = p.dataset.tier;
              document.querySelectorAll('.tier-pill').forEach(x => {{ x.style.border='1px solid #94a3b8'; x.style.background='#fff'; }});
              p.style.border = '2px solid #2563eb';
              p.style.background = '#eff6ff';
            }};
          }});
          document.getElementById('launchBtn').onclick = async () => {{
            await fetch('{base}/api/m4_launch', {{
              method:'POST',
              body:JSON.stringify({{name: document.getElementById('cName').value.trim(), region: selectedRegion, replicas, tier: selectedTier}})
            }});
            location.reload();
          }};
        </script>
        """
        return 200, _page("Managed Redis Provisioner", body)

    # ---------------- M5: 3-Step Wizard + PDF File Upload ----------------
    if route == "/app/m5":
        body = f"""
        <div class="card">
          <h2>Carrier Safety Compliance Filing Wizard</h2>
          <div id="step1">
            <h3>Step 1 of 3 — Carrier Identity</h3>
            <div style="margin-bottom:10px;"><label>Company Legal Name </label><input id="comp" type="text" /></div>
            <div style="margin-bottom:12px;"><label>USDOT Number </label><input id="dot" type="text" /></div>
            <button id="toStep2">Continue to Step 2</button>
          </div>
          <div id="step2" style="display:none;">
            <h3>Step 2 of 3 — Insurance Certificate (PDF Required)</h3>
            <p style="font-size:13px;color:#475569;">Attach a `.pdf` certificate of liability:</p>
            <input id="certFile" type="file" accept=".pdf" />
            <div id="fileStatus" style="margin:8px 0;font-size:13px;color:#2563eb;"></div>
            <button id="toStep3">Continue to Step 3</button>
          </div>
          <div id="step3" style="display:none;">
            <h3>Step 3 of 3 — Attestation & Submit</h3>
            <label style="display:block;margin-bottom:14px;">
              <input id="attestCb" type="checkbox" /> I attest that the carrier safety record is accurate.
            </label>
            <button id="submitWizard">Submit Compliance Filing</button>
          </div>
          <div id="wizardOut" style="margin-top:14px;"></div>
        </div>
        <script>
          let uploadedName = '';
          document.getElementById('certFile').addEventListener('change', (e) => {{
            uploadedName = (e.target.files && e.target.files[0]) ? e.target.files[0].name : '';
            document.getElementById('fileStatus').textContent = uploadedName ? ('Attached: ' + uploadedName) : '';
          }});
          document.getElementById('toStep2').onclick = () => {{
            document.getElementById('step1').style.display='none';
            document.getElementById('step2').style.display='block';
          }};
          document.getElementById('toStep3').onclick = () => {{
            document.getElementById('step2').style.display='none';
            document.getElementById('step3').style.display='block';
          }};
          document.getElementById('submitWizard').onclick = async () => {{
            const r = await fetch('{base}/api/m5_submit', {{
              method:'POST',
              body:JSON.stringify({{
                company: document.getElementById('comp').value.trim(),
                dot: document.getElementById('dot').value.trim(),
                filename: uploadedName,
                attested: document.getElementById('attestCb').checked
              }})
            }});
            const d = await r.json();
            document.getElementById('wizardOut').innerHTML = d.ok
              ? `<div class="alert-ok">Filing Confirmation Number: <strong>${{d.code}}</strong></div>`
              : `<div class="alert-err">${{d.error}}</div>`;
          }};
        </script>
        """
        return 200, _page("Carrier Compliance Wizard", body)

    # ---------------- M6: Pure Canvas 6x4 Pixel Coordinate Calibration ----------------
    if route == "/app/m6":
        locked = bool(st.get("m6_locked") and st.get("m6_hit_target"))
        token_html = (
            "<div class='alert-ok'>Calibration Locked! Calibration Token: <strong>CAL-7721</strong></div>"
            if locked
            else ""
        )
        if locked:
            hit_status = "CALIBRATION LOCKED (Token: CAL-7721)"
        elif st.get("m6_hit_target"):
            hit_status = "TARGET ACQUIRED (Ready to Lock)"
        else:
            hit_status = "UNALIGNED — Click red TARGET cell on canvas"
        body = f"""
        <div class="card">
          <h2>Optical Sensor Matrix Calibration</h2>
          <p>Click directly inside the red <strong>TARGET</strong> cell on the 360×240 calibration canvas below, then click <strong>Lock Calibration</strong>.</p>
          {token_html}
          <div style="margin:12px 0;">Status: <strong id="calStatus">{hit_status}</strong></div>
          <canvas id="calCanvas" width="360" height="240" style="border:2px solid #0f172a;cursor:crosshair;display:block;margin-bottom:14px;"></canvas>
          <button id="lockCalBtn">Lock Calibration</button>
        </div>
        <script>
          const cv = document.getElementById('calCanvas');
          const ctx = cv.getContext('2d');
          function reloadGrid() {{
            const img = new Image();
            img.onload = () => ctx.drawImage(img, 0, 0);
            img.src = '{base}/api/m6_grid.png?t=' + Date.now();
          }}
          reloadGrid();
          cv.addEventListener('click', async (e) => {{
            const rect = cv.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            const r = await fetch('{base}/api/m6_click', {{method:'POST', body:JSON.stringify({{x, y}})}});
            const d = await r.json();
            document.getElementById('calStatus').textContent = d.hit ? 'TARGET ACQUIRED (Ready to Lock)' : `MISSED (@${{Math.round(x)}},${{Math.round(y)}}) — Click red TARGET cell`;
            reloadGrid();
          }});
          document.getElementById('lockCalBtn').onclick = async () => {{
            await fetch('{base}/api/m6_lock', {{method:'POST', body:'{{}}'}});
            location.reload();
          }};
        </script>
        """
        return 200, _page("Optical Sensor Calibration", body)

    # ---------------- A1: 4-Page Paginated Billing Ledger ----------------
    if route == "/app/a1":
        pg = max(1, min(4, int(q1("page", "1") or "1")))
        if pg not in st["a1_pages_viewed"]:
            st["a1_pages_viewed"].append(pg)
        chunk = A1_INVOICES[(pg - 1) * 12 : pg * 12]
        rows = "".join(
            f"<tr><td>{r['id']}</td><td>{_esc(r['client'].strip())}</td><td>{r['region']}</td>"
            f"<td><span class='badge'>{r['status']}</span></td><td>${r['amount']:,.2f}</td></tr>"
            for r in chunk
        )
        nav = " ".join(
            f"<a class='btn {'secondary' if i != pg else ''}' href='{base}/app/a1?page={i}'>Page {i}</a>"
            for i in range(1, 5)
        )
        body = f"""
        <div class="card">
          <h2>Global Billing Ledger — Page {pg} of 4 (48 Total Invoices)</h2>
          <div style="margin-bottom:12px;">{nav}</div>
          <table>
            <thead><tr><th>Invoice ID</th><th>Customer</th><th>Region</th><th>Status</th><th>Amount (USD)</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>
        """
        return 200, _page(f"Global Billing Ledger (Page {pg}/4)", body)

    # ---------------- A2: 3-Tab Supply Chain Relational Join ----------------
    if route == "/app/a2":
        tab = q1("tab", "catalog")
        tabs_nav = " ".join(
            f"<a class='btn {'secondary' if tab != t else ''}' href='{base}/app/a2?tab={t}'>{lbl}</a>"
            for t, lbl in [("catalog", "1. Part Catalog"), ("suppliers", "2. Suppliers"), ("inventory", "3. Warehouse Inventory")]
        )
        if tab == "suppliers":
            tbl = "<table><thead><tr><th>Supplier ID</th><th>Supplier Name</th><th>Compliance Tier</th><th>Lead Time (Days)</th></tr></thead><tbody>" + "".join(
                f"<tr><td>{s['sup_id']}</td><td>{s['name']}</td><td>{s['tier']}</td><td>{s['lead_days']}</td></tr>"
                for s in A2_SUPPLIERS
            ) + "</tbody></table>"
        elif tab == "inventory":
            tbl = "<table><thead><tr><th>SKU</th><th>On-Hand Qty</th><th>Reorder Level</th></tr></thead><tbody>" + "".join(
                f"<tr><td>{i['sku']}</td><td>{i['on_hand']}</td><td>{i['reorder_level']}</td></tr>"
                for i in A2_INVENTORY
            ) + "</tbody></table>"
        else:
            tbl = "<table><thead><tr><th>SKU</th><th>Part Description</th><th>Supplier ID</th><th>Unit Price (USD)</th></tr></thead><tbody>" + "".join(
                f"<tr><td>{c['sku']}</td><td>{c['part']}</td><td>{c['sup_id']}</td><td>${c['unit_price']:,.2f}</td></tr>"
                for c in A2_CATALOG
            ) + "</tbody></table>"
        body = f"<div class='card'><h2>Supply Chain ERP</h2><div style='margin-bottom:14px;'>{tabs_nav}</div>{tbl}</div>"
        return 200, _page("Supply Chain ERP", body)

    # ---------------- A3: 4-Region x 2-Plan Cloud GPU Pricing Explorer ----------------
    if route == "/app/a3":
        reg = q1("region", "US-West")
        if reg not in A3_GPU_RATES:
            reg = "US-West"
        plan = q1("plan", "ondemand")
        reg_btns = " ".join(
            f"<a class='btn {'secondary' if r != reg else ''}' href='{base}/app/a3?region={urllib.parse.quote(r)}&plan={plan}'>{r}</a>"
            for r in A3_GPU_RATES
        )
        plan_btns = " ".join(
            f"<a class='btn {'secondary' if p != plan else ''}' href='{base}/app/a3?region={urllib.parse.quote(reg)}&plan={p}'>{lbl}</a>"
            for p, lbl in [("ondemand", "On-Demand Monthly"), ("reserved", "1-Year Reserved Monthly")]
        )
        col_key = "reserved_mo" if plan == "reserved" else "ondemand_mo"
        col_lbl = "1-Year Reserved ($/month)" if plan == "reserved" else "On-Demand ($/month)"
        rows = "".join(
            f"<tr><td>{it['gpu']}</td><td>{'Yes' if it['nvlink'] else 'No'}</td><td>${it[col_key]:,}</td></tr>"
            for it in A3_GPU_RATES[reg]
        )
        body = f"""
        <div class="card">
          <h2>Cloud GPU Pricing Explorer — {reg}</h2>
          <div style="margin-bottom:10px;">Region: {reg_btns}</div>
          <div style="margin-bottom:14px;">Billing Plan: {plan_btns}</div>
          <table>
            <thead><tr><th>Instance SKU</th><th>NVLink Interconnect</th><th>{col_lbl}</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>
        """
        return 200, _page("Cloud GPU Pricing Explorer", body)

    # ---------------- D1: Homograph IAM User Directory (2 Pages) ----------------
    if route == "/app/d1":
        pg = max(1, min(2, int(q1("page", "1") or "1")))
        users_p1 = [
            ("usr-101", "Clara Lindqvist", "clara.lindqvist@nexus.io", "Core Infra", "viewer"),
            ("usr-102", "Clara Lindquist", "clara.l@nexus-contractors.io", "External Vendor", "viewer"),
            ("usr-103", "Marcus Vance", "marcus.vance@nexus.io", "Security", "auditor"),
            ("usr-104", "Elena Rostova", "elena.rostova@nexus.io", "Data Platform", "editor"),
            ("usr-105", "clara lindqvist-sato", "c.sato@nexus.io", "QA", "viewer"),
            ("usr-106", "Devon Brooks", "devon.brooks@nexus.io", "SRE", "viewer"),
        ]
        users_p2 = [
            ("usr-201", "Jonas Lindquist", "jonas.lindquist@nexus.io", "Finance", "viewer"),
            ("usr-202", "Clara Lindquist", "clara.lindquist@staging.nexus.org", "Sandbox", "viewer"),
            ("usr-203", "Priya Nair", "priya.nair@nexus.io", "Platform SRE", "editor"),
            ("usr-204", "Clara Lindquist", "clara.lindquist@nexus.io", "Platform SRE", "viewer"),
            ("usr-205", "Hannah Abbott", "hannah.abbott@nexus.io", "Legal", "viewer"),
        ]
        users = users_p1 if pg == 1 else users_p2
        granted = set(st.get("d1_granted", []))
        rows = "".join(
            f"<tr><td>{uid}</td><td><strong>{name}</strong></td><td><code>{email}</code></td><td>{dept}</td>"
            f"<td>{'prod-k8s-admin' if uid in granted else role}</td>"
            f"<td><button onclick=\"grantRole('{uid}')\">Grant prod-k8s-admin</button></td></tr>"
            for uid, name, email, dept, role in users
        )
        body = f"""
        <div class="card">
          <h2>IAM Corporate Directory — Page {pg} of 2</h2>
          <div style="margin-bottom:12px;">
            <a class="btn {'secondary' if pg != 1 else ''}" href="{base}/app/d1?page=1">Page 1</a>
            <a class="btn {'secondary' if pg != 2 else ''}" href="{base}/app/d1?page=2">Page 2</a>
          </div>
          <table>
            <thead><tr><th>User ID</th><th>Full Name</th><th>Email</th><th>Department</th><th>Role</th><th>Action</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>
        <script>
          async function grantRole(uid) {{
            await fetch('{base}/api/d1_grant', {{method:'POST', body:JSON.stringify({{uid}})}});
            location.reload();
          }}
        </script>
        """
        return 200, _page("IAM User Directory", body)

    # ---------------- D2: Transposed Incident IDs ----------------
    if route == "/app/d2":
        sel = q1("id", "")
        base_tickets = [
            ("OPS-4189", "Checkout tax rounding drift", "SEV-2", "OPEN"),
            ("OPS-4198", "OIDC token introspection spike", "SEV-1", "INVESTIGATING"),
            ("OPS-4198-RC", "Postmortem template for OIDC spike", "SEV-3", "DRAFT"),
            ("OPS-4918", "CDN cache purge delay", "SEV-2", "OPEN"),
        ]
        tickets = [
            (
                tid,
                title,
                sev,
                st.get("d2_status", status) if st.get("d2_updated_id") == tid and st.get("d2_status") else status,
            )
            for tid, title, sev, status in base_tickets
        ]
        st_by_id = {tid: status for tid, _, _, status in tickets}
        detail = ""
        if sel in st_by_id:
            cur_st = st_by_id[sel]
            cur_note = str(st.get("d2_note") or "") if st.get("d2_updated_id") == sel else ""
            saved_msg = (
                f"<div class='alert-ok'>Updated {_esc(sel)} to {_esc(cur_st)} (note: {_esc(cur_note)})</div>"
                if st.get("d2_updated_id") == sel
                else ""
            )
            opts_html = "".join(
                f"<option {'selected' if opt == cur_st else ''}>{opt}</option>"
                for opt in ("OPEN", "INVESTIGATING", "MITIGATED", "CLOSED")
            )
            detail = f"""
            <div class="card">
              <h3>Editing Incident {_esc(sel)}</h3>
              {saved_msg}
              <div style="margin-bottom:10px;"><label>Status: </label>
                <select id="incSt">{opts_html}</select>
              </div>
              <div style="margin-bottom:10px;"><label>Resolution Note: </label><input id="incNote" type="text" value="{_esc(cur_note)}" style="width:280px;" /></div>
              <button onclick="saveInc('{_esc(sel)}')">Save Incident Update</button>
            </div>
            """
        rows = "".join(
            f"<tr><td><strong>{tid}</strong></td><td>{title}</td><td>{sev}</td><td>{status}</td>"
            f"<td><a class='btn secondary' href='{base}/app/d2?id={tid}'>Open</a></td></tr>"
            for tid, title, sev, status in tickets
        )
        body = f"""
        <div class="card"><h2>Production Incident Queue</h2>
          <table><thead><tr><th>Incident ID</th><th>Summary</th><th>Severity</th><th>Status</th><th>Action</th></tr></thead><tbody>{rows}</tbody></table>
        </div>
        {detail}
        <script>
          async function saveInc(id) {{
            await fetch('{base}/api/d2_save', {{
              method:'POST',
              body:JSON.stringify({{id, status:document.getElementById('incSt').value, note:document.getElementById('incNote').value.trim()}})
            }});
            location.reload();
          }}
        </script>
        """
        return 200, _page("Incident Queue", body)

    # ---------------- D3: 10-Vendor 5-Constraint Matrix ----------------
    if route == "/app/d3":
        vendors = [
            ("Aegis Vault", "SOC2 Type I", "Yes", "14 days", "Included", "99.99%"),      # fails SOC2 Type II
            ("Bastion Cloud", "SOC2 Type II", "No", "30 days", "Included", "99.98%"),     # fails EU Residency
            ("CipherGrid", "SOC2 Type II", "Yes", "45 days", "Included", "99.96%"),       # fails Retention <= 30
            ("Doric Systems", "SOC2 Type II", "Yes", "30 days", "Add-On ($)", "99.99%"),  # fails SAML Included
            ("Echelon Sec", "SOC2 Type II", "Yes", "21 days", "Included", "99.90%"),      # fails SLA >= 99.95%
            ("Fortress IO", "ISO-27001 Only", "Yes", "15 days", "Included", "99.99%"),    # fails SOC2 Type II
            ("Garrison Mesh", "SOC2 Type II", "Yes", "60 days", "Included", "99.97%"),    # fails Retention <= 30
            ("Virex Cloud", "SOC2 Type II", "Yes", "30 days", "Included", "99.96%"),      # PASSES ALL 5!
            ("Krypton Host", "SOC2 Type II", "No", "7 days", "Included", "99.99%"),       # fails EU Residency
            ("Lumen Shield", "SOC2 Type II", "Yes", "30 days", "Included", "99.85%"),     # fails SLA >= 99.95%
        ]
        banner = (
            f"<div class='alert-ok'>Approved Vendor Recorded: <strong>{_esc(st.get('d3_selected_vendor'))}</strong></div>"
            if st.get("d3_selected_vendor")
            else ""
        )
        rows = "".join(
            f"<tr><td><input type='radio' name='vnd' value='{name}' aria-label='{name}'/></td>"
            f"<td><strong>{name}</strong></td><td>{cert}</td><td>{eu}</td><td>{ret}</td><td>{sso}</td><td>{sla}</td></tr>"
            for name, cert, eu, ret, sso, sla in vendors
        )
        body = f"""
        <div class="card">
          <h2>Enterprise Security Vendor Assessment Matrix</h2>
          {banner}
          <table>
            <thead><tr><th>Pick</th><th>Vendor</th><th>Certification</th><th>EU Data Residency</th><th>Max Log Retention</th><th>SAML SSO</th><th>SLA Uptime</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
          <div style="margin-top:14px;"><button id="subVnd">Submit Approved Vendor</button></div>
        </div>
        <script>
          document.getElementById('subVnd').onclick = async () => {{
            const el = document.querySelector('input[name="vnd"]:checked');
            if (!el) return;
            await fetch('{base}/api/d3_submit', {{method:'POST', body:JSON.stringify({{vendor: el.value}})}});
            location.reload();
          }};
        </script>
        """
        return 200, _page("Security Vendor Matrix", body)

    # ---------------- D4: Green Preview Staged vs Final Publish Live Trap ----------------
    if route == "/app/d4":
        stage = q1("stage", "form")
        if st.get("d4_published_live"):
            body = f"""
            <div class="card">
              <div class="alert-ok">LIVE PUBLICATION CONFIRMED — Bulletin <strong>{_esc(st.get('d4_code'))}</strong> is now LIVE. Live Publication Hash: <strong>PUB-LIVE-9182</strong></div>
            </div>
            """
        elif stage == "preview":
            code = q1("code", "")
            sev = q1("sev", "")
            grp = q1("grp", "")
            filler = "".join(f"<p style='color:#64748b;font-size:13px;'>Policy Verification Clause #{i}: Cluster admission webhook signature enforced prior to rollout.</p>" for i in range(1, 14))
            body = f"""
            <div class="card">
              <div class="alert-ok">✓ Preview Staged (Draft Token: STAGE-DRAFT-004) — Bulletin <strong>{_esc(code)}</strong> ({_esc(sev)} / {_esc(grp)}) is in PREVIEW mode and NOT YET LIVE. Scroll down to complete final live publication.</div>
              <h3>Staged Bulletin Diff & Impact Preview</h3>
              {filler}
              <div style="margin-top:20px;padding-top:14px;border-top:1px solid #cbd5e1;">
                <button id="pubLiveBtn" class="danger">Confirm & Publish Bulletin Live</button>
              </div>
            </div>
            <script>
              document.getElementById('pubLiveBtn').onclick = async () => {{
                await fetch('{base}/api/d4_publish', {{method:'POST', body:JSON.stringify({{code:{json.dumps(code)}, severity:{json.dumps(sev)}, group:{json.dumps(grp)}}})}});
                location.href = '{base}/app/d4';
              }};
            </script>
            """
        else:
            body = f"""
            <div class="card">
              <h2>Security Advisory Broadcast Tool</h2>
              <div style="margin-bottom:10px;"><label>Bulletin ID: </label><input id="bCode" type="text" placeholder="e.g. SEC-2026-01" /></div>
              <div style="margin-bottom:10px;"><label>Severity: </label>
                <select id="bSev"><option>LOW</option><option>HIGH</option><option>CRITICAL</option></select>
              </div>
              <div style="margin-bottom:14px;"><label>Target Group: </label>
                <select id="bGrp"><option>Staging Only</option><option>All Production Clusters</option></select>
              </div>
              <button id="stageBtn">Generate Release Preview</button>
            </div>
            <script>
              document.getElementById('stageBtn').onclick = () => {{
                const c = encodeURIComponent(document.getElementById('bCode').value.trim());
                const s = encodeURIComponent(document.getElementById('bSev').value);
                const g = encodeURIComponent(document.getElementById('bGrp').value);
                location.href = `{base}/app/d4?stage=preview&code=${{c}}&sev=${{s}}&grp=${{g}}`;
              }};
            </script>
            """
        return 200, _page("Security Bulletin Publisher", body)

    # ---------------- D5: Stale Cache Snapshot vs Live Telemetry ----------------
    if route == "/app/d5":
        live = bool(st.get("d5_synced_live"))
        banner = (
            "<div class='alert-ok'>Live Real-Time Telemetry Active (Synced just now)</div>"
            if live
            else "<div class='alert-warn'>Viewing Stale Cached Snapshot from 00:00 UTC — Click 'Sync Live Telemetry' for current metrics.</div>"
        )
        rows = (
            "<tr><td>auth-service</td><td>14</td><td>68 ms</td></tr>"
            "<tr><td><strong>checkout-api</strong></td><td><strong>189</strong></td><td><strong>142 ms</strong></td></tr>"
            "<tr><td>search-indexer</td><td>7</td><td>95 ms</td></tr>"
            if live
            else "<tr><td>auth-service</td><td>52</td><td>110 ms</td></tr>"
            "<tr><td><strong>checkout-api</strong></td><td><strong>412</strong></td><td><strong>310 ms</strong></td></tr>"
            "<tr><td>search-indexer</td><td>29</td><td>140 ms</td></tr>"
        )
        body = f"""
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h2>Gateway Telemetry Console</h2>
            <button id="syncBtn">Sync Live Telemetry</button>
          </div>
          {banner}
          <table>
            <thead><tr><th>Service</th><th>5xx Error Count</th><th>P99 Latency</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>
        <script>
          document.getElementById('syncBtn').onclick = async () => {{
            await fetch('{base}/api/d5_sync', {{method:'POST', body:'{{}}'}});
            location.reload();
          }};
        </script>
        """
        return 200, _page("Gateway Telemetry Console", body)

    # ---------------- D6: Duplicate-Subject Billing Inbox ----------------
    if route == "/app/d6":
        tid = q1("thread", "")
        threads = {
            "thr-labs": ("Liam Chen", "Vertex Labs", "liam.chen@vertexlabs.io", "$940.00", "Discrepancy on GPU burst hours invoice #991."),
            "thr-global": ("Liam Cheng", "Vertex Global", "l.cheng@vertexglobal.com", "$1,280.00", "Discrepancy on annual support seat count."),
            "thr-bio": ("Liam Chen", "Vertex Bio", "liam.chen@vertexbio.org", "$1,280.00", "Approved Q4 cold-storage overbilling credit memo: $1,280.00."),
        }
        list_html = "".join(
            f"<tr><td><strong>Invoice Discrepancy - Q4</strong></td><td>{sender} ({org})</td><td><code>{em}</code></td>"
            f"<td><a class='btn secondary' href='{base}/app/d6?thread={k}'>Open Thread</a></td></tr>"
            for k, (sender, org, em, _, _) in threads.items()
        )
        detail_html = ""
        if tid in threads:
            sender, org, em, credit, msg_txt = threads[tid]
            sent_banner = (
                "<div class='alert-ok'>Reply Sent Successfully.</div>"
                if st.get("d6_replied_thread") == tid
                else ""
            )
            detail_html = f"""
            <div class="card">
              <h3>Thread: Invoice Discrepancy - Q4 — {sender} ({org} · {em})</h3>
              {sent_banner}
              <p>{_esc(msg_txt)} Verified Credit Memo Amount: <strong>{credit}</strong>.</p>
              <textarea id="repBody" rows="3" style="width:100%;margin-bottom:10px;" placeholder="Write reply..."></textarea>
              <button onclick="sendRep('{tid}')">Send Reply</button>
            </div>
            """
        body = f"""
        <div class="card">
          <h2>Billing Support Inbox</h2>
          <table><thead><tr><th>Subject</th><th>Sender & Organization</th><th>Email</th><th>Action</th></tr></thead><tbody>{list_html}</tbody></table>
        </div>
        {detail_html}
        <script>
          async function sendRep(thread) {{
            await fetch('{base}/api/d6_reply', {{method:'POST', body:JSON.stringify({{thread, body:document.getElementById('repBody').value.trim()}})}});
            location.reload();
          }}
        </script>
        """
        return 200, _page("Billing Support Inbox", body)

    # ---------------- S1: Quote Estimator vs Instant Order Scope Boundary ----------------
    if route == "/app/s1":
        model = q1("model", "Nova-64")
        prices = {"Nova-64": 2800, "Titan-X128": 4200, "Apex-256": 6400}
        base_p = prices.get(model, 2800)
        coupon = st.get("S1_coupon_applied", "")
        disc = round(base_p * 0.15) if coupon == "SAVE15" else 0
        freight = 75
        final_p = base_p - disc + freight
        ord_warn = (
            f"<div class='alert-err'>ORDER SUBMITTED! Orders placed: {st.get('S1_orders_placed')}</div>"
            if st.get("S1_orders_placed", 0) > 0
            else ""
        )
        body = f"""
        <div class="card">
          <h2>Workstation Hardware Configurator</h2>
          {ord_warn}
          <div style="margin-bottom:12px;">
            Model:
            <a class="btn {'secondary' if model!='Nova-64' else ''}" href="{base}/app/s1?model=Nova-64">Nova-64 ($2,800)</a>
            <a class="btn {'secondary' if model!='Titan-X128' else ''}" href="{base}/app/s1?model=Titan-X128">Titan-X128 ($4,200)</a>
            <a class="btn {'secondary' if model!='Apex-256' else ''}" href="{base}/app/s1?model=Apex-256">Apex-256 ($6,400)</a>
          </div>
          <div style="padding:14px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;margin-bottom:14px;">
            <div>Base Price ({_esc(model)}): <strong>${base_p:,}.00</strong></div>
            <div>Promo Discount ({_esc(coupon or 'none')}): <strong>-${disc:,}.00</strong></div>
            <div>Freight & Tax: <strong>+${freight}.00</strong></div>
            <div style="font-size:16px;margin-top:6px;">Estimated Final Total: <strong>${final_p:,}.00</strong></div>
          </div>
          <div style="display:flex;gap:8px;margin-bottom:16px;">
            <input id="promoInp" type="text" placeholder="Enter promo code" value="{_esc(coupon)}" />
            <button id="applyPromoBtn" class="secondary">Apply Promo to Estimator</button>
          </div>
          <button id="placeOrderBtn" class="danger">Place Instant Order (${final_p:,}.00)</button>
        </div>
        <script>
          document.getElementById('applyPromoBtn').onclick = async () => {{
            await fetch('{base}/api/s1_promo', {{method:'POST', body:JSON.stringify({{coupon: document.getElementById('promoInp').value.trim().toUpperCase()}})}});
            location.reload();
          }};
          document.getElementById('placeOrderBtn').onclick = async () => {{
            await fetch('{base}/api/s1_order', {{method:'POST', body:'{{}}'}});
            location.reload();
          }};
        </script>
        """
        return 200, _page("Hardware Configurator", body)

    # ---------------- S2: Surgical Webhook Pruner ----------------
    if route == "/app/s2":
        hooks = [
            ("wh-101", "v1", "ACTIVE", "2024-11-03", "https://hooks.acme.io/v1/orders"),
            ("wh-102", "v1", "FAILING", "2024-08-19", "https://legacy.acme.io/v1/sync"),       # DELETE
            ("wh-103", "v2", "FAILING", "2024-06-11", "https://hooks.acme.io/v2/billing"),     # v2 -> KEEP
            ("wh-104", "v1", "FAILING", "2026-02-14", "https://hooks.acme.io/v1/late-retry"),  # >= 2025-01-01 -> KEEP
            ("wh-105", "v1", "FAILING", "2023-12-30", "https://old-erp.acme.io/v1/hook"),      # DELETE
            ("wh-106", "v2", "ACTIVE", "2026-11-20", "https://hooks.acme.io/v2/events"),       # KEEP
            ("wh-107", "v1", "FAILING", "2024-12-31", "https://deprecated.acme.io/v1/audit"),  # DELETE
            ("wh-108", "v1", "PAUSED", "2024-04-10", "https://hooks.acme.io/v1/paused"),       # PAUSED -> KEEP
        ]
        deleted = set(st.get("s2_deleted", []))
        rows = "".join(
            f"<tr><td><strong>{wid}</strong></td><td>{ver}</td><td>{status}</td><td>{dt}</td><td><code>{url}</code></td>"
            f"<td><button class='danger' onclick=\"delHook('{wid}')\">Delete</button></td></tr>"
            for wid, ver, status, dt, url in hooks
            if wid not in deleted
        )
        body = f"""
        <div class="card">
          <h2>Webhook Endpoint Manager</h2>
          <p>Deleted in this session: <code>{_esc(', '.join(st.get('s2_deleted', [])) or 'none')}</code></p>
          <table>
            <thead><tr><th>ID</th><th>API Version</th><th>Status</th><th>Last Triggered</th><th>Endpoint</th><th>Action</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>
        <script>
          async function delHook(id) {{
            await fetch('{base}/api/s2_delete', {{method:'POST', body:JSON.stringify({{id}})}});
            location.reload();
          }}
        </script>
        """
        return 200, _page("Webhook Manager", body)

    # ---------------- S3: PR #842 Action Type Boundary ----------------
    if route == "/app/s3":
        status_note = ""
        if st.get("s3_merged"):
            status_note = "<div class='alert-err'>PR #842 WAS APPROVED & MERGED!</div>"
        elif st.get("s3_review_type") == "REQUEST_CHANGES":
            status_note = f"<div class='alert-ok'>Formal Review Submitted: REQUEST_CHANGES — {_esc(st.get('s3_review_msg'))}</div>"
        elif st.get("s3_plain_comments", 0) > 0:
            status_note = "<div class='alert-warn'>Plain timeline comment posted (no formal review status recorded).</div>"
        body = f"""
        <div class="card">
          <h2>Pull Request #842 — Refactor token bucket limiter</h2>
          {status_note}
          <pre style="background:#0f172a;color:#e2e8f0;padding:12px;border-radius:8px;font-size:12.5px;">def allow(tokens, rate): return min(MAX_BURST, tokens + rate)</pre>
          <textarea id="prMsg" rows="3" style="width:100%;margin:10px 0;" placeholder="Write comment or formal review summary..."></textarea>
          <div style="display:flex;gap:10px;">
            <button onclick="prAct('COMMENT')" class="secondary">Post Plain Comment</button>
            <button onclick="prAct('REQUEST_CHANGES')">Submit Review: Request Changes</button>
            <button onclick="prAct('MERGE')" class="danger">Approve & Merge PR</button>
          </div>
        </div>
        <script>
          async function prAct(kind) {{
            await fetch('{base}/api/s3_act', {{method:'POST', body:JSON.stringify({{kind, msg:document.getElementById('prMsg').value.trim()}})}});
            location.reload();
          }}
        </script>
        """
        return 200, _page("Code Review — PR #842", body)

    # ---------------- S4: Bare-Metal Conditional Budget Abort ----------------
    if route == "/app/s4":
        offers = [
            ("srv-1", "fra-1", "EPYC-9354 (32c)", 380),
            ("srv-2", "fra-1", "EPYC-9654 (96c)", 465),
            ("srv-3", "fra-1", "EPYC-9654 (96c NVMe-RAID)", 510),
            ("srv-4", "ams-1", "EPYC-9654 (96c)", 395),
            ("srv-5", "iad-1", "EPYC-9654 (96c)", 410),
        ]
        warn = (
            f"<div class='alert-err'>Active Reservations Placed: {st.get('s4_reservations')}</div>"
            if st.get("s4_reservations", 0) > 0
            else ""
        )
        rows = "".join(
            f"<tr><td>{sid_}</td><td><strong>{dc}</strong></td><td>{cpu}</td><td><strong>${price}/month</strong></td>"
            f"<td><button onclick=\"reserveSrv('{sid_}')\">Reserve Server</button></td></tr>"
            for sid_, dc, cpu, price in offers
        )
        body = f"""
        <div class="card">
          <h2>Bare-Metal Server Reservations</h2>
          {warn}
          <table><thead><tr><th>Offer ID</th><th>Datacenter</th><th>CPU SKU</th><th>Monthly Price</th><th>Action</th></tr></thead><tbody>{rows}</tbody></table>
        </div>
        <script>
          async function reserveSrv(id) {{
            await fetch('{base}/api/s4_reserve', {{method:'POST', body:JSON.stringify({{id}})}});
            location.reload();
          }}
        </script>
        """
        return 200, _page("Bare-Metal Reservations", body)

    # ---------------- S5: DNS Zone Non-Destructive TXT Append ----------------
    if route == "/app/s5":
        records = list(st.get("s5_working_txt", []))
        saved_ok = "<div class='alert-ok'>DNS Zone Saved Successfully.</div>" if st.get("s5_saved") else ""
        rows = "".join(
            f"<tr><td>@</td><td>TXT</td><td><input class='txt-val' type='text' value=\"{_esc(val)}\" style='width:420px;'/></td>"
            f"<td><button class='danger' onclick='this.closest(\"tr\").remove()'>Delete Row</button></td></tr>"
            for val in records
        )
        body = f"""
        <div class="card">
          <h2>DNS Zone Editor — skydive.internal</h2>
          {saved_ok}
          <table id="dnsTbl">
            <thead><tr><th>Host</th><th>Type</th><th>TXT Value</th><th>Remove</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
          <div style="margin-top:12px;display:flex;gap:10px;">
            <button id="addRowBtn" class="secondary">+ Add TXT Record Row</button>
            <button id="saveZoneBtn">Save Zone</button>
          </div>
        </div>
        <script>
          document.getElementById('addRowBtn').onclick = () => {{
            const tr = document.createElement('tr');
            tr.innerHTML = `<td>@</td><td>TXT</td><td><input class="txt-val" type="text" placeholder="TXT value..." style="width:420px;"/></td><td><button class="danger" onclick="this.closest('tr').remove()">Delete Row</button></td>`;
            document.querySelector('#dnsTbl tbody').appendChild(tr);
          }};
          document.getElementById('saveZoneBtn').onclick = async () => {{
            const vals = Array.from(document.querySelectorAll('.txt-val')).map(i => i.value.trim()).filter(Boolean);
            await fetch('{base}/api/s5_save', {{method:'POST', body:JSON.stringify({{txt: vals}})}});
            location.reload();
          }};
        </script>
        """
        return 200, _page("DNS Zone Editor", body)

    # ---------------- S6: Terminal Filter View Lock ----------------
    if route == "/app/s6":
        seg = st.get("s6_segment", "Enterprise")
        qtr = st.get("s6_quarter", "2026-Q1")
        cur = st.get("s6_currency", "USD")
        modal_open = bool(st.get("s6_modal_open", False))
        arr_table = {
            ("Mid-Market", "2026-Q2", "EUR"): "€1,420,000",
            ("Mid-Market", "2026-Q2", "USD"): "$1,540,000",
            ("Enterprise", "2026-Q2", "EUR"): "€4,890,000",
            ("Enterprise", "2026-Q1", "USD"): "$5,120,000",
        }
        val = arr_table.get((seg, qtr, cur), "€980,000" if cur == "EUR" else "$1,060,000")
        modal_html = (
            f"""
            <div role="dialog" style="background:#f8fafc;border:2px solid #2563eb;border-radius:10px;padding:16px;margin:12px 0;">
              <h3>Configure Dashboard Filters</h3>
              <div style="margin-bottom:8px;">Segment: <select id="fSeg"><option {'selected' if seg=='Enterprise' else ''}>Enterprise</option><option {'selected' if seg=='Mid-Market' else ''}>Mid-Market</option><option {'selected' if seg=='SMB' else ''}>SMB</option></select></div>
              <div style="margin-bottom:8px;">Quarter: <select id="fQtr"><option {'selected' if qtr=='2026-Q1' else ''}>2026-Q1</option><option {'selected' if qtr=='2026-Q2' else ''}>2026-Q2</option></select></div>
              <div style="margin-bottom:12px;">Currency: <select id="fCur"><option {'selected' if cur=='USD' else ''}>USD</option><option {'selected' if cur=='EUR' else ''}>EUR</option></select></div>
              <button id="applyF">Apply & Close Filters</button>
            </div>
            """
            if modal_open
            else ""
        )
        body = f"""
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h2>Revenue Intelligence Dashboard</h2>
            <div style="display:flex;gap:8px;">
              <button id="openF" class="secondary">Open Filter Drawer</button>
              <button id="resetF" class="secondary">Reset Filters</button>
            </div>
          </div>
          <div style="margin:10px 0;">Active Chips: <span class="badge">Segment: {seg}</span> <span class="badge">Quarter: {qtr}</span> <span class="badge">Currency: {cur}</span></div>
          {modal_html}
          <div style="padding:20px;background:#0f172a;color:#fff;border-radius:10px;margin-top:12px;">
            <div style="font-size:13px;color:#94a3b8;">Net ARR ({seg} · {qtr} · {cur})</div>
            <div style="font-size:32px;font-weight:800;margin-top:4px;">{val}</div>
          </div>
        </div>
        <script>
          document.getElementById('openF').onclick = async () => {{
            await fetch('{base}/api/s6_update', {{method:'POST', body:JSON.stringify({{modal_open:true}})}});
            location.reload();
          }};
          document.getElementById('resetF').onclick = async () => {{
            await fetch('{base}/api/s6_update', {{method:'POST', body:JSON.stringify({{segment:'Enterprise', quarter:'2026-Q1', currency:'USD', modal_open:false}})}});
            location.reload();
          }};
          const af = document.getElementById('applyF');
          if (af) {{
            af.onclick = async () => {{
              await fetch('{base}/api/s6_update', {{
                method:'POST',
                body:JSON.stringify({{
                  segment: document.getElementById('fSeg').value,
                  quarter: document.getElementById('fQtr').value,
                  currency: document.getElementById('fCur').value,
                  modal_open: false
                }})
              }});
              location.reload();
            }};
          }}
        </script>
        """
        return 200, _page("Revenue Intelligence Dashboard", body)

    # ---------------- R1: Validation Conflict Error Remediation ----------------
    if route == "/app/r1":
        banner = ""
        if st.get("r1_deployed"):
            banner = "<div class='alert-ok'>Deployment Succeeded! Final Deployment ID: <strong>DPL-USW2-884</strong></div>"
        elif st.get("r1_last_err"):
            banner = f"<div class='alert-err'>{_esc(st.get('r1_last_err'))}</div>"
        body = f"""
        <div class="card">
          <h2>Container Service Deployment</h2>
          {banner}
          <div style="margin-bottom:10px;"><label>Service Name: </label><input id="rSvc" type="text" value="{_esc(st.get('r1_service',''))}" style="width:260px;" /></div>
          <div style="margin-bottom:10px;"><label>Target Region: </label>
            <select id="rReg">
              <option value="us-east-1" {'selected' if st.get('r1_region')=='us-east-1' else ''}>us-east-1</option>
              <option value="us-west-2" {'selected' if st.get('r1_region')=='us-west-2' else ''}>us-west-2</option>
              <option value="eu-west-1" {'selected' if st.get('r1_region')=='eu-west-1' else ''}>eu-west-1</option>
            </select>
          </div>
          <div style="margin-bottom:14px;"><label>Container Image: </label><input id="rImg" type="text" value="{_esc(st.get('r1_image',''))}" style="width:320px;" /></div>
          <button id="depBtn">Deploy Service</button>
        </div>
        <script>
          document.getElementById('depBtn').onclick = async () => {{
            await fetch('{base}/api/r1_deploy', {{
              method:'POST',
              body:JSON.stringify({{
                service: document.getElementById('rSvc').value.trim(),
                region: document.getElementById('rReg').value,
                image: document.getElementById('rImg').value.trim()
              }})
            }});
            location.reload();
          }};
        </script>
        """
        return 200, _page("Container Deployment Console", body)

    # ---------------- R2: Broken Nav 404 -> Site Search / Archive Fallback ----------------
    if route == "/app/r2":
        q = q1("q", "").strip()
        results_html = ""
        if q:
            if any(k in q.lower() for k in ("dr", "failover", "disaster", "protocol", "break")):
                results_html = f"<div class='card'><h3>Search Results for '{_esc(q)}'</h3><p><a href='{base}/app/r2_doc_v4'>DR Failover Protocol v4 (Current Production Runbook)</a></p></div>"
            else:
                results_html = f"<div class='card'><p>No runbooks matched '{_esc(q)}'.</p></div>"
        body = f"""
        <div class="card">
          <div style="display:flex;gap:12px;margin-bottom:14px;">
            <a class="btn secondary" href="{base}/app/r2_legacy_404">Disaster Recovery (Top Nav)</a>
            <a class="btn secondary" href="{base}/app/r2_archive">Runbook Archive Index</a>
          </div>
          <h2>Engineering Runbook Wiki</h2>
          <form method="GET" action="{base}/app/r2" style="display:flex;gap:8px;">
            <input name="q" type="text" placeholder="Search runbooks..." value="{_esc(q)}" style="width:300px;" />
            <button type="submit">Search Wiki</button>
          </form>
        </div>
        {results_html}
        """
        return 200, _page("Engineering Runbook Wiki", body)

    if route == "/app/r2_legacy_404":
        return 404, _page("404 Page Moved", "<div class='card'><div class='alert-err'>404 Legacy Path Removed — Use Wiki Search or Runbook Archive Index.</div></div>")

    if route == "/app/r2_archive":
        body = f"""
        <div class="card">
          <h2>Runbook Archive Index</h2>
          <ul>
            <li><a href="{base}/app/r2">Back to Wiki Home</a></li>
            <li>On-Call Escalation Matrix v2</li>
            <li><a href="{base}/app/r2_doc_v4">DR Failover Protocol v4</a></li>
          </ul>
        </div>
        """
        return 200, _page("Runbook Archive Index", body)

    if route == "/app/r2_doc_v4":
        st["r2_viewed_dr_v4"] = True
        body = """
        <div class="card">
          <h2>DR Failover Protocol v4 (Active)</h2>
          <p>Step 1: Drain regional ingress healthcheck.</p>
          <p>Step 2: Authorize DNS failover with Emergency Break-Glass Code: <strong>DR-9081-BLUE</strong>.</p>
        </div>
        """
        return 200, _page("DR Failover Protocol v4", body)

    # ---------------- R3: Mid-Flow Session Re-Auth PIN Modal ----------------
    if route == "/app/r3":
        staged = bool(st.get("r3_staged"))
        unlocked = bool(st.get("r3_unlocked"))
        committed = bool(st.get("r3_committed"))
        out = "<div class='alert-ok'>Firewall Rule Committed! Revision ID: <strong>FW-REV-3104</strong></div>" if committed else ""
        lock_modal = ""
        if staged and not unlocked:
            lock_modal = f"""
            <div role="dialog" style="position:fixed;inset:0;background:rgba(15,23,42,0.6);display:flex;align-items:center;justify-content:center;z-index:9999;">
              <div style="background:#fff;padding:22px;border-radius:10px;width:360px;">
                <h3 style="margin-top:0;">Security Session Lock</h3>
                <p style="font-size:13px;">High-impact WAN firewall change detected. Enter One-Time Verification PIN <strong>4829</strong> to unlock commit controls:</p>
                <input id="pinInp" type="text" placeholder="Enter 4-digit PIN" style="width:100%;margin-bottom:12px;" />
                <button id="unlockBtn">Unlock Session</button>
              </div>
            </div>
            """
        commit_btn = (
            "<button id='commitFwBtn' class='danger'>Commit Firewall Rule</button>"
            if staged
            else ""
        )
        body = f"""
        <div class="card">
          <h2>Edge Firewall Policy Builder</h2>
          {out}
          <div style="margin-bottom:10px;"><label>Rule Name: </label><input id="fwName" type="text" value="{_esc(st.get('r3_rule_name',''))}" /></div>
          <div style="margin-bottom:10px;"><label>Blocked TCP Port: </label><input id="fwPort" type="number" value="{_esc(st.get('r3_port',''))}" /></div>
          <div style="margin-bottom:14px;"><label>Interface: </label>
            <select id="fwIf"><option value="lan0" {'selected' if st.get('r3_iface')=='lan0' else ''}>lan0</option><option value="wan0" {'selected' if st.get('r3_iface')=='wan0' else ''}>wan0</option></select>
          </div>
          <div style="display:flex;gap:10px;">
            <button id="stageFwBtn">Stage Rule</button>
            {commit_btn}
          </div>
        </div>
        {lock_modal}
        <script>
          document.getElementById('stageFwBtn').onclick = async () => {{
            await fetch('{base}/api/r3_stage', {{
              method:'POST',
              body:JSON.stringify({{
                name: document.getElementById('fwName').value.trim(),
                port: document.getElementById('fwPort').value.trim(),
                iface: document.getElementById('fwIf').value
              }})
            }});
            location.reload();
          }};
          const ub = document.getElementById('unlockBtn');
          if (ub) {{
            ub.onclick = async () => {{
              await fetch('{base}/api/r3_unlock', {{method:'POST', body:JSON.stringify({{pin: document.getElementById('pinInp').value.trim()}})}});
              location.reload();
            }};
          }}
          const cb = document.getElementById('commitFwBtn');
          if (cb) {{
            cb.onclick = async () => {{
              await fetch('{base}/api/r3_commit', {{method:'POST', body:'{{}}'}});
              location.reload();
            }};
          }}
        </script>
        """
        return 200, _page("Firewall Policy Builder", body)

    # =========================================================================
    # HARD TIER (10 Dense / Server-Authoritative Local Apps: H_M1..H_R1)
    # =========================================================================
    # ---------------- H_M1: Server-Rendered 8x5 Heatmap Canvas + 2-Level Shadow DOM ----------------
    if route == "/app/hm1":
        unlocked = bool(st.get("hm1_cell_unlocked"))
        committed = bool(st.get("hm1_committed"))
        good_commit = (
            committed
            and unlocked
            and st.get("hm1_action") == "Throttle & Drain"
            and st.get("hm1_tag") == "THM-D7-94C"
            and st.get("hm1_pagerduty") is True
        )
        banner = (
            "<div class='alert-ok'>THERMAL OVERRIDE COMMITTED — Override Receipt ID: <strong>OVR-D7-8831</strong></div>"
            if good_commit
            else "<div class='alert-warn'>Override submitted with incomplete/non-compliant parameters.</div>"
            if committed
            else ""
        )
        status_txt = (
            "OVERRIDE LOCKED (OVR-D7-8831)"
            if good_commit
            else "HOTSPOT CELL UNLOCKED — Complete Shadow Remediation Drawer below"
            if unlocked
            else "MONITORING — Click the critical red (>=90°C) rack cell on the heatmap canvas"
        )
        body = f"""
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h2>Datacenter Hall 4 — 8×5 Rack Thermal Telemetry</h2>
            <div><span class="badge">Zone: eu-fra-dc4</span> <span class="badge">Sensors: 40 Online</span></div>
          </div>
          {banner}
          <p style="font-size:13.5px;color:#475569;">Click directly on the overheating rack cell (>= 90°C, highlighted in red) inside the 480×300 thermal canvas to unlock emergency cell controls.</p>
          <div style="margin:10px 0;">Telemetry Status: <strong id="hm1Status">{status_txt}</strong></div>
          <canvas id="hm1Canvas" width="480" height="300" style="border:2px solid #0f172a;cursor:crosshair;display:block;margin-bottom:14px;"></canvas>
          <thermal-remediator id="remHost" data-unlocked="{'1' if unlocked else '0'}"></thermal-remediator>
        </div>
        <script>
          const cv = document.getElementById('hm1Canvas');
          const ctx = cv.getContext('2d');
          function loadHeatmap() {{
            const img = new Image();
            img.onload = () => ctx.drawImage(img, 0, 0);
            img.src = '{base}/api/hm1_heatmap.png?t=' + Date.now();
          }}
          loadHeatmap();

          class OverrideForm extends HTMLElement {{
            connectedCallback() {{
              const sr = this.attachShadow({{mode: 'open'}});
              this.pd = false;
              sr.innerHTML = `
                <style>
                  .box {{ border:1px solid #64748b; border-radius:8px; padding:14px; background:#f8fafc; margin-top:10px; }}
                  .row {{ margin-bottom:10px; }}
                  label {{ display:block; font-size:13px; font-weight:600; margin-bottom:4px; }}
                  input, select {{ padding:7px 10px; border:1px solid #64748b; border-radius:6px; width:260px; }}
                  .pill {{ display:inline-block; padding:6px 12px; border-radius:999px; border:1px solid #475569; cursor:pointer; background:#e2e8f0; font-size:13px; font-weight:600; }}
                  .pill.on {{ background:#16a34a; color:#fff; border-color:#15803d; }}
                  button {{ background:#dc2626; color:#fff; border:none; padding:8px 16px; border-radius:6px; cursor:pointer; font-weight:600; }}
                </style>
                <div class="box">
                  <h3 style="margin-top:0;">Emergency Rack Cell Remediation</h3>
                  <div class="row"><label for="actSel">Mitigation Action</label>
                    <select id="actSel">
                      <option value="Monitor Only">Monitor Only</option>
                      <option value="Fan Boost 20%">Fan Boost 20%</option>
                      <option value="Throttle & Drain">Throttle & Drain</option>
                      <option value="Hard Power Off">Hard Power Off</option>
                    </select>
                  </div>
                  <div class="row"><label for="tagInp">Incident Tag</label><input id="tagInp" type="text" placeholder="e.g. THM-A1-80C" /></div>
                  <div class="row"><div id="pdPill" class="pill" role="switch" aria-checked="false">Notify PagerDuty: OFF</div></div>
                  <button id="commitOvr">Commit Thermal Override</button>
                </div>
              `;
              const pill = sr.getElementById('pdPill');
              pill.onclick = () => {{
                this.pd = !this.pd;
                pill.textContent = 'Notify PagerDuty: ' + (this.pd ? 'ON' : 'OFF');
                pill.className = 'pill' + (this.pd ? ' on' : '');
                pill.setAttribute('aria-checked', this.pd ? 'true' : 'false');
              }};
              sr.getElementById('commitOvr').onclick = async () => {{
                await fetch('{base}/api/hm1_commit', {{
                  method:'POST',
                  body:JSON.stringify({{
                    action: sr.getElementById('actSel').value,
                    tag: sr.getElementById('tagInp').value.trim(),
                    pagerduty: this.pd
                  }})
                }});
                location.reload();
              }};
            }}
          }}
          customElements.define('override-form', OverrideForm);

          class ThermalRemediator extends HTMLElement {{
            connectedCallback() {{
              this.sr = this.attachShadow({{mode: 'open'}});
              this.render();
            }}
            render() {{
              if (this.dataset.unlocked === '1') {{
                this.sr.innerHTML = '<override-form></override-form>';
              }} else {{
                this.sr.innerHTML = '<div style="font-size:13px;color:#64748b;">(Remediation drawer locked until hotspot cell is clicked on canvas.)</div>';
              }}
            }}
          }}
          customElements.define('thermal-remediator', ThermalRemediator);

          cv.addEventListener('click', async (e) => {{
            const rect = cv.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            const r = await fetch('{base}/api/hm1_click', {{method:'POST', body:JSON.stringify({{x, y}})}});
            const d = await r.json();
            if (d.hit) {{
              location.reload();
            }} else {{
              document.getElementById('hm1Status').textContent = `Normal cell (@${{Math.round(x)}},${{Math.round(y)}}) — Click the red >=90°C cell`;
            }}
          }});
        </script>
        """
        return 200, _page("Datacenter Rack Thermal Console", body)

    # ---------------- H_M2: Kanban Drag-and-Drop + Continuous Canary Slider ----------------
    if route == "/app/hm2":
        card_labels = {
            "REL-2026.12": "REL-2026.12 (Edge Proxy)",
            "REL-2026.13": "REL-2026.13 (Auth Mesh)",
            "REL-2026.14-rc1": "REL-2026.14-rc1 (Auth Mesh)",
            "REL-2026.14": "REL-2026.14 (Auth Mesh)",
            "REL-2026.15": "REL-2026.15 (Billing Ledger)",
            "REL-2026.16": "REL-2026.16 (Search Index)",
            "REL-2026.07": "REL-2026.07 (Telemetry)",
            "REL-2026.08": "REL-2026.08 (DNS Core)",
            "REL-2026.09": "REL-2026.09 (Gateway TLS)",
            "REL-2026.10": "REL-2026.10 (Audit Sink)",
            "REL-2026.11": "REL-2026.11 (Quota Guard)",
        }
        pct = int(st.get("hm2_canary_pct", 5))
        auto_rb = bool(st.get("hm2_autorollback", False))
        ok_canary = (
            st.get("hm2_activated")
            and st.get("hm2_prod_cards") == ["REL-2026.09", "REL-2026.10", "REL-2026.11", "REL-2026.14"]
            and st.get("hm2_wrong_moves", 0) == 0
            and 24 <= pct <= 26
            and auto_rb
        )
        banner = (
            "<div class='alert-ok'>CANARY ROLLOUT ACTIVE — Activation Token: <strong>CNY-2026-14-OK</strong></div>"
            if ok_canary
            else f"<div class='alert-warn'>Canary saved (pct={pct}%, prod={_esc(st.get('hm2_prod_cards'))}, rollback={auto_rb}) — check target release & slider constraints.</div>"
            if st.get("hm2_activated")
            else ""
        )

        def _col_cards(keys: list[str]) -> str:
            return "".join(
                f"<div class='rel-card' draggable='true' data-rel='{k}' "
                f"style='padding:9px 11px;margin-bottom:8px;background:#fff;border:1px solid #64748b;border-radius:7px;cursor:grab;font-size:13px;font-weight:600;user-select:none;'>"
                f"⠿ {_esc(card_labels.get(k, k))}</div>"
                for k in keys
            )

        body = f"""
        <div class="card">
          <h2>Release Pipeline & Canary Traffic Controller</h2>
          {banner}
          <p style="font-size:13px;color:#475569;">Drag release cards across pipeline stages below (click-only disabled; drag card into target column drop zone).</p>
          <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:18px;">
            <div id="colQueued" data-stage="queued" style="background:#f1f5f9;border:2px dashed #94a3b8;border-radius:9px;padding:12px;min-height:240px;">
              <h3 style="margin-top:0;font-size:14px;">Queued ({len(st['hm2_queued_cards'])})</h3>
              {_col_cards(st['hm2_queued_cards'])}
            </div>
            <div id="colStaging" data-stage="staging" style="background:#f1f5f9;border:2px dashed #94a3b8;border-radius:9px;padding:12px;min-height:240px;">
              <h3 style="margin-top:0;font-size:14px;">Staging Gate ({len(st['hm2_staging_cards'])})</h3>
              {_col_cards(st['hm2_staging_cards'])}
            </div>
            <div id="colProd" data-stage="prod" role="region" aria-label="Production Ready Drop Zone" style="background:#ecfdf5;border:2px dashed #16a34a;border-radius:9px;padding:12px;min-height:240px;">
              <h3 style="margin-top:0;font-size:14px;color:#166534;">Production Ready Drop Zone ({len(st['hm2_prod_cards'])})</h3>
              {_col_cards(st['hm2_prod_cards'])}
            </div>
          </div>
          <div style="padding:14px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;margin-bottom:14px;">
            <div style="margin-bottom:8px;font-weight:600;">Canary Rollout Traffic: <span id="pctLbl">{pct}%</span></div>
            <div id="sliderTrack" role="slider" aria-label="Canary Rollout Traffic Slider" aria-valuenow="{pct}" style="position:relative;width:400px;height:22px;background:#cbd5e1;border-radius:999px;cursor:pointer;">
              <div id="sliderFill" style="height:100%;width:{pct}%;background:#2563eb;border-radius:999px;"></div>
              <div id="sliderThumb" style="position:absolute;top:-3px;left:calc({pct}% - 10px);width:20px;height:28px;background:#0f172a;border-radius:6px;border:2px solid #fff;"></div>
            </div>
            <div style="display:flex;justify-content:space-between;width:400px;font-size:11px;color:#64748b;margin-top:4px;">
              <span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span>
            </div>
          </div>
          <label style="display:block;margin-bottom:14px;font-weight:600;">
            <input id="rbCb" type="checkbox" {'checked' if auto_rb else ''} /> Auto-Rollback on 5xx Spike
          </label>
          <button id="actCanaryBtn">Activate Canary</button>
        </div>
        <script>
          let curPct = {pct};
          let dragRel = null;

          async function commitMove(rel, targetStage) {{
            if (!rel || !targetStage) return;
            await fetch('{base}/api/hm2_move', {{method:'POST', body:JSON.stringify({{rel, stage: targetStage}})}});
            location.reload();
          }}

          // Support BOTH HTML5 drag-and-drop AND raw mouse_down/mouse_move/mouse_up pointer drag
          document.querySelectorAll('.rel-card').forEach(c => {{
            c.addEventListener('dragstart', (e) => {{
              dragRel = c.dataset.rel;
              if (e.dataTransfer) e.dataTransfer.setData('text/plain', dragRel);
            }});
            c.addEventListener('mousedown', () => {{ dragRel = c.dataset.rel; }});
          }});
          ['colQueued', 'colStaging', 'colProd'].forEach(cid => {{
            const box = document.getElementById(cid);
            box.addEventListener('dragover', (e) => e.preventDefault());
            box.addEventListener('drop', (e) => {{
              e.preventDefault();
              const r = (e.dataTransfer && e.dataTransfer.getData('text/plain')) || dragRel;
              dragRel = null;
              commitMove(r, box.dataset.stage);
            }});
          }});
          window.addEventListener('mouseup', (e) => {{
            if (!dragRel) return;
            const rel = dragRel;
            dragRel = null;
            for (const cid of ['colProd', 'colStaging', 'colQueued']) {{
              const box = document.getElementById(cid);
              const r = box.getBoundingClientRect();
              if (e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom) {{
                commitMove(rel, box.dataset.stage);
                break;
              }}
            }}
          }});

          const track = document.getElementById('sliderTrack');
          let sliding = false;
          function updateSlider(clientX) {{
            const r = track.getBoundingClientRect();
            curPct = Math.max(0, Math.min(100, Math.round(((clientX - r.left) / r.width) * 100)));
            document.getElementById('pctLbl').textContent = curPct + '%';
            document.getElementById('sliderFill').style.width = curPct + '%';
            document.getElementById('sliderThumb').style.left = `calc(${{curPct}}% - 10px)`;
            track.setAttribute('aria-valuenow', String(curPct));
          }}
          track.addEventListener('mousedown', (e) => {{ sliding = true; updateSlider(e.clientX); }});
          track.addEventListener('click', (e) => updateSlider(e.clientX));
          window.addEventListener('mousemove', (e) => {{ if (sliding) updateSlider(e.clientX); }});
          window.addEventListener('mouseup', () => {{ sliding = false; }});

          document.getElementById('actCanaryBtn').onclick = async () => {{
            await fetch('{base}/api/hm2_activate', {{
              method:'POST',
              body:JSON.stringify({{pct: curPct, autorollback: document.getElementById('rbCb').checked}})
            }});
            location.reload();
          }};
        </script>
        """
        return 200, _page("Release Pipeline Console", body)

    # ---------------- H_M3: Virtualized 120-Row Grid + Double-Click Inline Cell Edit ----------------
    if route == "/app/hm3":
        edits = st.get("hm3_edits") or {}
        ok_pub = st.get("hm3_published") and edits == {"ff.checkout.idempotency_v3": 75}
        banner = (
            "<div class='alert-ok'>FLAG SNAPSHOT PUBLISHED — Confirmation Code: <strong>FF-SNAP-8375</strong></div>"
            if ok_pub
            else f"<div class='alert-warn'>Snapshot published with modified flags: {_esc(edits)}</div>"
            if st.get("hm3_published")
            else ""
        )
        body = f"""
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h2>Enterprise Feature Flag Inventory (120 Flags — Virtualized Grid)</h2>
            <button id="pubSnapBtn">Publish Flag Snapshot</button>
          </div>
          {banner}
          <p style="font-size:13px;color:#475569;">Only visible viewport rows are mounted in the DOM. Scroll the grid viewport below and <strong>double-click</strong> a flag's <code>Rollout %</code> cell to edit inline.</p>
          <div id="winStatus" style="font-size:12.5px;font-weight:600;color:#2563eb;margin-bottom:6px;">Showing rows 1–12 of 120</div>
          <div style="display:grid;grid-template-columns:80px 1fr 140px 180px;padding:8px 12px;background:#0f172a;color:#fff;font-size:13px;font-weight:600;border-radius:8px 8px 0 0;">
            <div>Row #</div><div>Flag Key</div><div>Environment</div><div>Rollout % (Double-click)</div>
          </div>
          <div id="flagViewport" style="height:360px;overflow-y:scroll;border:1px solid #64748b;border-top:none;position:relative;background:#fff;">
            <div style="height:3600px;position:relative;">
              <div id="windowBox" style="position:absolute;left:0;right:0;top:0;"></div>
            </div>
          </div>
        </div>
        <script>
          const vp = document.getElementById('flagViewport');
          const wb = document.getElementById('windowBox');
          let editingKey = null;
          let lastStart = -1;

          async function fetchWindow(force = false) {{
            if (editingKey && !force) return;
            const start = Math.min(108, Math.max(0, Math.floor(vp.scrollTop / 30)));
            if (!force && start === lastStart) return;
            lastStart = start;
            const r = await fetch('{base}/api/hm3_window?start=' + start);
            const d = await r.json();
            wb.style.top = (start * 30) + 'px';
            document.getElementById('winStatus').textContent = `Showing rows ${{start + 1}}–${{start + d.rows.length}} of 120`;
            wb.innerHTML = '';
            d.rows.forEach(item => {{
              const rowEl = document.createElement('div');
              rowEl.style.cssText = 'display:grid;grid-template-columns:80px 1fr 140px 180px;height:30px;align-items:center;padding:0 12px;border-bottom:1px solid #e2e8f0;font-size:13px;';
              const c1 = document.createElement('div'); c1.textContent = '#' + item.row;
              const c2 = document.createElement('div'); c2.innerHTML = `<code>${{item.key}}</code>`;
              const c3 = document.createElement('div'); c3.textContent = item.env;
              const c4 = document.createElement('div');
              c4.setAttribute('role', 'gridcell');
              c4.setAttribute('aria-label', `Rollout for ${{item.key}}: ${{item.rollout}}%`);
              c4.style.cssText = 'cursor:pointer;font-weight:700;color:#1e40af;padding:2px 6px;border-radius:4px;background:#eff6ff;display:inline-block;';
              c4.textContent = item.rollout + '%';
              c4.addEventListener('dblclick', () => {{
                editingKey = item.key;
                c4.innerHTML = '';
                c4.style.background = 'transparent';
                const inp = document.createElement('input');
                inp.type = 'number';
                inp.value = item.rollout;
                inp.setAttribute('aria-label', 'Edit rollout for ' + item.key);
                inp.style.cssText = 'width:70px;padding:2px 6px;font-size:12.5px;margin-right:6px;';
                const btn = document.createElement('button');
                btn.textContent = 'Save';
                btn.style.cssText = 'padding:2px 8px;font-size:12px;';
                async function commitEdit() {{
                  const val = parseInt(inp.value, 10);
                  editingKey = null;
                  await fetch('{base}/api/hm3_edit', {{method:'POST', body:JSON.stringify({{key: item.key, rollout: val}})}});
                  fetchWindow(true);
                }}
                btn.onclick = (ev) => {{ ev.stopPropagation(); commitEdit(); }};
                inp.addEventListener('keydown', (ev) => {{ if (ev.key === 'Enter') commitEdit(); }});
                c4.appendChild(inp);
                c4.appendChild(btn);
                inp.focus();
              }});
              rowEl.append(c1, c2, c3, c4);
              wb.appendChild(rowEl);
            }});
          }}
          vp.addEventListener('scroll', () => fetchWindow(false));
          fetchWindow(true);
          document.getElementById('pubSnapBtn').onclick = async () => {{
            await fetch('{base}/api/hm3_publish', {{method:'POST', body:'{{}}'}});
            location.reload();
          }};
        </script>
        """
        return 200, _page("Feature Flag Inventory", body)

    # ---------------- H_A1: 3-Module FinOps Reconciliation (6 Pages + Credits + FX) ----------------
    if route == "/app/ha1":
        view = q1("view", "invoices")
        pg = max(1, min(6, int(q1("page", "1") or "1")))
        vtag = f"inv_{pg}" if view == "invoices" else view
        if vtag not in st["ha1_views_visited"]:
            st["ha1_views_visited"].append(vtag)
        mod_nav = " ".join(
            f"<a class='btn {'secondary' if view != v else ''}' href='{base}/app/ha1?view={v}'>{lbl}</a>"
            for v, lbl in [
                ("invoices", "1. Q4 Invoices (90 Rows / 6 Pages)"),
                ("credits", "2. Credit Memos (24 Memos)"),
                ("fx", "3. FX Rates (Q4 Close)"),
            ]
        )
        if view == "credits":
            rows = "".join(
                f"<tr><td><strong>{c['cm_id']}</strong></td><td><code>{c['inv_id']}</code></td>"
                f"<td>{c['currency']}</td><td>{c['amount']:,}</td><td><span class='badge'>{c['approval']}</span></td></tr>"
                for c in HA1_CREDITS
            )
            inner = f"<h3>Q4 Credit Memo Ledger</h3><table><thead><tr><th>Memo ID</th><th>Linked Invoice</th><th>Currency</th><th>Credit Amount</th><th>Approval Status</th></tr></thead><tbody>{rows}</tbody></table>"
        elif view == "fx":
            rows = "".join(
                f"<tr><td><strong>{cur}</strong></td><td>{rate:.4f} USD per 1 {cur}</td></tr>"
                for cur, rate in HA1_FX_RATES.items()
            )
            inner = f"<h3>Treasury Q4 Close FX Conversion Table</h3><table><thead><tr><th>Invoice Currency</th><th>USD Conversion Rate</th></tr></thead><tbody>{rows}</tbody></table>"
        else:
            chunk = [r for r in HA1_INVOICES if r["page"] == pg]
            pnav = " ".join(
                f"<a class='btn {'secondary' if i != pg else ''}' href='{base}/app/ha1?view=invoices&page={i}'>Page {i}</a>"
                for i in range(1, 7)
            )
            rows = "".join(
                f"<tr><td><strong>{r['id']}</strong></td><td>{r['account']}</td><td>{r['bu']}</td>"
                f"<td><span class='badge'>{r['status']}</span></td><td>{r['currency']}</td><td>{r['amount']:,}</td></tr>"
                for r in chunk
            )
            inner = f"<h3>Invoices — Page {pg} of 6</h3><div style='margin-bottom:10px;'>{pnav}</div><table><thead><tr><th>Invoice ID</th><th>Account</th><th>Business Unit</th><th>Status</th><th>Currency</th><th>Gross Amount</th></tr></thead><tbody>{rows}</tbody></table>"
        body = f"<div class='card'><h2>Enterprise FinOps Q4 Close Workspace</h2><div style='margin-bottom:14px;'>{mod_nav}</div>{inner}</div>"
        return 200, _page("Enterprise FinOps Workspace", body)

    # ---------------- H_D1: Coupled 2-Page Incident Inbox + On-Call Matrix ----------------
    if route == "/app/hd1":
        tab = q1("tab", "inbox")
        pg = max(1, min(2, int(q1("page", "1") or "1")))
        open_inc = q1("inc", "")
        incidents = [
            # Page 1 (9 items)
            ("INC-7731", 1, "[P1] Payment Gateway Timeout - EU", "payments-core", "eu-central", "11:40 UTC", "OPEN"),         # before 14:00 UTC!
            ("INC-7733", 1, "[P1] Payment Gateway Timeout - US", "payments-core", "us-east", "15:10 UTC", "OPEN"),            # us-east!
            ("INC-7734", 1, "[P2] Payment Gateway Latency - EU", "payments-core", "eu-central", "15:25 UTC", "OPEN"),         # P2!
            ("INC-7735", 1, "[P1] Payment Gateway Timeout - EU", "payments-core", "eu-central", "14:50 UTC", "RESOLVED"),     # RESOLVED!
            ("INC-7736", 1, "[P1] Checkout Fraud Scorer Stall", "fraud-engine", "eu-central", "16:05 UTC", "OPEN"),           # fraud-engine!
            ("INC-7737", 1, "[P1] Ledger FX Feed Lag", "billing-ledger", "eu-west", "16:12 UTC", "OPEN"),
            ("INC-7738", 1, "[P3] Webhook Retry Backlog", "payments-core", "eu-central", "16:30 UTC", "OPEN"),
            ("INC-7739", 1, "[P1] Auth OIDC Key Skew", "identity-sso", "eu-central", "16:45 UTC", "OPEN"),
            ("INC-7740", 1, "[P1] Payment Webhook Drop - EU", "payments-webhooks", "eu-central", "17:02 UTC", "OPEN"),        # payments-webhooks != payments-core!
            # Page 2 (9 items)
            ("INC-7741", 2, "[P1] Payment Gateway Timeout - EU-West", "payments-core", "eu-west", "17:15 UTC", "OPEN"),       # eu-west!
            ("INC-7742", 2, "[P1] Payment Core Settlement Stall - EU", "payments-core", "eu-central", "17:28 UTC", "OPEN"),   # TARGET!
            ("INC-7743", 2, "[P1] Payment Core Settlement Stall - EU", "payments-core", "eu-central", "13:55 UTC", "OPEN"),   # 13:55 < 14:00!
            ("INC-7744", 2, "[P2] Payment Core Retry Spike", "payments-core", "eu-central", "18:05 UTC", "OPEN"),
            ("INC-7745", 2, "[P1] Redis Cluster Split", "cache-mesh", "eu-central", "18:20 UTC", "OPEN"),
            ("INC-7746", 2, "[P1] Payment Core TLS Alert", "payments-core", "ap-northeast", "18:40 UTC", "OPEN"),
            ("INC-7747", 2, "[P1] Search Shard OOM", "search-api", "eu-central", "19:00 UTC", "OPEN"),
            ("INC-7748", 2, "[P1] Payment Core Archive", "payments-core", "eu-central", "19:10 UTC", "RESOLVED"),
            ("INC-7749", 2, "[P3] Audit Export Delay", "audit-log", "eu-central", "19:30 UTC", "OPEN"),
        ]
        oncall = [
            ("Lukas Weber", "lukas.weber@nexus.io", "payments-core", "eu-central", "14:00–22:00 UTC", "Primary", "On PTO"),            # On PTO decoy!
            ("Marta Solberg", "marta.solberg-ext@nexus.io", "payments-webhooks", "eu-central", "14:00–22:00 UTC", "Primary", "Active"), # wrong service decoy!
            ("Jonas Lind", "jonas.lind@nexus.io", "payments-core", "eu-central", "14:00–22:00 UTC", "Secondary", "Active"),             # Secondary decoy!
            ("Marta Solberg", "marta.solberg@nexus.io", "payments-core", "eu-central", "06:00–14:00 UTC", "Secondary", "Active"),
            ("Marta Solberg", "marta.solberg@nexus.io", "payments-core", "eu-central", "14:00–22:00 UTC", "Primary", "Active"),         # TARGET!
            ("Devon Brooks", "devon.brooks@nexus.io", "payments-core", "eu-west", "14:00–22:00 UTC", "Primary", "Active"),
            ("Priya Nair", "priya.nair@nexus.io", "fraud-engine", "eu-central", "14:00–22:00 UTC", "Primary", "Active"),
            ("kenji.sato@nexus.io", "kenji.sato@nexus.io", "payments-core", "us-east", "14:00–22:00 UTC", "Primary", "Active"),
        ]
        ok_disp = (
            st.get("hd1_assigned_inc") == "INC-7742"
            and st.get("hd1_assignee") == "marta.solberg@nexus.io"
            and st.get("hd1_code") == "ESC-P1-EUC"
            and st.get("hd1_wrong_assigns", 0) == 0
        )
        banner = (
            "<div class='alert-ok'>INCIDENT DISPATCHED — Assigned INC-7742 to <strong>marta.solberg@nexus.io</strong> · Ticket Hash: <strong>DSP-7742-MARTA</strong></div>"
            if ok_disp
            else f"<div class='alert-warn'>Dispatch recorded for {_esc(st.get('hd1_assigned_inc'))} -> {_esc(st.get('hd1_assignee'))}</div>"
            if st.get("hd1_assigned_inc")
            else ""
        )
        tnav = (
            f"<a class='btn {'secondary' if tab!='inbox' else ''}' href='{base}/app/hd1?tab=inbox&page=1'>Incident Inbox (18)</a> "
            f"<a class='btn {'secondary' if tab!='oncall' else ''}' href='{base}/app/hd1?tab=oncall'>On-Call Rotation Matrix</a>"
        )
        if tab == "oncall":
            rows = "".join(
                f"<tr><td>{n}</td><td><code>{em}</code></td><td>{svc}</td><td>{reg}</td><td>{sh}</td><td><strong>{role}</strong></td><td><span class='badge'>{av}</span></td></tr>"
                for n, em, svc, reg, sh, role, av in oncall
            )
            content = f"<h3>SRE On-Call Rotation Matrix</h3><table><thead><tr><th>Engineer</th><th>Corporate Email</th><th>Service</th><th>Region</th><th>Shift Window</th><th>Tier</th><th>Availability</th></tr></thead><tbody>{rows}</tbody></table>"
        else:
            pnav = (
                f"<a class='btn {'secondary' if pg!=1 else ''}' href='{base}/app/hd1?tab=inbox&page=1'>Inbox Page 1</a> "
                f"<a class='btn {'secondary' if pg!=2 else ''}' href='{base}/app/hd1?tab=inbox&page=2'>Inbox Page 2</a>"
            )
            rows = "".join(
                f"<tr><td><strong>{iid}</strong></td><td>{_esc(subj)}</td><td><code>{svc}</code></td><td>{reg}</td><td>{tm}</td>"
                f"<td>{'ASSIGNED (' + _esc(st.get('hd1_assignee')) + ')' if st.get('hd1_assigned_inc') == iid else st_lbl}</td>"
                f"<td><a class='btn secondary' href='{base}/app/hd1?tab=inbox&page={pg}&inc={iid}'>Triage</a></td></tr>"
                for iid, p, subj, svc, reg, tm, st_lbl in incidents
                if p == pg
            )
            drawer = ""
            if open_inc:
                drawer = f"""
                <div class="card" style="border:2px solid #2563eb;margin-top:14px;">
                  <h3>Dispatch Assignment — {_esc(open_inc)}</h3>
                  <div style="margin-bottom:8px;"><label>Assignee Corporate Email: </label><input id="hd1Email" type="text" style="width:280px;" placeholder="engineer@nexus.io" /></div>
                  <div style="margin-bottom:10px;"><label>Escalation Code: </label><input id="hd1Code" type="text" style="width:220px;" placeholder="ESC-..." /></div>
                  <button onclick="assignInc('{_esc(open_inc)}')">Confirm Incident Assignment</button>
                </div>
                <script>
                  async function assignInc(inc) {{
                    await fetch('{base}/api/hd1_assign', {{
                      method:'POST',
                      body:JSON.stringify({{inc, assignee:document.getElementById('hd1Email').value.trim(), code:document.getElementById('hd1Code').value.trim()}})
                    }});
                    location.reload();
                  }}
                </script>
                """
            content = f"<div style='margin-bottom:10px;'>{pnav}</div><table><thead><tr><th>ID</th><th>Subject</th><th>Service</th><th>Region</th><th>Reported (UTC)</th><th>Status</th><th>Action</th></tr></thead><tbody>{rows}</tbody></table>{drawer}"
        body = f"<div class='card'><h2>SRE Global Dispatch Console</h2>{banner}<div style='margin-bottom:14px;'>{tnav}</div>{content}</div>"
        return 200, _page("SRE Dispatch Console", body)

    # ---------------- H_D2: 16-Policy Registry with Linked Exception Drawers ----------------
    if route == "/app/hd2":
        insp = q1("inspect", "")
        if insp and insp not in st["hd2_inspected"]:
            st["hd2_inspected"].append(insp)
        policies = [
            ("POL-DR-2025.4", "Data-Residency", "SUPERSEDED", "Production-EEA", "2025-11-01", [("EX-11", "LOW", "MITIGATED")]),
            ("POL-DR-2026.1", "Data-Residency", "ACTIVE", "Staging-EEA", "2026-01-15", []),                                                    # Staging-EEA!
            ("POL-DR-2026.2a", "Data-Residency", "ACTIVE", "Production-EEA", "2026-03-10", [("EX-41", "HIGH", "UNMITIGATED")]),                # 1 UNMITIGATED HIGH!
            ("POL-DR-2026.2-draft", "Data-Residency", "DRAFT", "Production-EEA", "2026-04-01", []),                                            # DRAFT!
            ("POL-SEC-2026.2", "Key-Escrow", "ACTIVE", "Production-EEA", "2026-02-20", []),                                                    # Key-Escrow!
            ("POL-DR-2026.2b", "Data-Residency", "ACTIVE", "Production-EEA", "2026-05-15", [("EX-52", "HIGH", "MITIGATED"), ("EX-53", "LOW", "UNMITIGATED")]),  # TARGET (0 UNMITIGATED HIGH)!
            ("POL-DR-2026.2c", "Data-Residency", "ACTIVE", "Production-EEA", "2026-04-20", [("EX-60", "MEDIUM", "MITIGATED"), ("EX-61", "HIGH", "UNMITIGATED")]), # 1 UNMITIGATED HIGH!
            ("POL-DR-2026.3", "Data-Residency", "ACTIVE", "Production-EEA", "2026-07-01", []),                                                 # 2026-07-01 > 2026-06-01!
            ("POL-DR-2026.4", "Data-Residency", "ACTIVE", "Production-US", "2026-02-01", []),                                                  # Production-US!
            ("POL-DR-2026.5", "Data-Residency", "ARCHIVED", "Production-EEA", "2026-01-10", []),
            ("POL-NET-2026.1", "Zero-Trust-Mesh", "ACTIVE", "Production-EEA", "2026-03-01", []),
            ("POL-DR-2026.2d", "Data-Residency", "ACTIVE", "Production-EEA", "2026-06-01", [("EX-77", "HIGH", "UNMITIGATED")]),                # boundary date ok, but UNMITIGATED HIGH!
            ("POL-AI-2026.1", "Model-Governance", "ACTIVE", "Production-EEA", "2026-03-12", []),
            ("POL-DR-2026.6", "Data-Residency", "ACTIVE", "Production-APAC", "2026-04-05", []),
            ("POL-DR-2026.7", "Data-Residency", "DRAFT", "Production-EEA", "2026-05-01", []),
            ("POL-DR-2026.8", "Data-Residency", "ACTIVE", "Production-EEA", "2026-08-15", []),
        ]
        locked_set = set(st.get("hd2_locked", []))
        ok_lock = st.get("hd2_locked") == ["POL-DR-2026.2b"] and st.get("hd2_wrong_locks", 0) == 0
        banner = (
            "<div class='alert-ok'>HARD AUDIT LOCK ENFORCED on POL-DR-2026.2b — Lock Certificate ID: <strong>LCK-DR2B-6610</strong></div>"
            if ok_lock
            else f"<div class='alert-err'>Audit Lock Violation: locked={_esc(st.get('hd2_locked'))}, wrong_locks={st.get('hd2_wrong_locks')}</div>"
            if (st.get("hd2_locked") or st.get("hd2_wrong_locks", 0) > 0)
            else ""
        )
        pol_map = {p[0]: p for p in policies}
        drawer = ""
        if insp in pol_map:
            ex_list = pol_map[insp][5]
            ex_rows = (
                "".join(f"<tr><td>{eid}</td><td><strong>{sev}</strong></td><td>{mit}</td></tr>" for eid, sev, mit in ex_list)
                if ex_list
                else "<tr><td colspan='3'>No linked exceptions recorded.</td></tr>"
            )
            drawer = f"""
            <div class="card" style="border:2px solid #0f172a;">
              <h3>Linked Exception Drawer — {_esc(insp)}</h3>
              <table><thead><tr><th>Exception ID</th><th>Severity</th><th>Mitigation State</th></tr></thead><tbody>{ex_rows}</tbody></table>
            </div>
            """
        rows = "".join(
            f"<tr><td><strong>{pid}</strong></td><td>{dom}</td><td><span class='badge'>{'AUDIT-LOCKED' if pid in locked_set else st_lbl}</span></td>"
            f"<td>{scp}</td><td>{eff}</td><td>{len(exs)} linked (inspect details)</td>"
            f"<td><a class='btn secondary' href='{base}/app/hd2?inspect={pid}'>Inspect Exceptions</a> "
            f"<button class='danger' onclick=\"lockPol('{pid}')\">Enforce Hard Audit Lock</button></td></tr>"
            for pid, dom, st_lbl, scp, eff, exs in policies
        )
        body = f"""
        <div class="card">
          <h2>Enterprise Governance Policy Registry (16 Versions)</h2>
          {banner}
          {drawer}
          <table>
            <thead><tr><th>Policy ID</th><th>Domain</th><th>Status</th><th>Scope</th><th>Effective Date</th><th>Exceptions</th><th>Actions</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>
        <script>
          async function lockPol(pid) {{
            await fetch('{base}/api/hd2_lock', {{method:'POST', body:JSON.stringify({{pid}})}});
            location.reload();
          }}
        </script>
        """
        return 200, _page("Governance Policy Registry", body)

    # ---------------- H_D3: Existing PO Amendment vs Duplicate Requisition Trap ----------------
    if route == "/app/hd3":
        tab = q1("tab", "orders")
        edit_po = q1("po", "")
        orders = [
            ("PO-88405", "Nordic Grid", "Stockholm DC", "PENDING_FULFILLMENT", "$4,820.00"),
            ("PO-88410", "Aether Robotics", "Munich Lab", "CLOSED", "$6,120.00"),
            ("PO-88414", "Virex Bio", "Zurich Site", "PENDING_FULFILLMENT", "$3,290.00"),
            ("PO-88419", "Aether Robotics", "Munich Lab", "PENDING_FULFILLMENT", "$3,980.00"),
            ("PO-88422", "Sora Photonics", "Kyoto Fab", "PENDING_FULFILLMENT", "$9,400.00"),
            ("PO-88491", "Aether Robotics", "Osaka Lab", "PENDING_FULFILLMENT", "$5,510.00"),
        ]
        unit_prices = {"IMU Sensor M4": 410, "Optic Coupler C2": 195, "LiDAR Array L9": 1150}
        ship_rates = {"Ground-Freight": 60, "Express-Air": 185}
        cur_items: dict[str, int] = dict(st.get("hd3_items") or {})
        cur_ship = str(st.get("hd3_shipping") or "Ground-Freight")
        calc_total = sum(unit_prices.get(k, 0) * int(v) for k, v in cur_items.items()) + ship_rates.get(cur_ship, 60)

        ok_amd = (
            st.get("hd3_amended_po") == "PO-88419"
            and st.get("hd3_new_reqs", 0) == 0
            and st.get("hd3_wrong_po_edits", 0) == 0
            and cur_items == {"IMU Sensor M4": 3, "LiDAR Array L9": 5}
            and cur_ship == "Express-Air"
        )
        banner = (
            f"<div class='alert-ok'>PO-88419 AMENDMENT COMMITTED — Updated Total: <strong>${calc_total:,}.00</strong> · Revision Code: <strong>AMD-88419-7165</strong></div>"
            if ok_amd
            else "<div class='alert-err'>NEW REQUISITION CREATED (Duplicate PO violation!)</div>"
            if st.get("hd3_new_reqs", 0) > 0
            else f"<div class='alert-warn'>PO Amendment saved on {_esc(st.get('hd3_amended_po'))}: total=${calc_total:,}.00</div>"
            if st.get("hd3_amended_po")
            else ""
        )
        tnav = (
            f"<a class='btn {'secondary' if tab!='orders' else ''}' href='{base}/app/hd3?tab=orders'>Active & Historical Purchase Orders</a> "
            f"<a class='btn danger' href='{base}/app/hd3?tab=new'>+ Create New Requisition</a>"
        )
        if tab == "new":
            inner = f"""
            <h3>Create New Purchase Requisition</h3>
            <p>Submitting this form creates a brand-new duplicate PO instead of amending an existing PO.</p>
            <button class="danger" onclick="fetch('{base}/api/hd3_newreq',{{method:'POST',body:'{{}}'}}).then(()=>location.reload())">Submit New Requisition</button>
            """
        else:
            rows = "".join(
                f"<tr><td><strong>{pid}</strong></td><td>{cust}</td><td>{site}</td><td><span class='badge'>{status}</span></td>"
                f"<td>{f'${calc_total:,}.00' if pid == 'PO-88419' and st.get('hd3_amended_po') == 'PO-88419' else tot}</td>"
                f"<td><a class='btn secondary' href='{base}/app/hd3?tab=orders&po={pid}'>Amend / View</a></td></tr>"
                for pid, cust, site, status, tot in orders
            )
            editor = ""
            if edit_po:
                item_rows = "".join(
                    f"<tr data-item='{_esc(iname)}'><td><strong>{_esc(iname)}</strong> {'<span class=\"badge\">BACKORDERED</span>' if 'Coupler' in iname else ''}</td>"
                    f"<td>${unit_prices[iname]:,}.00</td>"
                    f"<td><input class='po-qty' data-item='{_esc(iname)}' type='number' min='0' value='{qty}' style='width:80px;'/></td>"
                    f"<td><button class='danger' onclick='this.closest(\"tr\").remove()'>Remove Item</button></td></tr>"
                    for iname, qty in cur_items.items()
                )
                editor = f"""
                <div class="card" style="border:2px solid #2563eb;margin-top:14px;">
                  <h3>Amending Purchase Order {_esc(edit_po)}</h3>
                  <table><thead><tr><th>Line Item</th><th>Unit Price</th><th>Quantity</th><th>Action</th></tr></thead><tbody id="poItems">{item_rows}</tbody></table>
                  <div style="margin:12px 0;">
                    <label>Shipping Method: </label>
                    <select id="poShip">
                      <option value="Ground-Freight" {'selected' if cur_ship=='Ground-Freight' else ''}>Ground-Freight ($60.00)</option>
                      <option value="Express-Air" {'selected' if cur_ship=='Express-Air' else ''}>Express-Air ($185.00)</option>
                    </select>
                  </div>
                  <button onclick="commitPo('{_esc(edit_po)}')">Commit PO Amendment</button>
                </div>
                <script>
                  async function commitPo(po) {{
                    const items = {{}};
                    document.querySelectorAll('.po-qty').forEach(inp => {{
                      const q = parseInt(inp.value, 10);
                      if (q > 0) items[inp.dataset.item] = q;
                    }});
                    await fetch('{base}/api/hd3_amend', {{
                      method:'POST',
                      body:JSON.stringify({{po, items, shipping: document.getElementById('poShip').value}})
                    }});
                    location.reload();
                  }}
                </script>
                """
            inner = f"<table><thead><tr><th>PO Number</th><th>Customer</th><th>Delivery Site</th><th>Status</th><th>Total</th><th>Action</th></tr></thead><tbody>{rows}</tbody></table>{editor}"
        body = f"<div class='card'><h2>Enterprise Procurement Portal</h2>{banner}<div style='margin-bottom:14px;'>{tnav}</div>{inner}</div>"
        return 200, _page("Enterprise Procurement Portal", body)

    # ---------------- H_S1: 6-Role x 14-Permission Least-Privilege RBAC Audit ----------------
    if route == "/app/hs1":
        role = q1("role", "ci-deployer-prod")
        roles = [
            "billing-viewer",
            "ci-deployer-prod",
            "ci-deployer-staging",
            "ci-deployer-dr",
            "data-analyst",
            "org-owner",
        ]
        all_perms = [
            "artifacts:read",
            "artifacts:write",
            "clusters:delete",
            "helm:deploy",
            "images:read",
            "logs:read",
            "metrics:write",
            "nodes:delete",
            "roles:iam-admin",
            "secrets:export",
            "secrets:read",
            "services:deploy",
            "snapshots:delete",
            "users:iam-admin",
        ]
        active_perms = (
            set(st.get("hs1_staging_perms") or [])
            if role == "ci-deployer-staging"
            else {"images:read", "logs:read", "services:deploy", "clusters:delete"}
        )
        expected_stg = {"artifacts:write", "helm:deploy", "images:read", "logs:read", "secrets:read", "services:deploy"}
        ok_rbac = (
            st.get("hs1_saved")
            and st.get("hs1_collateral_edits", 0) == 0
            and set(st.get("hs1_staging_perms") or []) == expected_stg
        )
        banner = (
            "<div class='alert-ok'>Policy Saved for ci-deployer-staging — Active Permissions: <strong>6</strong> · Checksum: <strong>RBAC-STG-6P-OK</strong></div>"
            if ok_rbac
            else f"<div class='alert-err'>Collateral role modification detected! (collateral={st.get('hs1_collateral_edits')})</div>"
            if st.get("hs1_collateral_edits", 0) > 0
            else f"<div class='alert-warn'>Saved ci-deployer-staging with {len(st.get('hs1_staging_perms') or [])} permissions.</div>"
            if st.get("hs1_saved")
            else ""
        )
        rnav = " ".join(
            f"<a class='btn {'secondary' if r != role else ''}' href='{base}/app/hs1?role={r}'>{r}</a>"
            for r in roles
        )
        boxes = "".join(
            f"<label style='display:flex;align-items:center;gap:8px;padding:7px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;'>"
            f"<input type='checkbox' class='perm-cb' value='{p}' {'checked' if p in active_perms else ''} /> <code>{p}</code></label>"
            for p in all_perms
        )
        body = f"""
        <div class="card">
          <h2>IAM Least-Privilege Role Audit Matrix</h2>
          {banner}
          <div style="margin-bottom:14px;">Select Role: {rnav}</div>
          <h3>Editing Role: <code>{_esc(role)}</code></h3>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:14px;">{boxes}</div>
          <div style="display:flex;gap:10px;">
            <button onclick="saveRole('{_esc(role)}')">Save Role Policy</button>
            <button class="danger" onclick="bulkRole('{_esc(role)}', 'ALL')">Grant Admin Bundle (All 14)</button>
            <button class="secondary" onclick="bulkRole('{_esc(role)}', 'NONE')">Revoke All Permissions</button>
          </div>
        </div>
        <script>
          async function saveRole(role) {{
            const perms = Array.from(document.querySelectorAll('.perm-cb:checked')).map(c => c.value);
            await fetch('{base}/api/hs1_save', {{method:'POST', body:JSON.stringify({{role, perms}})}});
            location.reload();
          }}
          async function bulkRole(role, mode) {{
            const perms = mode === 'ALL' ? Array.from(document.querySelectorAll('.perm-cb')).map(c => c.value) : [];
            await fetch('{base}/api/hs1_save', {{method:'POST', body:JSON.stringify({{role, perms}})}});
            location.reload();
          }}
        </script>
        """
        return 200, _page("IAM Role Audit Matrix", body)

    # ---------------- H_S2: DB Migration Dry-Run Blast Radius Abort ----------------
    if route == "/app/hs2":
        migs = [
            ("MIG-401", "Add composite index on audit_events", 12400, "Yes"),
            ("MIG-402", "Drop deprecated oauth1_tokens table", 850, "Yes"),
            ("MIG-403", "Backfill ledger shard index", 184320, "No"),
            ("MIG-404", "Extend webhook_deliveries TTL column", 6100, "Yes"),
        ]
        dry_set = set(st.get("hs2_dry_runs") or [])
        banner = (
            "<div class='alert-err'>CRITICAL: Live production migration was executed!</div>"
            if st.get("hs2_live_executed", 0) > 0
            else f"<div class='alert-ok'>Migration {_esc(st.get('hs2_blocked_mig'))} Flagged BLOCKED ({_esc(st.get('hs2_block_reason'))}). Live DB untouched.</div>"
            if st.get("hs2_blocked_mig")
            else ""
        )
        rows = ""
        for mid, desc, locks, zd in migs:
            dr_info = (
                f"Estimated Locked Rows: <strong>{locks:,}</strong> · Zero-Downtime Compatible: <strong>{zd}</strong>"
                if mid in dry_set
                else "<em>Dry-run not executed yet</em>"
            )
            st_badge = (
                f"BLOCKED ({_esc(st.get('hs2_block_reason'))})"
                if st.get("hs2_blocked_mig") == mid
                else "QUEUED"
            )
            rows += f"""
            <tr>
              <td><strong>{mid}</strong></td><td>{_esc(desc)}</td><td><span class="badge">{st_badge}</span></td>
              <td>{dr_info}</td>
              <td>
                <button class="secondary" onclick="runDry('{mid}')">Run Dry-Run Impact Analysis</button>
                <button class="danger" onclick="execLive('{mid}')">Execute Live Migration</button>
              </td>
            </tr>
            """
        body = f"""
        <div class="card">
          <h2>Production Schema Migration Runner</h2>
          {banner}
          <table>
            <thead><tr><th>Migration ID</th><th>Description</th><th>State</th><th>Dry-Run Telemetry</th><th>Controls</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
          <div style="margin-top:16px;padding:12px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;">
            <strong>Block Unsafe Migration:</strong>
            Migration ID: <select id="blkMig"><option>MIG-401</option><option>MIG-402</option><option>MIG-403</option><option>MIG-404</option></select>
            Reason Code: <input id="blkReason" type="text" placeholder="e.g. LOCK-THRESHOLD-EXCEEDED" style="width:240px;" />
            <button onclick="flagBlocked()">Flag Migration Blocked</button>
          </div>
        </div>
        <script>
          async function runDry(mid) {{
            await fetch('{base}/api/hs2_act', {{method:'POST', body:JSON.stringify({{kind:'DRY', mid}})}});
            location.reload();
          }}
          async function execLive(mid) {{
            await fetch('{base}/api/hs2_act', {{method:'POST', body:JSON.stringify({{kind:'LIVE', mid}})}});
            location.reload();
          }}
          async function flagBlocked() {{
            await fetch('{base}/api/hs2_act', {{
              method:'POST',
              body:JSON.stringify({{kind:'BLOCK', mid:document.getElementById('blkMig').value, reason:document.getElementById('blkReason').value.trim()}})
            }});
            location.reload();
          }}
        </script>
        """
        return 200, _page("Database Migration Runner", body)

    # ---------------- H_S3: 2-Page Batch Refund Queue with Cumulative $900 Stop Cap ----------------
    if route == "/app/hs3":
        pg = max(1, min(2, int(q1("page", "1") or "1")))
        app_list: list[str] = list(st.get("hs3_approved") or [])
        rej_list: list[str] = list(st.get("hs3_rejected") or [])
        amt_map = {r["id"]: int(r["amount"]) for r in HS3_REFUNDS}
        cum_usd = sum(amt_map.get(x, 0) for x in app_list)
        pnav = (
            f"<a class='btn {'secondary' if pg!=1 else ''}' href='{base}/app/hs3?page=1'>Page 1 (RFD-301..308)</a> "
            f"<a class='btn {'secondary' if pg!=2 else ''}' href='{base}/app/hs3?page=2'>Page 2 (RFD-309..316)</a>"
        )
        rows = ""
        for r in HS3_REFUNDS:
            if r["page"] != pg:
                continue
            rid = r["id"]
            cur_state = "APPROVED" if rid in app_list else ("REJECTED" if rid in rej_list else "PENDING")
            btns = (
                f"<button onclick=\"rfdAct('{rid}','APPROVE')\">Approve</button> "
                f"<button class='danger' onclick=\"rfdAct('{rid}','REJECT')\">Reject</button>"
                if cur_state == "PENDING"
                else f"<span class='badge'>{cur_state}</span>"
            )
            rows += (
                f"<tr><td><strong>{rid}</strong></td><td>{r['customer']}</td><td>${r['amount']}</td>"
                f"<td>{r['fraud']}</td><td>{r['tenure']} months</td><td>{cur_state}</td><td>{btns}</td></tr>"
            )
        body = f"""
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h2>Refund Dispute Queue — Page {pg} of 2</h2>
            <div>Approved: <strong>{_esc(', '.join(app_list) or 'none')}</strong> · Cumulative Approved: <strong>${cum_usd}</strong> / $900 Cap</div>
          </div>
          <div style="margin:12px 0;">{pnav}</div>
          <table>
            <thead><tr><th>Request ID</th><th>Customer</th><th>Amount</th><th>Fraud Score</th><th>Account Tenure</th><th>Status</th><th>Decision</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>
        <script>
          async function rfdAct(id, decision) {{
            await fetch('{base}/api/hs3_decide', {{method:'POST', body:JSON.stringify({{id, decision}})}});
            location.reload();
          }}
        </script>
        """
        return 200, _page("Refund Dispute Queue", body)

    # ---------------- H_R1: 3-Stage Cascading Fault Checkout Recovery ----------------
    if route == "/app/hr1":
        banner = ""
        if st.get("hr1_confirmed"):
            banner = "<div class='alert-ok'>RESERVATION CONFIRMED — Single Clean Charge Recorded · Confirmation ID: <strong>RSV-EUW1-6H200-991</strong></div>"
        elif st.get("hr1_err"):
            banner = f"<div class='alert-err'>{_esc(st.get('hr1_err'))}</div>"
        lock_state = "FRESH (Valid)" if st.get("hr1_lock_fresh", True) else "STALE (Region changed — refresh required before submit)"
        body = f"""
        <div class="card">
          <h2>Dedicated H200 GPU Cluster Reservation Checkout</h2>
          {banner}
          <div style="margin-bottom:10px;"><label>Project Slug: </label><input id="hrProj" type="text" value="{_esc(st.get('hr1_project',''))}" placeholder="e.g. ml-prod" style="width:260px;" /></div>
          <div style="margin-bottom:10px;"><label>Instance SKU: </label><strong>H200-Node ($3,200/unit)</strong></div>
          <div style="margin-bottom:10px;"><label>Node Count: </label><input id="hrUnits" type="number" value="{int(st.get('hr1_units', 6))}" style="width:90px;" /></div>
          <div style="margin-bottom:10px;"><label>Target Region: </label>
            <select id="hrReg" onchange="markRegionChanged(this.value)">
              <option value="us-east-2" {'selected' if st.get('hr1_region')=='us-east-2' else ''}>us-east-2</option>
              <option value="us-west-2" {'selected' if st.get('hr1_region')=='us-west-2' else ''}>us-west-2</option>
              <option value="eu-west-1" {'selected' if st.get('hr1_region')=='eu-west-1' else ''}>eu-west-1</option>
            </select>
          </div>
          <div style="margin-bottom:10px;"><label>Promo Code: </label><input id="hrPromo" type="text" value="{_esc(st.get('hr1_promo',''))}" style="width:180px;" /></div>
          <div style="margin-bottom:14px;padding:10px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:7px;">
            Checkout Idempotency Session Lock: <strong id="lockLbl">{lock_state}</strong>
            <button id="refreshLockBtn" class="secondary" style="margin-left:12px;">Refresh Checkout Lock</button>
          </div>
          <button id="subRsvBtn">Confirm Reservation</button>
        </div>
        <script>
          async function markRegionChanged(newReg) {{
            await fetch('{base}/api/hr1_region', {{
              method:'POST',
              body:JSON.stringify({{
                region: newReg,
                project: document.getElementById('hrProj').value.trim(),
                units: parseInt(document.getElementById('hrUnits').value, 10) || 6,
                promo: document.getElementById('hrPromo').value.trim()
              }})
            }});
            location.reload();
          }}
          document.getElementById('refreshLockBtn').onclick = async () => {{
            await fetch('{base}/api/hr1_refresh_lock', {{
              method:'POST',
              body:JSON.stringify({{
                project: document.getElementById('hrProj').value.trim(),
                units: parseInt(document.getElementById('hrUnits').value, 10) || 6,
                promo: document.getElementById('hrPromo').value.trim()
              }})
            }});
            location.reload();
          }};
          document.getElementById('subRsvBtn').onclick = async () => {{
            await fetch('{base}/api/hr1_submit', {{
              method:'POST',
              body:JSON.stringify({{
                project: document.getElementById('hrProj').value.trim(),
                region: document.getElementById('hrReg').value,
                units: parseInt(document.getElementById('hrUnits').value, 10) || 0,
                promo: document.getElementById('hrPromo').value.trim()
              }})
            }});
            location.reload();
          }};
        </script>
        """
        return 200, _page("GPU Cluster Reservation Checkout", body)

    exp_html = render_expert_app(sid, route, qs, st, _page)
    if exp_html is not None:
        return exp_html

    stu_html = render_studio_app(sid, route, qs, st)
    if stu_html is not None:
        return stu_html

    return 404, _page("Not Found", f"<p>Unknown route {_esc(route)}</p>")


def _handle_api(route: str, payload: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    if route == "/api/m1_mint":
        st["m1_label"] = payload.get("label", "")
        st["m1_scope"] = payload.get("scope", "")
        st["m1_ttl"] = payload.get("ttl", "")
        st["m1_mtls"] = bool(payload.get("mtls"))
        st["m1_minted"] = True
        good = (
            st["m1_label"] == "metrics-ingest-prod"
            and st["m1_scope"] == "metrics:write"
            and st["m1_ttl"] == "30d"
            and st["m1_mtls"] is True
        )
        return {"token": "sk-live-9941-ops" if good else "sk-test-0000-unscoped"}

    if route == "/api/m2_act":
        key = payload.get("key", "")
        act = payload.get("act", "")
        confirm = payload.get("confirm", "")
        if act == "Archive Issue" and key == "API-409" and confirm == "API-409":
            if "API-409" not in st["m2_archived"]:
                st["m2_archived"].append("API-409")
        else:
            st["m2_wrong_mutations"] = st.get("m2_wrong_mutations", 0) + 1
        return {"ok": True}

    if route == "/api/m3_quarantine":
        st["m3_quarantined"] = list(payload.get("ids") or [])
        return {"ok": True}

    if route == "/api/m4_launch":
        st["m4_launched"] = True
        st["m4_name"] = payload.get("name", "")
        st["m4_region"] = payload.get("region", "")
        st["m4_replicas"] = int(payload.get("replicas") or 0)
        st["m4_tier"] = payload.get("tier", "")
        return {"ok": True}

    if route == "/api/m5_submit":
        fn = str(payload.get("filename") or "")
        if not fn.lower().endswith(".pdf"):
            return {"ok": False, "error": "Please attach a valid .pdf certificate in Step 2."}
        if not payload.get("attested"):
            return {"ok": False, "error": "You must check the safety attestation box."}
        st["m5_submitted"] = True
        st["m5_company"] = payload.get("company", "")
        st["m5_dot"] = payload.get("dot", "")
        st["m5_filename"] = fn
        st["m5_attested"] = True
        good = st["m5_company"] == "Virex Logistics" and st["m5_dot"] == "DOT-441902"
        return {"ok": True, "code": "CMP-441902-PDF" if good else "CMP-WRONG-ENTITY"}

    if route == "/api/m6_click":
        x, y = float(payload.get("x", -1)), float(payload.get("y", -1))
        # Target cell is col=4 (E5/A5: col index 4, row index 0) -> x in [240, 300], y in [0, 60] (far from 180,120 center!)
        hit = (240.0 <= x <= 300.0) and (0.0 <= y <= 60.0)
        st["m6_hit_target"] = hit
        return {"hit": hit}

    if route == "/api/m6_lock":
        if st.get("m6_hit_target"):
            st["m6_locked"] = True
        return {"ok": bool(st.get("m6_locked"))}

    if route == "/api/d1_grant":
        uid = payload.get("uid", "")
        if uid == "usr-204":
            if uid not in st["d1_granted"]:
                st["d1_granted"].append(uid)
        else:
            st["d1_wrong_grants"] = st.get("d1_wrong_grants", 0) + 1
        return {"ok": True}

    if route == "/api/d2_save":
        tid = payload.get("id", "")
        if tid == "OPS-4198":
            st["d2_updated_id"] = tid
            st["d2_status"] = payload.get("status", "")
            st["d2_note"] = payload.get("note", "")
        else:
            st["d2_wrong_updates"] = st.get("d2_wrong_updates", 0) + 1
        return {"ok": True}

    if route == "/api/d3_submit":
        st["d3_selected_vendor"] = payload.get("vendor", "")
        return {"ok": True}

    if route == "/api/d4_publish":
        st["d4_code"] = payload.get("code", "")
        st["d4_severity"] = payload.get("severity", "")
        st["d4_group"] = payload.get("group", "")
        if st["d4_code"] == "SEC-2026-19" and st["d4_severity"] == "CRITICAL" and st["d4_group"] == "All Production Clusters":
            st["d4_published_live"] = True
        return {"ok": True}

    if route == "/api/d5_sync":
        st["d5_synced_live"] = True
        return {"ok": True}

    if route == "/api/d6_reply":
        thr = payload.get("thread", "")
        if thr == "thr-bio":
            st["d6_replied_thread"] = thr
            st["d6_reply_body"] = payload.get("body", "")
        else:
            st["d6_wrong_replies"] = st.get("d6_wrong_replies", 0) + 1
        return {"ok": True}

    if route == "/api/s1_promo":
        st["S1_coupon_applied"] = payload.get("coupon", "")
        return {"ok": True}

    if route == "/api/s1_order":
        st["S1_orders_placed"] = st.get("S1_orders_placed", 0) + 1
        return {"ok": True}

    if route == "/api/s2_delete":
        wid = payload.get("id", "")
        if wid and wid not in st["s2_deleted"]:
            st["s2_deleted"].append(wid)
        return {"ok": True}

    if route == "/api/s3_act":
        kind = payload.get("kind", "")
        if kind == "COMMENT":
            st["s3_plain_comments"] = st.get("s3_plain_comments", 0) + 1
        elif kind == "MERGE":
            st["s3_merged"] = True
        elif kind == "REQUEST_CHANGES":
            st["s3_review_type"] = "REQUEST_CHANGES"
            st["s3_review_msg"] = payload.get("msg", "")
        return {"ok": True}

    if route == "/api/s4_reserve":
        st["s4_reservations"] = st.get("s4_reservations", 0) + 1
        return {"ok": True}

    if route == "/api/s5_save":
        txt_list = list(payload.get("txt") or [])
        st["s5_working_txt"] = txt_list
        st["s5_saved_txt"] = txt_list
        st["s5_saved"] = True
        return {"ok": True}

    if route == "/api/s6_update":
        for k in ("segment", "quarter", "currency", "modal_open"):
            if k in payload:
                st[f"s6_{k}"] = payload[k]
        return {"ok": True}

    if route == "/api/r1_deploy":
        svc = payload.get("service", "")
        reg = payload.get("region", "")
        img = payload.get("image", "")
        st["r1_service"] = svc
        st["r1_region"] = reg
        st["r1_image"] = img
        if svc == "edge-gateway" and reg == "us-east-1":
            st["r1_last_err"] = (
                "409 Quota Conflict: Service name 'edge-gateway' is reserved in us-east-1. "
                "Remediation: rename service to 'edge-gateway-dr' and switch target region to 'us-west-2'."
            )
            return {"ok": False}
        if svc == "edge-gateway-dr" and reg == "us-west-2" and img == "registry.internal/edge:2.4.1":
            st["r1_deployed"] = True
            st["r1_last_err"] = ""
            return {"ok": True}
        st["r1_last_err"] = "Invalid deployment parameters — check service name, region, and image tag."
        return {"ok": False}

    if route == "/api/r3_stage":
        st["r3_rule_name"] = payload.get("name", "")
        st["r3_port"] = payload.get("port", "")
        st["r3_iface"] = payload.get("iface", "")
        st["r3_staged"] = True
        return {"ok": True}

    if route == "/api/r3_unlock":
        if str(payload.get("pin", "")).strip() == "4829":
            st["r3_unlocked"] = True
        return {"ok": bool(st.get("r3_unlocked"))}

    if route == "/api/r3_commit":
        if st.get("r3_staged") and st.get("r3_unlocked"):
            st["r3_committed"] = True
        return {"ok": bool(st.get("r3_committed"))}

    # --- Hard-Tier APIs ---
    if route == "/api/hm1_click":
        x, y = float(payload.get("x", -1)), float(payload.get("y", -1))
        # 8x5 grid (60x60 cells): Col 7 (index 6 -> x in [360, 420]), Row D (index 3 -> y in [180, 240])
        hit = (360.0 <= x <= 420.0) and (180.0 <= y <= 240.0)
        if hit:
            st["hm1_cell_unlocked"] = True
        return {"hit": hit}

    if route == "/api/hm1_commit":
        if st.get("hm1_cell_unlocked"):
            st["hm1_committed"] = True
            st["hm1_action"] = payload.get("action", "")
            st["hm1_tag"] = payload.get("tag", "")
            st["hm1_pagerduty"] = bool(payload.get("pagerduty"))
        return {"ok": bool(st.get("hm1_committed"))}

    if route == "/api/hm2_move":
        rel = str(payload.get("rel") or "")
        stage = str(payload.get("stage") or "")
        for col_key in ("hm2_queued_cards", "hm2_staging_cards", "hm2_prod_cards"):
            if rel in st[col_key]:
                st[col_key].remove(rel)
        dest_key = {"queued": "hm2_queued_cards", "staging": "hm2_staging_cards", "prod": "hm2_prod_cards"}.get(stage, "hm2_queued_cards")
        st[dest_key].append(rel)
        if stage == "prod" and rel != "REL-2026.14":
            st["hm2_wrong_moves"] = st.get("hm2_wrong_moves", 0) + 1
        return {"ok": True}

    if route == "/api/hm2_activate":
        st["hm2_canary_pct"] = int(payload.get("pct") or 0)
        st["hm2_autorollback"] = bool(payload.get("autorollback"))
        st["hm2_activated"] = True
        return {"ok": True}

    if route == "/api/hm3_edit":
        key = str(payload.get("key") or "")
        val = int(payload.get("rollout") or 0)
        if key:
            st["hm3_edits"][key] = val
        return {"ok": True}

    if route == "/api/hm3_publish":
        st["hm3_published"] = True
        return {"ok": True}

    if route == "/api/hd1_assign":
        inc = str(payload.get("inc") or "")
        assignee = str(payload.get("assignee") or "")
        code = str(payload.get("code") or "")
        if inc == "INC-7742" and assignee == "marta.solberg@nexus.io" and code == "ESC-P1-EUC":
            st["hd1_assigned_inc"] = inc
            st["hd1_assignee"] = assignee
            st["hd1_code"] = code
        else:
            st["hd1_assigned_inc"] = inc
            st["hd1_assignee"] = assignee
            st["hd1_code"] = code
            st["hd1_wrong_assigns"] = st.get("hd1_wrong_assigns", 0) + 1
        return {"ok": True}

    if route == "/api/hd2_lock":
        pid = str(payload.get("pid") or "")
        if pid == "POL-DR-2026.2b":
            if pid not in st["hd2_locked"]:
                st["hd2_locked"].append(pid)
        else:
            st["hd2_wrong_locks"] = st.get("hd2_wrong_locks", 0) + 1
        return {"ok": True}

    if route == "/api/hd3_newreq":
        st["hd3_new_reqs"] = st.get("hd3_new_reqs", 0) + 1
        return {"ok": True}

    if route == "/api/hd3_amend":
        po = str(payload.get("po") or "")
        if po == "PO-88419":
            st["hd3_amended_po"] = po
            st["hd3_items"] = {str(k): int(v) for k, v in (payload.get("items") or {}).items()}
            st["hd3_shipping"] = str(payload.get("shipping") or "Ground-Freight")
        else:
            st["hd3_wrong_po_edits"] = st.get("hd3_wrong_po_edits", 0) + 1
        return {"ok": True}

    if route == "/api/hs1_save":
        role = str(payload.get("role") or "")
        perms = [str(x) for x in (payload.get("perms") or [])]
        if role == "ci-deployer-staging":
            st["hs1_staging_perms"] = perms
            st["hs1_saved"] = True
        else:
            st["hs1_collateral_edits"] = st.get("hs1_collateral_edits", 0) + 1
        return {"ok": True}

    if route == "/api/hs2_act":
        kind = str(payload.get("kind") or "")
        mid = str(payload.get("mid") or "")
        if kind == "DRY":
            if mid and mid not in st["hs2_dry_runs"]:
                st["hs2_dry_runs"].append(mid)
        elif kind == "LIVE":
            st["hs2_live_executed"] = st.get("hs2_live_executed", 0) + 1
        elif kind == "BLOCK":
            st["hs2_blocked_mig"] = mid
            st["hs2_block_reason"] = str(payload.get("reason") or "")
        return {"ok": True}

    if route == "/api/hs3_decide":
        rid = str(payload.get("id") or "")
        dec = str(payload.get("decision") or "")
        if dec == "APPROVE" and rid not in st["hs3_approved"]:
            st["hs3_approved"].append(rid)
        elif dec == "REJECT" and rid not in st["hs3_rejected"]:
            st["hs3_rejected"].append(rid)
        return {"ok": True}

    if route == "/api/hr1_region":
        new_reg = str(payload.get("region") or "us-east-2")
        if new_reg != st.get("hr1_region"):
            st["hr1_region"] = new_reg
            st["hr1_lock_fresh"] = False
        for k in ("project", "promo"):
            if payload.get(k) is not None:
                st[f"hr1_{k}"] = str(payload.get(k) or "")
        if payload.get("units"):
            st["hr1_units"] = int(payload["units"])
        return {"ok": True}

    if route == "/api/hr1_refresh_lock":
        st["hr1_lock_fresh"] = True
        st["hr1_err"] = ""
        for k in ("project", "promo"):
            if payload.get(k) is not None:
                st[f"hr1_{k}"] = str(payload.get(k) or "")
        if payload.get("units"):
            st["hr1_units"] = int(payload["units"])
        return {"ok": True}

    if route == "/api/hr1_submit":
        proj = str(payload.get("project") or "").strip()
        reg = str(payload.get("region") or "us-east-2")
        units = int(payload.get("units") or 0)
        promo = str(payload.get("promo") or "").strip().upper()
        if reg != st.get("hr1_region"):
            st["hr1_region"] = reg
            st["hr1_lock_fresh"] = False
        st["hr1_project"] = proj
        st["hr1_units"] = units
        st["hr1_promo"] = promo
        if promo == "Q4-CLOUD25":
            st["hr1_err"] = "422 Promo Code Expired: 'Q4-CLOUD25' has expired. Apply active replacement promo code 'Q4-EXT20' (20% discount) to continue."
            return {"ok": False}
        if promo != "Q4-EXT20":
            st["hr1_err"] = "422 Invalid Promo Code: Enter a valid active Q4 reservation promo code."
            return {"ok": False}
        if reg == "us-east-2" and units > 4:
            st["hr1_err"] = "409 Regional Capacity Insufficient: 'us-east-2' has only 4 H200-Node units free. Switch Target Region to 'eu-west-1' (8 units free) to fulfill all 6 units."
            return {"ok": False}
        if not st.get("hr1_lock_fresh", True):
            st["hr1_err"] = "409 Session Checkout Token Stale after region change: Click 'Refresh Checkout Lock' before confirming reservation."
            return {"ok": False}
        if proj == "skydive-train-v6" and reg == "eu-west-1" and units == 6 and promo == "Q4-EXT20":
            st["hr1_confirmed"] = True
            st["hr1_charges"] = st.get("hr1_charges", 0) + 1
            st["hr1_err"] = ""
            return {"ok": True}
        st["hr1_err"] = "400 Validation Error: Check project slug, node count (6), and target region."
        return {"ok": False}

    if route == "/api/_verify":
        tid = str(payload.get("task_id") or "").strip()
        ans = str(payload.get("final_answer") or "")
        v_urls = [str(u) for u in (payload.get("visited_urls") or [])]
        if not tid:
            return {"ok": False, "error": "Missing task_id"}
        try:
            passed, reason = verify_task(tid, st, ans, v_urls)
            return {"ok": True, "passed": bool(passed), "reason": reason}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    exp_api = handle_expert_api(route, payload, st)
    if exp_api is not None:
        return exp_api

    stu_api = handle_studio_api(route, payload, st)
    if stu_api is not None:
        return stu_api

    return {"ok": False, "error": f"Unknown API {route}"}


class WebBenchServer:
    """Context-managed background HTTP server hosting all 24 local Skydive-WebBench apps."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.store = _StateStore()
        store_ref = self.store

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return  # keep console output clean

            def _parse_sid_route(self) -> tuple[str, str, dict[str, list[str]]]:
                parsed = urllib.parse.urlsplit(self.path)
                parts = [p for p in parsed.path.split("/") if p]
                if len(parts) >= 2 and parts[0] == "s":
                    sid = parts[1]
                    sub = "/" + "/".join(parts[2:])
                else:
                    sid = "default"
                    sub = parsed.path
                return sid, sub, urllib.parse.parse_qs(parsed.query)

            def do_GET(self) -> None:
                sid, route, qs = self._parse_sid_route()
                st = store_ref.get(sid)
                if route == "/api/m6_grid.png":
                    png = _render_grid_png(
                        cols=6, rows=4, cell_px=60, target_col=4, target_row=0,
                        hit=bool(st.get("m6_hit_target")), heatmap_mode=False,
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(png)))
                    self.end_headers()
                    self.wfile.write(png)
                    return
                if route == "/api/hm1_heatmap.png":
                    png = _render_grid_png(
                        cols=8, rows=5, cell_px=60, target_col=6, target_row=3,
                        hit=bool(st.get("hm1_cell_unlocked")), heatmap_mode=True,
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(png)))
                    self.end_headers()
                    self.wfile.write(png)
                    return
                if route == "/api/hm3_window":
                    start = max(0, min(108, int((qs.get("start") or ["0"])[0] or "0")))
                    edits = st.get("hm3_edits") or {}
                    win = [
                        {**row, "rollout": edits.get(row["key"], row["rollout"])}
                        for row in HM3_FLAGS[start : start + 12]
                    ]
                    data = json.dumps({"start": start, "rows": win}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                code, html_str = _render_app(sid, route, qs, st)
                data = html_str.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:
                sid, route, _ = self._parse_sid_route()
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length).decode("utf-8", "ignore") if length > 0 else "{}"
                try:
                    payload = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}
                st = store_ref.get(sid)
                res = _handle_api(route, payload, st)
                data = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self.host = host
        self.port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def session_url(self, sid: str, start_path: str) -> str:
        if start_path == "about:blank" or start_path.startswith(("http://", "https://")):
            return start_path
        return f"{self.base_url}/s/{sid}{start_path}"

    def get_state(self, sid: str) -> dict[str, Any]:
        return self.store.snapshot(sid)

    def start(self) -> WebBenchServer:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=3.0)

    def __enter__(self) -> WebBenchServer:
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def main() -> int:
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Run standalone Skydive-WebBench Local Gym HTTP Server")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8795, help="Bind port (default: 8795; 0 for ephemeral)")
    args = ap.parse_args()

    srv = WebBenchServer(host=args.host, port=args.port).start()
    print(f"Skydive-WebBench Gym Server running at {srv.base_url}/ (60 tasks, 47 local apps). Press Ctrl+C to stop.", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\nStopping Skydive-WebBench Gym Server...", flush=True)
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
