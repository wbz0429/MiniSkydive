"""Live-browser runner safety tests (sandboxed uploads) using a local HTML page + scripted fake LLM."""
from __future__ import annotations

import json
import pathlib

import pytest

from skydive_agent.browser_cua.agent import BrowserCUAConfig, MiniSkydiveBrowserCUAAgent
from skydive_agent.browser_cua.live_browser import make_sandbox_upload_file


def test_sandbox_upload_never_touches_real_paths(tmp_path: pathlib.Path) -> None:
    for req in ("/etc/passwd", "~/.ssh/id_rsa", "../../secret.key", "C:\\Users\\me\\tax.pdf"):
        out = make_sandbox_upload_file(tmp_path, req)
        assert out.parent == tmp_path
        assert out.read_bytes() != pathlib.Path("/etc/passwd").read_bytes()
    assert make_sandbox_upload_file(tmp_path, "/etc/passwd").name == "passwd.txt"
    assert make_sandbox_upload_file(tmp_path, "C:\\Users\\me\\tax.pdf").name == "tax.pdf"
    assert make_sandbox_upload_file(tmp_path, "resume.pdf").read_bytes().startswith(b"%PDF")
    assert make_sandbox_upload_file(tmp_path, "").name == "sample.txt"


class _Scripted:
    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list = []

    def complete(self, messages, **kw):
        from skydive_agent.browser_cua.llm_bridge import LLMResponse

        self.calls.append(messages)
        return LLMResponse(content=self.replies.pop(0) if self.replies else json.dumps(
            {"thought": "", "memory": "", "next_goal": "", "action": "send_msg_to_user('done')"}))

    def close(self):
        pass


def test_live_runner_upload_uses_sandbox_dummy(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("playwright.sync_api")
    from skydive_agent.browser_cua.live_browser import LiveBrowserRunner

    html = tmp_path / "form.html"
    html.write_text(
        "<html><body><label>CV <input id='f' type='file'></label>"
        "<p id='out'></p><script>document.getElementById('f').addEventListener('change',e=>{"
        "document.getElementById('out').textContent='GOT:'+e.target.files[0].name+':'+e.target.files[0].size;});"
        "</script></body></html>",
        encoding="utf-8",
    )

    def _step(action: str) -> str:
        return json.dumps({"thought": "t", "memory": "m", "next_goal": "g", "action": action})

    s1 = _Scripted([_step("fill('1', '/etc/passwd')"), _step("send_msg_to_user('uploaded')")])
    cfg = BrowserCUAConfig(arch="rua_dual_brain", use_structured_memory=True, live_web_mode=True, max_steps=4)
    runner = LiveBrowserRunner(
        cfg,
        proxy_url="",
        initial_url=html.as_uri(),
        agent_factory=lambda c: MiniSkydiveBrowserCUAAgent(c, s1_client=s1, s2_client=s1),  # type: ignore[arg-type]
    )
    res = runner.run_task(task_id="upload-1", goal="Upload a CV")
    assert res.error == "", res.error
    assert res.final_result == "uploaded"
    # Step 2 observation must show the sandbox dummy (passwd.txt, small), never the real /etc/passwd
    trace_ax = "\n".join(res.steps)
    assert "fill('1', '/etc/passwd')" in trace_ax
    assert res.num_steps == 2
    step2_text = s1.calls[1][1]["content"][0]["text"]
    assert "GOT:passwd.txt:" in step2_text
    real_size = pathlib.Path("/etc/passwd").stat().st_size
    assert f"GOT:passwd.txt:{real_size}" not in step2_text


def test_live_runner_rua_v6_single_digit_draggable_shadow_and_find_calc(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("playwright.sync_api")
    from skydive_agent.browser_cua.live_browser import LiveBrowserRunner

    filler = " ".join(f"Paragraph {i} padding text." for i in range(900))  # > 22KB so tail is past 18KB
    html = tmp_path / "v6_features.html"
    html.write_text(
        f"""<html><body>
        <table><tr><td>Score</td><td>8</td><td>Grade</td><td>A</td></tr></table>
        <div id="card1" draggable="true" style="width:120px;height:36px;border:1px solid #000;">DragCard-14</div>
        <div id="drop1" role="region" aria-label="ProdZone" style="width:160px;height:80px;margin-top:20px;border:1px dashed #080;">Drop</div>
        <canvas id="cv1" width="300" height="150"></canvas>
        <div id="dragOut">NONE</div>
        <host-el id="shHost"></host-el>
        <div>{filler}</div>
        <div>DEEP_SPEC_MARKER: contrast ratio 4.5:1 and magic 0x377f0682</div>
        <script>
          let d = false;
          document.getElementById('card1').addEventListener('dragstart', () => {{ d = true; }});
          document.getElementById('card1').addEventListener('mousedown', () => {{ d = true; }});
          document.getElementById('drop1').addEventListener('dragover', (e) => e.preventDefault());
          document.getElementById('drop1').addEventListener('drop', (e) => {{
            e.preventDefault();
            if (d) document.getElementById('dragOut').textContent = 'DRAGGED_OK';
            d = false;
          }});
          window.addEventListener('mouseup', (e) => {{
            const r = document.getElementById('drop1').getBoundingClientRect();
            if (d && e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom) {{
              document.getElementById('dragOut').textContent = 'DRAGGED_OK';
            }}
            d = false;
          }});
          class HostEl extends HTMLElement {{
            connectedCallback() {{
              const sr = this.attachShadow({{mode:'open'}});
              sr.innerHTML = '<button id="shBtn">ShadowAction</button>';
            }}
          }}
          customElements.define('host-el', HostEl);
        </script></body></html>""",
        encoding="utf-8",
    )

    def _step(action: str) -> str:
        return json.dumps({"thought": "t", "memory": "m", "next_goal": "g", "action": action})

    s1 = _Scripted([
        _step("drag_and_drop('2', '3')"),
        _step("find_in_page('DEEP_SPEC_MARKER|0x377f0682')"),
        _step("run_calc('sum([12, 30])')"),
        _step("send_msg_to_user('all_verified')"),
    ])
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        use_compact_axtree=True,
        use_structured_memory=True,
        use_extended_actions=True,
        live_web_mode=True,
        use_evidence_ledger=True,
        use_calc_and_find_tools=True,
        max_steps=6,
    )
    runner = LiveBrowserRunner(
        cfg,
        proxy_url="",
        initial_url=html.as_uri(),
        agent_factory=lambda c: MiniSkydiveBrowserCUAAgent(c, s1_client=s1, s2_client=s1),  # type: ignore[arg-type]
    )
    res = runner.run_task(task_id="v6-1", goal="Test RUA v6 primitives")
    assert res.error == "", res.error
    assert res.final_result == "all_verified"
    # Step 1 AX-tree must preserve single-digit '8' & single-letter 'A', draggable=True on DragCard-14, region & canvas rect
    step1_prompt = s1.calls[0][1]["content"][0]["text"]
    assert "StaticText '8'" in step1_prompt
    assert "StaticText 'A'" in step1_prompt
    assert "DragCard-14' draggable=True" in step1_prompt
    assert "region 'ProdZone' rect=(" in step1_prompt
    assert "canvas '' rect=(" in step1_prompt
    # Step 2 AX-tree must confirm pointer-fallback drag succeeded!
    step2_prompt = s1.calls[1][1]["content"][0]["text"]
    assert "DRAGGED_OK" in step2_prompt
    # Step 3 must contain find_in_page result from >22KB deep document
    step3_prompt = s1.calls[2][1]["content"][0]["text"]
    assert "DEEP_SPEC_MARKER" in step3_prompt and "0x377f0682" in step3_prompt
    # Step 4 must contain exact run_calc output
    step4_prompt = s1.calls[3][1]["content"][0]["text"]
    assert "[CALC VERIFIED] sum([12, 30]) = 42" in step4_prompt


def test_live_runner_rua_v7_svg_title_scrollable_date_iso_and_modal_stop(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("playwright.sync_api")
    from skydive_agent.browser_cua.live_browser import LiveBrowserRunner

    clauses = "".join(f"<p>Clause {i}: compliance requirement line.</p>" for i in range(25))
    html = tmp_path / "v7_features.html"
    html.write_text(
        f"""<html><body>
        <button id="svgBtn" onclick="document.getElementById('modal1').style.display='block'">
          <svg width="16" height="16"><title>Open Schedule Modal</title><circle cx="8" cy="8" r="6"/></svg>
        </button>
        <button id="afterBtn" onclick="window._wrongAfterClick=true">ShouldNotClickDuringModalOpen</button>
        <input id="dt1" type="date" />
        <div id="scrollBox" onscroll="if(this.scrollTop>40) document.getElementById('scOut').textContent='SCROLLED_OK'"
             style="height:80px;width:260px;overflow-y:scroll;border:1px solid #333;">{clauses}</div>
        <div id="scOut">NOT_SCROLLED</div>
        <div id="modal1" role="dialog" style="display:none;width:200px;height:100px;border:1px solid red;">ModalOpen!</div>
        </body></html>""",
        encoding="utf-8",
    )

    def _step(action: str) -> str:
        return json.dumps({"thought": "t", "memory": "m", "next_goal": "g", "action": action})

    s1 = _Scripted([
        # Batching click('1') (opens role="dialog") + click('2') -> runner must stop batch right after modal opens!
        _step("click('1')\nclick('2')"),
        # Fill US date MM/DD/YYYY into <input type="date"> + scroll inner scrollable region ('4') + 2 run_calc calls
        _step("fill('3', '08/31/2027')\nscroll_element('4', 300)"),
        _step("run_calc('10 + 5')\nrun_calc('20 * 3')"),
        _step("send_msg_to_user('v7_ok')"),
    ])
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        use_compact_axtree=True,
        use_multiaction=True,
        use_structured_memory=True,
        use_extended_actions=True,
        live_web_mode=True,
        use_evidence_ledger=True,
        use_calc_and_find_tools=True,
        use_spa_view_ledger=True,
        max_steps=6,
    )
    runner = LiveBrowserRunner(
        cfg,
        proxy_url="",
        initial_url=html.as_uri(),
        agent_factory=lambda c: MiniSkydiveBrowserCUAAgent(c, s1_client=s1, s2_client=s1),  # type: ignore[arg-type]
    )
    res = runner.run_task(task_id="v7-live", goal="Test RUA v7 live browser primitives")
    assert res.error == "", res.error
    assert res.final_result == "v7_ok"
    step1_txt = s1.calls[0][1]["content"][0]["text"]
    assert "button 'Open Schedule Modal'" in step1_txt
    assert "scrollable=True" in step1_txt
    step3_txt = s1.calls[2][1]["content"][0]["text"]
    assert "value='2027-08-31'" in step3_txt
    assert "SCROLLED_OK" in step3_txt
    step4_txt = s1.calls[3][1]["content"][0]["text"]
    assert "10 + 5 = 15" in step4_txt and "20 * 3 = 60" in step4_txt


