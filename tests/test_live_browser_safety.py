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
