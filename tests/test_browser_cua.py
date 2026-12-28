"""Unit tests for MiniSkydive Browser-CUA (AX-tree pruning, SoM, parser, LLM bridge, RUA Dual-Brain)."""
from __future__ import annotations

import json
from typing import Any

from PIL import Image

from skydive_agent.browser_cua.action_parser import parse_agent_response, sanitize_browsergym_action
from skydive_agent.browser_cua.agent import BrowserCUAConfig, MiniSkydiveBrowserCUAAgent
from skydive_agent.browser_cua.axtree_som import (
    build_element_index,
    extract_page_telemetry,
    format_compact_axtree,
    render_som_screenshot,
)
from skydive_agent.browser_cua.llm_bridge import (
    BrowserCUAClient,
    LLMConfigSpec,
    LLMResponse,
    NonRetryableLLMError,
    _is_direct_ip_or_local,
)


class _FakeLLMClient:
    """Deterministic stub implementing `BrowserCUAClient.complete` for offline unit tests."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        content = self._responses.pop(0) if self._responses else '{"action": "noop(500)"}'
        return LLMResponse(content=content, elapsed_ms=12.5, prompt_tokens=100, completion_tokens=20, model="fake")

    def close(self) -> None:
        pass


def test_action_sanitizer_and_parser() -> None:
    # Unquoted numeric bid -> quoted string bid
    assert sanitize_browsergym_action("click(42)") == "click('42')"
    assert sanitize_browsergym_action("fill(15, 'neck pillow');") == "fill('15', 'neck pillow')"
    assert sanitize_browsergym_action("drag_and_drop(10, 20)") == "drag_and_drop('10', '20')"
    assert sanitize_browsergym_action("click(\u201c99\u201d)") == 'click("99")'

    # Structured JSON turn
    turn = parse_agent_response(
        json.dumps(
            {
                "thought": "Found the search box.",
                "memory": "Goal: order neck pillow",
                "next_goal": "Type query",
                "action": "fill(12, 'neck pillow')",
            }
        )
    )
    assert turn.parse_mode == "json"
    assert turn.action == "fill('12', 'neck pillow')"
    assert turn.memory == "Goal: order neck pillow"

    # Markdown code block fallback
    turn2 = parse_agent_response("Let's click Checkout now.\n```python\nclick('88')\n```")
    assert turn2.parse_mode == "codeblock"
    assert turn2.action == "click('88')"

    # Bracketed bid sanitization (e.g. click([2750]) -> click('2750'))
    assert sanitize_browsergym_action("click([2750])") == "click('2750')"
    assert sanitize_browsergym_action("click('[42]')") == "click('42')"
    # Prose with parentheticals must NOT be misparsed as an invalid Python call
    assert sanitize_browsergym_action("click (DOM re-rendered)", allow_multiaction=True) == "noop(500)"

    # Regex rescue on malformed JSON with unescaped newline in thought
    malformed = '{"thought": "Line 1\nLine 2", "memory": "ok", "action": "click([99])"}'
    rescued = parse_agent_response(malformed, allow_multiaction=True)
    assert rescued.parse_mode == "json_regex"
    assert rescued.action == "click('99')"

    # Multi-action parsing + terminal safety separation
    multi = sanitize_browsergym_action("fill(12, 'laptop')\npress(12, 'Enter')", allow_multiaction=True)
    assert multi == "fill('12', 'laptop')\npress('12', 'Enter')"
    safe_multi = sanitize_browsergym_action(
        "click(55)\nsend_msg_to_user('Done!')", allow_multiaction=True
    )
    assert safe_multi == "click('55')"


def test_compact_axtree_and_som_overlay() -> None:
    raw_ax = "\n".join(
        [
            "RootWebArea 'Shop'",
            "\t[1] generic ''",
            "\t[10] textbox 'Search' value=''",
            "\t[11] button 'Submit'",
            "\t[12] button 'Below Fold Checkout'",
            "\t[13] StaticText ''",
        ]
    )
    extra_props = {
        "1": {"visibility": 1.0, "bbox": [0, 0, 1280, 720], "clickable": False, "set_of_marks": False},
        "10": {"visibility": 1.0, "bbox": [100, 40, 300, 36], "clickable": True, "set_of_marks": True},
        "11": {"visibility": 1.0, "bbox": [420, 40, 90, 36], "clickable": True, "set_of_marks": True},
        "12": {"visibility": 0.0, "bbox": [100, 1200, 180, 40], "clickable": True, "set_of_marks": False},
    }
    tel = extract_page_telemetry(
        url="https://shop.example/",
        open_pages_urls=["https://shop.example/", "https://shop.example/finish"],
        active_page_index=[0],
        focused_element_bid="10",
        extra_element_properties=extra_props,
        axtree_txt=raw_ax,
    )
    assert tel.visible_interactive == 2
    assert tel.offscreen_below_count == 1
    assert "1 interactive elements BELOW viewport" in tel.to_prompt_header()
    assert "/finish" not in tel.to_prompt_header()

    compact = format_compact_axtree(raw_ax, extra_props, include_center_coords=True)
    assert "[10] textbox 'Search'" in compact
    assert "@(250,58)" in compact
    assert "[12] button 'Below Fold Checkout' [below]" in compact
    assert "[1] generic ''" not in compact

    idx = build_element_index(raw_ax, extra_props)
    assert "[11] button 'Submit' @(465,58)" in idx

    img = Image.new("RGB", (1280, 720), color=(245, 245, 245))
    som_img = render_som_screenshot(img, extra_props)
    assert som_img.size == (1280, 720)
    # Drawn border/badge should modify pixel values near element 10
    assert som_img.getpixel((100, 40)) != (245, 245, 245)


def test_llm_bridge_proxy_bypass_and_payload_dialect() -> None:
    assert _is_direct_ip_or_local("http://127.0.0.1:8088/v1") is True
    assert _is_direct_ip_or_local("http://10.0.0.5:8000/v1") is True
    assert _is_direct_ip_or_local("https://api.openai.com/v1") is False

    spec_openai = LLMConfigSpec(base_url="http://127.0.0.1:8088/v1", api_token="tok", model="gpt-6.1-terra", reasoning_effort="low")
    client = BrowserCUAClient(spec_openai)
    try:
        p = client.build_payload([{"role": "user", "content": "hi"}], json_mode=True)
        assert p["reasoning_effort"] == "low"
        assert p["max_tokens"] >= 4096
        assert "chat_template_kwargs" not in p
        assert "temperature" not in p
    finally:
        client.close()

    spec_ds = LLMConfigSpec(base_url="http://127.0.0.1:8088/v1", api_token="tok", model="deepseek-v4-flash", reasoning_effort="none")
    client2 = BrowserCUAClient(spec_ds)
    try:
        p2 = client2.build_payload([{"role": "user", "content": "hi"}])
        assert p2["chat_template_kwargs"] == {"enable_thinking": False}
    finally:
        client2.close()


def test_rua_dual_brain_verifier_rejects_premature_finish_and_recovers() -> None:
    s1 = _FakeLLMClient(
        [
            json.dumps(
                {
                    "thought": "Item is in cart, let's finish.",
                    "memory": "Added pillow to cart",
                    "next_goal": "Report completion",
                    "action": "send_msg_to_user('Ordered pillow!')",
                }
            ),
            json.dumps(
                {
                    "thought": "Order confirmation is now visible!",
                    "memory": "Order #999 confirmed",
                    "next_goal": "Finish",
                    "action": "send_msg_to_user('Your neck pillow order #999 is placed.')",
                }
            ),
        ]
    )
    s2 = _FakeLLMClient(
        [
            json.dumps(
                {
                    "approved": False,
                    "reason": "Item is still in cart; Place Order button was never clicked.",
                    "missing_steps": "Click Place Order button [55].",
                    "override_action": "click('55')",
                }
            ),
            json.dumps(
                {
                    "approved": True,
                    "reason": "Order confirmation page verified.",
                    "missing_steps": "",
                    "override_action": "",
                }
            ),
        ]
    )
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        use_compact_axtree=True,
        use_structured_memory=True,
        use_s2_verifier=True,
        use_screenshot=False,
    )
    agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1, s2_client=s2)  # type: ignore[arg-type]

    obs_cart = {
        "task_id": "test-1",
        "goal_object": [{"type": "text", "text": "Order a neck pillow"}],
        "url": "https://shop.example/cart",
        "axtree_txt": "RootWebArea 'Cart'\n\t[55] button 'Place Order'",
        "extra_element_properties": {"55": {"visibility": 1.0, "bbox": [10, 10, 100, 30], "clickable": True, "set_of_marks": True}},
        "last_action_error": "",
    }
    act1, info1 = agent.act(obs_cart)
    assert act1 == "click('55')"
    assert info1["brain"] == "S2_verify_reject"
    assert agent.verifier_rejections == 1

    obs_confirmed = {
        **obs_cart,
        "url": "https://shop.example/orders/999",
        "axtree_txt": "RootWebArea 'Order Confirmed'\n\tStaticText 'Thank you! Order #999 placed.'",
    }
    act2, info2 = agent.act(obs_confirmed)
    assert act2.startswith("send_msg_to_user(")
    assert "APPROVED" in info2["s2_verdict"]


def test_rua_dual_brain_stagnation_escalates_to_s2() -> None:
    s1 = _FakeLLMClient(
        [
            json.dumps({"thought": "step1", "memory": "m1", "next_goal": "g1", "action": "click('10')"}),
            json.dumps({"thought": "step2", "memory": "m1", "next_goal": "g1", "action": "click('10')"}),
        ]
    )
    s2 = _FakeLLMClient(
        [
            json.dumps(
                {
                    "thought": "Stuck on bid 10, try coordinate click.",
                    "memory": "m1",
                    "next_goal": "Coordinate fallback",
                    "action": "mouse_click(250, 58)",
                }
            )
        ]
    )
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        use_compact_axtree=True,
        use_structured_memory=True,
        use_stagnation_recovery=True,
        stagnation_threshold=2,
        use_screenshot=False,
    )
    agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1, s2_client=s2)  # type: ignore[arg-type]

    same_obs = {
        "task_id": "test-stag",
        "goal_object": [{"type": "text", "text": "Submit form"}],
        "url": "https://form.example/",
        "axtree_txt": "RootWebArea 'Form'\n\t[10] button 'Submit'",
        "extra_element_properties": {"10": {"visibility": 1.0, "bbox": [200, 40, 100, 36], "clickable": True, "set_of_marks": True}},
        "last_action_error": "",
    }
    a1, i1 = agent.act(same_obs)
    assert i1["brain"] == "S1"
    a2, i2 = agent.act(same_obs)  # streak=1
    assert i2["brain"] == "S1"
    a3, i3 = agent.act(same_obs)  # streak=2 -> S2 recovery!
    assert i3["brain"] == "S2_recover"
    assert a3 == "mouse_click(250, 58)"
    assert agent.s2_calls == 1


def test_rua_dual_brain_period2_oscillation_loop_escalates_to_s2() -> None:
    s1 = _FakeLLMClient(
        [
            json.dumps({"thought": "s1", "memory": "m", "next_goal": "type", "action": "fill('84', 'Golden Gates')"}),
            json.dumps({"thought": "s2", "memory": "m", "next_goal": "clr", "action": "clear('84')"}),
            json.dumps({"thought": "s3", "memory": "m", "next_goal": "type", "action": "fill('84', 'Golden Gates')"}),
            json.dumps({"thought": "s4", "memory": "m", "next_goal": "clr", "action": "clear('84')"}),
        ]
    )
    s2 = _FakeLLMClient(
        [
            json.dumps(
                {
                    "thought": "Detected fill/clear oscillation; press Enter or pick suggestion.",
                    "memory": "m",
                    "next_goal": "Pick suggestion",
                    "action": "click('901')",
                }
            )
        ]
    )
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        use_compact_axtree=True,
        use_structured_memory=True,
        use_stagnation_recovery=True,
        use_screenshot=False,
    )
    agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1, s2_client=s2)  # type: ignore[arg-type]

    obs_a = {
        "task_id": "osc-1",
        "goal_object": [{"type": "text", "text": "Book ride"}],
        "url": "https://ride.example/",
        "axtree_txt": "RootWebArea 'Ride'\n\t[84] textbox 'Pickup' value=''",
        "extra_element_properties": {},
        "last_action_error": "",
    }
    obs_b = {**obs_a, "axtree_txt": "RootWebArea 'Ride'\n\t[84] textbox 'Pickup' value='Golden Gates'\n\t[901] option 'Golden Gate Apartments'"}

    agent.act(obs_a)
    agent.act(obs_b)
    agent.act(obs_a)
    agent.act(obs_b)
    # 5th step sees period-2 oscillation fill/clear/fill/clear even though obs alternated!
    a5, i5 = agent.act(obs_a)
    assert i5["brain"] == "S2_recover"
    assert a5 == "click('901')"
    assert agent.s2_calls == 1


def test_rua_dual_brain_goback_loop_and_infeasible_gate() -> None:
    s1 = _FakeLLMClient(
        [
            json.dumps({"thought": "open 1", "memory": "", "next_goal": "open", "action": "click('100')"}),
            json.dumps({"thought": "back 1", "memory": "", "next_goal": "back", "action": "go_back()"}),
            json.dumps({"thought": "open 2", "memory": "", "next_goal": "open", "action": "click('200')"}),
            json.dumps({"thought": "back 2", "memory": "", "next_goal": "back", "action": "go_back()"}),
            json.dumps({"thought": "give up", "memory": "", "next_goal": "abort", "action": "report_infeasible('No 3pm slot')"}),
        ]
    )
    s2 = _FakeLLMClient(
        [
            # Step 5: S2_recover handles go_back ping-pong
            json.dumps({"thought": "Use time filter!", "memory": "", "next_goal": "set time", "action": "select_option('55', '3:00 PM')"}),
            # Step 6: S2 verifier rejects premature report_infeasible
            json.dumps(
                {
                    "approved": False,
                    "reason": "Did not check time dropdown yet.",
                    "missing_steps": "Change time to 3:00 PM.",
                    "override_action": "select_option('55', '3:00 PM')",
                }
            ),
        ]
    )
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        use_compact_axtree=True,
        use_structured_memory=True,
        use_stagnation_recovery=True,
        use_s2_verifier=True,
        use_screenshot=False,
    )
    agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1, s2_client=s2)  # type: ignore[arg-type]

    for i in range(4):
        obs = {
            "task_id": "od-1",
            "goal_object": [{"type": "text", "text": "Book 3pm Italian"}],
            "url": f"https://dining.example/p{i}",
            "axtree_txt": f"RootWebArea 'Dining'\n\t[55] combobox 'Time' value='7:00 PM'\n\t[{100+i}] link 'Place {i}'",
            "extra_element_properties": {},
            "last_action_error": "",
        }
        agent.act(obs)

    # Step 5 sees 2 go_back() calls in last 6 steps -> S2_recover!
    obs5 = {
        "task_id": "od-1",
        "goal_object": [{"type": "text", "text": "Book 3pm Italian"}],
        "url": "https://dining.example/list",
        "axtree_txt": "RootWebArea 'Dining'\n\t[55] combobox 'Time' value='7:00 PM'",
        "extra_element_properties": {},
        "last_action_error": "",
    }
    a5, i5 = agent.act(obs5)
    assert i5["brain"] == "S2_recover"
    assert a5 == "select_option('55', '3:00 PM')"

    # Step 6: S1 proposes report_infeasible -> S2 verifier rejects it!
    obs6 = {**obs5, "url": "https://dining.example/list?t=3pm"}
    a6, i6 = agent.act(obs6)
    assert i6["brain"] == "S2_verify_reject"
    assert a6 == "select_option('55', '3:00 PM')"


def test_rua_v4_prev_and_curr_screenshot_attached() -> None:
    s1 = _FakeLLMClient(
        [
            json.dumps({"thought": "s1", "memory": "m1", "next_goal": "g1", "action": "click('10')"}),
            json.dumps({"thought": "s2", "memory": "m2", "next_goal": "g2", "action": "click('11')"}),
        ]
    )
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        use_compact_axtree=True,
        use_structured_memory=True,
        use_screenshot=True,
        use_prev_screenshot=True,
    )
    agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1, s2_client=s1)  # type: ignore[arg-type]
    obs1 = {
        "task_id": "vis-1",
        "goal_object": [{"type": "text", "text": "Click next"}],
        "url": "https://ex.com/",
        "axtree_txt": "RootWebArea 'Ex'\n\t[10] button 'Next'",
        "extra_element_properties": {},
        "screenshot": Image.new("RGB", (640, 360), (200, 200, 200)),
        "last_action_error": "",
    }
    agent.act(obs1)
    # Turn 1: only 1 image_url (current)
    parts1 = s1.calls[0]["messages"][1]["content"]
    assert sum(1 for p in parts1 if p["type"] == "image_url") == 1

    obs2 = {**obs1, "screenshot": Image.new("RGB", (640, 360), (100, 220, 100))}
    agent.act(obs2)
    # Turn 2: 2 image_urls (previous + current visual diff!)
    parts2 = s1.calls[1]["messages"][1]["content"]
    assert sum(1 for p in parts2 if p["type"] == "image_url") == 2


def test_rua_v5_zero_trust_verifier_withholds_s1_memory() -> None:
    """Zero-Trust S2 Verifier must strip S1's working_memory so S2 verifies raw page evidence."""
    s1 = _FakeLLMClient(
        [
            json.dumps(
                {
                    "thought": "Finished!",
                    "memory": "SECRET_HALLUCINATED_CLAIM_ALEXA_OK",
                    "next_goal": "Done",
                    "action": "send_msg_to_user('Invited Alex Rodriguez!')",
                }
            )
        ]
    )
    s2 = _FakeLLMClient(
        [
            json.dumps(
                {
                    "approved": False,
                    "reason": "Screen shows Alexa Richardson, not Alex Rodriguez.",
                    "missing_steps": "Search for Alex Rodriguez.",
                    "override_action": "fill('10', 'Alex Rodriguez')",
                }
            )
        ]
    )
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        use_compact_axtree=True,
        use_structured_memory=True,
        use_s2_verifier=True,
        use_zero_trust_verifier=True,
        use_screenshot=False,
    )
    agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1, s2_client=s2)  # type: ignore[arg-type]
    obs = {
        "task_id": "zt-1",
        "goal_object": [{"type": "text", "text": "Invite Alex Rodriguez to the job"}],
        "url": "https://talent.example/messages",
        "axtree_txt": "RootWebArea 'Messages'\n\t[10] textbox 'Search'\n\tStaticText 'Chat with Alexa Richardson'",
        "extra_element_properties": {},
        "last_action_error": "",
    }
    act, info = agent.act(obs)
    assert act == "fill('10', 'Alex Rodriguez')"
    assert info["brain"] == "S2_verify_reject"
    # Verify S1's working_memory was NOT injected into S2 verifier prompt
    s2_prompt_text = s2.calls[0]["messages"][1]["content"][0]["text"]
    assert "SECRET_HALLUCINATED_CLAIM_ALEXA_OK" not in s2_prompt_text
    assert "ZERO-TRUST ADVERSARIAL AUDIT PROTOCOL" in s2.calls[0]["messages"][0]["content"]


def test_rua_placeholder_final_answer_is_rejected_then_real_answer_passes() -> None:
    """send_msg_to_user('...') must never terminate an episode; a real answer then goes through."""
    assert MiniSkydiveBrowserCUAAgent._is_placeholder_answer("send_msg_to_user('...')")
    assert MiniSkydiveBrowserCUAAgent._is_placeholder_answer('send_msg_to_user("")')
    assert MiniSkydiveBrowserCUAAgent._is_placeholder_answer("send_msg_to_user('<answer>')")
    assert not MiniSkydiveBrowserCUAAgent._is_placeholder_answer("send_msg_to_user('Spotify CA: C$13.99')")
    assert not MiniSkydiveBrowserCUAAgent._is_placeholder_answer("send_msg_to_user('42')")

    s1 = _FakeLLMClient(
        [
            json.dumps({"thought": "done", "memory": "CA=C$13.99", "next_goal": "finish", "action": "send_msg_to_user('...')"}),
            json.dumps({"thought": "done", "memory": "CA=C$13.99", "next_goal": "finish", "action": "send_msg_to_user('CA: C$13.99')"}),
        ]
    )
    cfg = BrowserCUAConfig(arch="rua_dual_brain", use_structured_memory=True, use_screenshot=False)
    agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1, s2_client=s1)  # type: ignore[arg-type]
    obs = {
        "task_id": "ph-1",
        "goal_object": [{"type": "text", "text": "Find Spotify CA price"}],
        "url": "https://www.spotify.com/ca-en/premium/",
        "axtree_txt": "RootWebArea 'Premium'\n\tStaticText 'C$13.99/month'",
        "extra_element_properties": {},
        "last_action_error": "",
    }
    a1, i1 = agent.act(obs)
    assert a1 == "noop(100)" and i1["brain"] == "guard_placeholder_answer"
    a2, _ = agent.act(obs)
    assert a2 == "send_msg_to_user('CA: C$13.99')"
    second_prompt = s1.calls[1]["messages"][1]["content"][0]["text"]
    assert "EMPTY or a placeholder" in second_prompt


def test_rua_v5_crop_zoom_recovery_and_live_web_actions() -> None:
    """Crop-Zoom attaches high-res zoomed crop on S2 stagnation, and live-web actions parse cleanly."""
    assert sanitize_browsergym_action("search_web('python 3.13 release date')") == "search_web('python 3.13 release date')"
    assert sanitize_browsergym_action("scroll_element(42, 600)") == "scroll_element('42', 600)"
    assert sanitize_browsergym_action("extract_content()") == "extract_content()"
    assert sanitize_browsergym_action("scroll_to_bottom()") == "scroll_to_bottom()"

    s1 = _FakeLLMClient(
        [
            json.dumps({"thought": "try", "memory": "m", "next_goal": "click", "action": "click('10')"}),
            json.dumps({"thought": "try again", "memory": "m", "next_goal": "click", "action": "click('10')"}),
        ]
    )
    s2 = _FakeLLMClient(
        [
            json.dumps({"thought": "zoomed icon seen", "memory": "m", "next_goal": "coord click", "action": "mouse_click(250, 58)"})
        ]
    )
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        live_web_mode=True,
        use_compact_axtree=True,
        use_structured_memory=True,
        use_stagnation_recovery=True,
        stagnation_threshold=2,
        use_crop_zoom_recovery=True,
        use_screenshot=True,
    )
    agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1, s2_client=s2)  # type: ignore[arg-type]
    obs = {
        "task_id": "cz-1",
        "goal_object": [{"type": "text", "text": "Delete item"}],
        "url": "https://web.example/",
        "axtree_txt": "RootWebArea 'Web'\n\t[10] button ''",
        "extra_element_properties": {"10": {"visibility": 1.0, "bbox": [230, 40, 40, 36], "clickable": True, "set_of_marks": True}},
        "screenshot": Image.new("RGB", (1280, 720), (240, 240, 240)),
        "last_action_error": "",
    }
    agent.act(obs)
    agent.act(obs)
    a3, i3 = agent.act(obs)
    assert i3["brain"] == "S2_recover"
    assert a3 == "mouse_click(250, 58)"
    s2_parts = s2.calls[0]["messages"][1]["content"]
    # Should include both current screenshot AND 2x Crop-Zoom image!
    assert sum(1 for p in s2_parts if p["type"] == "image_url") == 2
    assert any("2x Crop-Zoom" in str(p.get("text", "")) for p in s2_parts if p["type"] == "text")


def test_rua_v6_safe_calc_and_evidence_ledger() -> None:
    import pytest
    from skydive_agent.browser_cua.safe_calc import safe_eval_calc

    assert safe_eval_calc("round(sum([2140.50, 3480.25, 1875.00]), 2)") == "7495.75"
    assert safe_eval_calc("days_between('2021-10-04', '2022-10-24')") == "385"
    assert safe_eval_calc("len({2818, 7230} | {7230, 7540})") == "3"
    assert safe_eval_calc("sum([x * 2 for x in [10, 20, 30] if x >= 15])") == "100"
    assert sanitize_browsergym_action("run_calc('1 + 2')") == "run_calc('1 + 2')"
    assert sanitize_browsergym_action("find_in_page('1.4.3|1.4.6')") == "find_in_page('1.4.3|1.4.6')"
    assert sanitize_browsergym_action("mouse_drag(100, 200, 400, 200)") == "mouse_drag(100, 200, 400, 200)"

    # Security checks: attribute access, imports, dunders, huge exponents must fail
    for bad in ("().__class__", "__import__('os')", "9 ** 500", "open('/etc/passwd')"):
        with pytest.raises(Exception):
            safe_eval_calc(bad)

    # Multi-page Evidence Ledger feeds prior page DOM snapshots & verified calculations to BOTH S1 and S2 Verifier
    s1 = _FakeLLMClient(
        [
            json.dumps({"thought": "drag", "memory": "p1", "next_goal": "drag", "action": "mouse_drag(10, 20, 300, 20)"}),
            json.dumps({"thought": "read p1", "memory": "p1", "next_goal": "go p2", "action": "click('2')"}),
            json.dumps({"thought": "calc sum", "memory": "p1+p2", "next_goal": "calc", "action": "run_calc('120 + 380')"}),
            json.dumps({"thought": "done", "memory": "500", "next_goal": "finish", "action": "send_msg_to_user('Total is 500')"}),
        ]
    )
    s2 = _FakeLLMClient(
        [
            json.dumps({"approved": True, "reason": "Verified 120 on page 1 + 380 on page 2 = 500.", "missing_steps": "", "override_action": ""})
        ]
    )
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        live_web_mode=False,
        use_compact_axtree=True,
        use_structured_memory=True,
        use_s2_verifier=True,
        use_zero_trust_verifier=True,
        use_evidence_ledger=True,
        use_calc_and_find_tools=True,
        use_screenshot=False,
    )
    agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1, s2_client=s2)  # type: ignore[arg-type]

    obs1 = {
        "task_id": "led-1",
        "goal_object": [{"type": "text", "text": "Sum page 1 and page 2"}],
        "url": "https://app.example/ledger?page=1",
        "axtree_txt": "RootWebArea 'Ledger P1'\n StaticText 'INV-1: 120'\n [2] link 'Page 2'",
        "extra_element_properties": {"2": {"visibility": 1.0, "bbox": [10, 10, 60, 24], "clickable": True, "set_of_marks": True}},
        "last_action_error": "",
    }
    obs2 = {
        **obs1,
        "url": "https://app.example/ledger?page=2",
        "axtree_txt": "RootWebArea 'Ledger P2'\n StaticText 'INV-2: 380'",
    }
    act_drag, _ = agent.act(obs1)
    assert act_drag == "mouse_drag_and_drop(10, 20, 300, 20)"
    act1, _ = agent.act(obs1)
    assert act1 == "click('2')"
    # Non-live BrowserGym run_calc remaps outward action to noop(100) while recording exact calculation in ledger
    act2, _ = agent.act(obs2)
    assert act2 == "noop(100)"
    assert any("120 + 380 = 500" in c for c in agent.calc_ledger)

    act3, info3 = agent.act(obs2)
    assert act3 == "send_msg_to_user('Total is 500')"
    assert "APPROVED" in info3["s2_verdict"]
    # Verify S2 Zero-Trust Verifier saw Page 1's objective DOM StaticText AND the verified calculation!
    s2_prompt_txt = s2.calls[0]["messages"][1]["content"][0]["text"]
    assert "INV-1: 120" in s2_prompt_txt
    assert "[CALC VERIFIED] 120 + 380 = 500" in s2_prompt_txt


def test_llm_bridge_fast_fail_on_upstream_receiving_response_400_and_hetero_s2_failover() -> None:
    import httpx
    import pytest

    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            400,
            json={
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                    "stage": "receiving_response",
                    "retryable": False,
                }
            },
        )

    transport = httpx.MockTransport(handler)
    mock_http = httpx.Client(transport=transport)
    s2_client = BrowserCUAClient(
        LLMConfigSpec(
            base_url="http://127.0.0.1:8088/v1",
            api_token="tok",
            model="gpt-6.2-sol",
            reasoning_effort="high",
            max_retries=6,
        ),
        http_client=mock_http,
    )
    try:
        with pytest.raises(NonRetryableLLMError):
            s2_client.complete([{"role": "user", "content": "test"}], json_mode=True)
        # Must fail fast on attempt 1 without burning 6 retries
        assert call_count == 1

        # Verify heterogeneous S2 pre-finish verifier fails over to S1 at S2 reasoning effort instead of blind approve
        s1_stub = _FakeLLMClient(
            [
                json.dumps({"thought": "finish", "memory": "m", "next_goal": "g", "action": "send_msg_to_user('draft')"}),
                json.dumps(
                    {
                        "approved": False,
                        "reason": "Submit button not clicked yet.",
                        "missing_steps": "Click Submit.",
                        "override_action": "click('9')",
                    }
                ),
            ]
        )
        cfg = BrowserCUAConfig(
            arch="rua_dual_brain",
            s1_model="deepseek-v4-1-flash-1214",
            s1_reasoning_effort="low",
            s2_model="gpt-6.2-sol",
            s2_reasoning_effort="high",
            use_structured_memory=True,
            use_s2_verifier=True,
            use_zero_trust_verifier=True,
            use_screenshot=False,
        )
        agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1_stub, s2_client=s2_client)  # type: ignore[arg-type]
        obs = {
            "task_id": "failover-1",
            "goal_object": [{"type": "text", "text": "Submit form"}],
            "url": "https://app.example/form",
            "axtree_txt": "RootWebArea 'Form'\n [9] button 'Submit'",
            "extra_element_properties": {"9": {"visibility": 1.0, "bbox": [10, 10, 60, 24], "clickable": True, "set_of_marks": True}},
            "last_action_error": "",
        }
        act, info = agent.act(obs)
        assert act == "click('9')"
        assert info["brain"] == "S2_verify_reject"
        assert call_count == 2  # only 1 S2 attempt before immediate failover to S1(high)
        assert s1_stub.calls[-1]["kwargs"].get("reasoning_effort") == "high"
    finally:
        mock_http.close()


def test_rua_v7_spa_view_ledger_modal_safe_multiaction_and_final_step_guard() -> None:
    s1 = _FakeLLMClient(
        [
            # Step 1: risky multi-click batch where bid 10 is an [in-menu] option -> must truncate after click('10')
            json.dumps({"thought": "pick menu", "memory": "m1", "next_goal": "g1", "action": "click('10')\nclick('20')"}),
            # Step 2: safe multi-checkbox batch -> must keep all 3 checkbox clicks
            json.dumps({"thought": "check 2", "memory": "m2", "next_goal": "g2", "action": "click('31')\nclick('32')"}),
            # Step 3 (max_steps=3!): final answer on same SPA URL after state changed -> final-step guard preserves answer
            json.dumps({"thought": "done", "memory": "m3", "next_goal": "g3", "action": "send_msg_to_user('Deleted 4 emails, 50 left')"}),
        ]
    )
    # Even if S2 would have rejected, step 3 == max_steps=3 must not discard send_msg_to_user
    s2 = _FakeLLMClient(
        [
            json.dumps({"approved": False, "reason": "Re-check", "missing_steps": "noop", "override_action": "keyboard_press('Enter')"})
        ]
    )
    cfg = BrowserCUAConfig(
        arch="rua_dual_brain",
        max_steps=3,
        use_compact_axtree=True,
        use_multiaction=True,
        use_structured_memory=True,
        use_s2_verifier=True,
        use_zero_trust_verifier=True,
        use_evidence_ledger=True,
        use_spa_view_ledger=True,
        use_modal_safe_multiaction=True,
        use_final_step_terminal_guard=True,
        use_screenshot=False,
    )
    agent = MiniSkydiveBrowserCUAAgent(cfg, s1_client=s1, s2_client=s2)  # type: ignore[arg-type]

    ep = {
        "10": {"visibility": 1.0, "bbox": [10, 10, 80, 24], "clickable": True, "set_of_marks": True},
        "20": {"visibility": 1.0, "bbox": [10, 50, 80, 24], "clickable": True, "set_of_marks": True},
        "31": {"visibility": 1.0, "bbox": [10, 90, 20, 20], "clickable": True, "set_of_marks": True},
        "32": {"visibility": 1.0, "bbox": [10, 120, 20, 20], "clickable": True, "set_of_marks": True},
    }
    obs_step1 = {
        "task_id": "v7-1",
        "goal_object": [{"type": "text", "text": "Clean inbox"}],
        "url": "https://mail.example.com/",
        "axtree_txt": (
            "RootWebArea 'Mail'\n"
            " StaticText 'Showing 1-50 of 54'\n"
            " [20] button 'Save'\n"
            " [31] checkbox 'msg-1'\n"
            " [32] checkbox 'msg-2'\n"
            " [10] option 'Every weekday' [in-menu]"
        ),
        "extra_element_properties": ep,
        "last_action_error": "",
    }
    act1, _ = agent.act(obs_step1)
    assert act1 == "click('10')"

    obs_step2 = {
        **obs_step1,
        "axtree_txt": (
            "RootWebArea 'Mail'\n"
            " StaticText 'Showing 1-50 of 50'\n"
            " [31] checkbox 'msg-1'\n"
            " [32] checkbox 'msg-2'"
        ),
        "page_text": "[FIND_IN_PAGE query=\"Section 11\" total_matches=1 doc_chars=500]\n[Match 1 @char 10] ...Reserved 0x02...",
    }
    act2, _ = agent.act(obs_step2)
    assert act2 == "click('31')\nclick('32')"
    # Verify Step 2 prompt included Step 1 Initial Baseline State ('1-50 of 54') on the SAME SPA URL!
    step2_user_txt = s1.calls[1]["messages"][1]["content"][0]["text"]
    assert "Initial Baseline State of Current URL" in step2_user_txt
    assert "Showing 1-50 of 54" in step2_user_txt

    act3, _ = agent.act(obs_step2)
    assert act3 == "send_msg_to_user('Deleted 4 emails, 50 left')"
    assert len(s2.calls) == 0  # Final-step guard bypassed destructive rejection at step 3/3







