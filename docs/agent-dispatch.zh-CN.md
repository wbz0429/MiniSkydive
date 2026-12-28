# MiniSkydive 外部 Agent 调度接入指南（A2A / MCP / HTTP & WebSocket）

`MiniSkydive` 统一守护服务（默认监听 `http://127.0.0.1:8790`）原生支持作为多智能体系统中的**全能执行专员（Action Specialist Agent）**被任意上层主控 Agent 调度，统一收口四大物理执行域：

| 技能 ID (`skillId`) | 执行引擎 | 典型被调度任务 |
| :--- | :--- | :--- |
| **`browser_canvas_rua_v8`** | `RUA v8` 双脑浏览器与画布引擎 | 复杂多页 Web 业务核销、在线白板/CAD/`<canvas>` 高精度绘图（`mouse_stroke` + 视口像素标尺）、零信任 S2 校验 |
| **`desktop_gui_control`** | 原生 OS 桌面视觉执行器 | macOS / Windows / Linux 原生桌面软件操控（微信、飞书、Excel、Freeform）、屏幕实时监看提醒 |
| **`local_terminal_bash`** | `run_bash` 受控异步终端 | 本地文件检索、端口/进程诊断、Git 状态核查、Python/Shell 脚本运行（内置防删盘安全护栏） |
| **`android_adb_control`** | Android ADB 执行器 | USB / 无线连接的 Android 手机截屏与触控自动化 |

---

## 前置启动（单进程一键就绪）

无论是通过桌面端悬浮胶囊启动（`./start_app.sh`）还是服务器无头启动，均只需启动同一个 `8790` 服务：

```bash
# 方式 A：桌面端（启动 8790 服务 + 桌面轻量悬浮条）
./start_app.sh

# 方式 B：纯后台服务模式（适合被其他 Agent / 容器调度）
.venv/bin/skydive-agent serve --config config.toml --live --host 127.0.0.1 --port 8790
```

---

## 方式一：标准 A2A（Agent2Agent Protocol v0.2 / v0.3）对等调度

适用于 **Google ADK、LangGraph、AutoGen、CrewAI** 或企业自研多智能体网关进行自治子任务委派。

### 1. 自动发现 Agent Card（能力名片）

```bash
curl -s http://127.0.0.1:8790/.well-known/agent.json | jq .
# 同时兼容 /.well-known/agent-card.json
```

返回标准 A2A 名片（声明 `streaming: true`、`skills` 清单及 `/a2a` JSON-RPC 端点）。

### 2. 同步派发自治任务（`message/send` 或 `tasks/send`）

通过 `contextId`（或 `sessionId`）实现多并发上游 Agent 的会话记忆严格隔离；通过 `skillId` 可显式指定引擎（省略则自动智能路由）：

```bash
curl -s -X POST http://127.0.0.1:8790/a2a \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "req-001",
    "method": "message/send",
    "params": {
      "id": "task-arch-01",
      "contextId": "orchestrator-thread-alpha",
      "skillId": "browser_canvas_rua_v8",
      "metadata": { "headless": true },
      "message": {
        "role": "user",
        "parts": [
          {
            "kind": "text",
            "text": "打开 https://excalidraw.com 画一个包含 API Gateway、Order Service 和 Postgres 的三节点架构示意图"
          }
        ]
      }
    }
  }' | jq .
```

**返回结构（标准 A2A `Task` 对象）**：
- `result.status.state`：`"completed"` | `"working"` | `"canceled"` | `"failed"`
- `result.artifacts[0]`（`execution_result`）：最终验证通过的结构化文字汇报及步数元数据
- `result.artifacts[1]`（`final_screenshot`）：任务完成时刻的 Base64 JPEG 终态现场截图（可直接传回上游多模态主控 Agent 复核！）

### 3. SSE 流式实时订阅每一步进展（`message/stream` 或 `tasks/sendSubscribe`）

当子任务耗时 15~60 秒时，上游总控 Agent 可通过 SSE 实时接收每一步 `S1/S2` 动作流：

```bash
curl -N -X POST http://127.0.0.1:8790/a2a \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "req-stream-01",
    "method": "message/stream",
    "params": {
      "id": "task-stream-01",
      "contextId": "orchestrator-thread-alpha",
      "skillId": "local_terminal_bash",
      "message": {
        "role": "user",
        "parts": [{ "kind": "text", "text": "检查本机 8790 端口的监听进程并汇总状态" }]
      }
    }
  }'
```

流式依次推送：
1. `kind: "status-update"`（`state: "working"`, `final: false`，附带每一步实时动作如 `Step 1: [S1] mouse_stroke(...)`）
2. `kind: "artifact-update"`（文字结论 Artifact + 终态截图 Artifact）
3. `kind: "status-update"`（`state: "completed"`, `final: true`）

### 4. 异步非阻塞提交 + 状态轮询（`tasks/get`）+ 远程急停（`tasks/cancel`）

```bash
# 1) 非阻塞提交（立即返回 state="working"）
curl -s -X POST http://127.0.0.1:8790/a2a \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "1",
    "method": "message/send",
    "params": {
      "id": "job-42",
      "configuration": { "blocking": false },
      "message": { "role": "user", "parts": [{ "kind": "text", "text": "在浏览器里检索 RFC 9114 的保留帧类型列表" }] }
    }
  }'

# 2) 查询任务状态与产物
curl -s -X POST http://127.0.0.1:8790/a2a \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":"2","method":"tasks/get","params":{"id":"job-42"}}'

# 3) 随时远程中断正在执行的任务
curl -s -X POST http://127.0.0.1:8790/a2a \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":"3","method":"tasks/cancel","params":{"id":"job-42"}}'
```

### 5. Python 主控 Agent（LangGraph / ADK / 自定义编排器）极简调用示例

```python
import base64
import httpx

A2A_URL = "http://127.0.0.1:8790/a2a"

def dispatch_to_miniskydive(goal: str, *, skill: str = "browser_canvas_rua_v8", context_id: str = "agent-1") -> dict:
    payload = {
        "jsonrpc": "2.0",
        "id": "call-1",
        "method": "message/send",
        "params": {
            "contextId": context_id,
            "skillId": skill,
            "metadata": {"headless": True},
            "message": {"role": "user", "parts": [{"kind": "text", "text": goal}]},
        },
    }
    with httpx.Client(timeout=300.0, trust_env=False) as client:
        resp = client.post(A2A_URL, json=payload)
        resp.raise_for_status()
        task = resp.json()["result"]

    answer_text = task["artifacts"][0]["parts"][0]["text"]
    screenshot_bytes = None
    if len(task["artifacts"]) > 1:
        b64 = task["artifacts"][1]["parts"][0]["file"]["bytes"]
        screenshot_bytes = base64.b64decode(b64)
    return {"state": task["status"]["state"], "answer": answer_text, "screenshot": screenshot_bytes}
```

> **跨机器远程 A2A 鉴权**：若需让局域网或云端编排器跨机调用，启动前设置环境变量 `export SKYDIVE_A2A_TOKEN="your-secret-token"`（并在 `config.toml` 配置 `allowed_hosts`），上游 Agent 请求时带上 `Authorization: Bearer your-secret-token` 即可。

---

## 方式二：MCP（Model Context Protocol）工具级接入

适用于 **Claude Code、Antigravity、Cursor、Codex、Windsurf、Cline** 等支持 MCP Stdio 的编程/通用 Agent。

### 1. MCP 配置（`mcp_config.json`）

```json
{
  "mcpServers": {
    "skydive-computer-use": {
      "command": "/Users/steven/.gemini/antigravity/scratch/skydive-research/repos/MiniSkydive/.venv/bin/python",
      "args": ["-m", "skydive_agent.mcp_server"],
      "env": {
        "SKYDIVE_TARGET": "auto"
      }
    }
  }
}
```

### 2. 暴露的 5 个标准 MCP 工具

| MCP 工具名 | 用途 | 适用粒度 |
| :--- | :--- | :--- |
| **`browser_cua_task`** | 直接启动 `RUA v8` 自主完成多步网页业务流或 `<canvas>`/CAD 精细绘图，返回文字结论 + 终态截图 | **整包自治委派（网页/画布首选）** |
| **`computer_delegate`** | 将一句自然语言桌面/终端/手机目标委派给运行中的 `8790` 守护进程完成 | **整包自治委派（桌面/本地终端首选）** |
| **`computer_screenshot`** | 抓取 macOS / Windows / Android 实时高清截图并返回像素尺寸 `W × H` | 细粒度单步感知 |
| **`computer_action`** | 按像素坐标执行点击、平滑拖拽、连续曲线 `stroke`、屏幕透明批注 `pen`/`label` 或快捷键 | 细粒度单步操控 |
| **`computer_open`** | 直接按应用名或 URL 打开桌面应用 / 网页 | 快速预备动作 |

---

## 方式三：轻量原生 REST API 直接调用（免 JSON-RPC 封装）

如果你的上游系统只想用最简单的 REST JSON 调 `8790`：

```bash
# 1. 直接调度 RUA v8 浏览器与高精度画布引擎
curl -s -X POST http://127.0.0.1:8790/v1/browser/run \
  -H "Content-Type: application/json" \
  -H "X-SkyDive-Session-Id: worker-01" \
  -d '{
    "url": "https://www.rfc-editor.org/rfc/rfc9114.txt",
    "goal": "查找 HTTP/3 中被标记为 Reserved 的帧类型数量并汇总名称",
    "headless": true,
    "wait": true
  }' | jq .

# 2. 调度通用桌面 / 本地 Bash 终端 / 自动路由任务
curl -s -X POST http://127.0.0.1:8790/v1/input/text \
  -H "Content-Type: application/json" \
  -H "X-SkyDive-Session-Id: worker-01" \
  -d '{
    "text": "检查当前目录下最近一次 git commit 的标题和哈希",
    "wait": true
  }' | jq .

# 3. 紧急停止指定会话的当前任务
curl -s -X POST http://127.0.0.1:8790/v1/control/stop \
  -H "X-SkyDive-Session-Id: worker-01"
```
