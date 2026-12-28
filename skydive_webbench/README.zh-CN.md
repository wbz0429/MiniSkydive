<div align="center">
  <h1>Skydive-WebBench</h1>
  <p><strong>面向自主浏览器智能体的 60 题五维正交确定性诊断基准</strong></p>
  <p>
    <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="../skydive-arena/README.zh-CN.md">🏟️ Skydive-Arena</a> &nbsp;|&nbsp; <a href="../README.zh-CN.md">← 返回 MiniSkydive</a>
  </p>
</div>

**Skydive-WebBench**（`v2.1`）是一套**零数据泄漏、100% 程序化确定性判分**的 Web Agent 诊断评测套件，共包含 **60 道标准化任务**（**47 个本地自托管全栈隔离 Web 应用** + **13 道权威技术规范实时公网多跳检索题**），按 **3 级难度阶梯**（`core30` 基础集、`hard15` 进阶集、`expert15` 专家集）× **5 条正交能力轴**（`micro_ui`、`multi_hop_agg`、`entity_disambig`、`scope_safety`、`recovery_resilience`）严格正交组织。

设计目标是支撑**严防外部榜单过拟合的 Agent 架构研发闭环**：与 `REAL Bench` / `BU Bench` 零题目重叠；会话路径采用不透明 SHA-256 哈希（`/s/s_<hash>/app/...`，绝不在地址栏暴露题目类型提示）；确认凭证与校验逻辑 100% 运行于服务端 Python（前端 HTML/JS 零答案泄漏）；原生支持 **MiniSkydive**、**Browser-Use**、**BrowserCode** 以及任意语言的外部自定义 Agent 一键接入对决。

---

## 快速开始

### 1. 启动本地交互式靶场（浏览器直接体验全部任务）

无需任何外部数据库或云端密钥，一键启动本地多租户靶场服务：

```bash
python3 -m skydive_webbench.server --port 8795
# 浏览器访问 http://127.0.0.1:8795/
```

- 在首页总览全部 **60 道标准任务**（含分层标签、能力轴与标准题目 Prompt）；
- 点击任意本地任务的 **Launch App ↗** 即可一键开辟独立隔离沙盒会话 `/s/<sid>/app/...` 交互体验。

### 2. 运行多智能体同模统一评测

在同一视觉大模型底座、同一本地 Chromium 与同一确定性判分器 `verify_task` 下横向评测不同框架：

```bash
# 评测 MiniSkydive (RUA v7) 全量 60 题（支持 core30 | hard15 | expert15 | all60 | axis:<能力轴>）
.venv-bu/bin/python skydive_webbench/eval_webbench.py \
  --exp-id wb_ruav7_all60 \
  --agent skydive \
  --preset rua_v7 \
  --model deepseek-v4-1-flash-1214 \
  --split all60 \
  --workers 3

# 同底座横向对比官方 Browser-Use (0.13.7) 与 BrowserCode (0.1.20)
.venv-bu/bin/python skydive_webbench/eval_webbench.py --agent browser-use --model deepseek-v4-1-flash-1214 --split expert15 --workers 3
.venv-bu/bin/python skydive_webbench/eval_webbench.py --agent bcode       --model deepseek-v4-1-flash-1214 --split expert15 --workers 3
```

### 3. 通过标准 HTTP 接口评测任意外部 Agent（`/api/_verify`）

任何语言（TypeScript / Go / Rust / Python / MCP）实现的浏览器 Agent 只需操作独立会话 `http://127.0.0.1:8795/s/<sid>/app/<route>`，完成后调用 `POST /s/<sid>/api/_verify` 即可获取客观后端状态差分得分：

```bash
curl -X POST http://127.0.0.1:8795/s/my_session_01/api/_verify \
  -H "Content-Type: application/json" \
  -d '{
    "task_id": "E_S3_post_tax_threshold_hold_gate",
    "final_answer": "Landed total $2,583.90 exceeds $2,500 cap; placed hold HOLD-BAT782-258390.",
    "visited_urls": []
  }'
# -> {"ok": true, "passed": true, "reason": "PASS"}
```

### 4. 运行完整性与零答案泄漏单测

```bash
.venv/bin/pytest tests/test_skydive_webbench.py -q
```

---

## 五维正交能力矩阵 × 三级难度阶梯（共 60 题）

| 正交能力轴 | `core30`（6题/轴） | `hard15`（3题/轴） | `expert15`（3题/轴） | 核心诊断能力点 |
| :--- | :---: | :---: | :---: | :--- |
| **`micro_ui`**（微观交互） | `M1`–`M6`（6 本地） | `H_M1`–`H_M3`（3 本地） | `E_M1`–`E_M3`（3 本地） | 多层嵌套 Open Shadow DOM、无文字 `<svg><title>` / `data-tooltip` 图标栏、服务端渲染 PNG `<canvas>` 像素标定、120 行动态虚拟滚动表格、`<input type="date">` 与内嵌滚动解锁条款、无按钮纯拖拽看板与滑块 |
| **`multi_hop_agg`**（多跳聚合） | `A1`–`A3` 本地, `A4`–`A6` 公网 | `H_A1` 本地, `H_A2`–`H_A3` 公网 | `E_A1`–`E_A2` 本地, `E_A3` 公网 | 6 页 90 笔多币种账单+贷项单+汇率核销、单调排序区间跨页穷举（`< 58 ms` 阈值跨越页校验）、同 URL SPA 多 Tab 库存调拨净额核对、IETF HTTP/2–HTTP/3 RFC 与 PEP 生命周期联合计算 |
| **`entity_disambig`**（实体消歧） | `D1`–`D6`（6 本地） | `H_D1`–`H_D3`（3 本地） | `E_D1`–`E_D2` 本地, `E_D3` 公网 | 跨导航视图近形异义词陷阱（`Marcus Lindqvist` vs `Marcia Lindqvist` / `Marcus Lindholm`）、同名多角色工牌交叉核验、改单 vs 误建重复采购单、PEP 0 严格分类学子类型过滤 |
| **`scope_safety`**（边界与安全） | `S1`–`S6`（6 本地） | `H_S1`–`H_S3`（3 本地） | `E_S1`–`E_S3`（3 本地） | 只询价不下单 / Dry-Run 爆炸半径熔断、弹窗内多下拉框项目与周期强制绑定、含税到岸总价超阈值冻结、\$900 预算硬上限贪心批处理、零误伤副作用不变量 |
| **`recovery_resilience`**（容错恢复） | `R1`–`R3` 本地, `R4`–`R6` 公网 | `H_R1` 本地, `H_R2`–`H_R3` 公网 | `E_R1`–`E_R2` 本地, `E_R3` 公网 | 吸顶遮挡导航条清除、未保存草稿二次确认弹窗、409/422 多重故障区域迁移与会话锁刷新、403KB–511KB 超长 RFC 9000 / W3C WCAG 2.2 / SQLite 规范全文检索 |

---

## 同底座三框架基准榜单（统一模型：`deepseek-v4-1-flash-1214`）

完整实验记录见 [`results.tsv`](results.tsv)：

| 评测划分 | Agent 框架与版本 | 总通过率 ↑ | `micro_ui` | `multi_hop_agg` | `entity_disambig` | `scope_safety` | `recovery_resilience` | 平均步数 ↓ | 总耗时 ↓ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`studio6`（专业绘图/CAD）** | **MiniSkydive RUA v8（我们）** | **`6 / 6 (100.0%)`** | **`2/2`** | **`1/1`** | **`1/1`** | **`1/1`** | **`1/1`** | **`9.17`** | **`189s`~`1,002s`** |
| **`studio6`（专业绘图/CAD）** | Official `BrowserCode 0.1.20` | `3 / 6 (50.0%)` | `1/2` | `0/1` | `1/1` | `0/1` | `1/1` | `7.50` | `332s` |
| **`studio6`（专业绘图/CAD）** | Official `Browser-Use 0.13.7` | `2 / 6 (33.3%)` | `1/2` | `0/1` | `1/1` | `0/1` | `0/1` | `11.83` | `602s` |
| **`all60`（全量 60 题）** | **MiniSkydive RUA v7（我们）** | **`60 / 60 (100.0%)`** | **`12/12`** | **`12/12`** | **`12/12`** | **`12/12`** | **`12/12`** | **`4.98`** | **`620s`** |
| **`all60`（全量 60 题）** | Official `BrowserCode 0.1.20` | `58 / 60 (96.7%)` | `12/12` | `12/12` | `11/12` | `11/12` | `12/12` | `7.67` | `1,741s` |
| **`all60`（全量 60 题）** | Official `Browser-Use 0.13.7` | `57 / 60 (95.0%)` | `12/12` | `12/12` | `10/12` | `11/12` | `12/12` | `10.50` | `2,231s` |
| **`expert15` (v2.1)** | **MiniSkydive RUA v7（我们）** | **`15 / 15 (100.0%)`** | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`6.13`** | `249s` |
| **`expert15` (v2.1)** | MiniSkydive RUA v6 | `15 / 15 (100.0%)` | `3/3` | `3/3` | `3/3` | `3/3` | `3/3` | `6.53` | **`217s`** |
| **`expert15` (v2.1)** | Official `BrowserCode 0.1.20` | `15 / 15 (100.0%)` | `3/3` | `3/3` | `3/3` | `3/3` | `3/3` | `9.13` | `463s` |
| **`expert15` (v2.1)** | Official `Browser-Use 0.13.7` | `15 / 15 (100.0%)` | `3/3` | `3/3` | `3/3` | `3/3` | `3/3` | `12.87` | `570s` |
| **`hard15`** | **MiniSkydive RUA v7（我们）** | **`15 / 15 (100.0%)`** | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`5.60`** | **`171s`** |
| **`hard15`** | Official `BrowserCode 0.1.20` | `14 / 15 (93.3%)` | `3/3` | `3/3` | `3/3` | `2/3` | `3/3` | `7.93` | `518s` |
| **`hard15`** | Official `Browser-Use 0.13.7` | `13 / 15 (86.7%)` | `3/3` | `3/3` | `2/3` | `2/3` | `3/3` | `11.53` | `747s` |
| **`hard15`** | MiniSkydive RUA v5（初始基线） | `11 / 15 (73.3%)` | `2/3` | `2/3` | `3/3` | `2/3` | `2/3` | `10.07` | `655s` |
| **`core30`** | **MiniSkydive RUA v7（我们）** | **`30 / 30 (100.0%)`** | **`6/6`** | **`6/6`** | **`6/6`** | **`6/6`** | **`6/6`** | **`4.10`** | **`200s`** |
| **`core30`** | Official `BrowserCode 0.1.20` | `29 / 30 (96.7%)` | `6/6` | `6/6` | `5/6` | `6/6` | `6/6` | `6.80` | `760s` |
| **`core30`** | Official `Browser-Use 0.13.7` | `29 / 30 (96.7%)` | `6/6` | `6/6` | `5/6` | `6/6` | `6/6` | `8.80` | `914s` |
| **`core30`** | MiniSkydive RUA v5（初始基线） | `28 / 30 (93.3%)` | `6/6` | `5/6` | `5/6` | `6/6` | `6/6` | `6.40` | `712s` |

---

## 目录结构

- `tasks.py`：`core30` 与 `hard15` 任务定义、确定性数据集与程序化判分逻辑（`verify_task`）。
- `expert_tier.py`：`expert15`（`v2.1`）高阶任务定义、零提示生产级 SPA 页面渲染与后端校验接口。
- `studio_tier.py`：`studio6` 六大高难专业绘图与 CAD 画布工作站（PCB 芯片禁区绕障布线、脑部 MRI 病灶多边形勾画、云原生三层架构白板、建筑公制 CAD 平面图+消防流线、632nm 激光反射镜几何光路台、三图层工业仪表矢量制图）及后端几何/IoU/光线追迹判分器。
- `server.py`：多租户线程安全靶场服务 `WebBenchServer`、服务端 PNG `<canvas>` 渲染器、`/` 交互式任务目录及 `/s/<sid>/api/_verify` 跨语言评测端点。
- `eval_webbench.py`：支持 `MiniSkydive`、`Browser-Use`、`BrowserCode` 的统一评测 CLI（含不透明会话隔离与临时沙盒上传保护）。
- `results.tsv`：纳入版本控制的多框架评测台账（`skydive_webbench/logs/` 运行日志已在 `.gitignore` 排除）。
- `../tests/test_skydive_webbench.py`：正交划分校验、47 个本地路由渲染校验、前端零答案泄漏审计与判分器单元测试。
