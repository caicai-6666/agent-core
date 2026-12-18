# 应用大脑子包接入

`agent_core.brain` 是与 `agent_core.AgentRuntime` 并行提供的可选应用大脑底座子包，用于长期常驻、单飞串行进化、具备双通道技能、外部长期记忆与跨平台通信能力的宿主级主 Agent。详细开发约束与基础存储契约见 [Python 接入指南](integration.md) 与 [存储与记忆契约](../../architecture/data/storage.md)。

---

## 定位与零侵入边界

- **按需导入**：顶层包 `agent_core.__init__` 不导入 `agent_core.brain`，核心仅安装 5 个基础依赖即可运行既有 `AgentRuntime` / `TreeAgent`。
- **共享宿主底座**：`BrainRuntime` 复用宿主的 `Storage`（SQLite 或 MySQL）与 `Models`，不拥有业务数据库模型，也不读取 `.env`。
- **去业务化插槽**：宿主通过 `BrainPromptSpec` 注入应用名称、身份、生态上下文和禁区边界，通过 `tools` 挂载应用感知、子 Agent 分身或 MCP 工具。
- **可选模块按需开关**：`skills`、`memory`、`channel`、`group_channel` 任一传入 `None` 时不加载对应子模块、不注册工具、也不请求可选重依赖；`channel` 与 `group_channel` 可单开或双开，共启用时复用同一个 `MiddlewareSessionService`（仅登录一次）。
- **外部组件注入与存储懒解析**：支持通过 `skill_store` / `memory_service` 注入外部预先构造好的实例（外部 `memory_service` 由调用方自行管理关闭生命周期）；当进程启动阶段数据库尚未就绪时，可通过 `storage_factory` 替代 `storage` 在首次执行时再异步建立连接（配合 `channel` 时需同时提供 `channel_repository`）。

---

## 安装与可选依赖

| Extra | 包含依赖 | 适用能力 |
| --- | --- | --- |
| 默认核心 | 无额外重依赖 | `BrainRuntime`、收件箱软中断守卫、`Prompt` 插槽与上下文渲染 |
| `agent-core[brain-memory]` | `hy-memory>=2.0.17,<3` | 双轨认知/工作记忆（底层同 `agent-core[hy-memory]`，包含 `BrainMemoryService` + 8 个记忆工具） |
| `agent-core[brain-ops]` | `pymupdf>=1.25,<2`、`Pillow>=10`、`markdown>=3.7,<4`、`weasyprint>=63,<69`、`PyYAML>=6,<7` | 跨平台通道、`brain_schema_sql`、提案草稿箱、Markdown→PDF 与 `view_pdf` |
| `agent-core[brain]` | `agent-core[brain-memory,brain-ops]` | 完整启用应用大脑全部模块 |

### Markdown 转 PDF 与容器字体依赖

`render_markdown_to_pdf_bytes` 优先使用 `markdown` + `weasyprint` 渲染中英文排版 PDF；当运行环境未安装 `weasyprint` 或缺少系统图形库（抛出 `ImportError` / `OSError`）时，自动回退至 `pymupdf.Story` + `DocumentWriter`。

在 Linux / Docker 容器中启用 `WeasyPrint` 中文排版时，应在构建镜像阶段安装以下系统库与中文字体：

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    libcairo2 \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    libgdk-pixbuf-2.0-0 \
    shared-mime-info \
    fonts-noto-cjk \
  && rm -rf /var/lib/apt/lists/*
```

---

## 核心模块与公开接口

| 模块 | 核心类型与入口 | 默认注册工具 | 职责说明 |
| --- | --- | --- | --- |
| `agent_core.brain` | `BrainRuntime`、`BrainAgentConfig`、`BrainRuntimeConfig`、`BrainPromptSpec`、`BrainPromptComposer`、`BrainInboxGuard`、`BrainFinishTaskTool` | `read_new_ops_messages`、重写 `finish_task`（含 `prune_current_task`） | 单飞协调循环、收件箱软中断红点提示、心跳对账与优雅停机 |
| `agent_core.brain.skills` | `BrainSkillsConfig`、`BrainSkillStore`、`HardSkillToolRegistry`、`build_subagent_soft_skill_tools` | `list_skills`、`read_skill_file`、`write_soft_skill_file`、`delete_soft_skill`、`get_skill_tool_schema`、`invoke_skill_tool` | 硬技能只读与软技能可写物理隔离、原子写文件与子 Agent 只读软技能分发 |
| `agent_core.brain.memory` | `BrainMemoryConfig`、`HyMemoryEngine`、`BrainMemoryService` | `read_memory_overview`、`recall_memory`、`list_memories`、`save_memory`、`update_memory`、`delete_memory`、`list_work_history`、`archive_working_memory` | 基于 [通用 hy-memory](hy-memory.md) 的主 Agent 特化层（兼容 `service_state.json` 与 `BRAIN_MEMORY_PROFILE` 分类） |
| `agent_core.brain.channel` | `BrainChannelConfig`、`MiddlewareClientConfig`、`brain_schema_sql`、`SQLiteBrainChannelRepository`、`MySQLBrainChannelRepository`、`MiddlewareClient`、`MiddlewareSessionService`、`BrainChannelFileStore`、`BrainOpsChannelService`、`PersistentOpsInbox` | `send_ops_message`、`list_proposal_drafts`、`read_proposal_draft`、`save_proposal_draft`、`delete_proposal_draft`、`send_ops_proposal`、`read_ops_message_detail`、`list_recent_ops_messages`、`view_pdf` | 1:1 通道消息拉取/确认/发布、独立 2 表持久化、纯 PDF 附件、提案草稿防重发与逐页 PDF 查看 |
| `agent_core.brain.group` | `BrainGroupChannelConfig`、`brain_group_schema_sql`、`SQLiteBrainGroupRepository`、`MySQLBrainGroupRepository`、`AgentGroupMiddlewareClient`、`BrainGroupChannelService`、`PersistentGroupInbox` | `list_my_groups`、`read_new_group_messages`、`send_group_message`、`list_group_history` | 跨平台多群协作、`should_wake` 分级唤醒、心跳首轮旁听提示与同群发前未读门禁（`Pre-Send Guard`） |

### 内核心跳对账配合

`SchedulerSettings.reconcile_failed_heartbeat` 默认为 `False`（兼容普通树），`BrainRuntimeConfig.reconcile_failed_heartbeat` 默认为 `True`：当上一次心跳节点已失败结束但工作区未被裁剪时，下一次空闲 `tick()` 会自动补充承认时间戳，避免异常后连续心跳死循环。`BrainFinishTaskTool` 满足 `supports_heartbeat_pruning` 契约并自动复用内核的心跳裁剪守卫、空转二次确认与多轮安全裁剪，且不会影响 `BrainInboxGuard` 在 `finish_task` 前对未读私聊/唤醒群消息的优先门禁拦截。

---

## 最小装配示例

```python
from agent_core import AgentRuntime, MySQLStorage
from agent_core.brain import (
    BrainAgentConfig,
    BrainChannelConfig,
    BrainGroupChannelConfig,
    BrainMemoryConfig,
    BrainPromptSpec,
    BrainRuntime,
    BrainRuntimeConfig,
    BrainSkillsConfig,
    MiddlewareClientConfig,
)

# 1. 与业务子 Agent Runtime 共用同一个 Storage 与 Models
subagent_runtime = AgentRuntime(models=models, database=storage)

# 2. 注入业务专属提示词插槽与感知/业务工具
prompt_spec = BrainPromptSpec(
    app_name='智能实验排程平台',
    app_code='lab-scheduler',
    app_identity='负责识别设备排队阻塞并与开发者协作演进系统。',
    ecosystem_context='一线排程顾问负责协助研究员拆分实验工单。',
    domain_boundaries='不得擅自放宽设备安全互锁校验。',
)

brain = BrainRuntime(
    models=models,
    storage=storage,
    agent_config=BrainAgentConfig(owner_id='lab-scheduler-brain'),
    runtime_config=BrainRuntimeConfig(
        owner_id='lab-scheduler-brain',
        tree_id='brain-main',
        heartbeat_interval_seconds=600,
    ),
    prompt_spec=prompt_spec,
    tools=custom_tools,
    skills=BrainSkillsConfig(hard_skills_dir=hard_dir, soft_skills_dir=soft_dir),
    memory=BrainMemoryConfig(workspace_id='lab-scheduler', storage_dir=mem_dir),
    channel=BrainChannelConfig(message_id_prefix='msg_ls_', storage_dir=ch_dir),
    group_channel=BrainGroupChannelConfig(message_id_prefix='msg_lsgrp_'),
    middleware=MiddlewareClientConfig(base_url=mw_url, platform_code='lab-scheduler', secret=mw_secret),
)
await brain.start()
```

---

## 通道独立数据库建表

跨平台 1:1 通道使用的 `brain_channel_messages`、`brain_channel_attachments` 与多群协作通道使用的 `brain_group_rooms`、`brain_group_messages` 均不包含在核心 `schema_sql()` 中。启用对应持久化通道的宿主应在部署或建表阶段显式执行 `brain_schema_sql(dialect)` 与 `brain_group_schema_sql(dialect)`：

```python
from agent_core.brain.channel import brain_schema_sql
from agent_core.brain.group import brain_group_schema_sql

channel_statements = brain_schema_sql('sqlite')        # 也支持 'mysql'
group_statements = brain_group_schema_sql('sqlite')    # 也支持 'mysql'
```

---

## 留在宿主项目的边界

- 各应用特有的数据库统计/只读感知工具（如业务指标、黑板、自定义业务表查询）。
- 具体子 Agent 分身注册与派发工具（需保留对业务 `AgentRuntime` 的直接控制）。
- 挂载给主大脑的特定 MCP 工具集与环境变量读取逻辑（`.env` loader）。
