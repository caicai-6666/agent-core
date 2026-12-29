# 通用 hy-memory 长期记忆工具

`agent_core.hy_memory` 将 `hy-memory` 双轨长期记忆能力封装为可复用工具集合与服务层，面向 `Agent`、`AgentRuntime`、`BrainRuntime` 及普通个人助理/子智能体按需注入。

与内置任务树向量记忆定位不同：`hy-memory` 与旧版内置全量记忆（`memory_scope='all'`、`search_memory` / `view_memory_query`）在同一实例上**严格互斥**，但可与内置 `agent_only` 自身历史回溯（`search_self_history` / `view_self_history`）**双轨共存**；详细接入入口见 [Python 接入指南](integration.md) 与 [应用大脑子包接入指南](brain.md)。

---

## 定位与安装

- **按需导入**：顶层包 `agent_core.__init__` 不主动导入 `agent_core.hy_memory` 或 `hy-memory` 三方库；未启用时不要求安装可选依赖。
- **独立 extra**：安装 `agent-core[hy-memory]` 即可独立使用（`agent-core[brain-memory]` 与 `agent-core[brain]` 继续保留兼容，包含同一依赖）。
- **按模式控制内置向量开销**：**仅 `hy-memory` 模式**（未选入内置记忆或自身历史回溯工具，且 `memory_tools=False`、`auto_index_memory=False`）不会触发内置 `Memory.index_task`、`embed(...)` 请求或内置 `memory` 表写入，`Models.embedding` 可直接传 `None`。启用**双轨共存**时，内置任务树仅按 `agent_only` 索引助手自身公开言行与精简公开动作摘要，与 `hy-memory` 共用 `Models.embedding`。

---

## 记忆模式与双轨共存矩阵

同一 `Agent`、`AgentRuntime.create`/`restore` 或 `agent.sessions.*` 实例支持以下记忆组合（另有无记忆基线）：

| 模式 | `Agent` 配置方式 | `AgentRuntime` 配置方式 | `Models.embedding` |
| --- | --- | --- | --- |
| 仅内置任务树记忆（`all`，默认） | `memory_tools=True`（默认） | `tools=[..., 'search_memory', 'view_memory_query']` | 必需 |
| 仅内置任务树记忆（`agent_only`） | `memory_scope='agent_only'`（默认未显式传 `memory_tools` 时自动收敛为 `memory_tools=False, self_history_tools=True`）或 `memory_tools=False, self_history_tools=True` | `self_history_tools=True`（或 `memory_scope='agent_only', tools=[..., 'search_self_history', 'view_self_history']`） | 必需 |
| 仅 `hy-memory` 长期记忆 | `memory_tools=False, auto_index_memory=False, tools=build_hy_memory_tools(...)` | `tools=[..., *build_hy_memory_tools(...)]`（不传内置记忆工具且 `auto_index_memory` 为 `None`/`False`） | 可为 `None` |
| 双轨共存：`hy-memory` + 内置 `agent_only` | `memory_tools=False, self_history_tools=True, tools=build_hy_memory_tools(...)`（或 `memory_scope='agent_only', tools=build_hy_memory_tools(...)`） | `tools=[..., *build_hy_memory_tools(...)], self_history_tools=True` | 必需（通过 `embedding_provider` 共用同一实例） |
| 无记忆（仅对话上下文） | `memory_tools=False` | 不传入任何记忆工具 | 可为 `None` |

双轨共存下，`hy-memory` 负责用户画像、偏好与长期认知，内置 `agent_only` 负责回溯助手自身在当前任务树中说过的话与做过的公开动作，两者职责分离。通过 `HyMemoryEngine(config, embedding_provider=shared_embedding)` 即可让 `hy-memory` 借用 `Models.embedding` 同一实例（经 `CoreEmbeddingServiceAdapter` 适配给 `HyMemoryClient.from_config(..., embedding_service=...)`）。

> **严格互斥边界：** 初始化与运行装配阶段会调用 `validate_memory_tool_exclusivity` 强校验；以下组合均会立即抛出 `ValueError`：
>
> - 同时装配 `hy-memory` 工具与旧版内置全量记忆（`memory_scope='all'` 下的 `memory_tools=True`、`auto_index_memory=True` 或 `search_memory`/`view_memory_query`）；
> - 显式传入 `memory_tools=True` 且同时设置 `memory_scope='agent_only'` 或 `self_history_tools=True`；
> - 同时启用 `search_memory`/`view_memory_query` 与 `search_self_history`/`view_self_history`；
> - `memory_scope='agent_only'` 搭配 `search_memory`/`view_memory_query`，或 `memory_scope='all'` 搭配 `self_history_tools=True`、`search_self_history`/`view_self_history`。

### 索引范围与隐私排除

`memory_scope='agent_only'` 的内置任务树索引与回看遵循以下规则：

- **不索引 `user_input`**：仅跳过用户输入向量化，避免与 `hy-memory` 争抢“用户说了什么”并节省向量开销；继续保留公开中途汇报（`intermediate_output`）、最终答复（`final_output`）以及旧版 `scope='all'` 全量兼容。
- **`action_trace` 来源收窄（默认零自由文本）**：索引 `intermediate_output`、`final_output` 与 `action_trace`（公开工具动作摘要）。默认排除 `thinking` 思考内容，以及 `finish_task`、`emit_progress`、全部记忆检索工具（含 `search_memory`/`view_memory_query`/`search_self_history`/`view_self_history` 与 `hy-memory` 检索工具）和 `workspace_*`、`compact_context`、`read_inbox_messages` 等内部维护工具。默认只记录**公开工具名与执行状态（成功/失败）**，格式为 `调用工具 <name>（状态：成功/失败）`；任意参数、结果正文、错误原文与嵌套文本默认完全省略，从来源阻断二进制/Base64、思考内容与敏感文本外泄，不依赖启发式正文清洗。
- **受控业务语义扩展（`ActionTracePublicField`）**：需要为特定公开工具补充额外业务语义时，仅支持通过显式声明且强类型校验的 `ActionTracePublicField`（从 `agent_core` / `agent_core.memory` 导出，透传至 `extract_action_traces`、`public_sources`、`Memory`、`render_memory_page`、`MemoryQueryViewer`、`build_self_history_search_registration`、`build_self_history_view_registration`）。仅允许提取顶层标量有限公开值，支持三类受控类型：`'enum'`（白名单枚举）、`'count'`（受界非负整数，排除布尔）与 `'bool'`（布尔），每工具最多声明 6 项，严禁自由文本。
- **工具级隐私排除与跨重启持久化**：`RegisteredTool.memory_indexable: bool = True`（及 `BaseTool.memory_indexable: bool = True`）。设为 `False` 的工具（如静默小纸条或隐私内部工具）会从 `ToolRegistry.non_indexable_tool_names()` 收集并持久化写入 `Task.non_indexable_tools`（即使任务执行当时关闭自动索引也会记录；历史无该字段的旧任务向后兼容可读）。重启、更换工具或重建索引时，`action_trace` 索引与两种查看器（`view_self_history` 和 `view_memory_query`）均会合并该持久排除集合与当前注册表排除集合，确保隐私工具内容不会在后续回看或重建中泄漏。
- **策略存储分区、缓存标记与回看缓存隔离**：
  - **独立存储分区**：新策略在底层存储 `memory` 表上始终将 `action_trace` 写入独立策略分区 `action_trace:p2:<16位哈希>`（及对应 `source_id` 前缀，满足 MySQL `VARCHAR(64)` / `VARCHAR(255)`，零 Schema 改动；SQLite 与 MySQL 均在 ranking 截断前完成分区隔离）。`user_input`、`intermediate_output`、`final_output` 与旧版 `scope='all'` 保持原有 `field` / `source_id` 不变。
  - **索引缓存指纹**：`Memory.index_task` 在 `scope='agent_only'` 下的缓存键与 `marker` 均纳入新动作摘要策略指纹（`action_trace_policy`，连同 `scope` 与排除工具集合）；升级后不会命中旧版本遗留缓存标记，重新索引与重启均不会复用旧正文（`scope='all'` 且无自定义/任务级排除工具时继续沿用既有缓存键）。
  - **回看缓存与页面签名**：`MemoryQueryEntry` 新增 `policy_tag` 字段，`search_self_history` 写入当前策略标签，`MemoryQueryViewer`（`mode='agent_only'`）将策略标签纳入页面签名并在 `view` / `resolve_page` 校验匹配，旧策略遗留缓存条目与页面引用均被拒绝；`mode='all'` 保持向后兼容。
- **精简背景回看渲染**：`view_self_history` 仅按 `extract_action_traces`（遵循默认零自由文本与显式 `ActionTracePublicField` 策略）渲染 `### 历史公开动作摘要`（不展示原始 `exchanges` 参数或结果 JSON），保留单行截断（≤200 字）的 `### 当轮触发摘要` 作为上下文背景，并继续遵守终态语义展示 `### 历史中途汇报` 与 `### 历史最终答复`。

### 历史动作索引升级隔离与离线清理

升级至本版本后，新策略通过独立 `action_trace:p2:<16位哈希>` 分区、纳入 `action_trace_policy` 的新缓存标记与回看策略标签（`policy_tag`），自动与旧动作索引完全隔离；新检索、重索引与回看均不会读取或复用旧正文。

> **运行时不自动删库：** 库本身**不会**在运行时自动删除数据库中的历史记录，也不触碰权威 `task:*` 数据。

若下游业务此前曾使用受影响版本并开启过 `memory_scope='agent_only'`，且希望从磁盘物理清理遗留的旧动作索引记录，可在做好备份后通过离线维护窗口执行清理：

1. 清理 `memory` 表中非新策略分区的历史动作行（`field = 'action_trace'` 或 `field LIKE 'action_trace:%' AND field NOT LIKE 'action_trace:p2:%'`）；使用 SQLite 时须同时同步重建或清理对应的 `memory_fts` 索引；
2. 清理 `records` 表中不含新策略标记（`action_trace_policy`）的旧 `embedding:*` 缓存记录（后续检索或重索引将按新策略自动重建缓存标记）；
3. 无需改动 `task:*`、`tree` 或用户长期记忆数据。

### 自身历史回溯工具与免词回看

- **工具与进度提示**：`search_self_history`（`ToolProgress(type='recall', message='正在回溯历史言行')`）与 `view_self_history`（`ToolProgress(type='recall', message='正在查阅历史记录')`）均使用 `type='recall'` 与 `memory_indexable=False`，并复用 `scope='task'` 的 `CachePool` 存放分页结果集。
- **免词时间与最近 N 轮直通**：`search_self_history` 接受可选 `query` 与 `recent_turns`（1~50），至少提供一个；`SetRecentLimitArguments.limit` 与 `pool.py` 的 `validate_memory_tasks` / `validate_memory_result` 均已统一对齐为 `1~50` 条上限。当仅传 `recent_turns`（`query=None`）时走直通快路径，直接执行 `RetrievalPlan(queries=(), recent_limit=recent_turns)`，**完全跳过子 Agent 模型调用、任务索引与 Embedding 计算**，按时间倒序分页回看。
- **子图纯时间条件跳过向量化**：检索子图在 `agent_only` 模式下暴露 `set_action_trace_query`、`set_recent_limit` 等条件工具（**不暴露 `set_user_input_query`**），在 `all` 模式下同样对齐支持 `set_recent_limit` 与免词时间/终态/最近轮数回看；当 `queries=()` 且仅设置时间范围、终态或 `recent_limit` 时，两种模式均完全跳过 Embedding 计算直接倒序返回。

---

## 多作用域共享引擎与权限预设

### 1. 单引擎多租户派生

多用户场景只需在进程内创建一个 `HyMemoryEngine`，按 `(user_id, workspace_id, agent_id)` 派生互不干扰的 `HyMemoryService` 作用域实例：

- 所有派生服务共享同一个 `HyMemoryEngine`（`owns_engine=False`），避免重复打开向量库/图库句柄；
- 每个作用域将已归档轮次游标与后台 `evolve` 计数独立持久化到 `engine.data_dir / 'service_states' / '<scope_hash>.json'`（`BrainMemoryService` 兼容使用 `engine.data_dir / 'service_state.json'`）；
- `list_work_history` / `archive_working_memory` 会优先读取显式 `bind_repository_provider(...)`，未绑定时自动在工具执行期内通过 `current_tool_runtime().journal.repository` 获取当前任务仓库。

### 2. 三档工具预设（`build_hy_memory_tools`）

| `preset` | 包含工具 | 适用场景 |
| --- | --- | --- |
| `'full'`（默认，8 个） | 全部认知读写 + `list_work_history`、`archive_working_memory` | 常驻助理、支持工作轨迹归纳的 Agent |
| `'cognition'`（6 个） | `read_memory_overview`、`recall_memory`、`list_memories`、`save_memory`、`update_memory`、`delete_memory` | 只需事实/偏好记忆的对话助理（无 `TaskRepository` 工作史依赖） |
| `'readonly'`（3 个） | `read_memory_overview`、`recall_memory`、`list_memories` | 只读召回共享记忆的咨询分身或子 Agent |

也支持通过 `include_tools`、`exclude_tools` 进一步按工具名裁剪，并通过 `MemoryToolProfile` 自定义 `save_memory` 的枚举分类（通用默认为 `preference` / `fact` / `decision` / `insight` / `other`）与工具描述。

### 3. 默认执行进度提示（`ToolProgress`）

`build_hy_memory_tools` 为 8 个工具显式配置默认 `progress`，工具执行完毕后由 `ToolRegistry` 自动复位为默认 `ToolProgress(type='thinking', message='正在思考')`：

| 工具名 | `progress.type` | `progress.message` |
| --- | --- | --- |
| `read_memory_overview` | `'recall'` | `正在回忆长期记忆` |
| `recall_memory` | `'recall'` | `正在回忆相关记忆` |
| `list_memories` | `'recall'` | `正在回忆历史记忆` |
| `list_work_history` | `'recall'` | `正在回忆过往工作记录` |
| `save_memory` | `'thinking'` | `正在记下长期记忆` |
| `update_memory` | `'thinking'` | `正在更新长期记忆` |
| `delete_memory` | `'thinking'` | `正在清理长期记忆` |
| `archive_working_memory` | `'thinking'` | `正在沉淀工作经验` |

> **边界说明**：`type='recall'` 适用于 `agent_core.hy_memory` 的 4 个检索工具，以及内置 `agent_only` 自身历史回溯工具（`search_self_history` 与 `view_self_history`）；旧版内置任务树记忆工具（`search_memory` 与 `view_memory_query`）保持原有 `type='thinking'` 不变。

---

## 最小装配与轮次收尾约定

```python
from agent_core import AgentRuntime, Models
from agent_core.hy_memory import HyMemoryConfig, HyMemoryEngine, build_hy_memory_tools

# 场景一：仅 hy-memory（Models.embedding 可直接传 None，hy-memory 独立持有向量配置）
standalone_engine = HyMemoryEngine(
    HyMemoryConfig(
        storage_dir='./data/hy_memory',
        llm_base_url='http://127.0.0.1:8000',
        llm_model='qwen',
        embedding_base_url='http://127.0.0.1:8001',
        embedding_model='bge',
        embedding_dims=1024,
    )
)
standalone_memory = standalone_engine.scope(user_id='alice', workspace_id='assistant', agent_id='assistant')
runtime = AgentRuntime(models=Models(daily=chat, count_tokens=counter, embedding=None), database=db)
agent = await runtime.create(
    tree_id='alice-main',
    role='你是个人助理。',
    tools=build_hy_memory_tools(standalone_memory, preset='cognition'),
)

# 场景二：双轨共存（hy-memory + 内置 agent_only），共用同一个 shared_embedding 实例
dual_engine = HyMemoryEngine(
    HyMemoryConfig(
        storage_dir='./data/hy_memory_dual',
        llm_base_url='http://127.0.0.1:8000',
        llm_model='qwen',
        # 借用模式下无需重复配置 embedding_base_url / embedding_model；若填 embedding_dims 须与共享实例一致。
    ),
    embedding_provider=shared_embedding,
)
dual_memory = dual_engine.scope(user_id='alice', workspace_id='assistant', agent_id='assistant')
dual_runtime = AgentRuntime(
    models=Models(daily=chat, count_tokens=counter, embedding=shared_embedding),
    database=db,
)
dual_agent = await dual_runtime.create(
    tree_id='alice-dual',
    role='你是个人助理。',
    tools=build_hy_memory_tools(dual_memory, preset='cognition'),
    self_history_tools=True,
)
```

> **共享 `EmbeddingProvider` 借用契约**：传入 `HyMemoryEngine(config, embedding_provider=shared_embedding)` 时，引擎通过 `CoreEmbeddingServiceAdapter` 将该实例适配给 `HyMemoryClient.from_config(..., embedding_service=...)`：
>
> - **跨事件循环安全**：`hy-memory` 内部后台写/查线程调用适配器时，会自动通过 `run_coroutine_threadsafe` 调度回调用方事件循环执行（安全复用 `OpenAIEmbeddingClient` 内部的 `httpx.AsyncClient`）；
> - **维度与参数校验**：构造期即校验 `embed`、`space_id`、`dimensions`（正整数），若同时填写了 `HyMemoryConfig.embedding_dims` 且与 `shared_embedding.dimensions` 不一致则立即抛错；借用模式下 `build_hy_memory_config_dict` 无需强制填写 `embedding_base_url` / `embedding_model`（仅写入占位元数据）；自定义 2 参 `client_factory(config_dict, mode)` 仍兼容非借用模式，启用借用模式时需接受 `embedding_service` 关键字参数或 `**kwargs`（否则抛 `TypeError`）；
> - **生命周期归宿主持有**：`HyMemoryClient.close()` 与 `HyMemoryEngine.close()` 均不会关闭 `shared_embedding`，请由宿主在所有运行时退出后统一关闭。

> **参数说明**：`AgentRuntime.create` / `restore` 传入 `self_history_tools=True` 时，若 `tools` 未显式包含 `search_self_history`、`view_self_history` 会自动补入，且未显式指定 `memory_scope` 时自动收敛为 `'agent_only'`。直接使用 `Agent(memory_scope='agent_only')` 且未显式指定 `memory_tools` 时（内部默认 `_UNSET`），同样自动收敛为 `memory_tools=False, self_history_tools=True, memory_scope='agent_only'`。

若启用 `'full'` 预设并希望在对话中登记 `include_current_turn=True`（在本轮结束落盘后自动连同本轮工具轨迹一并归档）：

1. 在 `build_hy_memory_tools(user_memory, preset='full', allow_current_turn_archive=True)` 中显式开启；
2. 宿主在每轮任务结束后调用 `await user_memory.on_turn_complete(run_evolve=True)` 完成待归档队列冲刷与按需后台 `evolve`。默认 `allow_current_turn_archive=False` 不暴露该参数，防止未接入后置回调时静默丢失归档请求。

`agent_core.brain.memory` 基于本模块构建，在其上叠加 Brain 专属分类枚举（`BRAIN_MEMORY_PROFILE`）、`agent_id='brain'`、`service_state.json` 路径及 `BrainRuntime` 自动调度生命周期。

---

## LLM 协议形态与向量维度配置

`HyMemoryConfig` 支持通过 `llm_protocol: HyMemoryLLMProtocol`（从 `agent_core.hy_memory` 导出）适配不同推理网关，并默认保持 `'vllm'` 向后兼容：

| `llm_protocol` | 默认 `output_token_parameter` | `extra_body` 行为 | 说明 |
| --- | --- | --- | --- |
| `'vllm'`（默认） | `'max_tokens'` | 携带 `chat_template_kwargs`（`enable_thinking`、可选 `reasoning_effort`）；开启 thinking 时附加 `llm_agent_max_tokens` 覆盖 | 与既有本地 vLLM 部署 100% 一致 |
| `'entrance'` | `'max_completion_tokens'` | 仅携带 `enable_thinking`；开启 thinking 时仅允许附加 `extra_body['max_completion_tokens']` | 严格适配公司 Entrance 网关白名单；严禁发送 `chat_template_kwargs`、`reasoning_effort` 或 `max_tokens`（显式传入 `llm_output_token_parameter='max_tokens'` 将在校验期抛出 `ValueError`） |
| `'openai_compatible'` | `'max_completion_tokens'`（可显式覆写） | `None`（不发送任何私有扩展字段） | 适用于标准 OpenAI 或其他非 vLLM 兼容接口 |

- **向量维度发送开关**：`embedding_send_dimensions=False`（默认）时，`embedder.embedding_dims` 置为 `0`（不向 `/v1/embeddings` 发送 `dimensions`），同时 `vector_store.embedding_dims` 保持为真实维度（如 `qwen3-vl-embedding` 原生 `2560`）；仅在明确启用 MRL 降维时设为 `True`。
- **校验脱敏**：`HyMemoryConfig` 开启 `hide_input_in_errors=True`，校验失败的 `str`/`repr(ValidationError)` 不回显明文凭据或服务地址。
- **同系列时间线开关**：`same_series_timeline_enabled: bool = False`（默认关闭，透传至 `hy-memory` 的 `recall.same_series_timeline_enabled`）。开启后，SDK 在召回阶段会将同系列候选合并为时间线块，再由 `HyMemoryService` 与渲染钩子按「由新至旧」结构化呈现。

```python
from agent_core import load_entrance_pass_file
from agent_core.hy_memory import HyMemoryConfig, HyMemoryEngine

base_url, api_key = load_entrance_pass_file(pass_file_path)
engine = HyMemoryEngine(
    HyMemoryConfig(
        storage_dir='./data/hy_memory',
        llm_protocol='entrance',
        llm_base_url=base_url,
        llm_api_key=api_key,
        llm_model='deepseek-flash',
        llm_enable_thinking=False,
        embedding_base_url=base_url,
        embedding_api_key=api_key,
        embedding_model='qwen3-vl-embedding',
        embedding_dims=2560,
        embedding_send_dimensions=False,
    )
)
```

---

## 语义召回结构化提取与面向模型渲染

`recall_memory` 在程序侧保留扩展后的结构化 DTO（`MemoryRecallResult` / `MemoryRecallItem`，含 `MemoryEvolutionStep`、`MemoryCapsuleMember`、`MemoryCapsuleRelatedItem` 与 `MemoryTimelineEntry` 子模型），在模型可见正文侧由独立 `FeedbackOnlyHook` 渲染为中文 Markdown，并严格剥离工程元信息（如 `request_id`、`elapsed_ms`、`retrieval_source`、`lane_rank`、RRF 原始分、`user_id`/`workspace_id`、`extraction_source` 等）：

- **演变链与时间线排序**：带 `evolution_chain` 的认知记忆将当前有效版本置顶，历史版本严格按「由新至旧」排列（最多展示最近 5 条历史版本，超限标注已略条数）；`timeline_entries`（同系列时间线，最多展示 8 条）与 `capsule_memories`（会话事件胶囊，兼容渲染，最多展示 6 条）同样按「由新至旧」呈现。`same_series_timeline` 解析兼容 SDK 未缩进多行/空行正文，无法解析的复合时间线即便并存顶层演变链也无损保留原始块；
- **去壳与时间语义**：自动剥除普通记忆与演变链外层的 SDK 英文预包装（`Memory:` / `When: ... UTC`），并统一按北京时间（精确到分钟）展示；事件发生时间（`memory_at`）优先并标注「发生于」，缺失时回落入库时间并标注「记录于」。
- **事实与推断隔离**：`owner` 独立展示（如 `归属：用户`）；`speculate` 不混入正文，单独以「推断备注（系统推测，非明确原话）」标出；`layer` 仅映射为中文语义标签，并自动与通道标题去重。
- **工作记忆与 `scope="experience"` 兼容**：自动从 `statement`（工作事实）和 `task`/`solution`（工作经验）提取正文（同步修复 `list_memories(scope="experience")` 在缺少 `content` 键时正文为空的问题）；工作事实展示 `对象`、`演变摘要` 与长度受限的 `原文细节`（超 1200 字截断并提示原文长度）；工作经验展示 `有事实背书`（`via="fact_link"`）、`置信度`、`适用场景`、`适用前提`、`推荐解法`、`依据事实` 与 `涉及文件`。工作记忆召回与目录列表仅读取显式 `meta.category` 与标签，不将内部归档来源（如 `agent_work_archive`、`brain_work_archive` 或自定义 `work_archive_source`）误作业务分类。
- **真实相关度与局部降级**：`scene="all"` 融合召回优先读取原始语义分 `lane_score`（避免 RRF 排名分 ≈ `0.016` 误导模型）；当 `chat` 或 `working` 通道出现非 `disabled:` 局部失败时，通过 `degraded_channels` 在反馈末尾追加中性降级提示。
- **工具描述语义对齐**：`recall_memory`（通过共享常量 `HY_MEMORY_RECALL_RESULT_GUIDE`）及全套记忆工具描述已统一向模型阐明各通道类型与渲染特性（`当前有效` / `演变历程`、`同系列时间线` / `会话事件胶囊`、`归属`、`推断备注`、`适用前提`、`原文细节`、`有事实背书`、北京时间 `发生于` / `记录于` 与局部降级提示）的业务含义，不含工程元信息；`BRAIN_MEMORY_PROFILE` 复用同一语义说明以避免覆写遮蔽。

---

## 日志脱敏与隔离子进程安全冒烟

`hy-memory` 三方库会在其自身 `hy_memory` logger 的 handler 上输出含请求地址（如 `/v1/embeddings` 完整 URL）的 INFO 日志。为避免真实网关域名或凭据泄露到终端、测试输出或日志采集平台，本模块提供两项显式、可逆的防护能力（均不修改宿主全局 root logger 策略，也不影响既有 vLLM 行为）：

1. **按 handler 挂载脱敏 Filter**：宿主在 `await engine.initialize()` 之后可按需调用 `install_hy_memory_log_redaction(config)`，将 `HyMemoryLogRedactionFilter` 挂载到 `hy_memory` logger 现有 handlers 上（覆盖 `hy_memory.core.embed_service` 等子 logger 的传播日志与异常堆栈，将显式密钥/令牌替换为 `<REDACTED_KEY>`、`Bearer <REDACTED>`，显式域名/URL 替换为 `<REDACTED_HOST>`）；退出时可通过 `uninstall_hy_memory_log_redaction(attachments)` 卸载。
2. **隔离子进程安全冒烟入口**：使用真实通行证验证 `initialize -> add_chat -> search -> close` 时，必须通过 `python -m agent_core.hy_memory.smoke --pass-file <path>` 或 `run_hy_memory_smoke_isolated(...)` 运行。子进程在加载配置与初始化三方库前即执行 `logging.disable(sys.maxsize)`、从 OS fd 层屏蔽 stdout/stderr，并将 `MEMORY_DATA_DIR` / `MEMORY_LOG_DIR` 显式收口到临时目录（同时由 `run_hy_memory_smoke_isolated` 剥离父进程同名环境变量），全生命周期覆盖 `initialize`、初始化异常与 `close()`，不改动主进程全局日志策略；初始化后仍挂载脱敏 Filter 并在清理临时目录前关闭移除 `hy_memory` 的 `FileHandler`，仅向调用方输出严格白名单 JSON 汇总（`ok`、`add_ok`、`search_ok`、`search_total_count`、`search_buckets`、耗时与 `temp_dir_cleaned`）。

```bash
python -m agent_core.hy_memory.smoke \
  --pass-file /path/to/pass \
  --tmp-parent tests/tmp \
  --mode pro \
  --llm-protocol entrance \
  --llm-model deepseek-flash \
  --embedding-model qwen3-vl-embedding \
  --embedding-dims 2560
```

> **精确计数口径**：`hy-memory` `search` 的 `chat` 路径返回分桶字典 `{"schema": [...], "proactive": [...], "normal": [...]}`，应使用 `count_hy_memory_search_results(res)` 求和各桶列表长度，切勿直接对 `res["memories"]` 取 `len()`（否则会误得桶数 `3`）。
