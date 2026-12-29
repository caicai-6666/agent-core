# Python 库接入

先读 [项目边界](../../project.md) 和 [存储契约](../../architecture/data/storage.md)。树实例入口为 `agent_core.AgentRuntime`，现有 `agent_core.Agent` 接口继续可用；直接使用 `core.AgentCore` 是给高级宿主的底层接口，内存 Journal 不等于持久化。

---

## 树实例接口

一个 runtime 共享一组模型；可以在 runtime 上绑定默认数据库，也可在每次 `create` 或 `restore` 时传入 `database=` 选择另一数据库。每个数据库适配器拥有独立的驻留池，容量与空闲期限分别由 `capacity` 和 `ttl_seconds` 配置。调用者先校验业务权限，再用树 ID 打开实例。不同数据库可使用相同树 ID。数据库部署和业务扩展字段见[数据库准备](../../architecture/data/storage.md#数据库准备)。

```python
from agent_core import AgentRuntime, SQLiteStorage

database = SQLiteStorage.connect(database_path)
runtime = AgentRuntime(models=models, database=database, capacity=100)
agent = await runtime.create(
    tree_id="project-42", role=project_role, tools=["workspace_add", project_tool],
    persist_new_nodes=True, execution_mode="interruptible", workspace_retention="per_node",
)
job = await agent.generate("整理交付约定", external_id="group-event-123", source="business")
result = await job.result()

# 基于指定已提交节点派生咨询分身，可装配自己的角色和工具集合。
consultant = await runtime.restore(
    tree_id="project-42", start_node_id=job.id, role=consultation_role,
    tools=[lookup_tool], persist_new_nodes=False,
)
reply = await (await consultant.generate("哪些交付条件还要确认？")).result()
await consultant.close()
await runtime.close()
await database.close()
```

创建持久树时，`persist_new_nodes=True` 决定新任务节点写入数据库，`workspace_retention` 单独决定保留哪些工作区版本。

| `workspace_retention` | 适用场景 |
|---|---|
| `"per_node"`（默认） | 每个已提交节点保留对应工作区。需要以后从指定历史节点恢复上下文、派生分身时使用。 |
| `"latest"` | 保留任务轨迹，工作区只持久化最新版本。适合始终从当前树头继续的助理。 |

策略保存在树上，`restore` 自动读取；纯内存实例和分身产生的新工作区仅驻留内存。

| 操作 | 实例与存储行为 |
|---|---|
| `create(..., persist_new_nodes=False)` | 指定 ID 创建纯内存树，可以使用无数据库 runtime。驱逐、释放或关闭后结束其生命周期。 |
| `create(..., persist_new_nodes=True)` | 原子创建数据库中的树和执行模式；已有 ID 抛出 `StorageConflict`。 |
| `restore(..., persist_new_nodes=True)` | 找不到树时抛出 `KeyError`。复用驻留状态或按已登记的策略冷恢复。持久实例的句柄在空闲驱逐后可以继续 `generate`。 |
| `restore(..., persist_new_nodes=False)` | 复制树头或 `start_node_id` 的已提交上下文；`instance_id` 是分身自己的标识，`tree_id` 是来源。旧工作区已按 `latest` 策略释放时，历史派生返回冲突。 |

`tools` 接收库内置工具的名称（如 `workspace_add`、`emit_progress`、`create_reminder`、`add_file_note`、`delete_file_note`、`search_file_notes`、`view_file_note_query`、`search_memory`、`view_memory_query`、`search_self_history`、`view_self_history`）和业务 `RegisteredTool` 对象。每个实例仅装配所选工具和必需的 `finish_task`。可显式传入满足终态契约的自定义 `finish_task` 注册。恢复或派生时由宿主重新提供角色与工具；同一驻留本体需保持一致，业务回调和数据库凭据不写入树记录。分身可独立选择具有副作用的工具，库内提醒归属本体，文件备忘随分身独立内存库与本体隔离。

`generate` 返回任务句柄。用 `await job.result()` 等待终态，或用 `async for event in job.events()` 观察事件。`execution_mode="queue"` 依优先级及入队顺序领取；`"interruptible"` 同样排队，额外支持 `await agent.stop(job.id)` 和 `await agent.redirect(job.id, "新指令")`。定向替代优先接续旧任务；普通业务队列先处理已到期提醒，再处理等待中的业务任务，空闲时执行心跳。

优先级实例可在 `runtime.create(..., heartbeat=SchedulerSettings(heartbeat_interval_seconds=1800))` 时启用心跳，省略即关闭。`heartbeat_message` 可覆盖默认消息。实例自行启动轮询并保持驻留，关闭实例或运行时时结束轮询。持久树恢复时自动沿用存储的配置；内存实例的配置随实例释放，分身沿用本体的心跳归属。

首次空闲扫描即可触发心跳。只有树没有在途任务、没有到期提醒、也没有已激活的等待任务，才领取已到间隔的心跳。即使业务任务的优先级为负数，它也先于心跳；心跳一旦开始，随后到达的业务任务按队列规则等待。

- `priority` 是整数，数值越大越早被领取。
- `parent_id` 默认为 `"latest"`（继承当前 `head`）；传入指定已提交节点的 32 位小写十六进制任务 ID 可在同树内持久化创建历史分支，传入 `None` 可在同树内创建新根节点。`workspace_retention="latest"` 下历史节点的工作区已释放，从非当前 `head` 分支会以 `StorageConflict` 结束该任务；指定不存在的 `parent_id` 会以 `KeyError` 结束该任务，均自动出队而不阻塞后续任务。`redirect`（即 `replace_task_id`）不能与非 `"latest"` 的 `parent_id` 同时使用。
- `advance_head` 默认为 `True`（任务终态推进 `tree.head`）。传入 `advance_head=False` 可在不改变当前主线 `tree.head` 的前提下创建持久化旁路分支，后续默认 `generate()` 仍沿原主线 `head` 继续。`workspace_retention="latest"` 模式禁止 `advance_head=False`（抛出 `StorageConflict`）。对 `advance_head=False` 的在途任务执行 `redirect` 且未显式指定 `advance_head` 时，替代任务自动以被替代节点为父节点并沿用 `advance_head=False`。
- `await agent.generate("补充交付日期", priority=10, merge_with_previous=True)` 会追加到最近入队、同来源（`source` 相同，不跨 `"user"` 与 `"business"` 合并）、同优先级、同 `parent_id`、同 `advance_head` 且已就绪的普通等待任务。目标保留原任务 ID 和排队位置，两次提交共享执行结果；同一驻留实例也共享事件流。默认每次提交创建独立任务；没有符合条件的目标时按普通任务入队。
- 合并默认使用 `merge_separator="\n\n---\n\n"` 拼接每段 prompt（可自定义字符串），按入队事务提交顺序保留 `supplemental` 并保序去重（重复文本仅保留一份，兼容不含 `supplemental_parts` 的旧队列项），附件按文件 ID 去重。可通过可选参数控制单目标合并上限：`merge_max_messages`（最大合并条数）、`merge_max_bytes`（合并后 UTF-8 字节上限；单条自身超限仍可独立入队）、`merge_max_attachments`（去重后附件数上限）、`merge_interval_seconds`（距上次合并间隔秒数上限，时钟回拨即负时间差同样触发拆分）。任一上限超限时跳过目标并创建新任务。任务来源、创建时间和推理档位沿用目标任务；任何一次输入关闭预览时，该任务关闭预览。待激活输入和定向替代输入不能同时请求合并。在途任务、到期提醒和空闲心跳均不作为合并目标。
- 合并和领取使用同一队列版本校验。目标被抢先领取时重新选择，合并收据与队列更新在同一事务提交。`external_id` 重投返回原任务 ID，每段输入只追加一次。
- `external_id` 在本实例的任务作用域内去重；相同输入并发投递共用任务 ID，冲突输入报错。仅当 `parent_id != "latest"`、`advance_head=False` 或合并策略参数偏离默认值（自定义 `merge_separator` 或设置任一 `merge_max_*`/`merge_interval_seconds` 上限）时才将对应字段纳入指纹，默认请求的既有 `external_id` 指纹保持向后兼容。持久树的收据跨重启保留。使用 `latest` 时较早的任务仍有收据，完整结果回读遵循历史工作区保留策略。
- `created_at` 可传业务事件的带时区时间，用作模型的任务时间。省略时取提交时间。
- `deferred=True` 登记任务后等待显式激活；宿主可在首次订阅时调用 `await job.activate()`。重启后恢复实例并调用 `await agent.activate(task_id)` 可重新获得句柄。等待激活的任务不会阻塞其他已就绪任务。`agent.redirect(task_id, instruction, deferred=True)` 同样支持延迟激活：会立即打断目标任务进入 `superseded`，同时将替代任务保持在 `pending_activation` 直到宿主调用 `activate()`。
- `guidance_factory` 可在 `create`、`restore` 绑定会话默认临时请求提示策略（如 `ProgressGuidance.factory(interval_seconds=60.0)`），也可在 `generate(..., guidance_factory=...)` 按单任务覆盖或传 `None` 临时关闭。工厂为进程内 Python 回调，不写入持久队列 JSON；`ProgressGuidance.factory(...)` 支持按参数值比较相等，便于持久实例 `restore` 核对配置一致性，空闲驱逐后冷重绑自动保留原工厂。
- `dynamic_context_provider`（`Callable[[], str | None | Awaitable[str | None]] | None = None`）可在 `Agent`、`AgentRuntime.create`、`AgentRuntime.restore`（含持久恢复与分身）及 `agent.sessions.*` 上注入。每轮任务开始执行时（覆盖 `user`、`business`、`reminder`、`heartbeat` 四类轮次）实时调用一次形成本轮只读快照，返回非空字符串时作为独立 `user` 消息紧随工作区（无工作区时紧随历史前缀）之后、当前任务输入之前注入模型上下文，保证 `[system_prompt, *history_messages]` 前缀字节级稳定以复用 Prefix Cache；返回 `None`、空串或纯空白时自动省略，不写入 `system_prompt`、`WorkspacePayload` 或历史记录；回调异常不静默吞掉，按任务失败收束并释放租约。驻留重开核对回调一致性，空闲驱逐后冷重绑自动保留原回调。
- `auto_index_memory`（`bool | None = None`，默认 `None`）可在 `Agent`、`AgentRuntime`、`AgentRuntime.create`、`AgentRuntime.restore`（含持久恢复与分身）及 `agent.sessions.*` 上控制任务结束后的自动向量索引（`memory.index_task`）。默认为 `None` 时自动跟随当前实例/运行是否启用内置记忆或自身历史回溯工具（`Agent` 默认 `memory_tools=True`，保持原有默认自动索引前向兼容；`Agent(memory_scope='agent_only')` 在未显式传入 `memory_tools` 时自动收敛为 `memory_tools=False, self_history_tools=True, memory_scope='agent_only'`，显式传入 `memory_tools=True` 与 `memory_scope='agent_only'`/`self_history_tools=True` 仍抛 `ValueError`；当 `memory_tools=False` 且未启用 `self_history_tools=True`，或 `AgentRuntime` 托管实例未装配 `search_memory`/`view_memory_query`/`search_self_history`/`view_self_history` 时自动停止，不触发 `embed` 请求、不写入 `memory`/`embedding:*` 记录，也不产生 `embedding_deferred` / `memory.deferred`）；调用方也可显式传入 `True` 或 `False` 强制开启或关闭自动索引。**通用 [`agent_core.hy_memory`](hy-memory.md#记忆模式与双轨共存矩阵) 工具集与旧版内置全量记忆（`memory_scope='all'`、`search_memory`/`view_memory_query`）继续严格互斥，但支持与内置 `agent_only` 自身历史回溯（`self_history_tools=True` 或 `search_self_history`/`view_self_history`）双轨共存，且可通过 `HyMemoryEngine(config, embedding_provider=embedding)` 真正共用 `Models.embedding` 同一实例**；混用 `hy-memory` 与 `memory_scope='all'`、同时启用两套内置工具或 `memory_scope` 不匹配时立即抛出 `ValueError`。`AgentRuntime` 驻留重开核对 `memory_scope` 与自动索引配置一致性，空闲驱逐后冷重绑自动保留。关闭自动索引后，如后续按需恢复记忆检索，仍会在带语义词检索命中历史祖先节点时由 `Memory.search()` 自动补齐索引（`search_self_history(recent_turns=...)` 或 `all` 模式免词时间/终态/最近轮数查询均不触发向量化，`recent_turns` 与 `SetRecentLimitArguments.limit` 上限统一为 `1~50`）。`agent_only` 模式的 `action_trace` 默认仅记录公开工具名与执行状态（`调用工具 <name>（状态：成功/失败）`），完全省略任意参数、结果正文与错误原文，仅支持经 `ActionTracePublicField` 显式声明有限顶层标量语义，并通过独立策略分区、缓存指纹与回看策略签名与历史旧索引自动隔离（详见[索引范围与隐私排除](hy-memory.md#索引范围与隐私排除)与[历史动作索引升级隔离与离线清理](hy-memory.md#历史动作索引升级隔离与离线清理)）。
- `prompt_options`（`PromptOptions`，默认 `PromptOptions()`）可在 `Agent`、`AgentRuntime.create`、`AgentRuntime.restore`（含持久恢复与分身）及 `agent.sessions.*` 上控制主系统提示词与工作区上下文消息的模块化装配。默认 `workspace="auto"` 与 `compaction="auto"` 按当前实例实际装配的工具（及是否继承非空历史工作区）自动开关：未装配 `workspace_add` / `workspace_replace` / `workspace_delete` 且工作区为空时自动卸载工作区协议与工作区 `user` 消息，未装配 `compact_context` 时自动省略主动压缩指引；也可显式传入布尔值强制加载或强制卸载（包括在已有历史工作区的分身上设 `workspace=False`），或关闭 `interaction` / `relative_time`、追加 `output_guidance`、通过 `prompt_builder` 完全接管系统提示词构建。`PromptOptions` 不可变且按值比较，不写入树存储；驻留重开时核对一致性，持久实例空闲驱逐重绑时自动保留，分身可独立配置。
- `tool_hooks` 可在 `Agent`、`AgentRuntime.create`、`AgentRuntime.restore`（含持久恢复与分身）及 `agent.sessions.*` 上按工具名称附加执行后钩子（`Mapping[str, Sequence[ToolHook]]`），适用于所有静态与动态装配的内置工具（包括 `workspace_*`、`compact_context`、`emit_progress`、`finish_task`、`search_memory`、`view_memory_query`、`search_self_history`、`view_self_history`、`*_reminder`、`*_file_note*`）以及自定义工具。注册表在装配时调用 `RegisteredTool.with_hooks(*hooks)`，将新增业务钩子插入已有业务钩子之后、末尾 `FeedbackOnlyHook` 之前，不破坏原注册项的不可变性与渲染契约；指定未启用或不存在的工具名立即抛出 `ValueError`。钩子为进程内回调，不写入树存储；持久实例空闲驱逐重绑时自动保留，驻留重开时核对一致性。为默认心跳 `finish_task` 附加业务钩子时仍保留安全静默裁剪：`ToolOperationFailed` 会阻断裁剪并向模型反馈原因，裁剪前置拒绝时跳过额外业务钩子。
- `await agent.tree(include_display=True)` 与 `await runtime.tree(tree_id, database=None, include_display=True)` 返回只读 `TreeView`（含 `tree_id`、`head`、`active`、`workspace_retention` 及按创建顺序排列的全量 `TreeNode` 列表，覆盖主线与全部历史分支，不含工作区大对象与私有审计）。每个 `TreeNode` 携带 `started_at`、`finished_at`、`duration_ms` 计时字段（旧记录缺省为 `None`）与 `advance_head` 标记（旧记录缺省为 `True`，用于区分主干推进与旁路分支，包括在途 `generating` 节点）；当 `include_display=True`（默认）时附带只读 `display: TaskDisplay | None`（含持久化的非 delta 公开 `events`、驻留活跃任务的内存实时 `streaming_messages` 前缀与 `last_sequence`），传 `include_display=False` 时省略以节省读取开销。`runtime.tree(...)` 无需预先装配角色或工具即可打开整棵树渲染，找不到树时抛出 `KeyError`。
- `AgentRuntime(..., lease_seconds=300.0)` 与 `Agent(..., lease_seconds=300.0)` 为每个运行实例分配唯一 `owner_id` 并维护执行租约（`active_lease`）：任务运行期间后台每 `lease_seconds / 3` 自动 CAS 续租，若检测到租约被外部接管或丢失则立即中断并取消本任务以防脑裂；任务终态、裁剪或恢复时同事务释放租约。
- `await runtime.queue_status(tree_id, database=None) -> QueueStatus` 无状态只读查询指定树的 `ready_count`、`deferred_count`、`active_task_id`、`lease_owner_id`、`lease_expires_at` 与 `lease_expired`，**不创建驻留会话也不占用 `capacity`**，适合重启扫描与监控巡检；树不存在时抛出 `KeyError`。
- `await agent.resume(recover_expired=True, recover_unleased=False) -> ResumeResult`（对应底层 `session.resume(...)`）幂等执行重启恢复：先按需收束过期在途任务，再统计就绪队列并唤醒后台消费，返回 `ResumeResult(recovered_task_id, queued_count, draining)`。
- `await agent.recover_stale(now=None, status="failed", recover_unleased=False, stale_owner_ids=None, requeue_if_unstarted=False)` 委托 `TaskRepository.recover_expired_active(...)` 按租约过期状态或已知失效 `owner_id` 自动收束僵尸任务（绝不抢占健康租约）；默认遵循不重放原则，仅当显式传入 `requeue_if_unstarted=True` 且该任务严格零副作用（无检查点、无公开输出、无工具结果）且来源为 `"user"`/`"business"` 时才在同事务重新入队。`agent.recover(task_id)` 继续用于宿主人工确认旧执行进程已停止后的显式收束。
- `await runtime.close(graceful=True, timeout=30.0)`（以及 `await agent.close(graceful=True, timeout=30.0)`）支持优雅停机：先停止各驻留会话与调度器继续领取新任务（完好保留持久 `runtime_queue`），最多等待 `timeout` 秒让当前在途单任务自然收尾；超时仍未结束则主动中断并取消在途任务，使其通过 `journal.abort("cancelled")` 立即释放 `tree.active` 与 `active_lease`，本地未完成句柄标记为 `SessionExpired`，新进程重启后调用 `restore()` + `resume()` 即可无缝接续剩余队列。默认 `graceful=False` 保持严格校验（存在排队或执行中任务时抛出 `StorageConflict`）。
- 新接口使用数据库内固定的树命名空间。接续旧 `Agent` 创建的树时，用 `AgentRuntime(..., legacy_owner=原owner)` 绑定其原有命名空间；原数据库的执行模式与工作区策略继续有效。拥有同名树的多个旧 owner 应分别绑定。

---

## 调用方需要准备什么

| 输入 | 必须提供的内容 | 库负责的内容 |
| --- | --- | --- |
| 日常模型 | `ChatProvider.create_chat_completion`、精确 token 计数器、生成预算 | 工具循环、内部检索规划、工作区与历史压缩、纠错 |
| Embedding（可选） | 当启用内置记忆检索或 `auto_index_memory=True` 时提供：`space_id`、`dimensions`、`embed(texts, purpose=...)`；纯业务工具/外置记忆场景可传 `embedding=None` | 公开来源选择、统一 L2/float32 向量、来源复核、结果集；关闭内置记忆时不触发任何向量化或索引读写 |
| 数据库 | `Storage.read/atomic/index/search`，或直接用 `SQLiteStorage` | 任务树、父链、检查点、幂等、工作区版本、压缩窗口、恢复 |
| 业务角色 | `role`：职责、规则、边界、输入输出与示例 | 按 `PromptOptions` 模块化追加交互、压缩与工作区协议（未使用时自动卸载） |
| 个性化工具 | `RegisteredTool` 或 `tool_factory(ToolContext)` | 参数 Schema 校验、独立钩子、权威提交与反馈消息 |

日常模型与 token 计数器为必需输入；`Models.embedding` 可为 `None`（默认 `None`），仅在启用内置记忆工具（`memory_tools=True` 或托管实例选入 `search_memory` / `view_memory_query`）、内置 `agent_only` 自身历史回溯（`self_history_tools=True` 或选入 `search_self_history` / `view_self_history`）或显式设置 `auto_index_memory=True` 时必需，缺失时抛出 `ValueError`。各模型可以使用完全不同的服务。`RuntimeSettings` 不绑定 vLLM HTTP 协议；vLLM 由随包适配器提供。

---

## 使用内置 vLLM 适配器

```python
from agent_core import Agent, Models, SQLiteStorage
from agent_core.providers import (
    VLLMClient, VLLMSettings, VLLMEmbedding, vllm_counter,
)

# 地址和凭据由宿主配置层取得；库不自动读取 .env。
daily_settings = VLLMSettings(base_url=daily_url, model=daily_model,
                              tool_tag_enabled=False)
daily = VLLMClient(daily_settings)
embedding = VLLMEmbedding(client=embedding_openai_client, model=embedding_model,
                          space_id="my-model:generic-text-retrieval-v1:l2", dimensions=4096)
store = SQLiteStorage(database_path)
agent = Agent(models=Models(daily, embedding, vllm_counter(daily_settings)),
              storage=store, settings=daily_settings, role="你的完整业务角色提示词")
result = await agent.run("本次任务", owner=trusted_user_id, tree_id=conversation_id)
print(result.answer)
```

`VLLMEmbedding` 沿用原项目 ChatML 文本检索指令；普通 OpenAI-compatible 服务可用 `OpenAIEmbedding`。不同预处理、模型、维度、归一化方式必须使用不同 `space_id`，不能换模型后复用旧空间。

自定义日常 API 实现应返回 `MLLMCompletion` 和 `MLLMToolCall`（见 `infrastructure/mllm.py`），保留原始响应及结束原因。`on_raw_chunk` 接收私有原始分片；`on_tool_delta` 接收累计工具消息快照，不能传单个增量碎片替代累计参数。关闭流式的供应商可以返回完整对象；SSE 最终结果依然可用，但没有真正的提前正文预览。

`json_schema` 用于内部主题摘要等受控输出，不能只实现主 Agent 的工具调用而忽略该参数。模型不原生支持 Schema 时，适配器可以显式提示格式，返回后仍由库严格校验，不能把非法输出伪装成合法完成。

`Models.count_tokens(messages, tools, generation)` 必须计算实际模型协议对应的上下文 token 数；生产不能使用字符数近似或固定值。内置 vLLM 计数器使用服务端 tokenize。

---

## 使用通用 OpenAI-Compatible 与公司网关适配器

对于不提供 vLLM 扩展参数或 `/tokenize` 的云端 API 与公司网关（如 Entrance、DashScope、DeepSeek、SiliconFlow 或标准 OpenAI 接口），库提供与 vLLM 栈平行的基础设施：`OpenAIChatProfile`、`OpenAIChatSettings`、`OpenAIChatClient`、`gateway_counter`（`GatewayTokenCounter`）与 `local_token_counter`（`LocalTokenCounter`）。库同样不读取 `.env`、不硬编码私有域名或默认凭据路径。

```python
from agent_core import (
    AgentRuntime,
    ENTRANCE_PROFILE,
    Models,
    OpenAIChatClient,
    OpenAIChatSettings,
    gateway_counter,
    load_entrance_pass_file,
)

# 仅在调用方显式传参时校验 0600 权限并内存读取（不设默认路径）。
base_url, api_key = load_entrance_pass_file(pass_file_path)
settings = OpenAIChatSettings(
    base_url=base_url,
    api_key=api_key,
    model="deepseek-flash",
    profile=ENTRANCE_PROFILE,
    context_window_tokens=131072,
)
client = OpenAIChatClient(settings)
# 网关提供 /v1/tokenize 时直接复用对话、单文本与批量文本计数（FIFO 自动单次批量计量）：
counter = gateway_counter(settings)
runtime = AgentRuntime(
    models=Models(client, None, counter),
    database=storage,
    settings=settings,
)
```

| 预设 Profile | 聊天路径 | `tokenize_path` | 思考开关字段 | 采样字段白名单 | `parallel_tool_calls` | `tools.strict` | `json_schema` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ENTRANCE_PROFILE` | `/v1/chat/completions` | `/v1/tokenize`（支持批量） | `enable_thinking` | `temperature`、`top_p` | 省略 | 剥离 | 提示词降级 |
| `DASHSCOPE_PROFILE` | `/compatible-mode/v1/chat/completions` | `None` | `enable_thinking` | `temperature`、`top_p`、`presence_penalty`、`seed` | 支持 | 剥离 | 支持 |
| `DEEPSEEK_PROFILE` | `/chat/completions` | `None` | `thinking: {"type": ...}` | `temperature`、`top_p` | 支持 | 剥离 | 提示词降级 |
| `SILICONFLOW_PROFILE` | `/v1/chat/completions` | `None` | `enable_thinking` | `temperature`、`top_p` | 支持 | 剥离 | 支持 |
| `STANDARD_OPENAI_PROFILE` | `/v1/chat/completions` | `None` | 省略 | `temperature`、`top_p`、`presence_penalty`、`seed` | 支持 | 保留 | 支持 |

- **严格字段裁剪与错误码映射**：`OpenAIChatClient` 仅发送 `profile` 允许的采样与工具字段，自动剥离 `top_k`、`repetition_penalty`、`chat_template_kwargs` 及未授权键；不跟随 HTTP 重定向且忽略环境代理（`trust_env=False`）。错误响应与流中错误优先按 `profile.retryable_error_codes` / `profile.request_error_codes` 归类为 `MLLMUnavailableError` / `MLLMRequestError`，不泄露请求正文、地址或凭据。
- **`json_schema` 降级语义**：当 `profile.supports_json_schema=False` 时，不发送 `response_format`，改为在本次请求副本的 `system` 消息末尾追加紧凑 Schema 约束（禁用工具与代码围栏），返回正文仍交由既有 `validate_model_json` 与纠错循环严格验收。
- **网关分词与本地保守计数器**：`gateway_counter(settings)` 对接 `/v1/tokenize`（不占用推理侧 `'mllm'` 并发信号量），`Core.fifo_usage` 会自动调用其 `count_texts` 将历史轮次、摘要与活动消息合并为单次批量请求。若目标网关尚未提供 `/v1/tokenize`，可暂用零外部依赖的 `local_token_counter()`（支持 `OpenAIChatClient(settings, usage_observer=counter.observe_usage)` 按实际 `usage.prompt_tokens` 动态 EMA 校准，或通过 `tokenizer=...` 注入本地精确分词回调）。
- **1M 上下文窗口与 `hy-memory` 多协议协同**：`OpenAIChatSettings`、`RuntimeSettings` 与 `MLLMSettings` 的 `context_window_tokens` 均无隐蔽上限（可直接按模型真实窗口设为 `1_000_000` 并搭配 `max_completion_tokens=16384/32768/65536` 等大输出预算，3:7 工作区/轨迹预算按实际窗口放量，且仍强制要求 `max_completion_tokens < context_window_tokens`）。若同时使用 `agent_core.hy_memory` 长期记忆对接公司网关，需显式设置 `HyMemoryConfig(llm_protocol='entrance', ...)`，详见 [通用 hy-memory 长期记忆工具](hy-memory.md#llm-协议形态与向量维度配置)。

### 向量模型适配器（`/v1/embeddings`）

启用内置记忆检索或 `auto_index_memory=True` 且对接公司网关或非 vLLM OpenAI-Compatible 向量服务（如 `qwen3-vl-embedding`）时，可使用平行的 `OpenAIEmbeddingProfile`、`OpenAIEmbeddingSettings` 与 `OpenAIEmbeddingClient`（均从顶层 `agent_core` 导出，满足 `EmbeddingProvider` 协议）：

```python
from agent_core import (
    AgentRuntime,
    ENTRANCE_EMBEDDING_PROFILE,
    ENTRANCE_PROFILE,
    Models,
    OpenAIChatClient,
    OpenAIChatSettings,
    OpenAIEmbeddingClient,
    OpenAIEmbeddingSettings,
    gateway_counter,
    load_entrance_pass_file,
)

base_url, api_key = load_entrance_pass_file(pass_file_path)
chat_settings = OpenAIChatSettings(
    base_url=base_url,
    api_key=api_key,
    model="deepseek-flash",
    profile=ENTRANCE_PROFILE,
    context_window_tokens=131072,
)
embedding_settings = OpenAIEmbeddingSettings(
    base_url=base_url,
    api_key=api_key,
    model="qwen3-vl-embedding",
    space_id="entrance:qwen3-vl-embedding:4096:qwen_instruct",
    dimensions=4096,
    profile=ENTRANCE_EMBEDDING_PROFILE,
    input_format="qwen_instruct",  # 默认查询拼接 Instruct/Query 模板，文档原样透传
    send_dimensions=False,         # 未确认网关开启 MRL 截断前保持关闭
)
chat = OpenAIChatClient(chat_settings)
embedding = OpenAIEmbeddingClient(embedding_settings)
runtime = AgentRuntime(
    models=Models(chat, embedding, gateway_counter(chat_settings)),
    database=storage,
    settings=chat_settings,
)
```

| 预设 Profile | 向量路径 | `encoding_format` | `dimensions`（MRL） | `user` 字段 | `max_batch_size` |
| --- | --- | --- | --- | --- | --- |
| `ENTRANCE_EMBEDDING_PROFILE` | `/v1/embeddings` | 发送 `"float"` | 默认关闭（可显式放开） | 支持 | `32` |
| `STANDARD_OPENAI_EMBEDDING_PROFILE` | `/v1/embeddings` | 发送 `"float"` | 支持 | 支持 | `64` |
| `DASHSCOPE_EMBEDDING_PROFILE` | `/compatible-mode/v1/embeddings` | 发送 `"float"` | 支持 | 省略 | `10` |
| `SILICONFLOW_EMBEDDING_PROFILE` | `/v1/embeddings` | 发送 `"float"` | 不支持 | 省略 | `32` |

- **输入格式与防误拼**：`input_format` 支持 `"plain"`（默认，按 `query_prefix` / `document_prefix` 拼接）、`"qwen_instruct"`（查询渲染为 `Instruct: <query_instruction>\nQuery: <text>`，文档仅允许可选 `document_prefix`；要求 `query_prefix=""`）与 `"vllm_chatml"`（复用既有 ChatML 检索指令；要求两项前缀均为空）。更换模型、维度、输入格式或归一化策略时必须同步更换 `space_id`。
- **白名单请求、自动分批与强校验**：严格按 `profile` 控制是否携带 `encoding_format="float"`、`dimensions`、`user`；自动按 `batch_size`（默认取 `profile.max_batch_size`）分批请求并按 `data[*].index` 排序还原。返回结果强校验数量、连续整数索引、维度、有限浮点数与非零向量（含超大整数转浮点溢出保护）；通用接口可省略 `usage`，一旦响应包含 `usage` 字段，则要求严格提供两个非负整数 `prompt_tokens` 与 `total_tokens`。
- **共享 `EmbeddingProvider` 借用**：双轨共存模式下，可将同一 `OpenAIEmbeddingClient`（或任意 `EmbeddingProvider`）同时传入 `Models(..., embedding=embedding)` 与 `HyMemoryEngine(config, embedding_provider=embedding)`，避免重复配置连接或双份并发池；适配器自动处理跨事件循环调度且关闭引擎时不关闭底层 `embedding`（详见[通用 hy-memory 长期记忆工具](hy-memory.md#最小装配与轮次收尾约定)）。
- **并发池隔离、重试与零泄露错误分类**：独立使用 `'embedding'` 并发信号量，不与推理侧 `'mllm'` 抢占配额；重试退避（优先解析 `429`/`503` 的数值型 `Retry-After` 秒数，上限 5s）在信号量外执行。配置校验失败隐藏原始输入（`hide_input_in_errors=True`）；`301/302/303/307/308` 重定向、`404`（`EmbeddingProviderNotReadyError`）与 `401/403` 硬边界优先于服务端可重试错误码且绝不重试，其余错误按 `profile.retryable_error_codes` / `profile.request_error_codes` 及状态码归类为 `EmbeddingUnavailableError`（可重试）或 `EmbeddingRequestError`（不可重试）。禁止跟随 HTTP 重定向与环境代理（`trust_env=False`），异常消息不含输入正文、地址或密钥，警告日志仅记录白名单安全错误码或固定占位（`unknown` / `none`）。

---

## 注册业务工具

```python
from textwrap import dedent
from pydantic import BaseModel, Field
from agent_core import RegisteredTool, ToolExecutionResult
from agent_core.core.tool.hooks import FeedbackOnlyHook
from agent_core.core.tool.feedback import with_feedback

class Arguments(BaseModel):
    project: str = Field(description="需要查询的项目全称；不能猜测用户未提供的名称。")

async def execute(args):
    row = await project_repository.find(args.project)
    if row is None:
        return ToolExecutionResult(status="failed", tool_result={
            "reason": "没有找到该项目，本次没有返回项目资料。",
            "action": "请核实项目全称后再查询。",
        })
    return ToolExecutionResult(status="succeeded", tool_result={"date": row.date})

def render(args, execution, context):
    data = execution.result.tool_result
    if execution.result.status == "failed":
        text = dedent("""
            ### 项目查询未完成

            原因：{reason}
            下一步：{action}
        """).strip().format(**data)
    else:
        text = dedent("""
            ### 项目计划

            状态：查询成功
            交付日期：{date}
        """).strip().format(**data)
    return with_feedback(execution, text)

tool = RegisteredTool("project_schedule", "按项目全称查询交付计划。", Arguments,
    lambda name, raw, workspace, args: workspace,
    executor=execute, hooks=(FeedbackOnlyHook(render),))
```

将 `tool` 放入 `Agent(tools=[tool], ...)`；需要可信用户/树作用域、私有审计等资源时使用 `tool_factory(ToolContext)` 为每个任务创建注册项，不把任务身份放入模型参数。

默认参数解析器按工具的 Pydantic Schema 解码模型输出的对象和数组，包括多编码成 JSON 文本的字段。对带 discriminator 的联合类型，解析器只处理标签选定分支的字段。普通文本按原值传入，后续业务类型校验继续生效。

所有字段（含嵌套和动态属性）必须具有准确 description；注册时检查实际 JSON Schema。工具主体返回结构化结果，末尾 `FeedbackOnlyHook` 只渲染正文。业务钩子按工具独立、顺序运行，不能修改执行状态；失败同样提供友好反馈。对已有 `RegisteredTool` 追加钩子可使用 `entry.with_hooks(*hooks)`，该方法返回新注册项并将新业务钩子插在末尾 `FeedbackOnlyHook` 之前，新 `FeedbackOnlyHook` 追加在末尾；为静态或动态装配的内置工具挂钩子时，直接在 `Agent`、`AgentRuntime.create`/`restore` 或 `Session` 上传入 `tool_hooks={"tool_name": [hook]}` 即可。

外部写操作须自行支持幂等，可信调用 ID 可从 `core.tool.registry.current_tool_call_id` 取得。`persist_result=True` 可随检查点保存结构化结果。`ToolExecution.after_commit` 只在提交成功后执行；它不是跨数据库分布式事务。可靠外部交付仍应由宿主提供 outbox/幂等接口，禁止把提交后网络发送描述为原子保证。

可通过 `builtin_names` 选择工作区、`emit_progress` 中途输出与上下文整理工具；默认全选。`finish_task` 始终必需，可继承 `FinishTaskTool` 自定义参数与钩子。通用 PDF 查看工具（`view_pdf`）、通用文件检索/候选查看工具（`search_files`、`view_file_candidates`）、内置 `agent_only` 自身历史回溯工具（`search_self_history`、`view_self_history`，可通过 `self_history_tools=True` 开启）以及通用外部认知记忆工具集（`agent_core.hy_memory.build_hy_memory_tools`，支持与 `agent_only` 双轨共存，详见[通用 hy-memory 长期记忆工具](hy-memory.md#记忆模式与双轨共存矩阵)）均可按需显式装配；文件加载、授权与搜索后端由宿主提供。

---

## 普通调用、分支和事件流

- 普通运行：`await agent.run(question, owner=..., tree_id=..., task_id=...)`。
- 默认继承最近结束任务；`parent_id=<task_id>` 从指定任务创建分支；`parent_id=None` 开始同树的新根。
- `task_id` 为可选 32 位小写 UUID hex。主动传入便于幂等与失败回查；相同 ID 和输入且已完成时直接读回结果，不再调用模型。
- 数据边界由可信 `owner` 和 `tree_id` 绑定。调用方先认证，库不接受模型决定用户身份。

```python
from contextlib import aclosing

async with aclosing(agent.stream("任务", owner=user_id, tree_id=tree_id)) as events:
    async for event in events:
        yield event.sse()  # 宿主框架设置 text/event-stream
```

事件包括 `task.started`、`progress`、`message.delta`、`message.completed`、`task.completed`、`task.failed`、`task.cancelled`、`task.superseded`、`task.cached` 和索引延期时的 `memory.deferred`。其中 `progress` 载荷对应 `ToolProgress` 枚举（`thinking`、`online-search`、`external-expert`、`local-search`、`a2a`、`boardcast`、`recall`，其中 `recall` 用于 `hy-memory` 长期记忆检索及内置 `agent_only` 自身历史回溯工具 `search_self_history` / `view_self_history`，工具执行完毕后自动复位为默认 `thinking`）。每个实时流式事件均分配从 `1` 起严格单调递增的 `AgentEvent.sequence`；`event.sse()` 在 `sequence > 0` 时输出带标准 SSE 序号头的 `id: <seq>\nevent: <type>\ndata: <json>\n\n`（兼容默认 `sequence=0` 的旧格式）。

`message.delta` 是候选预览；只有 `message.completed` 的 `status=completed` 才确认提交，`interrupted` 不可保存成正式答案。`task.completed` 包含最终 `AgentResult`。带正文转换钩子或条件交付的工具自动关闭预览，等待最终验收后发布。

退出消费时必须使用 `aclosing` 或显式 `aclose()`，让库取消生产者并等待清理。`Agent.close()` 要求已停止活动任务，仅关闭库自己持有的会话资源；注入的数据库和模型客户端由调用方关闭。

---

## 故障与恢复

先用 `await runtime.queue_status(tree_id)` 或 `agent.repository(owner, tree_id).load(task_id)` 查看权威状态与租约是否过期。进程崩溃后：

- **租约自动恢复**：租约过期后，新进程在 `await agent.resume()`、`await agent.recover_stale()`、`Session._drain()` 节流巡检或 `AgentScheduler._tick()` 中均可自动通过 `recover_expired_active()` 收束僵尸任务、关闭残留 `display:<task_id>` 流式消息并释放 `tree.active` 与 `active_lease`，随后自动继续消费持久队列。升级前遗留的无租约僵尸可通过 `recover_unleased=True` 显式接管；已知下线实例的 `owner_id` 可通过 `stale_owner_ids` 提前收束。
- **心跳僵尸联动**：若过期的在途任务来源为 `"heartbeat"`，`recover_expired_active()` 会在同一事务内一并清除 `heartbeat.heartbeat_pending` 而不推进 `last_heartbeat_at`，避免后续心跳永久卡死。
- **人工收束与不重放边界**：宿主确认旧执行器已停止时也可直接调用 `agent.recover(...)` 指定 `"failed"`、`"cancelled"` 或 `"superseded"`。库默认保留已提交轨迹和私有审计，不自动重放可能已执行的工具；仅在显式开启 `requeue_if_unstarted=True` 且任务尚未产生任何检查点、输出或工具结果时才允许重入队。
- **优雅停机与重启续跑**：滚动发布前调用 `await runtime.close(graceful=True, timeout=...)` 保留未消费队列并及时释放执行权，重启后通过 `queue_status()` 筛选有待处理任务的树，再按需 `restore()` + `resume()` 恢复消费。

新任务将读取已确认的工作区、完整历史、终态语义和压缩窗口。需要继续业务时创建后续任务，并在涉及外部写操作前核实未确认动作的实际状态。幂等任务 ID 不等于任意外部工具自动具备 exactly-once 语义。

---

## 空闲心跳与定时任务

以下为直接使用 `Agent` 的接入方式。树实例使用上文的 `heartbeat` 配置。

`Agent` 沿用个人助理的空闲心跳、静默裁剪和提醒工具。宿主显式绑定已授权的用户及任务树，在运行中的异步事件循环启动调度器。普通接入默认关闭这两项能力。

```python
from agent_core import Agent, SchedulerSettings

agent = Agent(models=models, storage=store, role=role, reminder_tools=True)
scheduler = agent.scheduler(
    owner=user_id,
    tree_id=conversation_id,
    settings=SchedulerSettings(
        heartbeat_interval_seconds=1800,
        heartbeat_message="请检查当前项目的待办和已有进展。",
        poll_seconds=30,
    ),
    publish=publish,  # 可选异步函数，签名为 publish(kind, text)
)
scheduler.start()
# 服务退出时先等待在途任务结束，再关闭宿主持有的数据库及模型连接。
await agent.close()
```

- **心跳**：`heartbeat_interval_seconds=-1` 关闭，正整数开启。首次空闲扫描即可触发，以最近一次确认完成的心跳计时。省略 `heartbeat_message` 时使用“请结合已有记忆、工作区和待办，检查现在是否有值得推进、核查或整理的事项。”任务输入和历史均标记为系统心跳，记忆索引中仅收录该任务的公开输出。
- **定时任务**：`reminder_tools=True` 注册 `create_reminder`、`list_reminders`、`delete_reminder`。支持一次性、固定秒数间隔以及按时区的日、周、月排期。默认时区为 Asia/Shanghai。月末缺日策略需明确选择；夏令时跳过不存在的时刻，重复时刻取第一次。创建或取消与工具检查点一起提交。已入队的提醒保留，停机错过多个周期时合并为一次。仅使用提醒时，保留心跳间隔默认值并启动调度器。
- **运行方式**：可以让宿主周期性等待 `scheduler.tick()` 代替 `start()`；一次检查最多执行一个到期任务。按已登记的任务树逐个恢复调度器，提醒排期、队列与心跳确认时间从数据库恢复。到期提醒优先，当前执行中的任务继续运行。库使用同一存储适配器完成入队与领取，外部员工目录、消息中间件和钉钉交付由宿主接入。业务系统另有用户消息积压时，应在业务队列空闲后调用 `tick()`。
- **收尾与裁剪**：默认结束工具通过 `send_to_user` 决定是否调用宿主交付回调。空转心跳可通过 `finish_task(content="无新事项", send_to_user=false, prune_current_task=true)` 静默裁剪；若本轮心跳未调用任何其他工具、未修改工作区且首次提交 `send_to_user=false, prune_current_task=false`，运行时默认触发一次可纠正的空转二次确认提示（每轮最多 1 次，若第 2 轮仍选择 `prune_current_task=false` 则直接保留记录）。`PersistentJournal` 支持对仅因 `finish_task` 参数纠错或二次确认产生的多轮纯 `main` 成功生成执行同事务原子裁剪并一并清理全部 `generation:*` 记录，同时通过审计事件与工作区一致性严格拦截包含任何非 `finish_task` 工具调用或校验失败的轮次；产生额外生成目的（如内部整理、失败响应）、修改工作区、携带附件或需要通知时同样保留该轮。自定义 `finish_task`（包括通过 `AgentRuntime.create(tools=[...])` 传入的自定义 `RegisteredTool('finish_task', ...)`，以及自定义 `FinishTaskTool` 子类或附加钩子）若同时满足裁剪契约——`output_kind='final'`、声明 `deliver_output` 回调、且参数模型包含 `bool` 类型的 `send_to_user` 与 `prune_current_task`（推荐直接继承 `HeartbeatFinishArguments`，可用 `supports_heartbeat_pruning(entry)` 检查）——运行时会自动包装心跳裁剪守卫（含空转二次确认与多轮安全裁剪）；未声明该契约的自定义结束工具仍可正常执行心跳，只是关闭裁剪并保留完整记录。
- **故障处理**：心跳执行失败、进程崩溃或交付未确认时，后续心跳等待宿主核实。通过该作用域 `heartbeat` 记录的 `heartbeat_pending` 定位任务；若仍在执行态，先按故障恢复流程终止旧执行，再在确认处理结果后调用 `await agent.repository(user_id, tree_id).acknowledge_heartbeat(task_id)`。确认操作启动下一个间隔。存储事务和裁剪适配方式见[存储契约](../../architecture/data/storage.md#调度与心跳裁剪)。

---

## 统一会话运行时

业务系统在同一事件循环复用 `agent.sessions`。先选择会话形态，再选择执行模式；由宿主认证并传入可信 owner。首次绑定持久树时保存执行模式，重启按同一模式重新绑定。

| 入口 | 上下文与轨迹 |
| --- | --- |
| `await agent.sessions.persistent(owner=..., tree_id=..., mode=...)` | 使用宿主存储。按已提交父节点复用内存快照，冷启动从任务树恢复。 |
| `await agent.sessions.memory(owner=..., context=..., mode=...)` | 使用会话独享的内存 SQLite，初始上下文可省略。释放时关闭内存库，纯内存应用可省略 Agent 的 storage 参数。 |
| `await agent.sessions.fork(parent, task_id=..., tools=..., mode=...)` | 从持久本体指定的已结束节点复制快照。默认取当前已提交 head，本体在途期间可咨询。后续轮次、工作区、审计、索引均在分身内存中。 |

三个入口均支持通过 `tools` 增加会话级注册项，沿用 Agent 的角色、模型和业务工具。工具可执行宿主授权的业务写入。分身复用本体的提醒仓库，提醒先落到本体，再向分身提交内存回执。两种存储之间没有分布式事务；提交结果不明时应回查本体提醒列表。本体调度器到点后在本体上下文中执行。纯内存会话的提醒随该会话释放。

### 提交、插队与打断

```python
session = await agent.sessions.persistent(
    owner=user_id, tree_id=conversation_id, mode="interruptible",
)
task = await session.submit("整理供应商报价")
# 业务事件保留真实来源。priority 越大越靠前，同级按入队顺序。
event_task = await session.submit("项目审批已通过", source="business", priority=10)
# 在另一请求中明确替代仍在执行的 task；宿主保留原任务 ID。
replacement = await session.submit("改为只比较 A 和 B", replace_task_id=task.id)
async for event in replacement.events():
    yield event.sse()
```

- 默认 `mode="queue"` 始终等待当前任务收尾，且默认启用持久信箱与回答前检查（见下节[信箱式排队与回答前检查](#信箱式排队与回答前检查)）。高优先级仅改变等待顺序。
- `mode="interruptible"` 同样对普通提交排队。`await session.stop(task_id)` 等待停止并返回终态；`replace_task_id` 在旧任务确认 `superseded` 后优先接续。迟到的指令被拒绝，已进入最终工具收尾时以该工具的实际结果为准。可从运行时任务的 `task.started` 事件或 `session.active_task_id` 获取当前执行标识。
- 停止时取消主模型生成；已进入的工具继续至结果与检查点确认。工具执行结果不确定时，旧任务失败，依赖其成功替代的指令不会开始。已提交的外部写入保留。工具自行阻塞时，安全切换需要等待工具返回。
- `await task.result()` 返回 `AgentResult`，已打断任务抛出带终态的 `TaskInterrupted`。`task.events(after_sequence=0)` 可订阅任一模式并按 `after_sequence` 严格从 `after_sequence + 1` 断点续传（与 `AgentEvent.sequence` 及 `TreeNode.display.last_sequence` 共用同一单调序号源），断开订阅后执行继续。提交时传入 `preview=False` 可关闭候选正文预览，进度与已提交输出仍可观察。每个句柄保留最近 256 个事件；若 `after_sequence` 落在窗口之前或大于当前最新序号，抛出 `ReplayUnavailableError`（非法参数抛 `ValueError`），宿主可通过 `tree()` 获取最新 `display` 快照（含实时 `streaming_messages` 与 `last_sequence`）后再续接。任务终态与最终 `display:<task_id>` 均先落库再推送终态 SSE 事件，避免前端收到终态瞬间回查 `tree()` 出现竞态。旧的 `agent.stream()` 仍沿用断流取消契约，同样输出单调 `sequence` 与 `id:` 帧。
- `session.submit(..., parent_id=..., advance_head=..., deferred=...)` 支持指定历史父节点或 `None` 新根、以 `advance_head=False` 保留主线 `head`，以及 `replace_task_id` 与 `deferred=True` 组合；`await session.tree(include_display=True)` 返回当前会话对应任务树的全量只读 `TreeView`（活跃任务自动叠加内存实时 `streaming_messages` 与 `last_sequence`）。
- `session.scheduler(...).start()` 显式开启已有心跳或提醒调度。已到期提醒优先于等待中的普通业务输入，调度不抢占。冻结分身取得本体的调度器；内存会话的调度器随会话关闭。

### 信箱式排队与回答前检查

`AgentRuntime.create` / `restore` 与 `agent.sessions.persistent` / `memory` / `fork` 均支持可选参数 `inbox_policy: InboxPolicy | None = None`（从 `agent_core` 导出）。未显式传入时，`execution_mode="queue"` 默认启用 `InboxPolicy()`，`execution_mode="interruptible"` 默认使用 `InboxPolicy(enabled=False)`。驻留重开核对策略一致性，持久实例空闲驱逐后冷重绑自动保留原策略。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `enabled` | `True`（`queue`） | 设为 `False` 或 `max_interrupts=0` 时均退回传统隔离排队（不装配 `read_inbox_messages`，也不触发步前提醒或回答前检查）。 |
| `max_interrupts` | `2` | 单轮最多因兼容新消息暂缓 `finish_task` 的次数 `k`（非负整数）；独立于 `max_consecutive_errors`，不触发重复失败提醒。 |
| `mid_turn_notice` | `False` | 默认执行中零打扰；设为 `True` 时在每轮模型请求前温和提醒未读兼容新消息，可与 `guidance_factory` 组合。 |
| `max_batch_messages` | `None` | 可选单次 `read_inbox_messages` 最大消费条数（正整数或 `None` 全量拉取）。 |
| `preview_max_chars` | `80` | 精简信箱预览单条正文最大字符数（正整数）。 |

- **回答前检查与自主选择**：仅对 `source in ("user", "business")` 的活动任务启用。准备调用 `finish_task` 时若持久 `runtime_queue` 存在本轮尚未提示过的兼容新消息（`deferred=False`、`replace=None`、同 `source`、`parent_id="latest"`、同 `advance_head`）且未达上限，则暂缓收口并向模型返回精简预览（未读条数、到达时间、摘要、附件数，不含内部 ID）。模型可自主选择调用 `read_inbox_messages` 原子消费完整消息并调整回复，或直接再次调用 `finish_task` 放行当前回答（未读消息保留在队列由下一轮独立执行）。
- **无闪烁流式预览规则**：开步前已存在可触发拦截的未提示新消息时，该轮自动关闭候选 `message.delta` 流式预览；若已向前端流式吐出最终正文后才到达新消息，则不再撤回或标记 `interrupted`，新消息留待下一轮处理。`preview=False` 时生成期间到达新消息照常触发回答前检查。
- **被吸收句柄与跨进程联动**：`read_inbox_messages` 在同一 `storage.atomic` 事务内移除队列项并写入 `runtime_absorbed:<child_task_id>`。被吸收句柄会收到 `task.absorbed` 事件（`{"absorbed_by": active_task_id}`），并在宿主任务终态时共享同一结果或异常；跨进程观察者通过 `runtime_absorbed:<id>` 自动跟踪宿主权威终态，`activate()` 保持幂等。宿主自定义外发工具可复用 `SessionInboxGuard.check_before_send()`。

### 驻留与部署

Agent 的 `session_capacity` 默认 100，`session_ttl_seconds` 默认 1800。运行时自动清理空闲会话；达到容量上限时先驱逐最久未用的空闲会话，全部活跃则返回冲突。执行、排队与快照读取期间保护对应会话。宿主也可显式 `await agent.sessions.release(session)`。使用 `await agent.sessions.get(owner=..., session_id=...)` 续接驻留会话，内存会话和分身释放后返回 `SessionExpired`。

同一会话的提交、SSE 与停止请求应路由到同一运行进程。任务领取依赖数据库版本校验；跨进程竞争后本地句柄可以回查持久终态，实时分片与取消信号由执行进程持有。优雅下线时应调用 `await agent.close(graceful=True, timeout=...)`（或 `await runtime.close(graceful=True, timeout=...)`）保留未消费队列并及时释放执行权；持久会话重新绑定后可调用 `await session.resume()` 恢复消费并按租约自动收束过期僵尸任务，或先通过 `await runtime.queue_status(tree_id)` 无状态巡检。内存会话的队列随进程结束。需要排队和打断时使用 `session.submit()`；原有直接调用 `agent.run()` 的忙时冲突语义保留。

---

## 继承自定义工具

从 `agent_core` 导入 `BaseTool`，在子类上声明 `name`、`description` 和 Pydantic `arguments_model`。将子类实例放入 `tools=[ProjectSchedule()]` 即可；完整示例见 [minimal.py](../../../examples/minimal.py)。

| 扩展点 | 实现约定 |
| --- | --- |
| `execute(arguments)` | 同步或异步执行，返回 `ToolExecutionResult` 或带提交回调的 `ToolExecution`。需要预演工作区修改时覆盖 `prepare`。 |
| `hooks` | 按声明顺序执行成功路径的业务钩子，可异步。末尾的展示钩子由基类安装。 |
| `render_success(arguments, result, context)` | 从本次已确认结果生成普通工具的非空文本。可预期的失败在业务分支用 `self.failure(code, reason, required_action, mode=...)` 返回，默认按原因及下一步排版；需要业务格式时覆盖 `render_failure`。 |
| `retry_guidance` | 可选，填写反复尝试同一方法后适合本工具的替代操作。省略使用库的通用建议。 |
| `memory_indexable` | 默认 `True`；设为 `False` 时写入 `Task.non_indexable_tools` 持久保留，重启、换工具或重建索引后仍排除出 `action_trace` 索引与 `view_self_history` / `view_memory_query` 回看展示（详见[索引范围与隐私排除](hy-memory.md#索引范围与隐私排除)）。 |

`failure` 的 `mode` 默认是 `correctable`。已确认操作失败用 `failed`，权限或宿主生命周期要求终止用 `dependency`。外部写入无法确认时返回 `status="unknown"`，由库停止以避免重复写入。输出工具、可折叠工具和已有注册项可继续用 `RegisteredTool` 声明专用能力。计数与回执生命周期见[工具反馈渲染规范](../../standard/tool-feedback.md#重复调用失败时的指导)。

---

## 工具结果对象缓存池

工具结果对象缓存池用于在同一任务或同一会话驻留期内复用内存结果对象（如查询句柄、解析后的结构化对象），不写入数据库，也不直接暴露给模型。

> **可选声明：** 工具默认不声明任何缓存池（`read_pools = ()`、`write_pools = ()`），保持普通一次性执行，无额外分配或生命周期开销。

### 声明规格与访问模式

通过 `CachePool[T](name, capacity=10, scope="session", on_evict=None)` 定义不可变缓存池规格，并在 `BaseTool` 子类或 `RegisteredTool` 上通过 `read_pools`、`write_pools` 声明权限。工具在 `execute(arguments)` 内调用 `self.cache(pool)`（函数式 `RegisteredTool` 使用 `current_tool_cache(pool)`）获取受限句柄，由库按声明权限强校验：

| 声明方式 | 可得句柄 | 适用场景 |
| --- | --- | --- |
| 均不声明（默认） | 不可访问（访问抛 `PermissionError`） | 普通一次性工具 |
| 仅 `write_pools` | `WriteOnlyCache`（`put`、`delete`） | 配套工具中的生产者（生成句柄写入池） |
| 仅 `read_pools` | `ReadOnlyCache`（`get`、`__contains__`、`keys`） | 配套工具中的消费者/分页查看器（未命中可返回 `correctable` 失败） |
| 同时声明 `read_pools` 与 `write_pools` | 同池为 `ReadWriteCache`；不同池分别只读/只写 | 查缓存→未命中计算并写入，或读池 A 写池 B 的流水线 |

```python
from agent_core import BaseTool, CachePool, ToolExecutionResult

query_pool = CachePool[dict]("query_results", capacity=8, scope="session")

class RunQuery(BaseTool):
    name = "run_query"
    description = "执行查询并缓存结果对象。"
    arguments_model = QueryArgs
    write_pools = (query_pool,)

    async def execute(self, arguments):
        self.cache(query_pool).put(arguments.key, {"rows": [...]})
        return ToolExecutionResult(status="succeeded", tool_result={"key": arguments.key})
```

同一作用域内禁止不同 `CachePool` 实例使用相同 `name`（注册或访问时抛出 `ValueError`）；不同作用域（`task` 与 `session`）允许同名。

### 事务提交与作用域生命周期

- **事务一致提交**：`execute` 期间的 `put`/`delete` 仅暂存在单次工具调用内（读写句柄支持同调用读己所写）。只有工具最终返回 `status="succeeded"` 且 `journal.commit` 成功后，暂存变更才随 `after_commit` 落入权威 LRU；工具返回失败、抛出异常、被取消或业务钩子抛出 `ToolOperationFailed` 时均丢弃暂存，不污染缓存。
- **LRU 与驱逐回调**：`get` 命中并提交后刷新最近使用顺序；超出 `capacity` 时淘汰最久未用条目并调用 `on_evict(key, value)`。作用域关闭时对剩余条目逐一触发 `on_evict`。
- **`scope="task"`**：仅存活于单次任务执行，任务结束后立即清理（内置记忆检索工具 `search_memory` / `view_memory_query` 与自身历史回溯工具 `search_self_history` / `view_self_history` 均使用 `scope="task"` 共享 `CachePool`，由 `AgentCore.run` 自动管理生命周期）。
- **`scope="session"`**：由 `Agent` 按可信 `(owner, tree_id)` 隔离管理（受 `session_capacity` 有界 LRU 保护，任务运行期间自动钉住不驱逐）。在同树连续任务间复用，跨树、跨 `owner` 以及冻结分身（`restore(..., persist_new_nodes=False)` / `sessions.fork`）均完全隔离；会话释放、空闲 TTL 驱逐或 `Agent.close()` 时清理。

---

## 通用 PDF 查看与文件检索工具

两套内置可选文件工具均基于 `CachePool` 管理会话/任务期内存句柄，不绑定特定数据库表、注册中心或平台协议。

### 通用 PDF 查看（`view_pdf`）

PDF 渲染依赖（`pymupdf`、`Pillow`）作为可选扩展 `agent-core[pdf]` 提供，未安装时不影响 `import agent_core`；仅在实际打开/渲染 PDF 时按需导入，缺失时抛出提示执行 `pip install "agent-core[pdf]"` 的 `ImportError`。

```python
from agent_core import (
    PDFSource,
    PDFViewer,
    build_pdf_view_registration,
    create_pdf_cache_pool,
)

pdf_pool = create_pdf_cache_pool(name="pdf_documents", capacity=4, scope="session")
viewer = PDFViewer(
    load_pdf=lambda file_id: PDFSource(path=resolve_path(file_id), name=resolve_name(file_id)),
    pool=pdf_pool,
    authorize=lambda file_id: check_permission(user_id, file_id),
)
view_pdf_tool = build_pdf_view_registration(viewer)
```

- **任意 `file_id` 与两种模式**：接受任意非空字符串 `file_id`。传入 `load_pdf` 时声明 `read_pools=(pool,)` 与 `write_pools=(pool,)`，缓存命中直接复用已打开 `PDFDocument`，未命中加载并在提交后写入缓存池；省略 `load_pdf` 时仅声明 `read_pools=(pool,)`，只读消费前置工具写入同一 `CachePool` 的 `PDFDocument`。
- **自动关闭与权限复核**：`create_pdf_cache_pool` 默认绑定 `on_evict` 自动调用 `PDFDocument.close()`。每次查看与页面解析（`resolve_page`）都会重新执行 `authorize`，撤权后不回放缓存图像。
- **逐页折叠与游标**：省略 `page_number` 自动翻至下一页，越界或末页返回 `correctable` 失败且不推进游标；页面内容通过 `FoldableToolContent` 与 `page_resolver` 按需展开。

### 通用文件检索与候选查看（`search_files` / `view_file_candidates`）

宿主只需实现 `FileSearchBackend` 协议（`settings: FileSearchSettings`、`async read(file_ids=None) -> Sequence[FileSearchRecord]`、`async search(field, query, scope=None) -> Sequence[tuple[str, float]]`，其中 `field` 为 `'name' | 'summary' | 'tag'`），即可装配检索子 Agent 与分页候选查看器：

```python
from agent_core import (
    FileCandidateViewer,
    build_file_candidates_registration,
    build_file_search_registration,
    create_file_search_cache_pool,
)

search_pool = create_file_search_cache_pool(name="file_search_results", capacity=10, scope="task")
# 省略 core、journal、thinking_effort 时，执行期自动通过 current_tool_runtime() 解析当前任务上下文，
# 可直接静态传入 AgentRuntime.create(tools=[search_tool, candidates_tool])。
search_tool = build_file_search_registration(
    backend=my_backend,
    cache_pool=search_pool,
)
candidates_tool = build_file_candidates_registration(
    FileCandidateViewer(my_backend, cache_pool=search_pool),
)
```

- **动态解析与显式兼容**：`build_file_search_registration` 省略 `core`、`journal`、`thinking_effort` 时，在 `execute` 期间自动从 `current_tool_runtime()` 读取当前任务的宿主核心、日志（子检索审计记录写入主任务 `generation:*`）与推理档位；底层直接调用 `AgentCore` 时仍兼容显式传入 `core`、`journal`（支持实例或无参回调）和 `thinking_effort`。
- **共享 `CachePool` 与二次缩窄**：`search_files` 声明对 `cache_pool` 的读写权限，将 `FileSearchResultSet` 随 `journal.commit` 原子写入缓存池，并支持传入已有 `result_id` 在原结果集范围内二次检索；`result_id` 缺失或失效时返回 `correctable` 反馈。
- **权威回查与折叠分页**：`view_file_candidates` 仅声明只读权限，按页回查 `backend.read(ids)` 获取最新文件元信息与权限状态，不在缓存池中保存文件名或摘要；缓存驱逐或作用域关闭时触发 `on_evict` 使结果集失效，阻止旧页面引用继续解析。

### 文件备忘工具（`add_file_note` / `delete_file_note` / `search_file_notes` / `view_file_note_query`）

文件备忘工具按 `(owner, tree_id)` 作用域持久化到存储适配器的 `file_notes` 表（`SQLiteStorage` 与 `MySQLStorage` 均实现 `FileNoteStore` 协议），默认关闭，可按需通过 `Agent(..., file_note_tools=True, file_note_authorize=...)` 或 `AgentRuntime.create(tools=["add_file_note", "delete_file_note", "search_file_notes", "view_file_note_query"])` 启用：

```python
from agent_core import AgentRuntime

runtime = AgentRuntime(
    models=models,
    database=database,
    file_note_authorize=lambda file_id: check_permission(user_id, file_id),  # 可选，支持同步或异步
)
agent = await runtime.create(
    tree_id="project-42",
    role=project_role,
    tools=["add_file_note", "delete_file_note", "search_file_notes", "view_file_note_query"],
)
```

- **不覆盖写入与幂等删除**：`add_file_note` 与 `delete_file_note` 均为不声明缓存池的一次性工具。同一作用域内重复 `file_id` 会被拒绝（不提供覆盖更新工具）；需要修改时先删除再重新添加。`delete_file_note` 在目标不存在时幂等返回。提交阶段结果不明时返回 `status="unknown"`，避免盲目重放。
- **可选授权回调**：提供 `file_note_authorize(file_id)` 时，`add_file_note` 在写入前执行授权校验；返回 `False` 或抛出 `FileNoteRejected` 均返回可纠正失败，不写入数据库。
- **检索、二次缩窄与可折叠分页**：`search_file_notes` 支持中英文文件名/摘要关键词（`and`/`or`）、时间窗口（`start_time` 含、`end_time` 不含）及基于已有 `query_id` 的二次缩窄，命中结果经 `scope="task"` 的 `CachePool` 随 `journal.commit` 原子发布（最多保留 1000 条并向二次缩窄传递截断标记；空结果不入池）。`view_file_note_query` 只读消费同一 `CachePool`，以 HMAC 签名的 `FoldableToolContent` 按页展开；缓存失效或驱逐时返回 `correctable` 反馈并阻止旧页面引用解析。
- **作用域隔离**：不同 `owner`、不同 `tree_id` 及冻结分身（`restore(..., persist_new_nodes=False)`）的备忘完全隔离。

---

## 临时请求提示与工具运行时上下文

### 临时请求提示（`RequestGuidance` / `ProgressGuidance`）

`RequestGuidance` 用于在单次模型请求前注入临时操作提示（如开场阶段进展引导、周期进展提醒），仅附加到当轮发往模型的消息末尾，**不写入已提交历史、工作区或压缩摘要**。

```python
from agent_core import AgentRuntime, ProgressGuidance

guidance = ProgressGuidance.factory(interval_seconds=60.0)
agent = await runtime.create(
    tree_id="project-42",
    role=project_role,
    tools=["emit_progress", "workspace_add"],
    guidance_factory=guidance,
)
# 单个任务可临时覆盖或传 None 关闭：
job = await agent.generate("快速确认一个字段", guidance_factory=None)
```

- **开场与周期计时**：`ProgressGuidance` 在第 1 轮返回开场提示并记录起始时间；后续轮次若距上次计时已达到 `interval_seconds`（默认 60 秒）则返回周期提醒并重置计时；每次公开输出（`emit_progress`、`finish_task`）提交并交付后通过 `after_output` 重置计时。
- **可裁剪与校验**：`interval_seconds=None` 关闭周期提醒（非 `None` 时必须为有限正数，拒绝 `bool`）；`opening_prompt=None` 或 `reminder_prompt=None` 分别关闭对应提示。消息统一经 `build_system_guidence_message` 生成（`action_guidance`），不含工程元信息。
- **透传范围**：`Agent`、`AgentRuntime.create`、`AgentRuntime.restore`（含持久恢复、空闲驱逐后冷重绑与冻结分身）及 `TreeAgent.generate` 均支持 `guidance_factory`。

### 工具运行时上下文（`ToolRuntimeContext` / `current_tool_runtime`）

自定义组合工具（如内部需要复用主任务模型客户端、写入主任务生成审计或读取当前推理档位的子循环工具）可在 `execute` 期间调用 `current_tool_runtime()` 获取当前任务的只读 `ToolRuntimeContext(core, journal, thinking_effort)`：

- `AgentCore._run_loop` 在每次工具执行边界内通过 `ContextVar` 自动绑定并在退出时恢复。
- 在工具 `execute` 之外调用 `current_tool_runtime()` 抛出 `RuntimeError`。
- `build_file_search_registration` 即基于该机制支持静态构造后直接传入 `AgentRuntime.create(tools=[...])`。
