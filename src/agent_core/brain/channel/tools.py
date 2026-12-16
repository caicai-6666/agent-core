"""应用大脑（主 Agent）与中央指挥台（`ops-platform`）双向通信、提案草稿、历史查阅及 PDF 阅览工具集。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Literal, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictStr

from ...core.file import PDFRenderConfig, PDFViewError, PDFViewer, create_pdf_cache_pool
from ...core.tool import RegisteredTool, build_pdf_view_registration
from ...core.tool.feedback import with_feedback
from ...core.tool.hooks import FeedbackOnlyHook
from ...core.tool.result import ToolExecution, ToolExecutionResult
from ..context import format_beijing_time, format_file_size, wrap_fenced_text_block

OpsProposalCategory = Literal['capability_upgrade', 'business_adjustment', 'other']
OpsProposalPriority = Literal['low', 'medium', 'high']
ProposalDraftEditMode = Literal['overwrite', 'append', 'replace']
ProposalDraftStatus = Literal['draft', 'sent']
OpsMessageDirectionFilter = Literal['all', 'inbound', 'outbound']
OpsMessageTypeFilter = Literal['all', 'message', 'proposal']

BRAIN_CHANNEL_TOOL_NAMES: frozenset[str] = frozenset({
    'send_ops_message',
    'list_proposal_drafts',
    'read_proposal_draft',
    'save_proposal_draft',
    'delete_proposal_draft',
    'send_ops_proposal',
    'read_ops_message_detail',
    'list_recent_ops_messages',
    'view_pdf',
})

_CATEGORY_LABELS: dict[str, str] = {
    'capability_upgrade': '能力提升申请',
    'business_adjustment': '业务结构调整申请',
    'other': '其他',
}
_DRAFT_STATUS_LABELS: dict[str, str] = {
    'draft': '待发送草稿',
    'sent': '已发送',
}


class OpsChannelError(Exception):
    """主 Agent 跨平台消息通道业务或上游交互错误，映射为模型可识别的反馈状态。"""

    def __init__(
        self,
        code: str,
        reason: str,
        *,
        required_action: str = '请根据上述原因调整参数后重试。',
        retryable: bool = True,
    ) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.required_action = required_action
        self.retryable = retryable


class MarkdownPdfAttachmentInput(BaseModel):
    """随消息或提案附带的文档输入；服务端自动排版转换为轻量 PDF 后跨平台上传发送。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    filename: StrictStr = Field(
        min_length=1,
        max_length=200,
        description='附件展示文件名（例如 `2026-W50-卡点分析报告.pdf`；若省略 `.pdf` 后缀将自动补全）。',
    )
    markdown_content: StrictStr = Field(
        min_length=1,
        max_length=200_000,
        description='附件的完整 Markdown 正文（支持标题、列表、表格、引用与代码块，发送前自动转为纯 PDF）。',
    )


class OpsAttachmentSummary(BaseModel):
    """已发送或已接收 PDF 附件元数据摘要。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    file_id: StrictStr
    filename: StrictStr
    size_bytes: int
    page_count: int | None = None


class OpsSendMessageResult(BaseModel):
    """上行消息或正式提案发送回执（不泄露中间件内部序列细节给控制面）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    message_id: StrictStr
    message_type: Literal['message', 'proposal']
    title: StrictStr | None = None
    reply_to_message_id: StrictStr | None = None
    sent_at: AwareDatetime
    attachments: tuple[OpsAttachmentSummary, ...] = ()


class OpsMessageDetail(BaseModel):
    """按 `message_id` 查询到的完整历史消息或提案详情。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    message_id: StrictStr
    direction: Literal['inbound', 'outbound']
    message_type: Literal['message', 'proposal']
    title: StrictStr | None = None
    content: StrictStr = ''
    reply_to_message_id: StrictStr | None = None
    sender_username: StrictStr | None = None
    sent_at: AwareDatetime
    attachments: tuple[OpsAttachmentSummary, ...] = ()


class OpsMessageSummary(BaseModel):
    """近期往来消息与提案列表项摘要。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    message_id: StrictStr
    direction: Literal['inbound', 'outbound']
    message_type: Literal['message', 'proposal']
    title: StrictStr | None = None
    excerpt: StrictStr = ''
    reply_to_message_id: StrictStr | None = None
    sender_username: StrictStr | None = None
    sent_at: AwareDatetime
    attachment_count: int = 0


class ProposalDraftSummary(BaseModel):
    """持久化提案草稿列表项摘要。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    draft_id: StrictStr
    title: StrictStr
    category: OpsProposalCategory
    priority: OpsProposalPriority
    status: ProposalDraftStatus
    sent_message_id: StrictStr | None = None
    char_count: int = Field(ge=0)
    created_at: AwareDatetime
    updated_at: AwareDatetime


class ProposalDraftDetail(BaseModel):
    """单个持久化提案草稿的完整元信息与 Markdown 正文。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    draft_id: StrictStr
    title: StrictStr
    category: OpsProposalCategory
    priority: OpsProposalPriority
    status: ProposalDraftStatus
    sent_message_id: StrictStr | None = None
    body_markdown: StrictStr = ''
    char_count: int = Field(ge=0)
    created_at: AwareDatetime
    updated_at: AwareDatetime


class BrainOpsChannel(Protocol):
    """供主 Agent 工具层依赖的中央指挥台消息总线端口。"""

    async def send_message(
        self,
        *,
        content: str,
        reply_to_message_id: str | None = None,
        markdown_attachments: Sequence[MarkdownPdfAttachmentInput] = (),
    ) -> OpsSendMessageResult: ...

    async def send_proposal(
        self,
        *,
        draft_id: str,
        reply_to_message_id: str | None = None,
        markdown_attachments: Sequence[MarkdownPdfAttachmentInput] = (),
    ) -> OpsSendMessageResult: ...

    async def list_proposal_drafts(self) -> tuple[ProposalDraftSummary, ...]: ...

    async def get_proposal_draft(self, draft_id: str) -> ProposalDraftDetail | None: ...

    async def save_proposal_draft(
        self,
        *,
        draft_id: str | None = None,
        title: str | None = None,
        category: OpsProposalCategory | None = None,
        priority: OpsProposalPriority | None = None,
        mode: ProposalDraftEditMode = 'overwrite',
        content: str | None = None,
        old_text: str | None = None,
        new_text: str | None = None,
    ) -> ProposalDraftDetail: ...

    async def delete_proposal_draft(self, draft_id: str) -> bool: ...

    async def get_message_detail(self, message_id: str) -> OpsMessageDetail | None: ...

    async def list_recent_messages(
        self,
        *,
        limit: int = 10,
        direction: OpsMessageDirectionFilter = 'all',
        message_type: OpsMessageTypeFilter = 'all',
    ) -> tuple[OpsMessageSummary, ...]: ...

    async def has_attachment(self, file_id: str) -> bool: ...

    async def load_attachment_pdf(self, file_id: str) -> bytes: ...

    async def get_attachment_filename(self, file_id: str) -> str | None: ...


class SendOpsMessageArguments(BaseModel):
    """向中央指挥台（`ops-platform`）开发者发送常规消息、答复或主动汇报。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    content: StrictStr = Field(
        default='',
        max_length=200_000,
        description='发送给开发者的 Markdown 正文（若未附带文档附件则必须非空白；仅发 PDF 报告时可留空）。',
    )
    reply_to_message_id: StrictStr | None = Field(
        default=None,
        max_length=128,
        description='可选引用的历史消息或提案 ID；仅在明确回应某条上下文或消除歧义时填写，一般新话题或合并回复可省略。',
    )
    markdown_attachments: list[MarkdownPdfAttachmentInput] = Field(
        default_factory=list,
        max_length=5,
        description='可选随消息附带的长报告或数据文档列表（最多 5 份）；每份由服务端自动转换为轻量化 PDF 文件后再跨平台上传发送。',
    )


class ListProposalDraftsArguments(BaseModel):
    """列出本地提案草稿箱中的全部提案草稿（无必填参数，方便检查未发送或曾发送过的草稿）。"""

    model_config = ConfigDict(extra='ignore', frozen=True)


class ReadProposalDraftArguments(BaseModel):
    """读取指定提案草稿的完整标题、分类、优先级与 Markdown 正文，供提交前审校或基于其继续修订。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    draft_id: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='目标草稿标识 `draft_id`（可从 `list_proposal_drafts` 或 `save_proposal_draft` 回执中获取）。',
    )


class SaveProposalDraftArguments(BaseModel):
    """在本地提案草稿本中起草新提案或修订已有草稿；发送前应先用本工具打磨成熟，再通过 `send_ops_proposal` 引用 `draft_id` 发出。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    draft_id: StrictStr | None = Field(
        default=None,
        max_length=64,
        description='可选草稿 ID；留空时系统自动生成 ID 并新建一份草稿，传入已有 `draft_id` 时编辑对应草稿（也可传入自定义的 3~64 位小写字母/数字/`_`/`-` 作为新 ID）。',
    )
    title: StrictStr | None = Field(
        default=None,
        max_length=150,
        description='提案简明标题（新建草稿时必填；编辑已有草稿时留空则保留原标题）。',
    )
    category: OpsProposalCategory | None = Field(
        default=None,
        description=(
            '提案三大类别（新建草稿时必填；编辑时留空保留原类别）：'
            '`capability_upgrade`（能力提升申请：新增工具、硬 Skill、外部数据/资源能力等）；'
            '`business_adjustment`（业务结构调整申请：任何业务流程、规则、字段结构或产品机制建议）；'
            '`other`（其他正式申请）。'
        ),
    )
    priority: OpsProposalPriority | None = Field(
        default=None,
        description='可选建议优先级：`low`、`medium` 或 `high`（新建时默认 `medium`，编辑时留空保留原值）。',
    )
    mode: ProposalDraftEditMode = Field(
        default='overwrite',
        description=(
            '正文编辑模式：'
            '`overwrite`（新建或整篇覆写草稿正文，默认；编辑已有草稿且只想改标题/类别/优先级时，`content` 可留空）；'
            '`append`（将 `content` 追加到原草稿末尾）；'
            '`replace`（使用 `old_text` 与 `new_text` 对已有草稿局部精确替换）。'
        ),
    )
    content: StrictStr | None = Field(
        default=None,
        max_length=200_000,
        description='Markdown 提案正文（清晰陈述真实依据、问题根因、方案与验证建议，无需手写 Frontmatter；新建时必填，`overwrite`/`append` 模式使用）。',
    )
    old_text: StrictStr | None = Field(
        default=None,
        max_length=50_000,
        description='仅当 `mode="replace"` 时必填：待替换的原文片段，须在当前草稿正文中精确唯一出现（只匹配 1 处）。',
    )
    new_text: StrictStr | None = Field(
        default=None,
        max_length=200_000,
        description='仅当 `mode="replace"` 时必填：用于替换 `old_text` 的新片段（可为空字符串以删除该片段）。',
    )


class DeleteProposalDraftArguments(BaseModel):
    """删除本地提案草稿箱中不再需要的草稿文件。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    draft_id: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='要删除的草稿标识 `draft_id`。',
    )


class SendOpsProposalArguments(BaseModel):
    """引用本地草稿本中已审校完成的提案草稿（`draft_id`），正式提交给中央指挥台（`ops-platform`）。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    draft_id: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='已起草并审校完毕的提案草稿标识 `draft_id`（必须先通过 `save_proposal_draft` 创建并通过 `read_proposal_draft` 确认内容）。',
    )
    reply_to_message_id: StrictStr | None = Field(
        default=None,
        max_length=128,
        description='可选关联的历史消息或旧提案 ID；如针对开发者某次追问或旧提案反馈发出修订方案时填写，否则省略。',
    )
    markdown_attachments: list[MarkdownPdfAttachmentInput] = Field(
        default_factory=list,
        max_length=5,
        description='可选支撑提案的详尽附表或数据分析报告（最多 5 份），发送前自动排版转为纯 PDF 随提案一并上传。',
    )


class ReadOpsMessageDetailArguments(BaseModel):
    """按 `message_id` 查阅历史往来消息或正式提案的完整原文及 PDF 附件索引。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    message_id: StrictStr = Field(
        min_length=1,
        max_length=128,
        description='要查阅的历史消息或正式提案 `message_id`（通常来自上下文引用摘录或 `list_recent_ops_messages`）。',
    )


class ListRecentOpsMessagesArguments(BaseModel):
    """只读查看近期与开发者往来的消息与正式提案摘要，便于追踪讨论脉络与旧提案引用。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    limit: int = Field(
        default=10,
        ge=1,
        le=30,
        description='最多返回多少条近期记录，范围 1~30，默认 10（按发送时间倒序）。',
    )
    direction: OpsMessageDirectionFilter = Field(
        default='all',
        description='按收发方向过滤：`all`（全部，默认）、`inbound`（开发者发来）、`outbound`（主 Agent 发出）。',
    )
    message_type: OpsMessageTypeFilter = Field(
        default='all',
        description='按消息类型过滤：`all`（全部，默认）、`message`（常规对话）、`proposal`（正式提案）。',
    )


def _keep_workspace(_tool_name: str, _raw: str, workspace: object, _arguments: object) -> object:
    return workspace


def _error_execution(exc: OpsChannelError) -> ToolExecution:
    if exc.code in ('dependency_unavailable', 'middleware_unavailable', 'storage_unavailable'):
        failure_mode: Literal['dependency', 'correctable', 'failed'] = 'dependency'
    elif exc.retryable:
        failure_mode = 'correctable'
    else:
        failure_mode = 'failed'
    return ToolExecution(
        result=ToolExecutionResult(
            status='failed',
            failure_mode=failure_mode,
            tool_result={
                'code': exc.code,
                'reason': exc.reason,
                'required_action': exc.required_action,
            },
        )
    )


def _render_error_feedback(title: str, execution: ToolExecution) -> ToolExecution:
    payload = execution.result.tool_result
    reason = payload.get('reason') if isinstance(payload, dict) else '操作失败'
    action = payload.get('required_action') if isinstance(payload, dict) else '请核对参数后重试。'
    return with_feedback(execution, f'### {title}失败\n- 原因：{reason}\n- 下一步：{action}')


def _format_attachment_lines(items: Sequence[dict[str, object]]) -> list[str]:
    if not items:
        return []
    lines = ['', f'#### 附带 PDF 文件（{len(items)} 份）']
    for item in items:
        size_text = format_file_size(int(item['size_bytes']))  # type: ignore[arg-type]
        pages = item.get('page_count')
        pages_part = f' · 共 {pages} 页' if pages is not None else ''
        lines.append(
            f'- `{item["filename"]}`（{size_text}{pages_part} · `file_id`: `{item["file_id"]}`）'
        )
    return lines


def _format_sent_at(raw: object) -> str:
    if isinstance(raw, datetime):
        return format_beijing_time(raw)
    if isinstance(raw, str) and raw:
        return format_beijing_time(datetime.fromisoformat(raw))
    return str(raw)


def _render_send_feedback(_args: BaseModel, execution: ToolExecution, _ctx: object) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_error_feedback('跨平台发送', execution)
    data = execution.result.tool_result
    msg_type = data.get('message_type', 'message')
    heading = '正式提案已发出' if msg_type == 'proposal' else '开发者消息已发出'
    lines = [
        f'### {heading}',
        f'- **消息 ID**：`{data["message_id"]}`',
        f'- **发送时间**：{_format_sent_at(data["sent_at"])}（北京时间）',
    ]
    if data.get('title'):
        lines.append(f'- **提案标题**：{data["title"]}')
    if data.get('reply_to_message_id'):
        lines.append(f'- **引用消息 ID**：`{data["reply_to_message_id"]}`')
    lines.extend(_format_attachment_lines(data.get('attachments') or ()))
    return with_feedback(execution, '\n'.join(lines))


def _render_detail_feedback(_args: BaseModel, execution: ToolExecution, _ctx: object) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_error_feedback('查阅历史消息', execution)
    data = execution.result.tool_result
    if not data.get('found'):
        return with_feedback(
            execution,
            f'未在本地历史记录中找到消息 `{data.get("message_id", "")}`。可通过 `list_recent_ops_messages` 核对近期的 `message_id`。',
        )
    msg = data['message']
    direction_label = '开发者 → 主 Agent' if msg['direction'] == 'inbound' else '主 Agent → 开发者'
    type_label = '正式提案（proposal）' if msg['message_type'] == 'proposal' else '常规消息（message）'
    lines = [
        f'### 历史消息详情（`{msg["message_id"]}`）',
        f'- **方向 / 类型**：{direction_label} · {type_label}',
        f'- **时间**：{_format_sent_at(msg["sent_at"])}（北京时间）',
    ]
    if msg.get('sender_username'):
        lines.append(f'- **发送人**：{msg["sender_username"]}')
    if msg.get('title'):
        lines.append(f'- **提案标题**：{msg["title"]}')
    if msg.get('reply_to_message_id'):
        lines.append(f'- **引用消息 ID**：`{msg["reply_to_message_id"]}`')
    lines.extend(['', '#### 正文'])
    body = str(msg.get('content') or '').strip()
    if body:
        lines.append(wrap_fenced_text_block(body))
    else:
        lines.append('（无文字正文，仅包含 PDF 附件）')
    lines.extend(_format_attachment_lines(msg.get('attachments') or ()))
    if msg.get('attachments'):
        lines.append('> 如需阅读以上 PDF 页面，请调用 `view_pdf` 并传入对应 `file_id`。')
    return with_feedback(execution, '\n'.join(lines))


def _render_list_feedback(_args: BaseModel, execution: ToolExecution, _ctx: object) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_error_feedback('查询近期消息', execution)
    data = execution.result.tool_result
    items = data.get('items') or ()
    if not items:
        return with_feedback(execution, '当前暂无符合过滤条件的开发者往来消息或正式提案记录。')
    lines = [f'### 近期开发者往来记录（共 {len(items)} 条，按时间倒序）']
    for idx, item in enumerate(items, start=1):
        direction_label = '收件' if item['direction'] == 'inbound' else '发出'
        type_label = '提案' if item['message_type'] == 'proposal' else '消息'
        sender = f' · 发送人：{item["sender_username"]}' if item.get('sender_username') else ''
        title_part = f' · 《{item["title"]}》' if item.get('title') else ''
        reply_part = f' · 引用 `{item["reply_to_message_id"]}`' if item.get('reply_to_message_id') else ''
        att_part = f' · PDF×{item["attachment_count"]}' if item.get('attachment_count', 0) > 0 else ''
        lines.append(
            f'{idx}. `{item["message_id"]}` [{direction_label}/{type_label}] '
            f'{_format_sent_at(item["sent_at"])}{sender}{title_part}{reply_part}{att_part}'
        )
        excerpt = str(item.get('excerpt') or '').strip()
        if excerpt:
            lines.append(f'   > {excerpt}')
    lines.append('')
    lines.append('> 如需查看某条记录的完整正文或附件索引，请调用 `read_ops_message_detail`。')
    return with_feedback(execution, '\n'.join(lines))


def _render_draft_list_feedback(_args: BaseModel, execution: ToolExecution, _ctx: object) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_error_feedback('查询提案草稿箱', execution)
    items = (execution.result.tool_result or {}).get('items') or ()
    if not items:
        return with_feedback(execution, '当前提案草稿箱为空。可调用 `save_proposal_draft` 新建提案草稿。')
    lines = [f'### 本地提案草稿箱（共 {len(items)} 份，按更新时间倒序）']
    for idx, item in enumerate(items, start=1):
        cat_label = _CATEGORY_LABELS.get(item['category'], item['category'])
        status_label = _DRAFT_STATUS_LABELS.get(item['status'], item['status'])
        sent_note = f'（对应已发提案 `{item["sent_message_id"]}`）' if item.get('sent_message_id') else ''
        lines.append(
            f'{idx}. `{item["draft_id"]}` 《{item["title"]}》 [{cat_label} · 优先级 {item["priority"]}] '
            f'· {status_label}{sent_note} · {item["char_count"]} 字 · 更新于 {_format_sent_at(item["updated_at"])}'
        )
    lines.append('')
    lines.append('> 建议发送前先调用 `read_proposal_draft(draft_id=...)` 核对正文，确认后调用 `send_ops_proposal(draft_id=...)` 正式发送。')
    return with_feedback(execution, '\n'.join(lines))


def _render_draft_detail_feedback(_args: BaseModel, execution: ToolExecution, _ctx: object) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_error_feedback('操作提案草稿', execution)
    data = execution.result.tool_result
    if data.get('action') == 'read' and not data.get('found'):
        return with_feedback(
            execution,
            f'未找到草稿 `{data.get("draft_id", "")}`。请先调用 `list_proposal_drafts` 查看现有草稿或用 `save_proposal_draft` 新建。',
        )
    draft = data['draft']
    cat_label = _CATEGORY_LABELS.get(draft['category'], draft['category'])
    status_label = _DRAFT_STATUS_LABELS.get(draft['status'], draft['status'])
    heading = '提案草稿已保存' if data.get('action') == 'saved' else f'提案草稿详情（`{draft["draft_id"]}`）'
    lines = [
        f'### {heading}',
        f'- **草稿 ID**：`{draft["draft_id"]}`',
        f'- **标题**：{draft["title"]}',
        f'- **类别 / 优先级**：{cat_label}（`{draft["category"]}`） · {draft["priority"]}',
        f'- **状态 / 字数**：{status_label} · {draft["char_count"]} 字 · 更新于 {_format_sent_at(draft["updated_at"])}',
        '',
        '#### 正文预览',
        wrap_fenced_text_block(draft.get('body_markdown') or ''),
        '',
        f'> 若确认定稿，请调用 `send_ops_proposal(draft_id="{draft["draft_id"]}")` 正式发送给 `ops-platform`；如需修改请继续调用 `save_proposal_draft`。',
    ]
    return with_feedback(execution, '\n'.join(lines))


def _render_draft_delete_feedback(_args: BaseModel, execution: ToolExecution, _ctx: object) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_error_feedback('删除提案草稿', execution)
    data = execution.result.tool_result
    draft_id = data.get('draft_id', '')
    if data.get('deleted'):
        return with_feedback(execution, f'已删除提案草稿 `{draft_id}`。')
    return with_feedback(execution, f'草稿 `{draft_id}` 不存在，无需重复删除。')


def build_brain_ops_channel_tools(channel: BrainOpsChannel) -> tuple[RegisteredTool, ...]:
    """为主 Agent 构建中央指挥台消息收发、提案草稿本、历史查询与 PDF 阅览工具集（9 个工具）。"""

    async def exec_send_message(arguments: SendOpsMessageArguments) -> ToolExecution:
        try:
            res = await channel.send_message(
                content=arguments.content,
                reply_to_message_id=arguments.reply_to_message_id,
                markdown_attachments=arguments.markdown_attachments,
            )
        except OpsChannelError as exc:
            return _error_execution(exc)
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result=res.model_dump(mode='json')))

    async def exec_list_drafts(_arguments: ListProposalDraftsArguments) -> ToolExecution:
        try:
            items = await channel.list_proposal_drafts()
        except OpsChannelError as exc:
            return _error_execution(exc)
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={'items': [item.model_dump(mode='json') for item in items]},
            )
        )

    async def exec_read_draft(arguments: ReadProposalDraftArguments) -> ToolExecution:
        clean_id = arguments.draft_id.strip()
        try:
            draft = await channel.get_proposal_draft(clean_id)
        except OpsChannelError as exc:
            return _error_execution(exc)
        if draft is None:
            return ToolExecution(
                result=ToolExecutionResult(
                    status='succeeded',
                    tool_result={'action': 'read', 'found': False, 'draft_id': clean_id},
                )
            )
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={'action': 'read', 'found': True, 'draft': draft.model_dump(mode='json')},
            )
        )

    async def exec_save_draft(arguments: SaveProposalDraftArguments) -> ToolExecution:
        try:
            draft = await channel.save_proposal_draft(
                draft_id=arguments.draft_id,
                title=arguments.title,
                category=arguments.category,
                priority=arguments.priority,
                mode=arguments.mode,
                content=arguments.content,
                old_text=arguments.old_text,
                new_text=arguments.new_text,
            )
        except OpsChannelError as exc:
            return _error_execution(exc)
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={'action': 'saved', 'found': True, 'draft': draft.model_dump(mode='json')},
            )
        )

    async def exec_delete_draft(arguments: DeleteProposalDraftArguments) -> ToolExecution:
        clean_id = arguments.draft_id.strip()
        try:
            deleted = await channel.delete_proposal_draft(clean_id)
        except OpsChannelError as exc:
            return _error_execution(exc)
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={'draft_id': clean_id, 'deleted': deleted},
            )
        )

    async def exec_send_proposal(arguments: SendOpsProposalArguments) -> ToolExecution:
        try:
            res = await channel.send_proposal(
                draft_id=arguments.draft_id,
                reply_to_message_id=arguments.reply_to_message_id,
                markdown_attachments=arguments.markdown_attachments,
            )
        except OpsChannelError as exc:
            return _error_execution(exc)
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result=res.model_dump(mode='json')))

    async def exec_read_detail(arguments: ReadOpsMessageDetailArguments) -> ToolExecution:
        msg_id = arguments.message_id.strip()
        try:
            detail = await channel.get_message_detail(msg_id)
        except OpsChannelError as exc:
            return _error_execution(exc)
        if detail is None:
            return ToolExecution(
                result=ToolExecutionResult(
                    status='succeeded',
                    tool_result={'found': False, 'message_id': msg_id},
                )
            )
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={'found': True, 'message': detail.model_dump(mode='json')},
            )
        )

    async def exec_list_recent(arguments: ListRecentOpsMessagesArguments) -> ToolExecution:
        try:
            items = await channel.list_recent_messages(
                limit=arguments.limit,
                direction=arguments.direction,
                message_type=arguments.message_type,
            )
        except OpsChannelError as exc:
            return _error_execution(exc)
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={'items': [item.model_dump(mode='json') for item in items]},
            )
        )

    async def authorize_pdf(file_id: str) -> bool:
        try:
            return await channel.has_attachment(file_id)
        except Exception:
            return False

    async def load_pdf(file_id: str) -> bytes:
        try:
            return await channel.load_attachment_pdf(file_id)
        except OpsChannelError as exc:
            raise PDFViewError(exc.code, exc.reason, exc.required_action) from None
        except FileNotFoundError:
            raise PDFViewError(
                'file_not_found',
                '本地附件存储中未找到该 PDF 文件。',
                '请核对 file_id 或提醒开发者重新发送。',
            ) from None
        except ValueError:
            raise PDFViewError(
                'invalid_file',
                'PDF 附件路径或文件内容校验未通过。',
                '请核对 file_id 是否来自有效的通道消息。',
            ) from None

    async def resolve_pdf_name(file_id: str) -> str | None:
        try:
            return await channel.get_attachment_filename(file_id)
        except Exception:
            return None

    pdf_viewer = PDFViewer(
        load_pdf=load_pdf,
        pool=create_pdf_cache_pool(name='brain_ops_channel_pdfs', capacity=4, scope='session'),
        authorize=authorize_pdf,
        file_name=resolve_pdf_name,
        config=PDFRenderConfig(),
    )
    view_pdf_tool = build_pdf_view_registration(
        pdf_viewer,
        name='view_pdf',
        description=(
            '逐页查看开发者发来或历史提案附带的纯 PDF 文件原生页面图像。'
            '传入上下文或消息详情中的完整 `file_id`；支持指定页码或省略页码顺序翻页。'
        ),
        title='跨平台 PDF 附件查看',
    )

    return (
        RegisteredTool(
            name='send_ops_message',
            description=(
                '向驻留在中央指挥台（`ops-platform`）的开发者发送常规消息、问题答复或主动汇报。'
                '支持可选 `reply_to_message_id` 引用某条历史消息，也支持附带 Markdown 文档（发送前自动转为纯 PDF 跨平台传送）。'
            ),
            arguments_model=SendOpsMessageArguments,
            handler=_keep_workspace,
            executor=exec_send_message,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_send_feedback),),
        ),
        RegisteredTool(
            name='list_proposal_drafts',
            description=(
                '列出本地提案草稿箱中的全部提案草稿（显示 `draft_id`、标题、三大类别、状态及字数），'
                '便于继续修订已有草稿或检索待发送草稿。'
            ),
            arguments_model=ListProposalDraftsArguments,
            handler=_keep_workspace,
            executor=exec_list_drafts,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_draft_list_feedback),),
        ),
        RegisteredTool(
            name='read_proposal_draft',
            description=(
                '读取指定 `draft_id` 提案草稿的完整标题、类别、优先级与 Markdown 正文，'
                '用于在正式调用 `send_ops_proposal` 前复核细节或做局部精确替换修改。'
            ),
            arguments_model=ReadProposalDraftArguments,
            handler=_keep_workspace,
            executor=exec_read_draft,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_draft_detail_feedback),),
        ),
        RegisteredTool(
            name='save_proposal_draft',
            description=(
                '在本地提案草稿本中起草新提案或修订已有草稿（支持整篇覆写 `overwrite`、末尾追加 `append` 与局部精确替换 `replace`）。'
                '向开发者提出能力提升、业务结构调整或其他正式申请时，应先用本工具打磨成熟，再通过 `send_ops_proposal` 引用 `draft_id` 发出。'
            ),
            arguments_model=SaveProposalDraftArguments,
            handler=_keep_workspace,
            executor=exec_save_draft,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_draft_detail_feedback),),
        ),
        RegisteredTool(
            name='delete_proposal_draft',
            description='删除本地提案草稿箱中不再需要的草稿文件。',
            arguments_model=DeleteProposalDraftArguments,
            handler=_keep_workspace,
            executor=exec_delete_draft,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_draft_delete_feedback),),
        ),
        RegisteredTool(
            name='send_ops_proposal',
            description=(
                '引用本地草稿本中已审校完成的提案草稿 `draft_id`，正式提交给中央指挥台（`ops-platform`）。'
                '本工具不直接内联编写正文：请先调用 `save_proposal_draft`（及按需用 `read_proposal_draft` 审校），定稿后传入 `draft_id` 发送；'
                '服务端会自动拼装标准 Frontmatter 元数据并支持附带转 PDF 的支撑报告。'
            ),
            arguments_model=SendOpsProposalArguments,
            handler=_keep_workspace,
            executor=exec_send_proposal,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_send_feedback),),
        ),
        RegisteredTool(
            name='read_ops_message_detail',
            description=(
                '按 `message_id` 查阅本地持久化记录中的完整历史消息或正式提案原文与 PDF 附件清单，'
                '适合开发者引用某条较早消息/提案进行指导回复而摘要被截断时按需深读。'
            ),
            arguments_model=ReadOpsMessageDetailArguments,
            handler=_keep_workspace,
            executor=exec_read_detail,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_detail_feedback),),
        ),
        RegisteredTool(
            name='list_recent_ops_messages',
            description=(
                '只读列出近期与开发者之间的消息往来与已提交提案摘要（可按方向或 `message`/`proposal` 过滤），'
                '便于回顾历史讨论与查找可引用的 `message_id`。'
            ),
            arguments_model=ListRecentOpsMessagesArguments,
            handler=_keep_workspace,
            executor=exec_list_recent,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_list_feedback),),
        ),
        view_pdf_tool,
    )


__all__ = [
    'BRAIN_CHANNEL_TOOL_NAMES',
    'BrainOpsChannel',
    'DeleteProposalDraftArguments',
    'ListProposalDraftsArguments',
    'ListRecentOpsMessagesArguments',
    'MarkdownPdfAttachmentInput',
    'OpsAttachmentSummary',
    'OpsChannelError',
    'OpsMessageDetail',
    'OpsMessageDirectionFilter',
    'OpsMessageSummary',
    'OpsMessageTypeFilter',
    'OpsProposalCategory',
    'OpsProposalPriority',
    'OpsSendMessageResult',
    'ProposalDraftDetail',
    'ProposalDraftEditMode',
    'ProposalDraftStatus',
    'ProposalDraftSummary',
    'ReadOpsMessageDetailArguments',
    'ReadProposalDraftArguments',
    'SaveProposalDraftArguments',
    'SendOpsMessageArguments',
    'SendOpsProposalArguments',
    'build_brain_ops_channel_tools',
]
