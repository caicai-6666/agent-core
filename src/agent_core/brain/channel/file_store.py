"""主 Agent 跨平台消息总线纯 PDF 附件原子存储、提案草稿本与 Markdown→PDF 渲染工具。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import io
import logging
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any, Literal
from uuid import uuid4

from ...infrastructure.pdf_lock import serialized_pdf_operation

logger = logging.getLogger(__name__)

BrainChannelFileDirection = Literal['inbound', 'outbound']
ProposalDraftCategory = Literal['capability_upgrade', 'business_adjustment', 'other']
ProposalDraftPriority = Literal['low', 'medium', 'high']
ProposalDraftStatus = Literal['draft', 'sent']

PROPOSAL_DRAFT_ID_PATTERN = r'^[a-z0-9][a-z0-9_-]{2,63}$'
MAX_PROPOSAL_DRAFTS = 100
MAX_PROPOSAL_DRAFT_BYTES = 256 * 1024

_SAFE_FILE_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
_PROPOSAL_DRAFT_ID_RE = re.compile(PROPOSAL_DRAFT_ID_PATTERN)
_DRAFT_FRONTMATTER_RE = re.compile(r'^\s*---\r?\n(.*?)\r?\n---(?:\r?\n|$)', re.DOTALL)
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
_HEADING_RE = re.compile(r'^(#{1,4})\s+(.+)$')
_ORDERED_ITEM_RE = re.compile(r'^\s*\d+\.\s+(.+)$')
_UNORDERED_ITEM_RE = re.compile(r'^\s*[-*+]\s+(.+)$')
_HR_RE = re.compile(r'^\s*(?:---+|\*\*\*+)\s*$')
_INLINE_CODE_RE = re.compile(r'`([^`]+)`')
_BOLD_RE = re.compile(r'\*\*([^*]+)\*\*')

_PDF_USER_CSS = """
body {
    font-family: sans-serif;
    font-size: 10.5pt;
    line-height: 1.55;
    color: #1f2937;
}
h1 {
    font-size: 16pt;
    margin: 0 0 10pt 0;
    padding-bottom: 4pt;
    border-bottom: 1pt solid #d1d5db;
    color: #111827;
}
h2 {
    font-size: 13pt;
    margin: 12pt 0 6pt 0;
    color: #111827;
}
h3 {
    font-size: 11.5pt;
    margin: 10pt 0 4pt 0;
    color: #1f2937;
}
h4 {
    font-size: 10.5pt;
    margin: 8pt 0 4pt 0;
    color: #374151;
}
p {
    margin: 0 0 6pt 0;
}
ul, ol {
    margin: 0 0 8pt 0;
    padding-left: 18pt;
}
li {
    margin: 2pt 0;
}
blockquote {
    margin: 6pt 0;
    padding: 4pt 8pt;
    border-left: 2.5pt solid #9ca3af;
    background-color: #f9fafb;
    color: #4b5563;
}
pre {
    font-family: monospace;
    font-size: 8.5pt;
    line-height: 1.4;
    background-color: #f3f4f6;
    border: 0.5pt solid #d1d5db;
    padding: 6pt 8pt;
    margin: 6pt 0;
    white-space: pre-wrap;
    word-break: break-all;
}
code {
    font-family: monospace;
    font-size: 9pt;
    background-color: #f3f4f6;
    padding: 1pt 3pt;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 8pt 0;
    font-size: 9.5pt;
}
th, td {
    border: 0.5pt solid #d1d5db;
    padding: 4pt 6pt;
    text-align: left;
    vertical-align: top;
}
th {
    background-color: #f3f4f6;
    font-weight: bold;
}
hr {
    border: none;
    border-top: 0.5pt solid #d1d5db;
    margin: 10pt 0;
}
"""


_WEASYPRINT_CSS = """
@page {
    size: A4;
    margin: 20mm 18mm;
}
body {
    font-family: 'Noto Sans CJK SC', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif;
    font-size: 10.5pt;
    line-height: 1.6;
    color: #1f2937;
    word-break: break-word;
}
h1 {
    font-size: 16pt;
    margin: 0 0 10pt 0;
    padding-bottom: 4pt;
    border-bottom: 1pt solid #d1d5db;
    color: #111827;
}
h2 {
    font-size: 13pt;
    margin: 14pt 0 6pt 0;
    color: #111827;
}
h3 {
    font-size: 11.5pt;
    margin: 10pt 0 4pt 0;
    color: #1f2937;
}
h4 {
    font-size: 10.5pt;
    margin: 8pt 0 4pt 0;
    color: #374151;
}
p {
    margin: 0 0 6pt 0;
}
ul, ol {
    margin: 0 0 8pt 0;
    padding-left: 18pt;
}
li {
    margin: 2pt 0;
}
blockquote {
    margin: 6pt 0;
    padding: 4pt 8pt;
    border-left: 2.5pt solid #9ca3af;
    background-color: #f9fafb;
    color: #4b5563;
}
pre {
    font-family: 'Noto Sans Mono CJK SC', 'SFMono-Regular', Consolas, monospace;
    font-size: 8.5pt;
    line-height: 1.4;
    background-color: #f3f4f6;
    border: 0.5pt solid #d1d5db;
    padding: 6pt 8pt;
    margin: 6pt 0;
    white-space: pre-wrap;
    word-break: break-all;
}
code {
    font-family: 'Noto Sans Mono CJK SC', 'SFMono-Regular', Consolas, monospace;
    font-size: 9pt;
    background-color: #f3f4f6;
    padding: 1pt 3pt;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 8pt 0;
    font-size: 9.5pt;
}
th, td {
    border: 0.5pt solid #d1d5db;
    padding: 4pt 6pt;
    text-align: left;
    vertical-align: top;
}
th {
    background-color: #f3f4f6;
    font-weight: bold;
}
hr {
    border: none;
    border-top: 0.5pt solid #d1d5db;
    margin: 10pt 0;
}
"""


def _import_pymupdf() -> Any:
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        raise RuntimeError(
            '未安装可选依赖 pymupdf，请先安装 `agent-core[brain-ops]` 或 `agent-core[brain]` 后重试。'
        ) from None
    return pymupdf


def _dump_frontmatter_yaml(meta: dict[str, Any]) -> str:
    try:
        import yaml  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        lines: list[str] = []
        for key, value in meta.items():
            if value is None:
                lines.append(f'{key}: null')
            else:
                escaped = str(value).replace('\\', '\\\\').replace('"', '\\"')
                lines.append(f'{key}: "{escaped}"')
        return '\n'.join(lines)
    return yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, default_flow_style=False).strip()


def _load_frontmatter_yaml(raw: str) -> dict[str, object]:
    try:
        import yaml  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        parsed: dict[str, object] = {}
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith('#') or ':' not in stripped:
                continue
            key, val = stripped.split(':', 1)
            k = key.strip()
            v = val.strip()
            if not k:
                continue
            if v in ('null', 'None', '~', ''):
                parsed[k] = None
            elif len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                inner = v[1:-1]
                parsed[k] = inner.replace('\\"', '"').replace('\\\\', '\\') if v[0] == '"' else inner.replace("''", "'")
            else:
                parsed[k] = v
        return parsed
    try:
        loaded = yaml.safe_load(raw)
    except yaml.YAMLError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


@dataclass(frozen=True, slots=True)
class StoredBrainChannelPdf:
    """持久化落盘后的通道 PDF 附件元信息。"""

    file_id: str
    rel_path: str
    size_bytes: int
    sha256: str
    page_count: int


def _render_inline_markdown(text: str) -> str:
    """先做完整 HTML 转义，再轻量还原行内代码与加粗标记，杜绝注入任意标签。"""
    parts: list[str] = []
    pos = 0
    for match in _INLINE_CODE_RE.finditer(text):
        before = html.escape(text[pos:match.start()], quote=True)
        before = _BOLD_RE.sub(lambda m: f'<strong>{m.group(1)}</strong>', before)
        parts.append(before)
        code_text = html.escape(match.group(1), quote=True)
        parts.append(f'<code>{code_text}</code>')
        pos = match.end()
    tail = html.escape(text[pos:], quote=True)
    tail = _BOLD_RE.sub(lambda m: f'<strong>{m.group(1)}</strong>', tail)
    parts.append(tail)
    return ''.join(parts)


def _is_table_divider(line: str) -> bool:
    stripped = line.strip()
    if '|' not in stripped:
        return False
    cells = [cell.strip() for cell in stripped.strip('|').split('|')]
    return bool(cells) and all(bool(re.fullmatch(r':?-{2,}:?', cell)) for cell in cells if cell)


def _split_table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip('|').split('|')]


def _markdown_to_safe_html(markdown_text: str, *, title: str | None = None) -> str:
    """将 Markdown 正文转为严格转义后的结构化 HTML，供 `pymupdf.Story` 排版渲染。"""
    blocks: list[str] = []
    if title and title.strip():
        blocks.append(f'<h1>{html.escape(title.strip(), quote=True)}</h1>')

    lines = markdown_text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    idx = 0
    total = len(lines)

    while idx < total:
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            idx += 1
            continue

        if stripped.startswith('```'):
            idx += 1
            code_lines: list[str] = []
            while idx < total and not lines[idx].strip().startswith('```'):
                code_lines.append(lines[idx])
                idx += 1
            if idx < total:
                idx += 1
            code_html = html.escape('\n'.join(code_lines), quote=True)
            blocks.append(f'<pre>{code_html}</pre>')
            continue

        if _HR_RE.match(line):
            blocks.append('<hr/>')
            idx += 1
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            level = len(heading.group(1))
            blocks.append(f'<h{level}>{_render_inline_markdown(heading.group(2).strip())}</h{level}>')
            idx += 1
            continue

        if '|' in stripped and idx + 1 < total and _is_table_divider(lines[idx + 1]):
            headers = _split_table_cells(stripped)
            idx += 2
            rows: list[list[str]] = []
            while idx < total and '|' in lines[idx] and lines[idx].strip():
                rows.append(_split_table_cells(lines[idx]))
                idx += 1
            thead = ''.join(f'<th>{_render_inline_markdown(cell)}</th>' for cell in headers)
            tbody_rows: list[str] = []
            for row in rows:
                padded = (row + [''] * len(headers))[:len(headers)]
                tds = ''.join(f'<td>{_render_inline_markdown(cell)}</td>' for cell in padded)
                tbody_rows.append(f'<tr>{tds}</tr>')
            blocks.append(f'<table><thead><tr>{thead}</tr></thead><tbody>{"".join(tbody_rows)}</tbody></table>')
            continue

        if stripped.startswith('>'):
            quote_lines: list[str] = []
            while idx < total and lines[idx].strip().startswith('>'):
                quote_lines.append(lines[idx].strip()[1:].lstrip())
                idx += 1
            inner = '<br/>'.join(_render_inline_markdown(item) for item in quote_lines)
            blocks.append(f'<blockquote><p>{inner}</p></blockquote>')
            continue

        if _UNORDERED_ITEM_RE.match(line):
            items: list[str] = []
            while idx < total:
                match = _UNORDERED_ITEM_RE.match(lines[idx])
                if not match:
                    break
                items.append(f'<li>{_render_inline_markdown(match.group(1).strip())}</li>')
                idx += 1
            blocks.append(f'<ul>{"".join(items)}</ul>')
            continue

        if _ORDERED_ITEM_RE.match(line):
            items = []
            while idx < total:
                match = _ORDERED_ITEM_RE.match(lines[idx])
                if not match:
                    break
                items.append(f'<li>{_render_inline_markdown(match.group(1).strip())}</li>')
                idx += 1
            blocks.append(f'<ol>{"".join(items)}</ol>')
            continue

        para_lines: list[str] = []
        while idx < total:
            cur = lines[idx]
            cur_stripped = cur.strip()
            if (
                not cur_stripped
                or cur_stripped.startswith('```')
                or cur_stripped.startswith('>')
                or _HR_RE.match(cur)
                or _HEADING_RE.match(cur_stripped)
                or _UNORDERED_ITEM_RE.match(cur)
                or _ORDERED_ITEM_RE.match(cur)
                or ('|' in cur_stripped and idx + 1 < total and _is_table_divider(lines[idx + 1]))
            ):
                break
            para_lines.append(cur_stripped)
            idx += 1
        if para_lines:
            joined = '<br/>'.join(_render_inline_markdown(item) for item in para_lines)
            blocks.append(f'<p>{joined}</p>')

    body = '\n'.join(blocks) if blocks else '<p></p>'
    return f'<html><body>{body}</body></html>'


@serialized_pdf_operation
def validate_and_inspect_pdf_bytes(content: bytes) -> int:
    """校验 PDF 魔数与物理可读性，拒绝伪造后缀、加密或零页文件，返回总页数。"""
    if not isinstance(content, (bytes, bytearray)) or len(content) < 5 or not bytes(content).startswith(b'%PDF-'):
        raise ValueError('附件内容不是有效的 PDF 文件（缺少 %PDF- 魔数）')
    pymupdf = _import_pymupdf()
    try:
        with pymupdf.open(stream=bytes(content), filetype='pdf') as document:
            if not document.is_pdf or document.needs_pass or document.page_count < 1:
                raise ValueError('PDF 附件已加密或无有效页面')
            return int(document.page_count)
    except ValueError:
        raise
    except Exception:
        raise ValueError('PDF 附件损坏或无法解析') from None


def _try_render_pdf_with_weasyprint(markdown_text: str, *, title: str | None = None) -> bytes | None:
    """优先尝试使用 WeasyPrint + Markdown 渲染高排版质量中文 PDF；缺少依赖或系统库时返回 None 回退 PyMuPDF。"""
    try:
        import markdown as md_lib  # type: ignore[import-not-found]
        import weasyprint  # type: ignore[import-not-found]
    except (ImportError, OSError) as exc:
        logger.debug('WeasyPrint 或 markdown 不可用，回退至 PyMuPDF 渲染 PDF: %s', exc)
        return None

    body_html = md_lib.markdown(
        markdown_text,
        extensions=['tables', 'fenced_code', 'sane_lists', 'nl2br'],
    )
    title_block = f'<h1>{html.escape(title.strip(), quote=True)}</h1>\n' if title and title.strip() else ''
    html_doc = (
        '<!DOCTYPE html>\n'
        '<html lang="zh-CN">\n'
        '<head><meta charset="utf-8"/>'
        f'<style>{_WEASYPRINT_CSS}</style>'
        '</head>\n'
        f'<body>{title_block}{body_html}</body>\n'
        '</html>'
    )
    try:
        rendered = weasyprint.HTML(string=html_doc).write_pdf()
    except OSError as exc:
        logger.warning('WeasyPrint 系统库加载或渲染失败，回退至 PyMuPDF: %s', exc)
        return None
    if not isinstance(rendered, (bytes, bytearray)) or not bytes(rendered).startswith(b'%PDF-'):
        raise ValueError('WeasyPrint 生成的 PDF 字节流校验失败')
    return bytes(rendered)


@serialized_pdf_operation
def _render_pdf_with_pymupdf(markdown_text: str, *, title: str | None = None) -> bytes:
    """使用 PyMuPDF Story 在无额外 OS 共享库环境下将 Markdown 渲染为可读 PDF 字节流。"""
    pymupdf = _import_pymupdf()
    html_doc = _markdown_to_safe_html(markdown_text, title=title)
    story = pymupdf.Story(html=html_doc, user_css=_PDF_USER_CSS)
    mediabox = pymupdf.paper_rect('a4')
    where = mediabox + (48, 48, -48, -48)
    raw_buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(raw_buffer)
    more = 1
    page_counter = 0
    while more and page_counter < 200:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
        page_counter += 1
    writer.close()

    with pymupdf.open(stream=raw_buffer.getvalue(), filetype='pdf') as doc:
        if not doc.is_pdf or doc.page_count < 1:
            raise ValueError('Markdown 转 PDF 未生成有效页面')
        doc.subset_fonts()
        pdf_bytes = doc.tobytes(garbage=4, deflate=True)

    if not pdf_bytes.startswith(b'%PDF-'):
        raise ValueError('生成的 PDF 字节流校验失败')
    return pdf_bytes


def render_markdown_to_pdf_bytes(markdown_text: str, *, title: str | None = None) -> bytes:
    """将 Markdown 正文排版渲染为中文可读 PDF 字节流（优先 WeasyPrint，缺失或系统库受限时回退 PyMuPDF）。"""
    if not isinstance(markdown_text, str) or not markdown_text.strip():
        raise ValueError('待转换为 PDF 的 Markdown 正文不能为空白')

    weasy_bytes = _try_render_pdf_with_weasyprint(markdown_text, title=title)
    if weasy_bytes is not None:
        return weasy_bytes
    return _render_pdf_with_pymupdf(markdown_text, title=title)


def _atomic_write_bytes(target: Path, content: bytes) -> tuple[int, str]:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f'.{target.name}.{uuid4().hex}.tmp'
    digest = hashlib.sha256(content).hexdigest()
    try:
        with open(tmp, 'wb') as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return len(content), digest


def _read_bytes_sync(target: Path) -> bytes:
    with open(target, 'rb') as handle:
        return handle.read()


@dataclass(frozen=True, slots=True)
class StoredProposalDraft:
    """持久化存储在 `storage_dir/drafts/<draft_id>.md` 的提案草稿实体。"""

    draft_id: str
    title: str
    category: ProposalDraftCategory
    priority: ProposalDraftPriority
    body_markdown: str
    status: ProposalDraftStatus
    sent_message_id: str | None
    created_at: datetime
    updated_at: datetime
    rel_path: str = ''
    size_bytes: int = 0


def _parse_iso_utc(raw: object, fallback: datetime) -> datetime:
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=timezone.utc) if raw.tzinfo is None else raw.astimezone(timezone.utc)
    if isinstance(raw, str) and raw.strip():
        try:
            dt = datetime.fromisoformat(raw.strip())
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        except ValueError:
            pass
    return fallback


def _normalize_draft_category(raw: object) -> ProposalDraftCategory:
    text = str(raw or '').strip()
    if text in ('capability_upgrade', 'business_adjustment', 'other'):
        return text  # type: ignore[return-value]
    if text in ('tool_request', 'resource_request'):
        return 'capability_upgrade'
    if text in ('rule_upgrade', 'architecture_change'):
        return 'business_adjustment'
    return 'other'


def _parse_draft_markdown_bytes(raw_bytes: bytes, *, draft_id: str, rel_path: str) -> StoredProposalDraft:
    text = raw_bytes.decode('utf-8')
    now = datetime.now(timezone.utc)
    match = _DRAFT_FRONTMATTER_RE.match(text)
    meta: dict[str, object] = {}
    body = text
    if match:
        meta = _load_frontmatter_yaml(match.group(1))
        body = text[match.end():].lstrip('\r\n')

    title = str(meta.get('title') or draft_id).strip()[:150] or draft_id
    category = _normalize_draft_category(meta.get('category'))
    raw_prio = str(meta.get('priority') or 'medium').strip()
    priority: ProposalDraftPriority = raw_prio if raw_prio in ('low', 'medium', 'high') else 'medium'  # type: ignore[assignment]
    raw_status = str(meta.get('status') or 'draft').strip()
    status: ProposalDraftStatus = raw_status if raw_status in ('draft', 'sent') else 'draft'  # type: ignore[assignment]
    sent_msg = meta.get('sent_message_id')
    sent_message_id = str(sent_msg).strip() if isinstance(sent_msg, str) and sent_msg.strip() else None
    created_at = _parse_iso_utc(meta.get('created_at'), now)
    updated_at = _parse_iso_utc(meta.get('updated_at'), created_at)

    return StoredProposalDraft(
        draft_id=draft_id,
        title=title,
        category=category,
        priority=priority,
        body_markdown=body.rstrip() + ('\n' if body.strip() else ''),
        status=status,
        sent_message_id=sent_message_id,
        created_at=created_at,
        updated_at=updated_at,
        rel_path=rel_path,
        size_bytes=len(raw_bytes),
    )


def _read_proposal_draft_sync(target: Path, draft_id: str, rel_path: str) -> StoredProposalDraft | None:
    if not target.exists() or not target.is_file():
        return None
    raw_bytes = _read_bytes_sync(target)
    return _parse_draft_markdown_bytes(raw_bytes, draft_id=draft_id, rel_path=rel_path)


def _list_proposal_drafts_sync(store: BrainChannelFileStore, drafts_dir: Path) -> tuple[StoredProposalDraft, ...]:
    if not drafts_dir.exists():
        return ()
    items: list[StoredProposalDraft] = []
    for path in drafts_dir.iterdir():
        if not path.is_file() or path.suffix != '.md':
            continue
        draft_id = path.stem
        if _PROPOSAL_DRAFT_ID_RE.fullmatch(draft_id) is None:
            continue
        rel_path = f'drafts/{draft_id}.md'
        resolved = store.resolve_rel_path(rel_path)
        raw_bytes = _read_bytes_sync(resolved)
        items.append(_parse_draft_markdown_bytes(raw_bytes, draft_id=draft_id, rel_path=rel_path))
    items.sort(key=lambda d: (d.updated_at, d.draft_id), reverse=True)
    return tuple(items)


def _write_proposal_draft_sync(
    target: Path,
    drafts_dir: Path,
    rel_path: str,
    draft: StoredProposalDraft,
) -> StoredProposalDraft:
    if not target.exists() and drafts_dir.exists():
        existing_count = sum(
            1
            for p in drafts_dir.iterdir()
            if p.is_file() and p.suffix == '.md' and _PROPOSAL_DRAFT_ID_RE.fullmatch(p.stem) is not None
        )
        if existing_count >= MAX_PROPOSAL_DRAFTS:
            raise ValueError(f'提案草稿数量已达上限（最多 {MAX_PROPOSAL_DRAFTS} 份），请先删除旧草稿')

    meta = {
        'draft_id': draft.draft_id,
        'title': draft.title,
        'category': draft.category,
        'priority': draft.priority,
        'status': draft.status,
        'sent_message_id': draft.sent_message_id,
        'created_at': draft.created_at.astimezone(timezone.utc).isoformat(),
        'updated_at': draft.updated_at.astimezone(timezone.utc).isoformat(),
    }
    header = _dump_frontmatter_yaml(meta)
    body_clean = draft.body_markdown.strip()
    full_text = f'---\n{header}\n---\n\n{body_clean}\n' if body_clean else f'---\n{header}\n---\n'
    raw_bytes = full_text.encode('utf-8')
    if len(raw_bytes) > MAX_PROPOSAL_DRAFT_BYTES:
        raise ValueError(f'提案草稿 UTF-8 字节数不能超过 {MAX_PROPOSAL_DRAFT_BYTES} 字节')

    size_bytes, _ = _atomic_write_bytes(target, raw_bytes)
    return StoredProposalDraft(
        draft_id=draft.draft_id,
        title=draft.title,
        category=draft.category,
        priority=draft.priority,
        body_markdown=body_clean + ('\n' if body_clean else ''),
        status=draft.status,
        sent_message_id=draft.sent_message_id,
        created_at=draft.created_at,
        updated_at=draft.updated_at,
        rel_path=rel_path,
        size_bytes=size_bytes,
    )


def _delete_file_exists_sync(target: Path) -> bool:
    if not target.exists():
        return False
    target.unlink()
    return True


class BrainChannelFileStore:
    """管理 `storage_dir/{inbound,outbound,drafts}` 纯 PDF 附件与提案草稿的原子读写。"""

    def __init__(self, storage_dir: Path | str) -> None:
        self._root_dir = Path(storage_dir).resolve()

    @property
    def storage_dir(self) -> Path:
        return self._root_dir

    def resolve_rel_path(self, rel_path: str) -> Path:
        """安全解析相对路径，严格禁止路径穿越或逃逸出 `storage_dir`。"""
        raw = (rel_path or '').strip()
        if not raw or '\\' in raw or raw.startswith('/'):
            raise ValueError('附件/草稿相对路径不合法')
        # 兼容历史存储记录中可能带有的 `brain-channel/` 前缀
        if raw.startswith('brain-channel/'):
            raw = raw[len('brain-channel/'):]
        posix = PurePosixPath(raw)
        if not posix.parts or any(part in ('', '.', '..') or part.startswith('.') for part in posix.parts):
            raise ValueError('附件/草稿相对路径不允许包含隐藏段或 ..')
        candidate = (self._root_dir / posix.as_posix()).resolve()
        if not candidate.is_relative_to(self._root_dir) or candidate == self._root_dir:
            raise ValueError('目标路径超出通道存储目录边界')
        return candidate

    async def save_pdf(
        self,
        *,
        direction: BrainChannelFileDirection,
        file_id: str,
        content: bytes,
        expected_sha256: str | None = None,
        max_bytes: int = 20 * 1024 * 1024,
    ) -> StoredBrainChannelPdf:
        """校验真实 PDF 结构、核对 SHA-256 并原子写入本地持久化目录。"""
        if not _SAFE_FILE_ID_RE.fullmatch(file_id):
            raise ValueError('PDF 附件 file_id 格式不合法')
        if not isinstance(content, (bytes, bytearray)) or len(content) == 0:
            raise ValueError('PDF 附件内容不能为空')
        raw = bytes(content)
        if len(raw) > max_bytes:
            raise ValueError(f'PDF 附件体积超出上限（{max_bytes} 字节）')
        actual_sha = hashlib.sha256(raw).hexdigest().lower()
        if expected_sha256 is not None:
            normalized_sha = expected_sha256.strip().lower()
            if not _SHA256_RE.fullmatch(normalized_sha) or actual_sha != normalized_sha:
                raise ValueError('PDF 附件 SHA-256 校验不一致')

        page_count = await asyncio.to_thread(validate_and_inspect_pdf_bytes, raw)
        rel_path = f'{direction}/{file_id}.pdf'
        target = self.resolve_rel_path(rel_path)
        size_bytes, digest = await asyncio.to_thread(_atomic_write_bytes, target, raw)
        return StoredBrainChannelPdf(
            file_id=file_id,
            rel_path=rel_path,
            size_bytes=size_bytes,
            sha256=digest,
            page_count=page_count,
        )

    async def read_pdf_bytes(self, rel_path: str) -> bytes:
        """安全读取本地已落盘的通道 PDF 文件字节流。"""
        target = self.resolve_rel_path(rel_path)
        return await asyncio.to_thread(_read_bytes_sync, target)

    def _draft_rel_path(self, draft_id: str) -> str:
        if not isinstance(draft_id, str) or _PROPOSAL_DRAFT_ID_RE.fullmatch(draft_id) is None:
            raise ValueError('草稿 draft_id 格式不合法（须为 3~64 位小写字母、数字、下划线或短横线）')
        return f'drafts/{draft_id}.md'

    async def list_proposal_drafts(self) -> tuple[StoredProposalDraft, ...]:
        """读取 `drafts/` 下全部提案草稿，按更新时间倒序返回。"""
        drafts_dir = (self._root_dir / 'drafts').resolve()
        return await asyncio.to_thread(_list_proposal_drafts_sync, self, drafts_dir)

    async def read_proposal_draft(self, draft_id: str) -> StoredProposalDraft | None:
        """读取单个持久化提案草稿；不存在返回 None。"""
        rel_path = self._draft_rel_path(draft_id)
        target = self.resolve_rel_path(rel_path)
        return await asyncio.to_thread(_read_proposal_draft_sync, target, draft_id, rel_path)

    async def write_proposal_draft(self, draft: StoredProposalDraft) -> StoredProposalDraft:
        """校验正文体积与草稿总数上限后，原子持久化 `drafts/<draft_id>.md`。"""
        rel_path = self._draft_rel_path(draft.draft_id)
        target = self.resolve_rel_path(rel_path)
        drafts_dir = (self._root_dir / 'drafts').resolve()
        return await asyncio.to_thread(_write_proposal_draft_sync, target, drafts_dir, rel_path, draft)

    async def delete_proposal_draft(self, draft_id: str) -> bool:
        """删除指定提案草稿文件；存在并删除返回 True，不存在返回 False。"""
        rel_path = self._draft_rel_path(draft_id)
        target = self.resolve_rel_path(rel_path)
        return await asyncio.to_thread(_delete_file_exists_sync, target)


__all__ = [
    'BrainChannelFileDirection',
    'BrainChannelFileStore',
    'MAX_PROPOSAL_DRAFTS',
    'MAX_PROPOSAL_DRAFT_BYTES',
    'PROPOSAL_DRAFT_ID_PATTERN',
    'ProposalDraftCategory',
    'ProposalDraftPriority',
    'ProposalDraftStatus',
    'StoredBrainChannelPdf',
    'StoredProposalDraft',
    'render_markdown_to_pdf_bytes',
    'validate_and_inspect_pdf_bytes',
]
