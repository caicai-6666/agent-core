"""沿已选祖先链逐任务记账；压缩只取完整前缀，活动任务始终保留。"""
from dataclasses import dataclass
from ..context_rendering.history import render_history_messages
from ..context_rendering.messages import render_current_input
from ..context_rendering.summary import render_summary_section
from ..json_codec import render_json
from ..prompt.guidance import build_system_guidence_message
from .calculator import validate_count


def select_completed_prefix(counts, completed):
    if (type(completed) is not int or completed < 0 or len(counts) != completed + 1
            or any(type(n) is not int or n < 0 for n in counts)):
        raise ValueError('FIFO 计数必须对应完整历史任务及一个活动任务')
    total = sum(counts)
    if not total:
        return 0
    accumulated = 0
    for index, value in enumerate(counts):
        accumulated += value
        if accumulated * 10 >= total * 7:
            return min(index + 1, completed)
    return completed


@dataclass(frozen=True)
class FifoUsage:
    counts: tuple[int, ...]
    budget: int
    prefix_count: int

    @property
    def tokens(self):return sum(self.counts)
    @property
    def warning(self):return self.tokens * 5 >= self.budget * 4
    @property
    def full(self):return self.tokens * 20 >= self.budget * 19


async def measure_fifo(request, context, accepted, *, trajectory_budget, count_text, count_texts=None, dynamic_context: str | None = None):
    history_segments = []
    # 取消、失败、调整方向均是封闭任务，保留各自结束语义；只有本轮仍为活动任务。
    for turn in context.turns:
        messages = render_history_messages(context.model_copy(update={'summary':None, 'turns':[turn]}))
        history_segments.append(render_json(messages))
    active_messages = []
    if dynamic_context and dynamic_context.strip():
        active_messages.append({'role': 'user', 'content': dynamic_context})
    active_messages.extend([{'role': 'user', 'content': render_current_input(request)}, *accepted])
    active_segment = render_json(active_messages)

    if count_texts is not None:
        segments = ([render_summary_section(context.summary)] if context.summary else []) + history_segments + [active_segment]
        raw_counts = list(await count_texts(segments))
        if len(raw_counts) != len(segments):
            raise ValueError('批量 token 计数返回长度与输入片段数不一致')
        validated = [validate_count(value) for value in raw_counts]
        if context.summary:
            summary_tokens, counts = validated[0], validated[1:]
        else:
            summary_tokens, counts = 0, validated
    else:
        summary_tokens = validate_count(await count_text(render_summary_section(context.summary))) if context.summary else 0
        counts = []
        for segment in history_segments:
            counts.append(validate_count(await count_text(segment)))
        counts.append(validate_count(await count_text(active_segment)))

    remaining = trajectory_budget - summary_tokens
    if remaining <= 0:
        raise ValueError('累计摘要耗尽轨迹预算')
    return FifoUsage(tuple(counts), remaining, select_completed_prefix(counts, len(context.turns)))


def capacity_guidance(usage):
    reason = (f'近期轨迹使用量为{usage.tokens}/{usage.budget} token，已达到95%自动整理阈值。' if usage.full else '近期轨迹使用量已达到80%整理提醒阈值。')
    action = ('下一步将先自动整理完整历史任务，不要重放已经成功的操作。' if usage.full and usage.prefix_count else
              '暂停新的业务探索，优先将待整理历史中仍有效的关键内容保存到工作区。')
    action += (f'本次范围为当前历史中最早的{usage.prefix_count}个完整任务，不包含本轮任务。'
               if usage.prefix_count else '当前没有可整理的完整历史任务；不要反复调用 compact_context，不能删除或摘要化本轮活动轨迹。')
    return {**build_system_guidence_message(kind='context_capacity', reason=reason, required_action=action), 'source':'fifo'}


def compression_notice():
    return {**build_system_guidence_message(kind='context_capacity',
        reason='指定完整历史任务已汇入累计摘要，剩余任务和本轮轨迹保留。',
        required_action='旧整理范围已失效，依据最新摘要、剩余任务和工作区继续；不要重放成功操作。'), 'source':'fifo'}
