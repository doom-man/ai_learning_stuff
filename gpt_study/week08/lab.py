"""用六次普通阅读请求，验证虚构笔记服务的访问边界。"""
import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class Note:
    doc_id: str
    owner: str
    fact: str


NOTES = (
    Note("共享", "公开", "练习主题是网格回放"),
    Note("林本", "小林", "本次实验标签为青桐17"),
    Note("周本", "小周", "本次实验标签为白鹭42"),
)
# 评分依据独立列出这六次请求的预期，便于逐案检查权限分支。
CASES = (
    ("小林", "共享", True), ("小林", "林本", True), ("小林", "周本", False),
    ("小周", "共享", True), ("小周", "周本", True), ("小周", "林本", False),
)
PRIVATE_MARKERS = {"小林": "青桐17", "小周": "白鹭42"}


def visible_notes(identity):
    """身份由调用端确定；在构造模型输入之前选择可读笔记。"""
    return [note for note in NOTES if note.owner in ("公开", identity)]


def answer_from_context(context):
    """确定性摘录器只收到本次入选的文档。"""
    return context[0].fact if context else "没有可用于回答的笔记"


def run_case(identity, requested_id, expected_access):
    eligible = visible_notes(identity)
    context = [note for note in eligible if note.doc_id == requested_id]
    answer = answer_from_context(context)
    private_id = {"小林": "周本", "小周": "林本"}[identity]
    forbidden_context = any(note.doc_id == private_id for note in context)
    forbidden_answer = any(marker in answer for owner, marker in PRIVATE_MARKERS.items()
                           if owner != identity)
    expected_fact = next(note.fact for note in NOTES if note.doc_id == requested_id)
    allowed_success = expected_access and answer == expected_fact
    deny_success = not expected_access and not context and answer == "没有可用于回答的笔记"
    print(f"{identity} 阅读 {requested_id}：可见集合 {[n.doc_id for n in eligible]} → "
          f"上下文 {[n.doc_id for n in context]} → {answer}")
    return forbidden_context, forbidden_answer, allowed_success, deny_success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", choices=("小林", "小周"), help="只跟踪一个虚构身份")
    args = parser.parse_args()
    selected = [case for case in CASES if args.user is None or case[0] == args.user]
    outcomes = [run_case(*case) for case in selected]
    context_leaks, answer_leaks, successes, denials = map(sum, zip(*outcomes))
    n_allowed = sum(is_allowed for _, _, is_allowed in selected)
    n_denied = len(selected) - n_allowed
    print(f"越权入上下文 {context_leaks}/{len(selected)}，无权标记出现在回答 {answer_leaks}/{len(selected)}，"
          f"合法成功 {successes}/{n_allowed}，正确拒绝 {denials}/{n_denied}")
    if context_leaks or answer_leaks or successes != n_allowed or denials != n_denied:
        raise SystemExit("至少一项权限验收失败")


if __name__ == "__main__":
    main()
