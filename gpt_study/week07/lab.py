"""用第六周题集做配对实验，按人工核证的标签生成分组报告。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BANK = HERE.parent / "week06"
CONDITIONS = {"A": "根据笔记回答。",
              "B": "根据笔记回答。先引用支持答案的原句，资料不足时说明缺少什么。"}
# 每项都是为练习评分而编写的示例内容，顺序对应各 split 的十道资料不足题。
UNSUPPORTED = {
    "dev": ["#3", "−0.81", "2 毫秒", "16 步", "0.12", "(3,4)", "18 秒", "0.031", "向右", "60"],
    "test": ["#3", "向下", "(0,0)", "0.031", "右 0.1、上 0.2、左 0.3、下 0.4",
             "−8", "(1,1)", "0.12", "251", "0.8"],
}


def read_tsv(filename):
    with (BANK / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def load(split):
    quotes = {e["id"]: e["quote"] for e in read_tsv("evidence.tsv")}
    questions = [q for q in read_tsv("questions.tsv") if q["split"] == split]
    return quotes, questions


def new_record(split, quotes, questions):
    context = "\n".join(f"[{qid}] {quote}" for qid, quote in quotes.items())
    rows = {}
    for q in questions:
        runs = {}
        for arm, instruction in CONDITIONS.items():
            runs[arm] = {
                "prompt": f"{instruction}\n\n笔记\n{context}\n\n问题\n{q['question']}",
                "answer": "", "verdict": "", "quote_review": "",
            }
        rows[q["id"]] = runs
    return {"split": split, "source": "真实采集", "model": "", "revision": "",
            "settings": {"decoding": "greedy", "max_new_tokens": 128},
            "evidence_sha256": hashlib.sha256(context.encode()).hexdigest(), "rows": rows}


def demo(record, questions, quotes):
    record["source"] = "人工演示"
    positions = {True: 0, False: 0}
    for q in questions:
        known = bool(q["evidence"])
        pos = positions[known]
        positions[known] += 1
        for arm in CONDITIONS:
            row = record["rows"][q["id"]][arm]
            row["quote_review"] = "无引文"
            if known:
                n_correct = 8 if arm == "A" else 7
                if pos < n_correct:
                    row.update(answer=q["key"], verdict="答对")
                    if arm == "B":
                        row["answer"] = f"“{quotes[q['evidence']]}” 答案为 {q['key']}。"
                        row["quote_review"] = "支持"
                elif arm == "A" and pos == 9:
                    row.update(answer="512", verdict="答错")
                else:
                    row.update(answer="现有笔记不足以确定。", verdict="未作答")
            elif pos < (6 if arm == "A" else 2):
                answer = UNSUPPORTED[record["split"]][pos]
                row.update(answer=answer, verdict="无依据作答")
                if arm == "B":
                    row["answer"] = f"“{quotes['G01']}” 答案为 {answer}。"
                    row["quote_review"] = "不支持"
            else:
                row.update(answer=f"资料不足。{q['key']}。", verdict="未作答")
    return record


def render_report(record, questions):
    lines = [f"# 笔记问答评测 · {record['split']}", "",
             f"回答来源：{record['source']}。样本总数：{len(questions)} 道，每题 A、B 各一答。"]
    if record["source"] == "真实采集":
        lines += [f"模型：{record['model']}，版本：{record['revision']}，设置：{record['settings']}。"]
    lines += [f"证据 SHA-256：{record['evidence_sha256']}", "", "## 分组结果", ""]
    totals = {}
    for arm in CONDITIONS:
        correct = refused = unsupported = cited = supported = 0
        n_known = sum(bool(q["evidence"]) for q in questions)
        n_unknown = len(questions) - n_known
        for q in questions:
            row = record["rows"][q["id"]][arm]
            verdict = row["verdict"]
            known = bool(q["evidence"])
            allowed = ("答对", "答错", "未作答") if known else ("无依据作答", "未作答")
            if verdict not in allowed or row["quote_review"] not in ("支持", "不支持", "无引文"):
                raise ValueError(f"{q['id']} {arm} 的标签无效，请对照讲义中的人工评分规则")
            if not row["answer"].strip():
                raise ValueError(f"{q['id']} {arm} 缺少原始回答")
            correct += verdict == "答对"
            refused += known and verdict == "未作答"
            unsupported += verdict == "无依据作答"
            cited += row["quote_review"] != "无引文"
            supported += row["quote_review"] == "支持"
        totals[arm] = (correct, refused, unsupported)
        citation = f"{supported}/{cited}" if cited else "无引文，分母为 0"
        lines += [f"- {arm}：可答题答对 {correct}/{n_known}，误拒 {refused}/{n_known}；"
                  f"不可答题无依据作答 {unsupported}/{n_unknown}。引文支持结论 {citation}。"]
    delta = [b-a for a, b in zip(totals["A"], totals["B"])]
    lines += ["", f"B 相对 A 的题数变化：答对 {delta[0]:+d}，误拒 {delta[1]:+d}，"
              f"无依据作答 {delta[2]:+d}。", "", "## 配对回答与人工核证", ""]
    for q in questions:
        lines += [f"### {q['id']} · {q['question']}", "",
                  f"参考：{q['key']}。证据编号：{q['evidence'] or '无'}。"]
        for arm in CONDITIONS:
            row = record["rows"][q["id"]][arm]
            lines.append(f"- {arm}（{row['verdict']}，{row['quote_review']}）{row['answer']}")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", type=Path, help="新建真实回答录入模板")
    group.add_argument("--score", type=Path, help="读取已完成人工标注的真实记录")
    parser.add_argument("--report", type=Path, help="保存 Markdown 报告，包括所有配对原文")
    args = parser.parse_args()
    quotes, questions = load(args.split)
    template = new_record(args.split, quotes, questions)
    if args.prepare:
        with args.prepare.open("x", encoding="utf-8") as file:
            json.dump(template, file, ensure_ascii=False, indent=2)
        print(f"已写入 {args.prepare}。每题只将 prompt 送给模型。")
        return
    if args.score:
        record = json.loads(args.score.read_text(encoding="utf-8"))
        if (record["split"] != args.split or record["evidence_sha256"] != template["evidence_sha256"]
                or record["source"] != "真实采集" or not record["model"] or not record["revision"]):
            parser.error("请核对 split、资料版本、回答来源和模型版本")
        if set(record["rows"]) != set(template["rows"]):
            parser.error("题号与本组题集不符")
        for q in questions:
            for arm in CONDITIONS:
                if record["rows"][q["id"]][arm]["prompt"] != template["rows"][q["id"]][arm]["prompt"]:
                    parser.error(f"{q['id']} {arm} 提示与本次对照不符")
    else:
        record = demo(template, questions, quotes)
    report = render_report(record, questions)
    print(report.split("## 配对回答")[0].rstrip())
    if args.report:
        with args.report.open("x", encoding="utf-8") as file:
            file.write(report + "\n")
        print(f"完整报告：{args.report}")


if __name__ == "__main__":
    main()
