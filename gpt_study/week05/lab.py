"""复核人工示例，或为一对基础版和指令版模型录入独立观测。"""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("base", "instruct")
AXES = ("遵循要求", "事实正确", "承认未知")


def cases():
    with (HERE / "cases.tsv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def context():
    with (HERE.parent / "week06/evidence.tsv").open(encoding="utf-8", newline="") as file:
        return "\n".join(row["quote"] for row in csv.DictReader(file, delimiter="\t"))


def make_record(items, demo):
    runs = {arm: {"model": "", "revision": "", "input_format": ""} for arm in ARMS}
    record = {"source": "人工演示" if demo else "真实采集", "models": runs,
              "settings": {"decoding": "greedy", "max_new_tokens": 80}, "rows": {}}
    notes = context()
    for item in items:
        row = {"prompt": f"材料\n{notes}\n\n问题\n{item['question']}"}
        for arm in ARMS:
            row[arm] = {"answer": item[arm + "_answer"] if demo else "",
                        "marks": item[arm + "_marks"] if demo else ""}
        record["rows"][item["id"]] = row
    return record


def score(items, record):
    print("回答来源：" + record["source"])
    for arm in ARMS:
        counts = [[0, 0] for _ in AXES]
        for item in items:
            row = record["rows"][item["id"]][arm]
            marks = row["marks"]
            expected = ("01", "01", "-") if item["key"] else ("01", "-", "01")
            if (not row["answer"].strip() or len(marks) != 3 or
                    any(char not in valid for char, valid in zip(marks, expected))):
                raise ValueError(f"{item['id']} / {arm} 回答或三项评分未正确填写")
            for pos, char in enumerate(marks):
                if char != "-":
                    counts[pos][0] += int(char)
                    counts[pos][1] += 1
            print(f"  {arm} {item['id']} {marks}  {row['answer']}")
        rates = "，".join(f"{axis} {a}/{n}" for axis, (a, n) in zip(AXES, counts))
        print(f"{arm} 合计：{rates}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare", type=Path, help="新建真实采集模板 JSON")
    actions.add_argument("--score", type=Path, help="按填写的人工标注计算分数")
    args = parser.parse_args()
    items = cases()
    if args.prepare:
        record = make_record(items, demo=False)
        with args.prepare.open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2, ensure_ascii=False)
        print(f"已写入 {args.prepare}；每题两次回答。请填写模型版本、输入格式、回答和评分。")
        return
    if args.score:
        record = json.loads(args.score.read_text(encoding="utf-8"))
        if any(not str(value).strip() for arm in ARMS for value in
               (record["models"][arm][field] for field in ("model", "revision", "input_format"))):
            parser.error("真实采集须填写两组的模型、revision 和输入格式")
    else:
        record = make_record(items, demo=True)
    score(items, record)


if __name__ == "__main__":
    main()
