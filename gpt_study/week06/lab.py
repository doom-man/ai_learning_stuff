"""检查笔记摘录及分层题集，并翻开一题的评分依据。"""
import argparse
import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read_tsv(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def load_bank():
    evidence = read_tsv("evidence.tsv")
    items = read_tsv("questions.tsv")
    quotes = {row["id"]: row["quote"] for row in evidence}
    if len(quotes) != len(evidence) or len({q["id"] for q in items}) != len(items):
        raise ValueError("条目编号重复")
    for item in items:
        if item["evidence"] and item["evidence"] not in quotes:
            raise ValueError(f"证据编号无效 {item['id']}")
    return quotes, items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", default="D01", help="查看一题及参考标注")
    args = parser.parse_args()
    quotes, items = load_bank()
    for row in read_tsv("evidence.tsv"):
        if row["quote"] not in (ROOT / row["source"]).read_text(encoding="utf-8"):
            raise ValueError(f"原笔记中找不到摘录 {row['id']}，请核对版本")
    counts = Counter((q["split"], bool(q["evidence"])) for q in items)
    for split in ("dev", "test"):
        print(f"{split}：可答 {counts[split, True]}，资料不足 {counts[split, False]}")
    print(f"已核对 {len(quotes)} 条来源摘录，共 {len(items)} 道题")
    selected = next((q for q in items if q["id"] == args.show), None)
    if selected is None:
        parser.error("没有这个题号")
    print(f"{selected['id']} {selected['question']}")
    print("参考标注：" + selected["key"])
    if selected["evidence"]:
        print("原句：" + quotes[selected["evidence"]])


if __name__ == "__main__":
    main()
