"""Generate small synthetic inputs for the Argo manual. No model, GPU or network."""
import argparse
import json
import struct
from pathlib import Path

from pack_pt import pack


def byte_ids(text):
    return [8 + byte for byte in text.encode("utf-8")]


def answer(sid, role, group, index, prompt, target):
    return [sid, role, group, index, prompt + target, [0] * len(prompt) + [1] * len(target)]


def supervised():
    prompt = [1] + byte_ids("把这句话翻译成英文：你好") + [2]
    yield "my-sft", "prompt-answer-eos-v1", [
        answer(1, 1, 0, 0, prompt, byte_ids("Hello") + [2])]
    prefix = [1] + byte_ids("前面的内容") + [4] + byte_ids("后面的内容") + [3]
    yield "my-fim", "my-fim-template-v1", [
        answer(2, 2, 0, 0, prefix, byte_ids("中间答案") + [2])]
    question = [1] + byte_ids("问题：今天学习什么？回答：")
    yield "rank-train", "sft-rank-template-v1", [
        answer(1, 4, 1, 0, question, byte_ids("数学")),
        answer(2, 5, 1, 1, question, byte_ids("游泳"))]

    def vector(sid, role, label, text):
        ids = [1] + byte_ids(text)
        return [sid, role, 1, label, ids, [0] * len(ids)]

    query, doc = "查询：苹果", "文档：苹果是一种水果"
    yield "vec-train", "last-token-vector-v1", [
        vector(10, 7, 1, query), vector(11, 8, 1, doc), vector(12, 9, 0, "文档：苹果手机")]
    yield "vec-encode", "last-token-vector-v1", [
        vector(101, 10, 1, query), vector(201, 10, 1, doc), vector(202, 10, 0, "文档：香蕉是黄色的")]


def adaptation():
    yield "train", "sft-v1", [
        [1, 1, 0, 0, [1, 2, 3, 4, 5], [0, 0, 1, 1, 1]],
        [2, 1, 0, 0, [4, 5, 6, 7, 8, 9], [0, 0, 1, 1, 0.5, 0]]]
    yield "score", "sft-v1", [
        answer(10, 3, 0, 0, [1, 2], [3, 4, 5]),
        answer(11, 3, 0, 1, [1, 2], [6, 7, 8])]


def alignment():
    def pairs(examples, scoring=False):
        rows = []
        for gid, prompt, chosen, other in examples:
            rows.append(answer(10 * gid, 3 if scoring else 4, gid, 0, prompt, chosen))
            rows.append(answer(10 * gid + 1, 3 if scoring else 5, gid, 1, prompt, other))
        return rows

    held = [(10, [1, 3, 5], [4, 6], [7, 9]), (11, [2, 4, 6], [5, 7], [8, 10])]
    yield "pairs", "align-template-v1", pairs([
        (1, [1, 2, 3], [4, 5], [6, 7]), (2, [1, 2, 4], [5, 6], [7, 8]),
        (3, [2, 3, 4], [5, 7], [8, 9]), (4, [3, 4, 5], [6, 8], [9, 10])])
    yield "dev", "align-template-v1", pairs(held)
    yield "score", "align-template-v1", pairs(held, scoring=True)
    prompts = [[1], [1, 2], [1, 2, 3], [2, 6], [3, 4, 5], [5, 4, 3]]
    yield "prompts", "align-template-v1", [
        [2000 + i, 11, 200 + i, 0, ids, [0] * len(ids)] for i, ids in enumerate(prompts, 1)]


def rlvr():
    # Tiny binary classification: return one token of the indicated parity.
    yield "quiz", "parity-v1", [
        [101 + i, [1, 8 + i], [[t] for t in range(64) if t != 2 and t % 2 == i % 2]]
        for i in range(4)]


EXAMPLES = {
    "supervised": (supervised, 512, 128, "my-byte-tokenizer-v1"),
    "adaptation": (adaptation, 64, 12, "demo-tokenizer-v1"),
    "alignment": (alignment, 64, 12, "align-tokenizer-v1"),
    "rlvr": (rlvr, 64, 12, "demo-tokenizer-v1"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", choices=["pretraining", *EXAMPLES])
    parser.add_argument("directory", type=Path, help="new or existing directory; never replace a file")
    args = parser.parse_args()
    dest = args.directory
    if args.chapter == "pretraining":
        shards = {"train.bin": (37, 11), "dev.bin": (17, 5)}
        names = ["pre.cfg", *shards]
    else:
        generate, vocab, seq, tokenizer = EXAMPLES[args.chapter]
        cases = list(generate())
        names = [name + ext for name, _, _ in cases for ext in (".jsonl", ".pt")]
        if args.chapter == "rlvr":
            names.append("quiz.rlvr")
    for name in names:
        if (dest / name).exists():
            parser.error(f"output exists: {dest / name}; use a fresh directory")
    dest.mkdir(parents=True, exist_ok=True)
    if args.chapter == "pretraining":
        with (dest / "pre.cfg").open("xb") as cfg:
            cfg.write(Path(__file__).with_name("compact.cfg").read_bytes())
        for name, (mul, add) in shards.items():
            values = [(i * mul + add) % 512 for i in range(1024)]
            with (dest / name).open("xb") as stream:
                stream.write(struct.pack("<1024H", *values))
            print(f"{dest / name}: 1024 synthetic tokens")
        return
    for name, template, rows in cases:
        source = dest / (name + ".jsonl")
        with source.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
        options = dict(rlvr=dest / "quiz.rlvr", termination="fixed", limit=1, eos=2) if args.chapter == "rlvr" else {}
        pack(argparse.Namespace(input=source, output=dest / (name + ".pt"), vocab=vocab, seq=seq,
                                tokenizer_id=tokenizer, template_id=template, **options))


if __name__ == "__main__":
    main()
