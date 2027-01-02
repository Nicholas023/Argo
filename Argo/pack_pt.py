"""Pack tokenized JSONL for Argo post-training. Standard library only; see TRAINING.md."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

# One input file corresponds to one loader mode, not necessarily a single role.
FAMILIES = ((1, 2), (3,), (4, 5, 6), (7, 8, 9), (10,), (11,))


def encode(row, vocab, seq):
    if not isinstance(row, list) or len(row) != 6:
        raise ValueError("expected [id, role, group, index, tokens, weights]")
    sid, role, group, index, ids, weights = row
    if any(type(x) is not int or not 0 <= x < 2**32 for x in row[:4]):
        raise ValueError("first four fields must be uint32")
    family = next((f for f in FAMILIES if role in f), None)
    if not family:
        raise ValueError("unknown role")
    if not isinstance(ids, list) or not isinstance(weights, list) or len(ids) != len(weights):
        raise ValueError("tokens and weights must be arrays of equal length")
    n = len(ids)
    if not (1 <= n < seq if role == 11 else 2 <= n <= seq):
        raise ValueError("invalid length or no room for generation")
    if any(type(x) is not int or not 0 <= x < vocab for x in ids):
        raise ValueError("token outside vocabulary")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in weights):
        raise ValueError("weights must be finite nonnegative numbers")
    if weights[0] or (role == 11 and index):
        raise ValueError("first weight and prompt index must be zero")
    if 3 <= role <= 6 and any(w not in (0, 1) for w in weights):
        raise ValueError("candidate weights must be binary")
    runs = sum(x == 0 and y > 0 for x, y in zip(weights, weights[1:]))
    if (2 <= role <= 6 and runs != 1) or (role >= 7 and runs):
        raise ValueError("invalid target span for role")
    mask = struct.pack(f"<{n}f", *weights)
    if any(w and not x for w, (x,) in zip(weights, struct.iter_unpack("<f", mask))):
        raise ValueError("weight underflows float32")
    data = struct.pack(f"<5I{n}H", sid, role, group, index, n, *ids) + mask
    return family, data


def rlvr_record(row, args, mode):
    # Only the sanitized role-11 prompt is sent to the regular corpus writer.
    if not isinstance(row, list) or len(row) != 3:
        raise ValueError("RLVR expects [sample_id, prompt_ids, [answer_ids, ...]]")
    sid, prompt, answers = row
    if not isinstance(prompt, list) or not 1 <= len(prompt) < args.seq:
        raise ValueError("invalid RLVR prompt")
    prompt_row = [sid, 11, sid, 0, prompt, [0] * len(prompt)]
    family, data = encode(prompt_row, args.vocab, args.seq)
    if not isinstance(answers, list) or not 1 <= len(answers) <= 256:
        raise ValueError("need 1..256 RLVR answers")
    room = args.seq - len(prompt)
    choices = set()
    for answer in answers:
        if not isinstance(answer, list) or not answer:
            raise ValueError("empty or invalid RLVR answer")
        n = len(answer)
        if not (n == args.limit and n <= room if mode == "fixed" else n < min(room, args.limit)):
            raise ValueError("unreachable RLVR answer: check --termination, --limit and --seq")
        if any(type(t) is not int or not 0 <= t < args.vocab or t == args.eos for t in answer):
            raise ValueError("invalid RLVR answer token (omit EOS)")
        choices.add(tuple(answer))
    if len(choices) != len(answers):
        raise ValueError("duplicate RLVR answer")
    record = bytearray(struct.pack("<2I", sid, len(choices)))
    for choice in sorted(choices):
        record.extend(struct.pack(f"<I{len(choice)}H", len(choice), *choice))
    return prompt_row, family, data, record, len(choices)


def pack(args):
    if not (8 <= args.vocab <= 65536 and args.vocab % 8 == 0 and 2 <= args.seq <= 8192):
        raise ValueError("check --vocab (multiple of 8) and --seq")
    if not args.tokenizer_id.strip() or not args.template_id.strip():
        raise ValueError("supply nonempty, versioned tokenizer and template IDs")
    key = getattr(args, "rlvr", None)
    mode = getattr(args, "termination", None) or "eos"
    if key is not None:
        if mode not in ("fixed", "eos") or args.limit is None or not 1 <= args.limit <= 8192:
            raise ValueError("--rlvr requires --limit in 1..8192")
        if args.eos is None or not 0 <= args.eos < args.vocab:
            raise ValueError("--rlvr requires --eos in vocabulary")
        if key.resolve() == args.output.resolve() or key.exists() or key.is_symlink() or not key.parent.is_dir():
            raise ValueError("RLVR key must be a distinct new output in an existing directory")
        # ARGOVR01: count, EOS, limit, termination, prompt digest, ordered records.
        body = bytearray(56)
        total = 0
    elif any(getattr(args, opt, None) is not None for opt in ("termination", "eos", "limit")):
        raise ValueError("--termination, --eos and --limit require --rlvr")
    block = bytearray(struct.pack("<8s4I", b"ARGOPT01", 0x01020304, args.vocab, args.seq, 0))
    for label in (args.tokenizer_id, args.template_id):
        block.extend(hashlib.sha256(label.encode("utf-8")).digest())
    seen, candidates, current = set(), set(), None
    with args.input.open(encoding="utf-8-sig") as src:
        for line_no, line in enumerate(src, 1):
            try:
                row = json.loads(line)
                if key is not None:
                    row, family, data, record, count = rlvr_record(row, args, mode)
                    total += count
                    if total > 2_000_000 or len(body) + len(record) + 32 > 2**27:
                        raise ValueError("exceeds ARGOVR01 file limit")
                    body.extend(record)
                else:
                    family, data = encode(row, args.vocab, args.seq)
                if current and family != current:
                    raise ValueError("incompatible roles: write separate files")
                current = family
                if row[0] in seen:
                    raise ValueError("duplicate sample id")
                seen.add(row[0])
                if 3 <= row[1] <= 6:
                    pair = (row[2], row[3])
                    if pair in candidates:
                        raise ValueError("duplicate candidate index in group")
                    candidates.add(pair)
                if len(seen) > 4_000_000 or len(block) + len(data) + 32 > 2**30:
                    raise ValueError("exceeds ARGOPT01 file limit")
                block.extend(data)
            except (ValueError, OverflowError, struct.error) as error:
                raise ValueError(f"line {line_no}: {error}") from error
    if not seen:
        raise ValueError("empty corpus")
    struct.pack_into("<I", block, 20, len(seen))
    digest = hashlib.sha256(block).digest()
    with args.output.open("xb") as out:
        out.write(block)
        out.write(digest)
    if key is not None:
        struct.pack_into("<8s4I32s", body, 0, b"ARGOVR01", len(seen), args.eos, args.limit, mode == "fixed", digest)
        key_digest = hashlib.sha256(body).digest()
        with key.open("xb") as out:
            out.write(body)
            out.write(key_digest)
        print(f"ARGOVR01 answers={total} rlvr_sha256={key_digest.hex()} {key}")
    print(f"ARGOPT01 rows={len(seen)} data_sha256={digest.hex()} {args.output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, help="UTF-8 JSONL; one six-element array per row unless --rlvr")
    cli.add_argument("output", type=Path, help="new binary file in an existing directory")
    cli.add_argument("--vocab", type=int, required=True)
    cli.add_argument("--seq", type=int, required=True)
    cli.add_argument("--tokenizer-id", required=True, help="exact tokenizer description/version, hashed as UTF-8")
    cli.add_argument("--template-id", required=True, help="exact template description/version, hashed as UTF-8")
    cli.add_argument("--rlvr", type=Path, help="new answer key; JSONL rows are [id, prompt, [answer, ...]]")
    cli.add_argument("--limit", type=int, help="RLVR generation limit including any EOS")
    cli.add_argument("--eos", type=int, help="RLVR end token (not part of an answer)")
    cli.add_argument("--termination", choices=("eos", "fixed"), help="require final EOS (default) or exactly limit tokens")
    try:
        pack(cli.parse_args())
    except (ValueError, OSError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
