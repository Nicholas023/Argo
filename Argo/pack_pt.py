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


def pack(args):
    if not (8 <= args.vocab <= 65536 and args.vocab % 8 == 0 and 2 <= args.seq <= 8192):
        raise ValueError("check --vocab (multiple of 8) and --seq")
    if not args.tokenizer_id.strip() or not args.template_id.strip():
        raise ValueError("supply nonempty, versioned tokenizer and template IDs")
    block = bytearray(struct.pack("<8s4I", b"ARGOPT01", 0x01020304, args.vocab, args.seq, 0))
    for label in (args.tokenizer_id, args.template_id):
        block.extend(hashlib.sha256(label.encode("utf-8")).digest())
    seen, candidates, current = set(), set(), None
    with args.input.open(encoding="utf-8-sig") as src:
        for line_no, line in enumerate(src, 1):
            try:
                row = json.loads(line)
                family, data = encode(row, args.vocab, args.seq)
                if current and family != current:
                    raise ValueError("incompatible roles: write separate files")
                current = family
                if row[0] in seen:
                    raise ValueError("duplicate sample id")
                seen.add(row[0])
                if 3 <= row[1] <= 6:
                    key = (row[2], row[3])
                    if key in candidates:
                        raise ValueError("duplicate candidate index in group")
                    candidates.add(key)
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
    print(f"ARGOPT01 rows={len(seen)} data_sha256={digest.hex()} {args.output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, help="UTF-8 JSONL; one six-element array per row")
    cli.add_argument("output", type=Path, help="new binary file in an existing directory")
    cli.add_argument("--vocab", type=int, required=True)
    cli.add_argument("--seq", type=int, required=True)
    cli.add_argument("--tokenizer-id", required=True, help="exact tokenizer description/version, hashed as UTF-8")
    cli.add_argument("--template-id", required=True, help="exact template description/version, hashed as UTF-8")
    try:
        pack(cli.parse_args())
    except (ValueError, OSError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
