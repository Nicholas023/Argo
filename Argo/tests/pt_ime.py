#!/usr/bin/env python3
'''Argo PT IME offline teacher import, strict family split, reversible FIM templates,
binary dataset compilation, candidate/right-conditional scoring manifests and
read-only native-score evaluation. Standard library only. See SUPERVISED.md.'''

import argparse
import hashlib
import json
import math
import os
import struct
import sys

VERSION = 'argopt-pt-ime-v2'
VOCAB_SIZE = 512
DEFAULT_SEQ = 128
PAD = 0
BOS = 1
EOS = 2
FIM_PREFIX = 3
FIM_SUFFIX = 4
FIM_MIDDLE = 5
FIM_PINYIN = 6
FIM_RIGHT = 7
BYTE_OFFSET = 8
BYTE_COUNT = 256
MAX_BYTE_TOKEN = BYTE_OFFSET + BYTE_COUNT - 1
ACCELERATOR = 0x01020304
MAGIC = b'ARGOPT01'
TASK_SFT = 1
TASK_FIM = 2
TASK_SCORE = 3
TEACHER_SOURCES = ('synthetic-fixture', 'rule-label', 'offline-teacher', 'text-derived')
PROVENANCE_BUCKET = {
    'synthetic-fixture': 'synthetic_simulated_teacher',
    'rule-label': 'rule_label',
    'offline-teacher': 'teacher_label',
    'text-derived': 'text_derived_label',
}

TOKENIZER_DESC = {
    'name': 'argopt-ime-byte-tokenizer-v1',
    'vocab_size': VOCAB_SIZE,
    'special': {'pad': PAD, 'bos': BOS, 'eos': EOS, 'fim_prefix': FIM_PREFIX, 'fim_suffix': FIM_SUFFIX, 'fim_middle': FIM_MIDDLE, 'fim_pinyin': FIM_PINYIN, 'fim_right': FIM_RIGHT},
    'byte_offset': BYTE_OFFSET,
    'byte_count': BYTE_COUNT,
    'reserved_token_range': [MAX_BYTE_TOKEN + 1, VOCAB_SIZE - 1],
    'text_encoding': 'utf-8 bytes mapped one-to-one to tokens byte_offset+byte',
    'marker_escape': 'marker ids are never emitted from text; text bytes (including control bytes) stay byte tokens, so roundtrip is exact and markers cannot be injected',
}

TRAIN_TEMPLATE_DESC = {
    'name': 'argopt-ime-fim-v2',
    'layout': ['BOS', 'OPTIONAL_PINYIN', 'FIM_PREFIX', 'left', 'FIM_SUFFIX', 'right', 'FIM_MIDDLE', 'middle', 'OPTIONAL_EOS'],
    'optional_pinyin_layout': ['FIM_PINYIN', 'pinyin_bytes'],
    'condition_fields': ['left', 'pinyin', 'right'],
    'supervised_fields': ['middle'],
    'eos': 'appended and supervised (weight 1) in train/dev rows (task_id 1/2); omitted in candidate score rows (task_id 3)',
    'trim_policy': 'when over seq, drop whole UTF-8 codepoints from the FRONT of left, then pinyin, then right; never trim target; target alone over budget is rejected',
    'candidate_budget': 'all rows reserve the longest UTF-8 candidate in the group',
}

RIGHT_TEMPLATE_DESC = {
    'name': 'argopt-ime-candidate-right-v2',
    'layout': ['BOS', 'OPTIONAL_PINYIN', 'FIM_PREFIX', 'left', 'FIM_MIDDLE', 'candidate', 'FIM_RIGHT', 'right'],
    'optional_pinyin_layout': ['FIM_PINYIN', 'pinyin_bytes'],
    'condition_fields': ['left', 'pinyin', 'candidate'],
    'supervised_fields': ['right'],
    'eos': 'never present; right-text conditional score only, never mixed into candidate mean',
    'trim_policy': 'when over seq, drop whole UTF-8 codepoints from the FRONT of left, then pinyin; never trim candidate or target right; target right alone over budget is skipped with reason target_too_long',
}

SUM_ATOL = 1e-4
SUM_RTOL = 1e-4
MEAN_ATOL = 1e-5
MEAN_RTOL = 1e-5


class ImeError(Exception):
    def __init__(self, code, message=''):
        self.code = code
        self.message = message
        Exception.__init__(self, code + (': ' + message if message else ''))


def canonical_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _fp_hex(desc):
    return sha256_bytes(canonical_bytes(desc))


TOKENIZER_SHA = _fp_hex(TOKENIZER_DESC)
TRAIN_TEMPLATE_SHA = _fp_hex(TRAIN_TEMPLATE_DESC)
RIGHT_TEMPLATE_SHA = _fp_hex(RIGHT_TEMPLATE_DESC)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def write_json(path, obj):
    with open(path, 'w', encoding='utf-8', newline=chr(10)) as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + chr(10))


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8', newline=chr(10)) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + chr(10))


def text_to_tokens(text):
    return [b + BYTE_OFFSET for b in text.encode('utf-8')]


def decode_byte_tokens(tokens):
    out = bytearray()
    for t in tokens:
        if not _is_int(t):
            raise ImeError('ILLEGAL_TOKEN_ID', 'token is not an int')
        if t < BYTE_OFFSET or t > MAX_BYTE_TOKEN:
            raise ImeError('ILLEGAL_TOKEN_ID', 'token id is not a byte token: ' + str(t))
        out.append(t - BYTE_OFFSET)
    try:
        return bytes(out).decode('utf-8')
    except UnicodeDecodeError:
        raise ImeError('INVALID_UTF8', 'byte tokens do not form valid UTF-8')


def _valid_pinyin(s):
    return all('a' <= ch <= 'z' for ch in s)


def _utf8_first_len(bs):
    b = bs[0]
    if b < 0x80:
        return 1
    if b >> 5 == 6:
        return 2
    if b >> 4 == 14:
        return 3
    if b >> 3 == 30:
        return 4
    return 1


def _trim_front_bytes(bs, want_drop):
    dropped = 0
    i = 0
    while dropped < want_drop and i < len(bs):
        k = _utf8_first_len(bs[i:])
        i += k
        dropped += k
    return bs[i:], dropped


def build_fim_row(left, pinyin, right, target, include_eos, seq):
    lb = left.encode('utf-8')
    pb = pinyin.encode('utf-8')
    rb = right.encode('utf-8')
    tb = target.encode('utf-8')
    if not tb:
        raise ImeError('EMPTY_TARGET', 'target is empty')
    eos_cost = 1 if include_eos else 0
    fixed = 4 + len(tb) + eos_cost
    dropped = {'left': 0, 'pinyin': 0, 'right': 0}
    def total(l, p, r):
        return fixed + len(l) + len(r) + ((1 + len(p)) if p else 0)
    while total(lb, pb, rb) > seq and lb:
        over = total(lb, pb, rb) - seq
        lb, d = _trim_front_bytes(lb, over)
        dropped['left'] += d
    while total(lb, pb, rb) > seq and pb:
        need = total(lb, pb, rb) - seq
        take = min(need, len(pb))
        pb = pb[take:]
        dropped['pinyin'] += take
    while total(lb, pb, rb) > seq and rb:
        over = total(lb, pb, rb) - seq
        rb, d = _trim_front_bytes(rb, over)
        dropped['right'] += d
    if total(lb, pb, rb) > seq:
        raise ImeError('TARGET_TOO_LONG', 'target plus markers exceeds seq budget ' + str(seq))
    tokens = [BOS]
    if pb:
        tokens.append(FIM_PINYIN)
        tokens.extend([b + BYTE_OFFSET for b in pb])
    tokens.append(FIM_PREFIX)
    tokens.extend([b + BYTE_OFFSET for b in lb])
    tokens.append(FIM_SUFFIX)
    tokens.extend([b + BYTE_OFFSET for b in rb])
    tokens.append(FIM_MIDDLE)
    target_begin = len(tokens)
    tokens.extend([b + BYTE_OFFSET for b in tb])
    if include_eos:
        tokens.append(EOS)
    target_end = len(tokens)
    weights = [0.0] * len(tokens)
    for i in range(target_begin, target_end):
        weights[i] = 1.0
    meta = {
        'target_begin': target_begin, 'target_end': target_end,
        'target_tokens': list(tokens[target_begin:target_end]),
        'truncated': any(dropped.values()), 'dropped': dropped,
        'had_right': right != '', 'had_pinyin': pinyin != '',
        'restored_left': lb.decode('utf-8'), 'restored_pinyin': pb.decode('utf-8'),
        'restored_right': rb.decode('utf-8'), 'restored_target': tb.decode('utf-8'),
    }
    return tokens, weights, meta


def build_right_row(left, pinyin, candidate, right, seq):
    lb = left.encode('utf-8')
    pb = pinyin.encode('utf-8')
    cb = candidate.encode('utf-8')
    rb = right.encode('utf-8')
    if not rb:
        raise ImeError('EMPTY_RIGHT', 'right text is empty; right-conditional row not defined')
    fixed = 4 + len(cb) + len(rb)
    dropped = {'left': 0, 'pinyin': 0, 'right': 0}
    def total(l, p):
        return fixed + len(l) + ((1 + len(p)) if p else 0)
    while total(lb, pb) > seq and lb:
        over = total(lb, pb) - seq
        lb, d = _trim_front_bytes(lb, over)
        dropped['left'] += d
    while total(lb, pb) > seq and pb:
        need = total(lb, pb) - seq
        take = min(need, len(pb))
        pb = pb[take:]
        dropped['pinyin'] += take
    if total(lb, pb) > seq:
        raise ImeError('TARGET_TOO_LONG', 'right target plus condition exceeds seq budget ' + str(seq))
    tokens = [BOS]
    if pb:
        tokens.append(FIM_PINYIN)
        tokens.extend([b + BYTE_OFFSET for b in pb])
    tokens.append(FIM_PREFIX)
    tokens.extend([b + BYTE_OFFSET for b in lb])
    tokens.append(FIM_MIDDLE)
    tokens.extend([b + BYTE_OFFSET for b in cb])
    tokens.append(FIM_RIGHT)
    target_begin = len(tokens)
    tokens.extend([b + BYTE_OFFSET for b in rb])
    target_end = len(tokens)
    weights = [0.0] * len(tokens)
    for i in range(target_begin, target_end):
        weights[i] = 1.0
    meta = {
        'target_begin': target_begin, 'target_end': target_end,
        'target_tokens': list(tokens[target_begin:target_end]),
        'truncated': any(dropped.values()), 'dropped': dropped,
        'had_right': True, 'had_pinyin': pinyin != '',
        'restored_left': lb.decode('utf-8'), 'restored_pinyin': pb.decode('utf-8'),
        'restored_candidate': cb.decode('utf-8'), 'restored_right': rb.decode('utf-8'),
    }
    return tokens, weights, meta


def finalize_row(tokens, weights, meta, sample_id, task_id, group_id, candidate_index, seq):
    if len(tokens) != len(weights):
        raise ImeError('ROW_INCONSISTENT', 'tokens/weights length mismatch')
    if len(tokens) < 2 or len(tokens) > seq:
        raise ImeError('LENGTH_BUDGET', 'row length ' + str(len(tokens)) + ' outside 2..' + str(seq))
    for t in tokens:
        if not _is_int(t) or t < 0 or t >= VOCAB_SIZE:
            raise ImeError('ILLEGAL_TOKEN_ID', 'token outside vocabulary: ' + str(t))
        if MAX_BYTE_TOKEN < t < VOCAB_SIZE:
            raise ImeError('ILLEGAL_TOKEN_ID', 'reserved token id used: ' + str(t))
    if weights[0] != 0.0:
        raise ImeError('WEIGHT0', 'weight[0] must be 0')
    ones = []
    for i, w in enumerate(weights):
        if w not in (0.0, 1.0):
            raise ImeError('WEIGHT_VALUE', 'weights must be 0 or 1, got ' + str(w))
        if w == 1.0:
            ones.append(i)
    if not ones:
        raise ImeError('EMPTY_INTERVAL', 'no supervised positions')
    if ones != list(range(ones[0], ones[-1] + 1)):
        raise ImeError('NON_CONTIGUOUS_WEIGHTS', 'supervised interval is not contiguous')
    meta['weight_begin'] = ones[0]
    meta['weight_end'] = ones[-1] + 1
    return {'sample_id': sample_id, 'task_id': task_id, 'group_id': group_id, 'candidate_index': candidate_index, 'tokens': list(tokens), 'weights': list(weights), 'meta': meta}


def write_dataset(path, rows, template_sha, seq):
    seen = set()
    h = hashlib.sha256()
    body = bytearray()
    body.extend(MAGIC)
    body.extend(struct.pack('<IIII', ACCELERATOR, VOCAB_SIZE, seq, len(rows)))
    body.extend(bytes.fromhex(TOKENIZER_SHA))
    body.extend(bytes.fromhex(template_sha))
    for r in rows:
        sid = r['sample_id']
        if sid in seen:
            raise ImeError('DUPLICATE_SAMPLE', 'duplicate sample_id in dataset: ' + str(sid))
        seen.add(sid)
        toks = r['tokens']
        ws = r['weights']
        n = len(toks)
        body.extend(struct.pack('<5I', sid, r['task_id'], r['group_id'], r['candidate_index'], n))
        body.extend(struct.pack('<' + str(n) + 'H', *toks))
        body.extend(struct.pack('<' + str(n) + 'f', *ws))
    digest = hashlib.sha256(bytes(body)).digest()
    with open(path, 'wb') as f:
        f.write(bytes(body))
        f.write(digest)


def read_dataset(path):
    '''Reference reader used by verify/tests; see SUPERVISED.md.'''
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) < 8 + 16 + 64 + 32:
        raise ImeError('DATASET_TRUNCATED', path)
    if data[:8] != MAGIC:
        raise ImeError('DATASET_MAGIC', path)
    body = data[:-32]
    trailer = data[-32:]
    if hashlib.sha256(body).digest() != trailer:
        raise ImeError('DATASET_TRAILER_SHA_MISMATCH', path)
    acc, vocab, seq, count = struct.unpack_from('<IIII', data, 8)
    tok = data[24:56].hex()
    tpl = data[56:88].hex()
    pos = 88
    records = []
    for _ in range(count):
        sid, task, gid, ci, n = struct.unpack_from('<5I', data, pos)
        pos += 20
        toks = list(struct.unpack_from('<' + str(n) + 'H', data, pos))
        pos += 2 * n
        ws = list(struct.unpack_from('<' + str(n) + 'f', data, pos))
        pos += 4 * n
        records.append({'sample_id': sid, 'task_id': task, 'group_id': gid, 'candidate_index': ci, 'tokens': toks, 'weights': ws})
    if pos != len(data) - 32:
        raise ImeError('DATASET_TRAILING_BYTES', str(len(data) - 32 - pos))
    return {'accelerator': acc, 'vocab': vocab, 'seq': seq, 'count': count, 'tokenizer_sha256': tok, 'template_sha256': tpl, 'records': records, 'trailer_sha256': trailer.hex()}


def _read_jsonl(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
    except OSError as e:
        raise ImeError('FIXTURE_READ_ERROR', path + ': ' + str(e))
    out = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception as e:
            raise ImeError('FIXTURE_INVALID_JSON', path + ' line ' + str(line_no) + ': ' + str(e))
        out.append((line_no, obj))
    return out


def _rid_or_line(obj, line):
    if isinstance(obj, dict) and isinstance(obj.get('id'), str) and obj.get('id'):
        return obj['id']
    return 'line:' + str(line)


def validate_teacher(obj):
    if not isinstance(obj, dict):
        return None, 'INVALID_RECORD', 'record is not a JSON object'
    rid = obj.get('id')
    if not isinstance(rid, str) or not rid:
        return None, 'INVALID_ID', 'id must be a non-empty string'
    for k in ('task', 'left', 'pinyin', 'candidates', 'original_top1', 'family', 'split', 'category', 'teacher', 'source'):
        if k not in obj:
            return None, 'MISSING_FIELD', 'missing field ' + k
    if obj['task'] != 'ime_rank':
        return None, 'INVALID_TASK', 'task must be ime_rank'
    if not isinstance(obj['left'], str):
        return None, 'INVALID_FIELD_TYPE', 'left must be a string'
    right = obj.get('right', '')
    if right is None:
        right = ''
    if not isinstance(right, str):
        return None, 'INVALID_FIELD_TYPE', 'right must be a string'
    pinyin = obj['pinyin']
    if not isinstance(pinyin, str):
        return None, 'INVALID_FIELD_TYPE', 'pinyin must be a string'
    if not _valid_pinyin(pinyin):
        return None, 'INVALID_PINYIN', 'pinyin must contain only a-z'
    cands = obj['candidates']
    if not isinstance(cands, list):
        return None, 'INVALID_FIELD_TYPE', 'candidates must be a list'
    if not cands:
        return None, 'EMPTY_CANDIDATES', 'candidates is empty'
    for c in cands:
        if not isinstance(c, str) or not c:
            return None, 'EMPTY_CANDIDATE', 'candidate must be a non-empty string'
    if len(set(cands)) != len(cands):
        return None, 'DUPLICATE_CANDIDATE', 'duplicate candidate text'
    top1 = obj['original_top1']
    if not _is_int(top1):
        return None, 'INVALID_FIELD_TYPE', 'original_top1 must be an int'
    if top1 < 0 or top1 >= len(cands):
        return None, 'ORIGINAL_TOP1_OUT_OF_RANGE', 'original_top1 out of candidate range'
    if not isinstance(obj['family'], str) or not obj['family']:
        return None, 'INVALID_FAMILY', 'family must be a non-empty string'
    if obj['split'] not in ('train', 'dev', 'holdout'):
        return None, 'INVALID_SPLIT', 'split must be train, dev or holdout'
    if not isinstance(obj['category'], str) or not obj['category']:
        return None, 'INVALID_CATEGORY', 'category must be a non-empty string'
    if obj['source'] not in TEACHER_SOURCES:
        return None, 'INVALID_SOURCE', 'source must be one of ' + ','.join(TEACHER_SOURCES)
    ep = obj.get('external_priors')
    if ep is not None and not isinstance(ep, dict):
        return None, 'INVALID_EXTERNAL_PRIORS', 'external_priors must be an object when present'
    t = obj['teacher']
    if not isinstance(t, dict):
        return None, 'INVALID_TEACHER', 'teacher must be an object'
    action = t.get('action')
    if action not in ('KEEP', 'RERANK', 'ABSTAIN', 'NO_RECALL'):
        return None, 'INVALID_ACTION', 'action must be KEEP, RERANK, ABSTAIN or NO_RECALL'
    if action == 'NO_RECALL':
        if t.get('preferred') not in (None, []) or t.get('answer') is not None:
            return None, 'NO_RECALL_TARGET_MISMATCH', 'missing items must not be labeled as recalled'
        return None, 'NO_RECALL', 'teacher reports the correct candidate is missing; quarantined, never fabricated'
    preferred = t.get('preferred')
    if preferred is not None:
        if not isinstance(preferred, list):
            return None, 'INVALID_PREFERRED', 'preferred must be a list'
        for p in preferred:
            if not _is_int(p):
                return None, 'INVALID_PREFERRED', 'preferred entries must be ints'
            if p < 0 or p >= len(cands):
                return None, 'PREFERRED_OUT_OF_RANGE', 'preferred index out of candidate range'
        if len(set(preferred)) != len(preferred):
            return None, 'PREFERRED_DUPLICATE', 'preferred contains a duplicate index'
    answer = t.get('answer')
    if answer is not None:
        if not isinstance(answer, str):
            return None, 'INVALID_FIELD_TYPE', 'answer must be a string'
        if answer not in cands:
            return None, 'ANSWER_NOT_IN_CANDIDATES', 'answer text is not among the pre-given candidates'
    ranking = t.get('ranking')
    if ranking is not None:
        if not isinstance(ranking, list) or len(ranking) != len(cands) or not all(_is_int(x) for x in ranking) or sorted(ranking) != list(range(len(cands))):
            return None, 'INVALID_RANKING', 'ranking must be a permutation of candidate indices'
    if action == 'KEEP':
        if preferred is not None and preferred != [top1]:
            return None, 'KEEP_TARGET_MISMATCH', 'KEEP preferred must be absent or [original_top1]'
        if answer is not None and answer != cands[top1]:
            return None, 'KEEP_TARGET_MISMATCH', 'KEEP answer differs from original top1 candidate'
        kind = 'unique'
        acceptable = [top1]
        target_indices = [top1]
        norm_pref = None
    elif action == 'RERANK':
        if not preferred:
            return None, 'MISSING_TARGET', 'RERANK requires a non-empty preferred list'
        pref_texts = [cands[i] for i in preferred]
        if answer is not None and answer not in pref_texts:
            return None, 'ANSWER_NOT_PREFERRED', 'answer is not one of the preferred candidates'
        if len(preferred) == 1:
            kind = 'unique'
            acceptable = [preferred[0]]
        else:
            kind = 'tie'
            acceptable = sorted(preferred)
        target_indices = list(preferred)
        norm_pref = list(preferred)
    else:
        if preferred not in (None, []):
            return None, 'ABSTAIN_TARGET_MISMATCH', 'ABSTAIN must not carry preferred targets'
        if answer is not None:
            return None, 'ABSTAIN_TARGET_MISMATCH', 'ABSTAIN must not carry an answer'
        kind = 'insufficient'
        acceptable = []
        target_indices = []
        norm_pref = None
    rec = {
        'id': rid, 'task': 'ime_rank', 'left': obj['left'], 'right': right, 'pinyin': pinyin,
        'candidates': list(cands), 'original_top1': top1, 'family': obj['family'], 'split': obj['split'],
        'category': obj['category'], 'source': obj['source'], 'action': action, 'preferred': norm_pref,
        'answer': answer, 'ranking': ranking, 'evaluation_kind': kind, 'acceptable_indices': acceptable,
        'target_indices': target_indices,
        'had_right': ('right' in obj and isinstance(obj.get('right'), str) and obj.get('right') != ''),
        'right_field_present': ('right' in obj and obj.get('right') is not None),
        'external_priors': ep if ep is not None else None,
    }
    return rec, None, None


def _provenance_report(records):
    counts = {'synthetic_simulated_teacher': 0, 'rule_label': 0, 'teacher_label': 0, 'text_derived_label': 0}
    for r in records:
        counts[PROVENANCE_BUCKET[r['source']]] += 1
    return {
        'counts_on_kept_records': counts,
        'synthetic_simulated_teacher': counts['synthetic_simulated_teacher'],
        'rule_label': counts['rule_label'],
        'teacher_label': counts['teacher_label'],
        'real_text_derived_labels': counts['text_derived_label'],
        'real_teacher_experiment_labels': counts['teacher_label'],
        'note': 'synthetic-fixture records are simulated teacher behavior for pipeline self-tests. They are NOT real teacher-API experiments and NOT real-text-derived labels. text-derived / rule-label / offline-teacher sources are counted separately and are all zero in the bundled fixtures.',
    }


def load_teacher(path):
    data = _read_jsonl(path)
    quarantined = []
    active = []
    for line_no, obj in data:
        rec, reason, detail = validate_teacher(obj)
        if rec is None:
            quarantined.append({'id': _rid_or_line(obj, line_no), 'reason': reason, 'detail': detail,
                                'split': obj.get('split') if isinstance(obj, dict) else None})
        else:
            active.append(rec)
    fam_splits = {}
    for rec in active:
        fam_splits.setdefault(rec['family'], set()).add(rec['split'])
    conflicted = {f for f in fam_splits if len(fam_splits[f]) > 1}
    stage = []
    for rec in active:
        if rec['family'] in conflicted:
            quarantined.append({'id': rec['id'], 'reason': 'FAMILY_SPLIT_CONFLICT', 'detail': 'family ' + rec['family'] + ' declared in multiple splits: ' + ','.join(sorted(fam_splits[rec['family']]))})
        else:
            stage.append(rec)
    seen_ids = set()
    unique = []
    for rec in stage:
        if rec['id'] in seen_ids:
            quarantined.append({'id': rec['id'], 'reason': 'DUPLICATE_ID', 'detail': 'id already used by an earlier active record'})
        else:
            seen_ids.add(rec['id'])
            unique.append(rec)
    content_groups = {}
    content_order = []
    for rec in unique:
        key = (rec['left'], rec['right'], rec['pinyin'], tuple(rec['candidates']), rec['original_top1'])
        if key not in content_groups:
            content_groups[key] = []
            content_order.append(key)
        content_groups[key].append(rec)
    def label_key(rec):
        return (rec['action'], tuple(rec['preferred']) if rec['preferred'] is not None else None, rec['answer'], tuple(rec['ranking']) if rec['ranking'] is not None else None)
    kept = []
    dropped = []
    for key in content_order:
        grp = content_groups[key]
        labels = {label_key(r) for r in grp}
        if len(labels) > 1:
            ids = ','.join(sorted(r['id'] for r in grp))
            for r in grp:
                quarantined.append({'id': r['id'], 'reason': 'CONFLICTING_TEACHER_LABEL', 'detail': 'same content with different labels: ' + ids})
            continue
        first = grp[0]
        kept.append(first)
        for r in grp[1:]:
            if r['family'] == first['family'] and r['split'] == first['split']:
                dropped.append({'id': r['id'], 'reason': 'DUPLICATE_SAME_FAMILY', 'detail': 'duplicate of ' + first['id']})
            else:
                quarantined.append({'id': r['id'], 'reason': 'DUPLICATE_LEAKAGE', 'detail': 'duplicates content of ' + first['id'] + ' across family/split (held-out leakage blocked)'})
    kept_by_split = {'train': [], 'dev': [], 'holdout': []}
    for rec in kept:
        kept_by_split[rec['split']].append(rec)
    kept_family_splits = {}
    for rec in kept:
        kept_family_splits[rec['family']] = rec['split']
    report = {
        'schema': 'argo-pt-ime-teacher-import-report-v1',
        'generator': VERSION,
        'fixture': {'path': path, 'sha256': sha256_file(path)},
        'schema_version': 'teacher-v1',
        'total_records': len(data),
        'kept_count': len(kept),
        'kept_by_split': {k: [r['id'] for r in v] for k, v in kept_by_split.items()},
        'dropped_count': len(dropped),
        'dropped': dropped,
        'quarantined_count': len(quarantined),
        'quarantined': quarantined,
        'family_splits': kept_family_splits,
        'provenance': _provenance_report(kept),
        'kind_counts': {'unique': sum(1 for r in kept if r['evaluation_kind'] == 'unique'), 'tie': sum(1 for r in kept if r['evaluation_kind'] == 'tie'), 'insufficient': sum(1 for r in kept if r['evaluation_kind'] == 'insufficient')},
        'ties': [r['id'] for r in kept if r['evaluation_kind'] == 'tie'],
        'insufficient': [r['id'] for r in kept if r['evaluation_kind'] == 'insufficient'],
        'no_recall': [q['id'] for q in quarantined if q['reason'] == 'NO_RECALL'],
        'candidate_recall_note': 'NO_RECALL is quarantined. Holdout recall includes only known unique, tied and missing groups.',
        'dedup_policy': 'content key = (left, right, pinyin, candidates, original_top1); first occurrence wins; same label+same family+same split -> dropped DUPLICATE_SAME_FAMILY; same label across family/split -> quarantined DUPLICATE_LEAKAGE; differing labels -> all quarantined CONFLICTING_TEACHER_LABEL; events are detected BEFORE any family/sample derivation.',
        'split_policy': 'family split is declared in fixtures (pre-registered) and checked for consistency; all records of a family must share one split, otherwise the whole family is quarantined FAMILY_SPLIT_CONFLICT.',
    }
    return {'report': report, 'kept_by_split': kept_by_split}



def validate_fim(obj):
    if not isinstance(obj, dict):
        return None, 'INVALID_RECORD', 'record is not a JSON object'
    rid = obj.get('id')
    if not isinstance(rid, str) or not rid:
        return None, 'INVALID_ID', 'id must be a non-empty string'
    if 'task' in obj and obj['task'] != 'fim':
        return None, 'INVALID_TASK', 'task must be fim'
    if 'middle' not in obj:
        return None, 'MISSING_MIDDLE', 'FIM record has no middle target; missing right is NOT the same as missing middle'
    for k in ('family', 'split', 'source'):
        if k not in obj:
            return None, 'MISSING_FIELD', 'missing field ' + k
    left = obj.get('left', '')
    if left is None:
        left = ''
    right = obj.get('right', '')
    if right is None:
        right = ''
    pinyin = obj.get('pinyin', '')
    if pinyin is None:
        pinyin = ''
    middle = obj['middle']
    for name, val in (('left', left), ('right', right), ('pinyin', pinyin), ('middle', middle)):
        if not isinstance(val, str):
            return None, 'INVALID_FIELD_TYPE', name + ' must be a string'
    if not _valid_pinyin(pinyin):
        return None, 'INVALID_PINYIN', 'pinyin must contain only a-z'
    if middle == '':
        return None, 'EMPTY_MIDDLE', 'FIM middle target is empty'
    if not isinstance(obj['family'], str) or not obj['family']:
        return None, 'INVALID_FAMILY', 'family must be a non-empty string'
    if obj['split'] not in ('train', 'dev'):
        return None, 'INVALID_SPLIT', 'FIM split must be train or dev (holdout is reserved for IME scoring groups)'
    if obj['source'] not in TEACHER_SOURCES:
        return None, 'INVALID_SOURCE', 'source must be one of ' + ','.join(TEACHER_SOURCES)
    rec = {
        'id': rid, 'task': 'fim', 'left': left, 'right': right, 'pinyin': pinyin, 'middle': middle,
        'family': obj['family'], 'split': obj['split'], 'source': obj['source'],
        'had_right': right != '', 'right_field_present': ('right' in obj and obj.get('right') is not None),
    }
    return rec, None, None


def load_fim(path):
    data = _read_jsonl(path)
    quarantined = []
    active = []
    for line_no, obj in data:
        rec, reason, detail = validate_fim(obj)
        if rec is None:
            quarantined.append({'id': _rid_or_line(obj, line_no), 'reason': reason, 'detail': detail})
        else:
            active.append(rec)
    fam_splits = {}
    for rec in active:
        fam_splits.setdefault(rec['family'], set()).add(rec['split'])
    conflicted = {f for f in fam_splits if len(fam_splits[f]) > 1}
    stage = []
    for rec in active:
        if rec['family'] in conflicted:
            quarantined.append({'id': rec['id'], 'reason': 'FAMILY_SPLIT_CONFLICT', 'detail': 'family ' + rec['family'] + ' declared in multiple splits'})
        else:
            stage.append(rec)
    seen_ids = set()
    unique = []
    for rec in stage:
        if rec['id'] in seen_ids:
            quarantined.append({'id': rec['id'], 'reason': 'DUPLICATE_ID', 'detail': 'id already used by an earlier active record'})
        else:
            seen_ids.add(rec['id'])
            unique.append(rec)
    cond_groups = {}
    cond_order = []
    for rec in unique:
        key = (rec['left'], rec['right'], rec['pinyin'])
        if key not in cond_groups:
            cond_groups[key] = []
            cond_order.append(key)
        cond_groups[key].append(rec)
    kept = []
    dropped = []
    for key in cond_order:
        grp = cond_groups[key]
        middles = {r['middle'] for r in grp}
        if len(middles) > 1:
            ids = ','.join(sorted(r['id'] for r in grp))
            for r in grp:
                quarantined.append({'id': r['id'], 'reason': 'CONFLICTING_FIM_LABEL', 'detail': 'same FIM condition with different middle targets: ' + ids})
            continue
        first = grp[0]
        kept.append(first)
        for r in grp[1:]:
            if r['family'] == first['family'] and r['split'] == first['split']:
                dropped.append({'id': r['id'], 'reason': 'DUPLICATE_SAME_FAMILY', 'detail': 'duplicate of ' + first['id']})
            else:
                quarantined.append({'id': r['id'], 'reason': 'DUPLICATE_LEAKAGE', 'detail': 'duplicates FIM content of ' + first['id'] + ' across family/split'})
    kept_by_split = {'train': [], 'dev': []}
    for rec in kept:
        kept_by_split[rec['split']].append(rec)
    report = {
        'schema': 'argo-pt-ime-fim-report-v1',
        'generator': VERSION,
        'fixture': {'path': path, 'sha256': sha256_file(path)},
        'total_records': len(data),
        'kept_by_split': {k: [r['id'] for r in v] for k, v in kept_by_split.items()},
        'dropped': dropped,
        'quarantined': quarantined,
        'provenance': _provenance_report(kept),
        'right_policy': 'right is optional; missing/null/empty right is treated as an empty suffix and restores to the empty string. Missing middle is NOT silently fixed: it is quarantined MISSING_MIDDLE. Empty middle is quarantined EMPTY_MIDDLE.',
        'target_policy': 'only middle bytes and the agreed end marker EOS are supervised (weight 1); left, pinyin and right are condition (weight 0). When over budget, condition is trimmed from the FRONT in order left, pinyin, right at UTF-8 codepoint boundaries; the target is never trimmed.',
    }
    return {'report': report, 'kept_by_split': kept_by_split}


def compile_sft(records, split, seq, start_group_id):
    rows = []
    meta_rows = []
    groups = []
    quarantined = []
    gid = start_group_id
    for rec in records:
        if rec['split'] != split or rec['action'] not in ('KEEP', 'RERANK'):
            continue
        built = []
        failed = None
        for idx in rec['target_indices']:
            try:
                tokens, weights, meta = build_fim_row(rec['left'], rec['pinyin'], rec['right'], rec['candidates'][idx], True, seq)
            except ImeError as e:
                failed = (idx, e.code)
                break
            built.append((idx, tokens, weights, meta))
        if failed is not None:
            quarantined.append({'id': rec['id'], 'reason': failed[1], 'detail': 'SFT target index ' + str(failed[0]) + ' cannot fit the seq budget; whole record skipped from training'})
            continue
        if not built:
            continue
        g = {'group_id': gid, 'record_id': rec['id'], 'task': 'sft', 'task_id': TASK_SFT, 'family': rec['family'], 'split': split, 'targets': [b[0] for b in built], 'acceptable_indices': rec['acceptable_indices'], 'evaluation_kind': rec['evaluation_kind']}
        for idx, tokens, weights, meta in built:
            rc = finalize_row(tokens, weights, meta, len(rows), TASK_SFT, gid, idx, seq)
            m = {
                'sample_id': rc['sample_id'], 'task': 'sft', 'task_id': TASK_SFT, 'group_id': gid, 'candidate_index': idx,
                'record_id': rec['id'], 'family': rec['family'], 'split': split, 'category': rec['category'], 'source': rec['source'],
                'label_action': rec['action'], 'label_preferred': rec['preferred'], 'acceptable_indices': rec['acceptable_indices'], 'evaluation_kind': rec['evaluation_kind'],
                'target_index': idx, 'target_text': rec['candidates'][idx], 'target_tokens': meta['target_tokens'],
                'target_begin': meta['target_begin'], 'target_end': meta['target_end'], 'weight_begin': meta['weight_begin'], 'weight_end': meta['weight_end'],
                'tokens_count': len(rc['tokens']), 'had_right': rec['had_right'], 'truncated': meta['truncated'], 'dropped': meta['dropped'],
                'had_pinyin': meta['had_pinyin'], 'restored_left': meta['restored_left'], 'restored_right': meta['restored_right'],
            }
            rows.append(rc)
            meta_rows.append(m)
        groups.append(g)
        gid += 1
    return rows, meta_rows, groups, gid, quarantined


def compile_fim(records, split, seq, start_group_id, start_sample_id=0):
    rows = []
    meta_rows = []
    groups = []
    quarantined = []
    truncations = []
    gid = start_group_id
    for rec in records:
        if rec['split'] != split:
            continue
        try:
            tokens, weights, meta = build_fim_row(rec['left'], rec['pinyin'], rec['right'], rec['middle'], True, seq)
        except ImeError as e:
            quarantined.append({'id': rec['id'], 'reason': e.code, 'detail': e.message + '; FIM record skipped from training'})
            continue
        rc = finalize_row(tokens, weights, meta, start_sample_id + len(rows), TASK_FIM, gid, 0, seq)
        m = {
            'sample_id': rc['sample_id'], 'task': 'fim', 'task_id': TASK_FIM, 'group_id': gid, 'candidate_index': 0,
            'record_id': rec['id'], 'family': rec['family'], 'split': split, 'category': 'fim', 'source': rec['source'],
            'label_action': 'FIM', 'label_preferred': None, 'acceptable_indices': [], 'evaluation_kind': None,
            'target_index': None, 'target_text': rec['middle'], 'target_tokens': meta['target_tokens'],
            'target_begin': meta['target_begin'], 'target_end': meta['target_end'], 'weight_begin': meta['weight_begin'], 'weight_end': meta['weight_end'],
            'tokens_count': len(rc['tokens']), 'had_right': rec['had_right'], 'truncated': meta['truncated'], 'dropped': meta['dropped'],
            'had_pinyin': meta['had_pinyin'], 'restored_left': meta['restored_left'], 'restored_right': meta['restored_right'],
        }
        rows.append(rc)
        meta_rows.append(m)
        groups.append({'group_id': gid, 'record_id': rec['id'], 'task': 'fim', 'task_id': TASK_FIM, 'family': rec['family'], 'split': split, 'targets': [0]})
        if meta['truncated']:
            truncations.append({'split': split, 'id': rec['id'], 'dropped': meta['dropped']})
        gid += 1
    return rows, meta_rows, groups, gid, quarantined, truncations


def compile_score(records, seq):
    rows = []
    meta_rows = []
    right_rows = []
    right_meta = []
    groups = []
    gid = 0
    sid = 0
    rsid = 0
    for rec in records:
        gm = {
            'group_id': gid, 'record_id': rec['id'], 'family': rec['family'], 'split': rec['split'], 'category': rec['category'],
            'left': rec['left'], 'right': rec['right'], 'pinyin': rec['pinyin'], 'had_right': rec['had_right'],
            'candidates': rec['candidates'], 'original_top1': rec['original_top1'], 'original_top1_text': rec['candidates'][rec['original_top1']],
            'evaluation_kind': rec['evaluation_kind'], 'acceptable_indices': rec['acceptable_indices'],
            'acceptable_texts': [rec['candidates'][i] for i in rec['acceptable_indices']],
            'original_correct': rec['original_top1'] in rec['acceptable_indices'],
            'label_action': rec['action'], 'label_preferred': rec['preferred'], 'source': rec['source'],
            'candidate_rows': [], 'right_rows': [], 'skipped_candidates': [], 'skipped_right_candidates': [],
            'right_unscored_reason': None, 'external_priors': rec['external_priors'],
            'context_chars': len(rec['left']) + len(rec['right']), 'context_bytes': len(rec['left'].encode('utf-8')) + len(rec['right'].encode('utf-8')),
        }
        longest = max(len(text.encode('utf-8')) for text in rec['candidates'])
        for idx, text in enumerate(rec['candidates']):
            budget = seq - longest + len(text.encode('utf-8'))
            try:
                tokens, weights, meta = build_fim_row(rec['left'], rec['pinyin'], rec['right'], text, False, budget)
            except ImeError as e:
                gm['skipped_candidates'].append({'candidate_index': idx, 'candidate_id': rec['id'] + '#' + str(idx), 'reason': e.code})
                continue
            rc = finalize_row(tokens, weights, meta, sid, TASK_SCORE, gid, idx, seq)
            m = {
                'sample_id': sid, 'kind': 'candidate', 'protocol': 'candidate_fim', 'group_id': gid, 'record_id': rec['id'],
                'candidate_index': idx, 'candidate_id': rec['id'] + '#' + str(idx), 'target_text': text,
                'target_tokens': meta['target_tokens'], 'target_token_count': len(meta['target_tokens']),
                'target_begin': meta['target_begin'], 'target_end': meta['target_end'], 'weight_begin': meta['weight_begin'], 'weight_end': meta['weight_end'],
                'tokens_count': len(rc['tokens']), 'prompt_token_count': meta['target_begin'],
                'truncated': meta['truncated'], 'dropped': meta['dropped'], 'had_pinyin': meta['had_pinyin'], 'had_right': rec['had_right'],
                'restored_left': meta['restored_left'], 'restored_right': meta['restored_right'],
            }
            rows.append(rc)
            meta_rows.append(m)
            gm['candidate_rows'].append(sid)
            sid += 1
        if not rec['right']:
            gm['right_unscored_reason'] = 'empty_right'
        else:
            for idx, text in enumerate(rec['candidates']):
                try:
                    tokens, weights, meta = build_right_row(rec['left'], rec['pinyin'], text, rec['right'], seq - longest + len(text.encode('utf-8')))
                except ImeError as e:
                    gm['skipped_right_candidates'].append({'candidate_index': idx, 'candidate_id': rec['id'] + '#' + str(idx), 'reason': e.code})
                    continue
                rc = finalize_row(tokens, weights, meta, rsid, TASK_SCORE, gid, idx, seq)
                m = {
                    'sample_id': rsid, 'kind': 'right', 'protocol': 'candidate_then_right', 'group_id': gid, 'record_id': rec['id'],
                    'candidate_index': idx, 'candidate_id': rec['id'] + '#' + str(idx), 'target_text': rec['right'],
                    'target_tokens': meta['target_tokens'], 'target_token_count': len(meta['target_tokens']),
                    'target_begin': meta['target_begin'], 'target_end': meta['target_end'], 'weight_begin': meta['weight_begin'], 'weight_end': meta['weight_end'],
                    'tokens_count': len(rc['tokens']), 'prompt_token_count': meta['target_begin'],
                    'truncated': meta['truncated'], 'dropped': meta['dropped'], 'had_pinyin': meta['had_pinyin'], 'had_right': True,
                    'restored_left': meta['restored_left'], 'restored_candidate': meta['restored_candidate'],
                }
                right_rows.append(rc)
                right_meta.append(m)
                gm['right_rows'].append(rsid)
                rsid += 1
            if not gm['right_rows']:
                gm['right_unscored_reason'] = 'target_too_long'
        groups.append(gm)
        gid += 1
    return rows, meta_rows, right_rows, right_meta, groups


def _dataset_summary(path, rows):
    task_counts = {}
    for r in rows:
        task_counts[str(r['task_id'])] = task_counts.get(str(r['task_id']), 0) + 1
    return {'file': os.path.basename(path), 'bytes': os.path.getsize(path), 'sha256': sha256_file(path), 'rows': len(rows), 'task_counts': task_counts}


def _score_manifest(split, score_info, right_info, rows_meta, right_meta, groups, seq):
    return {
        'schema': 'argo-pt-ime-score-manifest-v1',
        'generator': VERSION,
        'split': split,
        'synthetic': True,
        'tokenizer': {'descriptor': TOKENIZER_DESC, 'sha256': TOKENIZER_SHA},
        'template': {'descriptor': TRAIN_TEMPLATE_DESC, 'sha256': TRAIN_TEMPLATE_SHA},
        'right_template': {'descriptor': RIGHT_TEMPLATE_DESC, 'sha256': RIGHT_TEMPLATE_SHA},
        'vocab': VOCAB_SIZE,
        'seq': seq,
        'score': {'file': score_info['file'], 'sha256': score_info['sha256'], 'rows': len(rows_meta)},
        'right': {'file': right_info['file'], 'sha256': right_info['sha256'], 'rows': len(right_meta)},
        'protocols': {
            'candidate_fim': 'tokens = BOS [FIM_PINYIN pinyin] FIM_PREFIX left FIM_SUFFIX right FIM_MIDDLE candidate; fixed FIM condition; target = candidate bytes only (weight 1 from target_begin to end); NO EOS; right text is condition, candidate mean is the ranking score.',
            'candidate_then_right': 'tokens = BOS [FIM_PINYIN pinyin] FIM_PREFIX left FIM_MIDDLE candidate FIM_RIGHT right; target = right bytes only; right-conditional diagnostic score kept in score_right.pt/right_rows and NEVER mixed into candidate ranking.',
        },
        'eos_policy': 'scoring excludes EOS: candidate and right targets contain only byte tokens (ids 8..263); target_tokens with EOS or reserved ids are rejected by evaluate.',
        'tie_policy': 'ranking = mean logp descending, ties broken by candidate_index ascending. mean is recomputed from the per-token logp array as fsum(logp)/count.',
        'stable_candidate_id': 'record_id + # + candidate_index (candidate_index is the 0-based original candidate index)',
        'external_priors_policy': 'external_priors are reported verbatim per group and are never used in mean, ranking, calibration or thresholding; model scores are kept separate from frequency priors.',
        'threshold_policy': 'keep/rerank threshold must be calibrated on dev only (evaluate --dev-manifest/--dev-scores); holdout is never used to choose the threshold.',
        'rows': rows_meta,
        'right_rows': right_meta,
        'groups': groups,
    }


def ensure_new_outdir(outdir):
    if os.path.exists(outdir):
        if not os.path.isdir(outdir):
            raise ImeError('OUTDIR_NOT_DIRECTORY', outdir)
        if os.listdir(outdir):
            raise ImeError('OUTDIR_NOT_EMPTY', 'requires a new or empty directory: ' + outdir)
    else:
        os.makedirs(outdir)


def check_partitions(teacher, fim, compiled):
    # Source labels are not enough: variable target lengths and trimming can alias two prompts.
    seen = {}
    def claim(kind, key, split):
        prev = seen.setdefault((kind, key), split)
        if prev != split:
            raise ImeError('SPLIT_LEAKAGE', kind + ' shared by ' + prev + ' and ' + split)
    for split, rows in compiled.items():
        for r in teacher.get(split, []) + fim.get(split, []):
            claim('family', r['family'], split)
            claim('record', r['id'], split)
            claim('source context', (r['left'], r['pinyin'], r['right']), split)
        for r in rows:
            claim('compiled prefix', tuple(r['tokens'][:r['weights'].index(1.0)]), split)
    return {key: sum(k == key for k, _ in seen) for key in sorted({k for k, _ in seen})}


def prepare(args):
    outdir = args.outdir
    seq = args.seq
    if seq < 16 or seq > 2048:
        raise ImeError('INVALID_SEQ', 'seq must be in 16..2048')
    teacher_path = args.teacher_fixtures if args.teacher_fixtures else 'Argo/tests/pt_ime_fixtures.jsonl'
    fim_path = args.fim_fixtures if args.fim_fixtures else 'Argo/tests/pt_ime_fim_fixtures.jsonl'
    ensure_new_outdir(outdir)
    tr = load_teacher(teacher_path)
    fr = load_fim(fim_path)
    teacher_report = tr['report']
    fim_report = fr['report']
    kept = tr['kept_by_split']
    fim_kept = fr['kept_by_split']
    train_sft_rows, train_sft_meta, train_sft_groups, gid, sft_q = compile_sft(kept['train'], 'train', seq, 0)
    train_fim_rows, train_fim_meta, train_fim_groups, gid, fim_q, fim_trunc = compile_fim(fim_kept['train'], 'train', seq, gid, len(train_sft_rows))
    # Deterministic round-robin: a short run must exercise both tasks.
    paired = [(rows[i], meta[i]) for i in range(max(len(train_sft_rows), len(train_fim_rows)))
              for rows, meta in ((train_sft_rows, train_sft_meta), (train_fim_rows, train_fim_meta)) if i < len(rows)]
    train_rows, train_meta = [], []
    for sid, (row, meta) in enumerate(paired):
        row['sample_id'] = meta['sample_id'] = sid
        train_rows.append(row)
        train_meta.append(meta)
    train_groups = train_sft_groups + train_fim_groups
    dev_sft_rows, dev_sft_meta, dev_sft_groups, dgid, dev_sft_q = compile_sft(kept['dev'], 'dev', seq, 0)
    dev_fim_rows, dev_fim_meta, dev_fim_groups, dgid, dev_fim_q, dev_fim_trunc = compile_fim(fim_kept['dev'], 'dev', seq, dgid, len(dev_sft_rows))
    dev_rows = dev_sft_rows + dev_fim_rows
    dev_meta = dev_sft_meta + dev_fim_meta
    dev_groups = dev_sft_groups + dev_fim_groups
    score_rows, score_meta, right_rows, right_meta, score_groups = compile_score(kept['holdout'], seq)
    dev_score_rows, dev_score_meta, dev_right_rows, dev_right_meta, dev_score_groups = compile_score(kept['dev'], seq)
    checked = check_partitions(kept, fim_kept, {'train': train_rows, 'dev': dev_rows + dev_score_rows, 'holdout': score_rows})
    if not train_rows or not dev_rows or not score_rows:
        raise ImeError('EMPTY_DATASET', 'train/dev/score datasets must all be non-empty')
    train_path = os.path.join(outdir, 'train.pt')
    dev_path = os.path.join(outdir, 'dev.pt')
    score_path = os.path.join(outdir, 'score.pt')
    right_path = os.path.join(outdir, 'score_right.pt')
    dev_score_path = os.path.join(outdir, 'score_dev.pt')
    dev_right_path = os.path.join(outdir, 'score_dev_right.pt')
    write_dataset(train_path, train_rows, TRAIN_TEMPLATE_SHA, seq)
    write_dataset(dev_path, dev_rows, TRAIN_TEMPLATE_SHA, seq)
    write_dataset(score_path, score_rows, TRAIN_TEMPLATE_SHA, seq)
    write_dataset(right_path, right_rows, RIGHT_TEMPLATE_SHA, seq)
    write_dataset(dev_score_path, dev_score_rows, TRAIN_TEMPLATE_SHA, seq)
    write_dataset(dev_right_path, dev_right_rows, RIGHT_TEMPLATE_SHA, seq)
    teacher_report['compile_quarantined'] = sft_q
    fim_report['compile_quarantined'] = fim_q + dev_fim_q
    fim_report['truncations'] = fim_trunc + dev_fim_trunc
    fim_report['family_splits'] = {}
    for rec in fim_kept['train'] + fim_kept['dev']:
        fim_report['family_splits'][rec['family']] = rec['split']
    if sft_q:
        teacher_report['quarantined'] = teacher_report['quarantined'] + [{'id': q['id'], 'reason': q['reason'], 'detail': q['detail']} for q in sft_q]
        teacher_report['quarantined_count'] = len(teacher_report['quarantined'])
    train_fam = {}
    dev_fam = {}
    hold_fam = {}
    for rec in kept['train']:
        train_fam[rec['family']] = rec['split']
    for rec in kept['dev']:
        dev_fam[rec['family']] = rec['split']
    for rec in kept['holdout']:
        hold_fam[rec['family']] = rec['split']
    families = {}
    for fam, split, src in [(f, 'train', train_fam) for f in train_fam] + [(f, 'dev', dev_fam) for f in dev_fam] + [(f, 'holdout', hold_fam) for f in hold_fam]:
        families[fam] = {'split': split, 'records': [r['id'] for r in kept[split] if r['family'] == fam], 'count': sum(1 for r in kept[split] if r['family'] == fam)}
    split_report = {
        'cross_task_disjoint_keys': checked,
        'schema': 'argo-pt-ime-split-report-v1',
        'generator': VERSION,
        'policy': 'pre-registered family split declared in fixtures; no random sample split. Strictly separate: selftest fixtures (separate files, never read by default prepare), train, dev, holdout.',
        'families': families,
        'train_families': sorted(train_fam.keys()),
        'dev_families': sorted(dev_fam.keys()),
        'holdout_families': sorted(hold_fam.keys()),
        'counts': {'train_groups': len(kept['train']), 'dev_groups': len(kept['dev']), 'holdout_groups': len(kept['holdout']), 'train_rows': len(train_rows), 'dev_rows': len(dev_rows), 'score_candidate_rows': len(score_rows), 'score_right_rows': len(right_rows), 'dev_score_candidate_rows': len(dev_score_rows), 'dev_score_right_rows': len(dev_right_rows)},
        'checks': {
            'families_disjoint': (not (set(train_fam) & set(dev_fam))) and (not (set(train_fam) & set(hold_fam))) and (not (set(dev_fam) & set(hold_fam))),
            'no_holdout_in_train': not (set(train_fam) & set(hold_fam)),
            'no_holdout_in_dev': not (set(dev_fam) & set(hold_fam)),
            'selftest_fixtures_passed_explicitly': teacher_path != 'Argo/tests/pt_ime_fixtures.jsonl',
        },
        'selftest_isolation': 'selftest/ directory fixtures live in separate files (pt_ime_selftest_teacher.jsonl / pt_ime_selftest_fim.jsonl) and are only passed explicitly by pt_ime_selftest.py into its own output directory.',
    }
    teacher_report_path = os.path.join(outdir, 'teacher_import_report.json')
    split_report_path = os.path.join(outdir, 'split_report.json')
    fim_report_path = os.path.join(outdir, 'fim_report.json')
    write_json(teacher_report_path, teacher_report)
    write_json(split_report_path, split_report)
    write_json(fim_report_path, fim_report)
    train_info = _dataset_summary(train_path, train_rows)
    dev_info = _dataset_summary(dev_path, dev_rows)
    score_info = _dataset_summary(score_path, score_rows)
    right_info = _dataset_summary(right_path, right_rows)
    dev_score_info = _dataset_summary(dev_score_path, dev_score_rows)
    dev_right_info = _dataset_summary(dev_right_path, dev_right_rows)
    train_manifest = {'schema': 'argo-pt-ime-training-manifest-v1', 'generator': VERSION, 'split': 'train', 'synthetic': True, 'artifact': train_info, 'tokenizer': {'descriptor': TOKENIZER_DESC, 'sha256': TOKENIZER_SHA}, 'template': {'descriptor': TRAIN_TEMPLATE_DESC, 'sha256': TRAIN_TEMPLATE_SHA}, 'rows': train_meta, 'groups': train_groups, 'policy': 'SFT rows (task_id 1) supervise the discretely labelled candidate + EOS; FIM rows (task_id 2) supervise middle + EOS; prompt positions have weight 0; holdout records never appear in train/dev.'}
    dev_manifest = {'schema': 'argo-pt-ime-training-manifest-v1', 'generator': VERSION, 'split': 'dev', 'synthetic': True, 'artifact': dev_info, 'tokenizer': {'descriptor': TOKENIZER_DESC, 'sha256': TOKENIZER_SHA}, 'template': {'descriptor': TRAIN_TEMPLATE_DESC, 'sha256': TRAIN_TEMPLATE_SHA}, 'rows': dev_meta, 'groups': dev_groups, 'policy': 'dev rows are for threshold calibration and development only; never included in train.pt.'}
    score_manifest = _score_manifest('holdout', score_info, right_info, score_meta, right_meta, score_groups, seq)
    dev_score_manifest = _score_manifest('dev', dev_score_info, dev_right_info, dev_score_meta, dev_right_meta, dev_score_groups, seq)
    for sm in (score_manifest, dev_score_manifest):
        sm['not_recalled'] = sorted({q['id'] for q in teacher_report['quarantined']
                                     if q['reason'] == 'NO_RECALL' and q['split'] == sm['split']})
    train_manifest_path = os.path.join(outdir, 'train_manifest.json')
    dev_manifest_path = os.path.join(outdir, 'dev_manifest.json')
    score_manifest_path = os.path.join(outdir, 'score_manifest.json')
    dev_score_manifest_path = os.path.join(outdir, 'score_dev_manifest.json')
    write_json(train_manifest_path, train_manifest)
    write_json(dev_manifest_path, dev_manifest)
    write_json(score_manifest_path, score_manifest)
    write_json(dev_score_manifest_path, dev_score_manifest)
    artifacts = []
    for name, info, rows in (('train.pt', train_info, train_rows), ('dev.pt', dev_info, dev_rows), ('score.pt', score_info, score_rows), ('score_right.pt', right_info, right_rows), ('score_dev.pt', dev_score_info, dev_score_rows), ('score_dev_right.pt', dev_right_info, dev_right_rows)):
        records = globals()['read_dataset'](os.path.join(outdir, name))
        artifacts.append({'name': name, 'bytes': info['bytes'], 'sha256': info['sha256'], 'rows': info['rows'], 'task_counts': info['task_counts'], 'vocab': records['vocab'], 'seq': records['seq'], 'record_count': records['count'], 'tokenizer_sha256': records['tokenizer_sha256'], 'template_sha256': records['template_sha256']})
    inventory_names = ['teacher_import_report.json', 'split_report.json', 'fim_report.json', 'train_manifest.json', 'dev_manifest.json', 'score_manifest.json', 'score_dev_manifest.json']
    inventory = []
    for name in inventory_names:
        p = os.path.join(outdir, name)
        inventory.append({'name': name, 'bytes': os.path.getsize(p), 'sha256': sha256_file(p)})
    manifest = {
        'schema': 'argo-pt-ime-manifest-v1',
        'generator': VERSION,
        'synthetic': True,
        'vocab': VOCAB_SIZE,
        'seq': seq,
        'special_tokens': TOKENIZER_DESC['special'],
        'byte_offset': BYTE_OFFSET,
        'byte_count': BYTE_COUNT,
        'tokenizer': {'descriptor': TOKENIZER_DESC, 'sha256': TOKENIZER_SHA},
        'template': {'descriptor': TRAIN_TEMPLATE_DESC, 'sha256': TRAIN_TEMPLATE_SHA},
        'right_template': {'descriptor': RIGHT_TEMPLATE_DESC, 'sha256': RIGHT_TEMPLATE_SHA},
        'fixtures': {'teacher': {'path': teacher_path, 'sha256': sha256_file(teacher_path)}, 'fim': {'path': fim_path, 'sha256': sha256_file(fim_path)}},
        'artifacts': artifacts,
        'inventory': inventory,
        'read_only_manifests': ['manifest.json', 'score_manifest.json', 'score_dev_manifest.json', 'train_manifest.json', 'dev_manifest.json'],
        'verify_policy': 'manifest.json and the sub-manifests are read-only inputs. python -B Argo/tests/pt_ime.py verify OUTDIR recomputes bytes/sha256 for every artifact, inventory file, manifest binding and fixture and fails on any mismatch. evaluate only reads manifests and native score JSONL and writes solely into its --out directory.',
        'right_protocol_note': 'score.pt / score_dev.pt contain candidate_fim rows whose template fingerprint equals train.pt/dev.pt. score_right.pt / score_dev_right.pt contain candidate_then_right rows with a DISTINCT template fingerprint (right_template) and are reported separately; they never enter candidate ranking.',
        'external_priors_policy': 'external priors are separated from model scores: stored in group metadata, output verbatim, never used in ranking or thresholding.',
        'git_policy': 'outputs are synthetic fixtures/artifacts only; no pretrained weights, real user text or formal training data are included.',
    }
    write_json(os.path.join(outdir, 'manifest.json'), manifest)
    summary = {'outdir': outdir, 'rows': {'train': len(train_rows), 'dev': len(dev_rows), 'score': len(score_rows), 'score_right': len(right_rows), 'score_dev': len(dev_score_rows), 'score_dev_right': len(dev_right_rows)}, 'groups': {'train': len(train_groups), 'dev': len(dev_groups), 'holdout': len(score_groups)}, 'quarantined': teacher_report['quarantined_count'], 'dropped': teacher_report['dropped_count'], 'fim_quarantined': len(fim_report['quarantined']), 'fim_compile_quarantined': len(fim_report['compile_quarantined'])}
    return summary


def verify(args):
    outdir = args.outdir
    manifest_path = os.path.join(outdir, 'manifest.json')
    if not os.path.isfile(manifest_path):
        raise ImeError('MANIFEST_MISSING', manifest_path)
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    artifacts = manifest.get('artifacts')
    inventory = manifest.get('inventory')
    if not isinstance(artifacts, list) or not isinstance(inventory, list):
        raise ImeError('INVALID_MANIFEST', 'manifest lacks artifacts/inventory')
    checked = 0
    for a in artifacts:
        p = os.path.join(outdir, a['name'])
        if not os.path.isfile(p):
            raise ImeError('ARTIFACT_MISSING', p)
        if os.path.getsize(p) != a['bytes']:
            raise ImeError('ARTIFACT_BYTES_MISMATCH', a['name'])
        if sha256_file(p) != a['sha256']:
            raise ImeError('ARTIFACT_SHA_MISMATCH', a['name'])
        ds = read_dataset(p)
        if ds['count'] != a['rows'] or ds['count'] != a['record_count']:
            raise ImeError('ARTIFACT_ROW_COUNT_MISMATCH', a['name'])
        if ds['tokenizer_sha256'] != TOKENIZER_SHA:
            raise ImeError('ARTIFACT_TOKENIZER_MISMATCH', a['name'])
        if ds['vocab'] != manifest['vocab'] or ds['seq'] != manifest['seq']:
            raise ImeError('ARTIFACT_CONFIG_MISMATCH', a['name'])
        checked += 1
    for it in inventory:
        p = os.path.join(outdir, it['name'])
        if not os.path.isfile(p):
            raise ImeError('INVENTORY_MISSING', it['name'])
        if os.path.getsize(p) != it['bytes'] or sha256_file(p) != it['sha256']:
            raise ImeError('INVENTORY_SHA_MISMATCH', it['name'])
        checked += 1
    manifest_checks = 0
    for name, score_key, right_key in (('score_manifest.json', 'score', 'right'), ('score_dev_manifest.json', 'score', 'right')):
        p = os.path.join(outdir, name)
        with open(p, 'r', encoding='utf-8') as f:
            sm = json.load(f)
        for key in (score_key, right_key):
            art = sm[key]
            ap = os.path.join(outdir, art['file'])
            if sha256_file(ap) != art['sha256']:
                raise ImeError('SCORE_MANIFEST_SHA_MISMATCH', name + ':' + key)
            ds = read_dataset(ap)
            if ds['count'] != art['rows']:
                raise ImeError('SCORE_MANIFEST_ROW_MISMATCH', name + ':' + key)
            if key == 'score' and ds['template_sha256'] != TRAIN_TEMPLATE_SHA:
                raise ImeError('SCORE_TEMPLATE_MISMATCH', name)
            if key == 'right' and ds['template_sha256'] != RIGHT_TEMPLATE_SHA:
                raise ImeError('RIGHT_TEMPLATE_MISMATCH', name)
            if key == 'score' and len(sm['rows']) != art['rows']:
                raise ImeError('SCORE_MANIFEST_ROW_MISMATCH', name)
            if key == 'right' and len(sm['right_rows']) != art['rows']:
                raise ImeError('SCORE_MANIFEST_ROW_MISMATCH', name + ':right')
            manifest_checks += 1
    for name in ('train_manifest.json', 'dev_manifest.json'):
        p = os.path.join(outdir, name)
        with open(p, 'r', encoding='utf-8') as f:
            tm = json.load(f)
        art = tm['artifact']
        ap = os.path.join(outdir, art['file'])
        if sha256_file(ap) != art['sha256'] or len(tm['rows']) != art['rows']:
            raise ImeError('TRAINING_MANIFEST_MISMATCH', name)
        manifest_checks += 1
    fixtures = manifest.get('fixtures', {})
    for key in ('teacher', 'fim'):
        fx = fixtures[key]
        fp = fx['path']
        if not os.path.isfile(fp):
            raise ImeError('FIXTURE_MISSING', fp)
        if sha256_file(fp) != fx['sha256']:
            raise ImeError('FIXTURE_SHA_MISMATCH', fp)
        manifest_checks += 1
    return {'schema': 'argo-pt-ime-verify-v1', 'ok': True, 'outdir': outdir, 'checked': {'artifacts': len(artifacts), 'inventory': len(inventory), 'manifest_bindings': manifest_checks, 'fixtures': 2}}



def load_manifest(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            m = json.load(f)
    except OSError as e:
        raise ImeError('MANIFEST_READ_ERROR', path + ': ' + str(e))
    except Exception as e:
        raise ImeError('INVALID_MANIFEST', path + ': ' + str(e))
    if not isinstance(m, dict) or not isinstance(m.get('rows'), list) or not isinstance(m.get('groups'), list):
        raise ImeError('INVALID_MANIFEST', 'manifest requires rows and groups lists')
    return m


def verify_artifact(manifest, manifest_path, key):
    art = manifest.get(key)
    if not isinstance(art, dict):
        return {'verified': False, 'reason': 'manifest has no ' + key + ' artifact entry'}
    sha = art.get('sha256')
    if sha is None:
        return {'verified': False, 'reason': 'sha256 is null; handcrafted synthetic manifest (artifact not verified)'}
    fn = art.get('file')
    if not isinstance(fn, str) or not fn:
        raise ImeError('INVALID_MANIFEST', key + ' artifact file missing')
    p = fn if os.path.isabs(fn) else os.path.join(os.path.dirname(os.path.abspath(manifest_path)), fn)
    if not os.path.isfile(p):
        raise ImeError('ARTIFACT_MISSING', p)
    actual = sha256_file(p)
    if actual != sha:
        raise ImeError('ARTIFACT_SHA_MISMATCH', p)
    if key == 'score' and art.get('rows') is not None and art['rows'] != len(manifest['rows']):
        raise ImeError('ARTIFACT_ROW_COUNT_MISMATCH', p)
    if key == 'right' and art.get('rows') is not None and art['rows'] != len(manifest.get('right_rows', [])):
        raise ImeError('ARTIFACT_ROW_COUNT_MISMATCH', p)
    ds = read_dataset(p)
    tpl = TRAIN_TEMPLATE_SHA if key == 'score' else RIGHT_TEMPLATE_SHA
    if ds['template_sha256'] != tpl or ds['tokenizer_sha256'] != TOKENIZER_SHA:
        raise ImeError('ARTIFACT_CONTRACT_MISMATCH', p)
    return {'verified': True, 'file': fn, 'sha256': actual, 'body_sha256': ds['trailer_sha256']}


def validate_manifest(manifest):
    rows_by_sid = {}
    for r in manifest['rows']:
        if not isinstance(r, dict):
            raise ImeError('INVALID_MANIFEST', 'row must be a JSON object')
        for k in ('sample_id', 'group_id', 'candidate_index', 'target_tokens', 'target_token_count', 'target_text'):
            if k not in r:
                raise ImeError('INVALID_MANIFEST', 'manifest row missing field ' + k)
        sid = r['sample_id']
        if not _is_int(sid) or not _is_int(r['group_id']) or not _is_int(r['candidate_index']):
            raise ImeError('INVALID_MANIFEST', 'row ids must be ints')
        if sid in rows_by_sid:
            raise ImeError('MANIFEST_DUPLICATE_SAMPLE', 'duplicate sample_id ' + str(sid))
        rows_by_sid[sid] = r
    right_rows = manifest.get('right_rows', [])
    if not isinstance(right_rows, list):
        raise ImeError('INVALID_MANIFEST', 'right_rows must be a list')
    right_by_sid = {}
    for r in right_rows:
        if not isinstance(r, dict):
            raise ImeError('INVALID_MANIFEST', 'right row must be a JSON object')
        for k in ('sample_id', 'group_id', 'candidate_index', 'target_tokens', 'target_token_count', 'target_text'):
            if k not in r:
                raise ImeError('INVALID_MANIFEST', 'right row missing field ' + k)
        sid = r['sample_id']
        if not _is_int(sid) or not _is_int(r['group_id']) or not _is_int(r['candidate_index']):
            raise ImeError('INVALID_MANIFEST', 'right row ids must be ints')
        if sid in right_by_sid:
            raise ImeError('MANIFEST_DUPLICATE_SAMPLE', 'duplicate right sample_id ' + str(sid))
        right_by_sid[sid] = r
    groups_by_id = {}
    used_rows = set()
    used_right = set()
    for g in manifest['groups']:
        if not isinstance(g, dict):
            raise ImeError('INVALID_MANIFEST', 'group must be a JSON object')
        for k in ('group_id', 'record_id', 'candidates', 'original_top1', 'evaluation_kind', 'acceptable_indices', 'category'):
            if k not in g:
                raise ImeError('INVALID_MANIFEST', 'group missing field ' + k)
        gid = g['group_id']
        if not _is_int(gid) or gid in groups_by_id:
            raise ImeError('MANIFEST_DUPLICATE_GROUP', 'group_id must be unique int')
        cands = g['candidates']
        if not isinstance(cands, list) or not cands or not all(isinstance(c, str) for c in cands):
            raise ImeError('INVALID_MANIFEST', 'group candidates must be a non-empty list of strings')
        top1 = g['original_top1']
        if not _is_int(top1) or top1 < 0 or top1 >= len(cands):
            raise ImeError('INVALID_MANIFEST', 'original_top1 out of range in group ' + str(gid))
        if g['evaluation_kind'] not in ('unique', 'tie', 'insufficient'):
            raise ImeError('INVALID_MANIFEST', 'bad evaluation_kind in group ' + str(gid))
        acc = g['acceptable_indices']
        if not isinstance(acc, list) or not all(_is_int(x) and 0 <= x < len(cands) for x in acc):
            raise ImeError('INVALID_MANIFEST', 'bad acceptable_indices in group ' + str(gid))
        size = len(set(acc))
        if len(acc) != size or {'unique': size != 1, 'tie': size < 2, 'insufficient': size != 0}[g['evaluation_kind']]:
            raise ImeError('INVALID_MANIFEST', 'labels incompatible with group kind')
        crows = g.get('candidate_rows', [])
        if not isinstance(crows, list):
            raise ImeError('INVALID_MANIFEST', 'candidate_rows must be a list in group ' + str(gid))
        seen_ci = set()
        for sid in crows:
            if not _is_int(sid) or sid not in rows_by_sid:
                raise ImeError('MANIFEST_INCONSISTENT', 'candidate_rows references unknown sample_id ' + str(sid))
            if sid in used_rows:
                raise ImeError('MANIFEST_INCONSISTENT', 'sample_id bound twice: ' + str(sid))
            used_rows.add(sid)
            r = rows_by_sid[sid]
            if r['group_id'] != gid:
                raise ImeError('MANIFEST_INCONSISTENT', 'row group_id mismatch for sample ' + str(sid))
            ci = r['candidate_index']
            if ci < 0 or ci >= len(cands):
                raise ImeError('MANIFEST_INCONSISTENT', 'row candidate_index out of range for sample ' + str(sid))
            if ci in seen_ci:
                raise ImeError('MANIFEST_INCONSISTENT', 'duplicate candidate_index in group ' + str(gid))
            seen_ci.add(ci)
        rrows = g.get('right_rows', [])
        if not isinstance(rrows, list):
            raise ImeError('INVALID_MANIFEST', 'right_rows must be a list in group ' + str(gid))
        seen_rci = set()
        for sid in rrows:
            if not _is_int(sid) or sid not in right_by_sid:
                raise ImeError('MANIFEST_INCONSISTENT', 'right_rows references unknown sample_id ' + str(sid))
            if sid in used_right:
                raise ImeError('MANIFEST_INCONSISTENT', 'right sample_id bound twice: ' + str(sid))
            used_right.add(sid)
            r = right_by_sid[sid]
            if r['group_id'] != gid:
                raise ImeError('MANIFEST_INCONSISTENT', 'right row group_id mismatch for sample ' + str(sid))
            ci = r['candidate_index']
            if ci < 0 or ci >= len(cands):
                raise ImeError('MANIFEST_INCONSISTENT', 'right row candidate_index out of range for sample ' + str(sid))
            if ci in seen_rci:
                raise ImeError('MANIFEST_INCONSISTENT', 'duplicate right candidate_index in group ' + str(gid))
            seen_rci.add(ci)
        groups_by_id[gid] = g
    if used_rows != set(rows_by_sid.keys()):
        raise ImeError('MANIFEST_INCONSISTENT', 'manifest rows not all bound to groups')
    if used_right != set(right_by_sid.keys()):
        raise ImeError('MANIFEST_INCONSISTENT', 'manifest right_rows not all bound to groups')
    return {'rows_by_sid': rows_by_sid, 'right_by_sid': right_by_sid}


def _reject_constant(s):
    raise ValueError('non-finite JSON constant ' + s)


def load_native_scores(path, manifest_rows, kind_label, artifact, identity):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
    except OSError as e:
        raise ImeError('SCORES_READ_ERROR', path + ': ' + str(e))
    parsed = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line, parse_constant=_reject_constant)
        except Exception as e:
            raise ImeError('INVALID_JSON', kind_label + ' line ' + str(line_no) + ': ' + str(e))
        parsed.append((line_no, obj))
    if not parsed:
        raise ImeError('EMPTY_SCORES', kind_label + ' scores file has no rows')
    manifest_by_sid = {}
    for r in manifest_rows:
        manifest_by_sid[r['sample_id']] = r
    by_sid = {}
    timings = []
    for line_no, obj in parsed:
        where = kind_label + ' line ' + str(line_no)
        if not isinstance(obj, dict):
            raise ImeError('INVALID_RECORD', where + ' must be a JSON object')
        model = obj.get('model_sha256')
        backend = obj.get('backend')
        if not isinstance(model, str) or len(model) != 64 or set(model) - set('0123456789abcdef'):
            raise ImeError('MODEL_ID_REQUIRED', where)
        if not artifact.get('verified') or obj.get('data_sha256') != artifact['body_sha256']:
            raise ImeError('SCORES_DATA_MISMATCH', where)
        if backend not in ('cpu-f64-v1', 'cuda-bf16-v1') or identity.setdefault('backend', backend) != backend or identity.setdefault('model_sha256', model) != model:
            raise ImeError('SCORES_MODEL_MISMATCH', where)
        for k in ('sample_id', 'group_id', 'candidate_index', 'count', 'sum', 'mean', 'logp'):
            if k not in obj:
                raise ImeError('MISSING_FIELD', where + ' missing ' + k)
        sid = obj['sample_id']
        gid = obj['group_id']
        ci = obj['candidate_index']
        cnt = obj['count']
        if not _is_int(sid) or not _is_int(gid) or not _is_int(ci) or not _is_int(cnt):
            raise ImeError('INVALID_FIELD_TYPE', where + ' id/count must be ints')
        if not _is_num(obj['sum']) or not _is_num(obj['mean']):
            raise ImeError('INVALID_FIELD_TYPE', where + ' sum/mean must be finite numbers')
        logp = obj['logp']
        if not isinstance(logp, list) or not all(_is_num(x) and x <= 0 for x in logp):
            raise ImeError('INVALID_FIELD_TYPE', where + ' logp must be a list of finite numbers')
        if cnt < 1:
            raise ImeError('EMPTY_TARGET_INTERVAL', where + ' count must be >= 1')
        if len(logp) != cnt:
            raise ImeError('COUNT_MISMATCH', where + ' count ' + str(cnt) + ' != len(logp) ' + str(len(logp)))
        if sid in by_sid:
            raise ImeError('DUPLICATE_SAMPLE', where + ' duplicate sample_id ' + str(sid))
        m = manifest_by_sid.get(sid)
        if m is None:
            raise ImeError('UNKNOWN_SAMPLE', where + ' sample_id not in manifest: ' + str(sid))
        if gid != m['group_id'] or ci != m['candidate_index']:
            raise ImeError('ROW_ID_MISMATCH', where + ' sample_id ' + str(sid) + ' group_id/candidate_index mismatch')
        tt = m.get('target_tokens')
        if not isinstance(tt, list) or len(tt) == 0:
            raise ImeError('EMPTY_TARGET_INTERVAL', 'manifest sample ' + str(sid) + ' has empty target interval')
        for t in tt:
            if not _is_int(t):
                raise ImeError('ILLEGAL_TOKEN_ID', 'target token is not an int in sample ' + str(sid))
            if t < BYTE_OFFSET or t > MAX_BYTE_TOKEN:
                raise ImeError('ILLEGAL_TOKEN_ID', 'target token id ' + str(t) + ' is not a byte token (8..263); EOS/special/reserved ids are illegal in scoring targets (sample ' + str(sid) + ')')
        if m.get('target_token_count') != len(tt):
            raise ImeError('MANIFEST_TARGET_COUNT_MISMATCH', 'manifest sample ' + str(sid) + ' target_token_count mismatch')
        if cnt != len(tt):
            raise ImeError('COUNT_MISMATCH_MANIFEST', where + ' count ' + str(cnt) + ' != manifest target token count ' + str(len(tt)))
        sref = math.fsum(logp)
        if abs(obj['sum'] - sref) > SUM_ATOL + SUM_RTOL * abs(sref):
            raise ImeError('SUM_INCONSISTENT', where + ' sum ' + str(obj['sum']) + ' != fsum(logp) ' + str(sref))
        mref = sref / cnt
        if abs(obj['mean'] - mref) > MEAN_ATOL + MEAN_RTOL * abs(mref):
            raise ImeError('MEAN_INCONSISTENT', where + ' mean ' + str(obj['mean']) + ' != fsum(logp)/count ' + str(mref))
        elapsed = obj.get('elapsed_ms')
        if elapsed is not None:
            if not _is_num(elapsed) or elapsed < 0:
                raise ImeError('INVALID_FIELD_TYPE', where + ' elapsed_ms must be a non-negative finite number')
            timings.append(float(elapsed))
        by_sid[sid] = {
            'sample_id': sid, 'group_id': gid, 'candidate_index': ci, 'count': cnt,
            'sum_reported': float(obj['sum']), 'mean_reported': float(obj['mean']),
            'sum': sref, 'mean': mref, 'logp': [float(x) for x in logp],
            'elapsed_ms': float(elapsed) if elapsed is not None else None, 'target_text': m.get('target_text', ''),
        }
    missing = [r['sample_id'] for r in manifest_rows if r['sample_id'] not in by_sid]
    if missing:
        raise ImeError('MISSING_SAMPLE', kind_label + ' missing sample rows: ' + ','.join(str(x) for x in missing[:10]))
    return by_sid, timings


def evaluate_groups(groups, rows_info):
    results = []
    for g in groups:
        cand_infos = {}
        for sid in g.get('candidate_rows', []):
            info = rows_info.get(sid)
            if info is None:
                raise ImeError('MISSING_SAMPLE', 'missing native row for sample ' + str(sid))
            cand_infos[info['candidate_index']] = info
        if len(cand_infos) != len(g['candidates']):
            results.append({'group': g, 'scored': False, 'ranked': [], 'reason': 'no_scorable_candidates', 'cand_infos': {}})
            continue
        idxs = sorted(cand_infos.keys())
        ranked = sorted(idxs, key=lambda i: (-cand_infos[i]['mean'], i))
        best = ranked[0]
        top1 = g['original_top1']
        if top1 not in cand_infos:
            results.append({'group': g, 'scored': False, 'ranked': ranked, 'reason': 'original_top1_unscored', 'cand_infos': cand_infos})
            continue
        delta = cand_infos[best]['mean'] - cand_infos[top1]['mean']
        results.append({'group': g, 'scored': True, 'ranked': ranked, 'best': best, 'delta': delta, 'cand_infos': cand_infos})
    return results


def _decide(res, tau):
    g = res['group']
    top1 = g['original_top1']
    kind = g['evaluation_kind']
    acc = set(g['acceptable_indices'])
    if not res['scored']:
        return {'scored': False, 'action': 'UNSCORED', 'intervened': False, 'final_top1': None, 'final_order': [], 'reason': res.get('reason', 'unscored'), 'orig_correct': None, 'final_correct': None, 'delta': None, 'best': None}
    best = res['best']
    delta = res['delta']
    ranked = res['ranked']
    no_context = g.get('left') == '' and g.get('right') == ''
    intervene = not no_context and best != top1 and delta > tau
    final_top1 = best if intervene else top1
    orig_correct = top1 in acc
    final_correct = final_top1 in acc
    if no_context:
        reason = 'no_context_keep'
    elif kind == 'insufficient':
        reason = 'over_intervention_insufficient' if intervene else 'abstain_insufficient_keep'
    elif best == top1:
        reason = 'original_top1_is_best'
    elif intervene:
        reason = 'margin_above_threshold'
    else:
        reason = 'margin_below_or_equal_threshold'
    order = ranked if intervene else [top1] + [i for i in range(len(g['candidates'])) if i != top1]
    return {'scored': True, 'action': 'RERANK' if intervene else 'KEEP', 'intervened': intervene, 'final_top1': final_top1, 'final_order': order, 'reason': reason, 'orig_correct': orig_correct, 'final_correct': final_correct, 'delta': delta, 'best': best}


def compute_metrics(results, tau):
    N = 0
    C = 0
    W = 0
    F = 0
    H = 0
    over = 0
    insuff = 0
    insuff_kept = 0
    intervened = 0
    scored = 0
    ties = tie_old = tie_new = 0
    per_cat = {}
    states = []
    for res in results:
        g = res['group']
        cat = g.get('category', 'uncategorized')
        st = _decide(res, tau)
        states.append(st)
        pc = per_cat.setdefault(cat, {'groups': 0, 'judgeable': 0, 'scored': 0, 'intervened': 0, 'original_hit1': 0, 'new_hit1': 0, 'original_hit3': 0, 'new_hit3': 0, 'original_hit5': 0, 'new_hit5': 0})
        pc['groups'] += 1
        if not st['scored']:
            continue
        scored += 1
        pc['scored'] += 1
        if st['intervened']:
            intervened += 1
            pc['intervened'] += 1
        kind = g['evaluation_kind']
        if kind == 'tie':
            ties += 1
            tie_old += st['orig_correct']
            tie_new += st['final_correct']
        elif kind == 'unique':
            N += 1
            pc['judgeable'] += 1
            acc = set(g['acceptable_indices'])
            if st['orig_correct']:
                C += 1
            else:
                W += 1
            if (not st['orig_correct']) and st['final_correct']:
                F += 1
            if st['orig_correct'] and (not st['final_correct']):
                H += 1
            top1 = g['original_top1']
            orig_order = [top1] + [i for i in range(len(g['candidates'])) if i != top1]
            if st['orig_correct']:
                pc['original_hit1'] += 1
            if st['final_correct']:
                pc['new_hit1'] += 1
            if any(i in acc for i in orig_order[:3]):
                pc['original_hit3'] += 1
            if any(i in acc for i in st['final_order'][:3]):
                pc['new_hit3'] += 1
            if any(i in acc for i in orig_order[:5]):
                pc['original_hit5'] += 1
            if any(i in acc for i in st['final_order'][:5]):
                pc['new_hit5'] += 1
        else:
            insuff += 1
            if st['intervened']:
                over += 1
            else:
                insuff_kept += 1
    orig_rate = (C / N) if N else None
    new_rate = ((C - H + F) / N) if N else None
    net_gain = ((F - H) / N) if N else None
    if N:
        lhs = orig_rate + net_gain
        passed = abs(lhs - new_rate) <= 1e-12
        if not passed:
            raise ImeError('METRIC_IDENTITY_FAILED', 'original_top1_rate + net_gain != new_top1_rate')
        ident = {'identity': 'original_top1_rate + net_gain == new_top1_rate', 'passed': passed, 'lhs': lhs, 'rhs': new_rate}
    else:
        ident = {'identity': 'original_top1_rate + net_gain == new_top1_rate', 'passed': True, 'lhs': None, 'rhs': None, 'note': 'N = 0 (no judgeable groups)'}
    per_category = {}
    for cat, pc in per_cat.items():
        j = pc['judgeable']
        per_category[cat] = {
            'groups': pc['groups'], 'judgeable': j, 'scored_groups': pc['scored'],
            'original_top1_rate': (pc['original_hit1'] / j) if j else None,
            'new_top1_rate': (pc['new_hit1'] / j) if j else None,
            'hit@1_original': (pc['original_hit1'] / j) if j else None,
            'hit@1_new': (pc['new_hit1'] / j) if j else None,
            'hit@3_original': (pc['original_hit3'] / j) if j else None,
            'hit@3_new': (pc['new_hit3'] / j) if j else None,
            'hit@5_original': (pc['original_hit5'] / j) if j else None,
            'hit@5_new': (pc['new_hit5'] / j) if j else None,
            'intervention_rate': (pc['intervened'] / pc['scored']) if pc['scored'] else None,
            'note': 'original hit@3/@5 assume original non-top1 order is candidate_index ascending after original_top1 (original full ranking is not provided).',
        }
    metrics = {
        'original_top5_rate': sum(c['original_hit5'] for c in per_cat.values()) / N if N else None,
        'new_top5_rate': sum(c['new_hit5'] for c in per_cat.values()) / N if N else None,
        'ties': {'groups': ties, 'original_accepted': tie_old, 'new_accepted': tie_new},
        'judgeable_total': N, 'original_correct': C, 'original_wrong': W, 'fixed': F, 'miscorrected': H,
        'original_top1_rate': orig_rate, 'new_top1_rate': new_rate, 'net_gain': net_gain,
        'correction_rate_F_over_W': (F / W) if W else None,
        'miscorrection_rate_H_over_C': (H / C) if C else None,
        'zero_denominator_policy': 'N/A is reported as null when the denominator is zero',
        'verification': ident,
        'intervention_rate': (intervened / scored) if scored else None,
        'intervened_groups': intervened, 'scored_groups': scored, 'total_groups': len(results),
        'unscored_groups': len(results) - scored,
        'insufficient': {'groups': insuff, 'kept': insuff_kept, 'over_intervened': over, 'keep_rate': (insuff_kept / insuff) if insuff else None, 'label': 'ABSTAIN/insufficient groups are excluded from N/C/W/F/H and reported separately; any intervention on them is an over-intervention.'},
        'per_category': per_category,
    }
    return metrics, states


def calibrate(results):
    taus = {0.0}
    for res in results:
        if res['scored'] and res['best'] != res['group']['original_top1'] and res['delta'] > 0:
            taus.add(res['delta'])
    grid = sorted(taus)
    table = []
    best = None
    for tau in grid:
        m, _states = compute_metrics(results, tau)
        kept = m['scored_groups'] - m['intervened_groups']
        over = m['insufficient']['over_intervened']
        obj = (m['fixed'] - m['miscorrected'], -(m['miscorrected'] + over), kept, -tau)
        row = {'tau': tau, 'fixed': m['fixed'], 'miscorrected': m['miscorrected'], 'over_intervention_insufficient': over, 'net_fixed_minus_miscorrected': m['fixed'] - m['miscorrected'], 'kept_groups': kept, 'judgeable_total': m['judgeable_total'], 'objective': list(obj), 'selected': False}
        table.append(row)
        if best is None or obj > best[0]:
            best = (obj, tau, row)
    if best is None:
        raise ImeError('CALIBRATION_FAILED', 'no dev groups available')
    best[2]['selected'] = True
    return best[1], table


def percentile_nearest_rank(sorted_vals, p):
    if not sorted_vals:
        return None
    k = int(math.ceil((p / 100.0) * len(sorted_vals))) - 1
    if k < 0:
        k = 0
    if k >= len(sorted_vals):
        k = len(sorted_vals) - 1
    return sorted_vals[k]


def _summary_stats(vals):
    if not vals:
        return None
    sv = sorted(vals)
    return {'n': len(sv), 'min': sv[0], 'max': sv[-1], 'mean': math.fsum(sv) / len(sv), 'p50': percentile_nearest_rank(sv, 50), 'p95': percentile_nearest_rank(sv, 95)}



def build_interventions(results, states, right_rows_info, manifest, tau):
    right_by_group = {}
    if right_rows_info is not None:
        for info in right_rows_info.values():
            right_by_group.setdefault(info['group_id'], []).append(info)
    trunc_by_group = {}
    for key in ('rows', 'right_rows'):
        for r in manifest.get(key, []):
            gid = r['group_id']
            if r.get('truncated'):
                trunc_by_group[gid] = True
            else:
                trunc_by_group.setdefault(gid, False)
    interventions = []
    misc = []
    for res, st in zip(results, states):
        g = res['group']
        rid = g['record_id']
        gid = g['group_id']
        cand_list = []
        for i, text in enumerate(g['candidates']):
            info = res['cand_infos'].get(i)
            entry = {'candidate_index': i, 'candidate_id': rid + '#' + str(i), 'text': text, 'status': 'scored' if info is not None else 'unscored', 'model': None}
            if info is not None:
                entry['model'] = {'count': info['count'], 'sum': info['sum'], 'sum_reported': info['sum_reported'], 'mean': info['mean'], 'mean_reported': info['mean_reported'], 'logp': info['logp'], 'candidate_only': True}
            cand_list.append(entry)
        right_ctx = None
        if right_rows_info is not None:
            entries = []
            for info in sorted(right_by_group.get(gid, []), key=lambda x: x['candidate_index']):
                entries.append({'candidate_index': info['candidate_index'], 'sample_id': info['sample_id'], 'count': info['count'], 'sum': info['sum'], 'mean': info['mean'], 'logp': info['logp'], 'note': 'right-conditional diagnostic score; never used in candidate ranking'})
            right_ctx = {'rows': entries}
        final_idx = st['final_top1']
        row = {
            'record_id': rid, 'group_id': gid, 'family': g.get('family'), 'category': g.get('category'),
            'evaluation_kind': g['evaluation_kind'], 'source': g.get('source'), 'left': g.get('left', ''), 'right': g.get('right', ''), 'pinyin': g.get('pinyin', ''),
            'candidates': cand_list, 'candidate_count': len(g['candidates']),
            'original_top1': g['original_top1'], 'original_top1_text': g['candidates'][g['original_top1']],
            'original_correct': st['orig_correct'], 'acceptable_indices': g['acceptable_indices'],
            'acceptable_texts': [g['candidates'][i] for i in g['acceptable_indices']],
            'final_order': st['final_order'], 'final_top1': final_idx,
            'final_top1_text': g['candidates'][final_idx] if final_idx is not None else None,
            'best_index': st['best'], 'action': st['action'], 'intervened': st['intervened'],
            'delta': st['delta'], 'threshold': tau, 'reason': st['reason'], 'final_correct': st['final_correct'],
            'external_priors': g.get('external_priors'), 'right_context': right_ctx,
            'truncated': trunc_by_group.get(gid, False),
        }
        interventions.append(row)
        if g['evaluation_kind'] in ('unique', 'tie'):
            if st['scored'] and st['orig_correct'] and (not st['final_correct']):
                misc.append({
                    'kind': 'miscorrection', 'record_id': rid, 'group_id': gid, 'family': g.get('family'), 'category': g.get('category'),
                    'evaluation_kind': g['evaluation_kind'], 'action': st['action'], 'intervened': st['intervened'],
                    'original_top1': g['original_top1'], 'original_text': g['candidates'][g['original_top1']],
                    'final_top1': final_idx, 'final_text': g['candidates'][final_idx], 'final_candidate_id': rid + '#' + str(final_idx),
                    'acceptable_indices': g['acceptable_indices'], 'acceptable_texts': [g['candidates'][i] for i in g['acceptable_indices']],
                    'delta': st['delta'], 'threshold': tau, 'reason': st['reason'],
                })
        else:
            if st['scored'] and st['intervened']:
                misc.append({
                    'kind': 'over_intervention_insufficient', 'record_id': rid, 'group_id': gid, 'family': g.get('family'), 'category': g.get('category'),
                    'evaluation_kind': 'insufficient', 'action': st['action'], 'intervened': True,
                    'original_top1': g['original_top1'], 'original_text': g['candidates'][g['original_top1']],
                    'final_top1': final_idx, 'final_text': g['candidates'][final_idx], 'final_candidate_id': rid + '#' + str(final_idx),
                    'acceptable_indices': [], 'acceptable_texts': [], 'delta': st['delta'], 'threshold': tau, 'reason': st['reason'],
                })
    return interventions, misc


def _hash_input(path):
    return {'path': path, 'sha256': sha256_file(path), 'bytes': os.path.getsize(path)}


def bound_manifest(path, split):
    root = os.path.dirname(os.path.abspath(path))
    name = 'score_dev_manifest.json' if split == 'dev' else 'score_manifest.json'
    with open(os.path.join(root, 'manifest.json'), encoding='utf-8') as f:
        inventory = json.load(f)['inventory']
    expected = [r['sha256'] for r in inventory if r['name'] == name]
    if expected != [sha256_file(path)]:
        raise ImeError('SCORE_SPLIT_MISMATCH', split)
    m = load_manifest(path)
    if m.get('split') != split or any(g['split'] != split for g in m['groups']):
        raise ImeError('SCORE_SPLIT_MISMATCH', split)
    validate_manifest(m)
    return m


def evaluate(args):
    if args.threshold is not None and ((args.dev_manifest is not None) or (args.dev_scores is not None)):
        raise ImeError('CONFLICTING_THRESHOLD_SOURCE', 'use either --threshold or --dev-manifest/--dev-scores, not both')
    if (args.dev_manifest is None) != (args.dev_scores is None):
        raise ImeError('INCOMPLETE_DEV_INPUT', 'provide both --dev-manifest and --dev-scores for calibration')
    if args.threshold is None and args.dev_manifest is None:
        raise ImeError('THRESHOLD_NOT_PROVIDED', 'provide --threshold or both --dev-manifest and --dev-scores')
    if args.threshold is not None:
        raise ImeError('DEV_CALIBRATION_REQUIRED', 'supply independent dev manifest and scores')
    ensure_new_outdir(args.out)
    identity = {}
    manifest_path = args.manifest
    manifest = bound_manifest(manifest_path, 'holdout')
    art_score = verify_artifact(manifest, manifest_path, 'score')
    art_right = verify_artifact(manifest, manifest_path, 'right')
    rows_info, timings = load_native_scores(args.scores, manifest['rows'], 'candidate scores', art_score, identity)
    right_rows_info = None
    if args.right_scores is not None:
        rrows = manifest.get('right_rows', [])
        if not rrows:
            raise ImeError('NO_RIGHT_ROWS', 'manifest has no right_rows to bind --right-scores against')
        right_rows_info, _rt = load_native_scores(args.right_scores, rrows, 'right-conditional scores', art_right, identity)
    if os.path.dirname(os.path.abspath(args.dev_manifest)) != os.path.dirname(os.path.abspath(manifest_path)):
        raise ImeError('SCORE_BUNDLE_MISMATCH', 'dev and holdout must share a verified inventory')
    dm = bound_manifest(args.dev_manifest, 'dev')
    dev_art = verify_artifact(dm, args.dev_manifest, 'score')
    dev_info, _dt = load_native_scores(args.dev_scores, dm['rows'], 'dev candidate scores', dev_art, identity)
    dev_results = evaluate_groups(dm['groups'], dev_info)
    tau, table = calibrate(dev_results)
    source = 'dev_calibration'
    dev_inputs = {'dev_manifest': _hash_input(args.dev_manifest), 'dev_scores': _hash_input(args.dev_scores)}
    calibration_obj = {
        'threshold_source': 'dev_calibration', 'threshold': tau, 'grid': table,
        'objective': 'lexicographic: maximize (F - H), then minimize (H + over_intervention_insufficient), then maximize kept_groups, then minimize tau',
        'dev_inputs': dev_inputs, 'dev_artifact_verification': dev_art, 'holdout_used': False,
        'note': 'Threshold is calibrated ONLY on the provided dev manifest/scores. Holdout scores are never consulted during calibration.',
    }
    results = evaluate_groups(manifest['groups'], rows_info)
    metrics, states = compute_metrics(results, tau)
    missed = manifest['not_recalled']
    found = sum(g['evaluation_kind'] in ('unique', 'tie') for g in manifest['groups'])
    known = found + len(missed)
    metrics['candidate_recall'] = {'found': found, 'known': known, 'rate': found / known if known else None, 'missing_ids': missed}
    interventions, incidents = build_interventions(results, states, right_rows_info, manifest, tau)
    misc = [r for r in incidents if r['evaluation_kind'] == 'unique']
    other = [r for r in incidents if r['evaluation_kind'] != 'unique']
    groups = manifest['groups']
    cand_counts = [len(g['candidates']) for g in groups]
    ctx_chars = [len(g.get('left', '')) + len(g.get('right', '')) for g in groups]
    ctx_bytes = [len(g.get('left', '').encode('utf-8')) + len(g.get('right', '').encode('utf-8')) for g in groups]
    cand_text_chars = [len(t) for g in groups for t in g['candidates']]
    if timings:
        sv = sorted(timings)
        timing = {'available': True, 'count': len(sv), 'p50_ms': percentile_nearest_rank(sv, 50), 'p95_ms': percentile_nearest_rank(sv, 95), 'mean_ms': math.fsum(sv) / len(sv), 'method': 'nearest-rank over optional per-row elapsed_ms in native candidate JSONL; row-weighted batch latency, not per-group', 'note': 'P50/P95 are only available when the native scorer supplies elapsed_ms; synthetic selftest rows may omit it.'}
    else:
        timing = {'available': False, 'p50_ms': None, 'p95_ms': None, 'note': 'N/A: native score JSONL did not include elapsed_ms'}
    right_summary = None
    if right_rows_info is not None:
        means = [i['mean'] for i in right_rows_info.values()]
        right_summary = {'provided': True, 'rows': len(right_rows_info), 'mean_of_means': math.fsum(means) / len(means), 'note': 'right-conditional scores are validated and reported separately; they are never used in candidate mean, ranking, metrics or threshold.'}
    trunc_rows = 0
    trunc_groups = []
    seen_tg = set()
    for key in ('rows', 'right_rows'):
        for r in manifest.get(key, []):
            if r.get('truncated'):
                trunc_rows += 1
                rid = r.get('record_id', str(r['group_id']))
                if rid not in seen_tg:
                    seen_tg.add(rid)
                    trunc_groups.append(rid)
    ext_entries = []
    for g in groups:
        if g.get('external_priors') is not None:
            ext_entries.append({'record_id': g['record_id'], 'external_priors': g['external_priors']})
    unscored = []
    for res, st in zip(results, states):
        if not st['scored']:
            unscored.append({'record_id': res['group']['record_id'], 'reason': st['reason']})
    evaluation = {
        'schema': 'argo-pt-ime-evaluation-v1',
        'generator': VERSION,
        'synthetic': True,
        'score_identity': identity,
        'note': 'Synthetic inputs only. Latencies are batch times observed by each candidate, not application latency or model quality.',
        'version': args.version,
        'device': args.device,
        'inputs': {'manifest': _hash_input(manifest_path), 'scores': _hash_input(args.scores), 'right_scores': _hash_input(args.right_scores) if args.right_scores else None, 'dev_manifest': dev_inputs['dev_manifest'] if dev_inputs else None, 'dev_scores': dev_inputs['dev_scores'] if dev_inputs else None},
        'artifact_verification': {'score': art_score, 'right': art_right, 'dev_score': dev_art},
        'threshold': tau, 'threshold_source': source,
        'calibration': calibration_obj,
        'protocols': {'candidate': 'mean of per-token logp over the candidate-only target interval (no EOS); ranking mean descending, ties candidate_index ascending; right text is condition in score.pt.', 'right_conditional': 'separate score_right.pt rows score right text conditioned on left+pinyin+candidate; reported only, never mixed into candidate ranking.'},
        'metrics': metrics,
        'candidate_stats': {'candidate_count': _summary_stats(cand_counts), 'candidate_text_chars': _summary_stats(cand_text_chars)},
        'context_stats': {'context_chars_left_plus_right': _summary_stats(ctx_chars), 'context_bytes_left_plus_right': _summary_stats(ctx_bytes)},
        'timing_ms': timing,
        'right_context': right_summary,
        'truncated_rows': trunc_rows, 'truncated_groups': trunc_groups,
        'external_priors': {'used_for_ranking': False, 'entries': ext_entries, 'note': 'External priors are reported verbatim and never enter candidate mean, ranking, calibration or threshold. Model scores stay separate from frequency/external priors.'},
        'unscored_groups': unscored,
        'intervention_count': len(interventions), 'miscorrection_count': len(misc), 'other_incident_count': len(other),
        'candidate_recall_note': 'Unique and tied groups count once; missing candidates are quarantined; abstentions are unknown. Recall is upstream of ranking.',
    }
    write_jsonl(os.path.join(args.out, 'interventions.jsonl'), interventions)
    write_jsonl(os.path.join(args.out, 'miscorrections.jsonl'), misc)
    write_jsonl(os.path.join(args.out, 'other_incidents.jsonl'), other)
    if calibration_obj is not None:
        write_json(os.path.join(args.out, 'calibration.json'), {'schema': 'argo-pt-ime-calibration-v1', 'generator': VERSION, 'threshold_source': source, 'threshold': tau, 'grid': calibration_obj.get('grid', []), 'objective': calibration_obj.get('objective'), 'holdout_used': False, 'note': 'Read-only dev calibration record; holdout was not used to select tau.'})
    write_json(os.path.join(args.out, 'evaluation.json'), evaluation)
    return {'outdir': args.out, 'threshold': tau, 'threshold_source': source, 'judgeable_total': metrics['judgeable_total'], 'original_correct': metrics['original_correct'], 'fixed': metrics['fixed'], 'miscorrected': metrics['miscorrected'], 'intervened_groups': metrics['intervened_groups'], 'intervention_count': len(interventions), 'miscorrection_count': len(misc)}


def cmd_import_teacher(args):
    path = args.fixtures if args.fixtures else 'Argo/tests/pt_ime_fixtures.jsonl'
    rep = load_teacher(path)['report']
    if args.out:
        parent = os.path.dirname(os.path.abspath(args.out))
        if not os.path.isdir(parent):
            raise ImeError('OUT_PARENT_MISSING', parent)
        write_json(args.out, rep)
        return {'out': args.out, 'kept': rep['kept_count'], 'dropped': rep['dropped_count'], 'quarantined': rep['quarantined_count']}
    return rep


def build_parser():
    p = argparse.ArgumentParser(prog='pt_ime.py', description='Argo PT IME offline teacher data, FIM compilation and read-only score evaluation (synthetic fixtures only).')
    sub = p.add_subparsers(dest='command')
    sp = sub.add_parser('prepare', help='compile a new synthetic output directory')
    sp.add_argument('outdir')
    sp.add_argument('--teacher-fixtures', default=None)
    sp.add_argument('--fim-fixtures', default=None)
    sp.add_argument('--seq', type=int, default=DEFAULT_SEQ)
    si = sub.add_parser('import-teacher', help='validate/dedup/family-split teacher fixtures and print or save the import report')
    si.add_argument('--fixtures', default=None)
    si.add_argument('--out', default=None)
    se = sub.add_parser('evaluate', help='consume native scoring JSONL and write interventions, miscorrections and metrics')
    se.add_argument('--manifest', required=True)
    se.add_argument('--scores', required=True)
    se.add_argument('--out', required=True)
    se.add_argument('--right-scores', default=None)
    se.add_argument('--threshold', type=float, default=None)
    se.add_argument('--dev-manifest', default=None)
    se.add_argument('--dev-scores', default=None)
    se.add_argument('--device', default='unspecified')
    se.add_argument('--version', dest='version', default='synthetic-eval')
    sv = sub.add_parser('verify', help='recompute bytes/sha256 of every artifact and manifest binding')
    sv.add_argument('outdir')
    sub.add_parser('version', help='print generator version')
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 2
    try:
        if args.command == 'prepare':
            result = prepare(args)
        elif args.command == 'import-teacher':
            result = cmd_import_teacher(args)
        elif args.command == 'evaluate':
            result = evaluate(args)
        elif args.command == 'verify':
            result = verify(args)
        elif args.command == 'version':
            result = {'version': VERSION}
        else:
            raise ImeError('UNKNOWN_COMMAND', str(args.command))
    except ImeError as e:
        sys.stderr.write('ERROR ' + e.code + ': ' + e.message + chr(10))
        return 2
    sys.stdout.write(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + chr(10))
    return 0


if __name__ == '__main__':
    sys.exit(main())
