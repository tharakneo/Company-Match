#!/usr/bin/env python3
"""Layer 2a: fuzzy match the unmatched names against LIVE CRM records only.

Catches typos like "morjan stabley" -> "morgan stanley". Deliberately strict:
names under MIN_LEN chars are skipped (a 1-char edit changes their meaning) and
the score must be >= SCORE_MIN. Only name keys that have at least one live
(DELETE_IND = N) record are searched, so a fuzzy hit never lands on a deleted
company. Active records are preferred over inactive ones.

Everything that fails the gates falls through to Layers 2b + 2c (candidates + LLM).

Outputs (data/processed/):
  layer2a_matched.csv     fuzzy hits (match_type FUZZY_*)
  layer2a_unmatched.csv   still unmatched -> Layer 2b
"""

import os
from collections import defaultdict

from rapidfuzz import fuzz, process

import common as c

MIN_LEN = 8      # skip short names entirely
SCORE_MIN = 95   # near-exact only: a 1-2 char typo on a real name


def live_keys(index):
    """Name keys that have at least one non-deleted record."""
    return [k for k, cands in index.items()
            if any(x['delete_ind'] == c.NOT_DELETED_VALUE for x in cands.values())]


def bucket_by_length(keys):
    buckets = defaultdict(list)
    for k in keys:
        buckets[len(k)].append(k)
    return buckets


def possible_keys(query, buckets):
    """Keys whose length could still reach SCORE_MIN. The best possible ratio for two
    lengths is 200*min/(a+b), so skipping the others cannot lose a match."""
    n = len(query)
    return [k for size, ks in buckets.items()
            if 200 * min(n, size) / (n + size) >= SCORE_MIN for k in ks]


def fuzzy_match_name(raw_name, index, buckets):
    result = c.empty_result()
    query = c.prepare_key(raw_name) or ''
    if len(query) < MIN_LEN:
        return result

    hits = process.extract(query, possible_keys(query, buckets), scorer=fuzz.ratio, score_cutoff=SCORE_MIN, limit=5)
    if not hits:
        return result

    # Best by (live/active/primary rank), then by score.
    scored = []
    for key, score, _ in hits:
        res = c.resolve_candidates(index[key])
        best_rank = c.rank(sorted(index[key].values(), key=c.rank)[0])
        scored.append((best_rank, -score, key, score, res))
    scored.sort(key=lambda t: t[:2])
    _, _, key, score, res = scored[0]

    res['match_type'] = f"FUZZY_{res['match_type']}"
    res['notes'] = f"Fuzzy match (score {score:.1f} >= {SCORE_MIN}) to '{key}'. " + res['notes']
    result.update(res)
    return result


def run(unmatched_path=None, out_dir=None, index=None):
    out_dir = out_dir or c.OUT_DIR
    unmatched_path = unmatched_path or f'{out_dir}/layer1_unmatched.csv'
    os.makedirs(out_dir, exist_ok=True)

    if index is None:
        index = c.build_index()
    keys = live_keys(index)
    buckets = bucket_by_length(keys)
    print(f"  Live name keys searched: {len(keys):,}")

    rows = c.read_table(unmatched_path)
    print(f"Fuzzy matching {len(rows):,} unmatched rows from {unmatched_path}...")

    cache = {}
    out_rows = []
    for i, row in enumerate(rows, 1):
        raw = row.get(c.INCOMING_NAME_COL)
        key = c.name_cache_key(raw)
        if row.get('ambiguous') == 'True':  # manual review: leave untouched
            out_rows.append(row)
            continue
        if key not in cache:
            cache[key] = fuzzy_match_name(raw, index, buckets)
        out_rows.append({**row, **cache[key]})
        if i % 5000 == 0:
            print(f"  Processed {i:,} rows ({len(cache):,} unique names)...")

    fields = c.row_fields(out_rows)
    matched = [r for r in out_rows if r['match_type'] != 'UNMATCHED']
    still = [r for r in out_rows if r['match_type'] == 'UNMATCHED']
    c.write_csv(f'{out_dir}/layer2a_matched.csv', fields, matched)
    c.write_csv(f'{out_dir}/layer2a_unmatched.csv', fields, still)

    print("\n=== LAYER 2a (FUZZY) ===")
    print(f"Fuzzy matched: {len(matched):,} rows")
    print(f"Still unmatched: {len(still):,} rows ({len({c.name_cache_key(r.get(c.INCOMING_NAME_COL)) for r in still}):,} unique names)")


if __name__ == '__main__':
    run()
