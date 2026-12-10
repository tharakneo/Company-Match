#!/usr/bin/env python3
"""Layer 1: clean incoming names and match them exactly against primary + alt names.

One pass, one lookup (see common.py): primary names and alternate/former names
are searched together, so a live company found through a former name beats a
soft-deleted record whose own primary name is an exact hit.

Each distinct name is matched once and the result is copied to every
constituent row that has that name.

Outputs (data/processed/):
  layer1_matched.csv     matched rows (check delete_ind_flag / ambiguous)
  layer1_unmatched.csv   valid names with no exact match -> next layer
  layer1_non_company.csv       self-employed / retired / junk, excluded from matching
"""

import os
from collections import defaultdict

import common as c


def run(incoming_path=None, out_dir=None, index=None):
    incoming_path = incoming_path or c.INCOMING_FILE
    out_dir = out_dir or c.OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    if index is None:
        print(f"Building lookup from {c.PRIMARY_DB_FILE} + {c.ALT_NAMES_FILE}...")
        index = c.build_index()
    print(f"  Distinct name keys: {len(index):,}")

    print(f"\nReading incoming from {incoming_path}...")
    incoming = c.read_table(incoming_path)
    print(f"  Total rows: {len(incoming):,}")

    cache = {}
    out_rows = []
    for row in incoming:
        raw = row.get(c.INCOMING_NAME_COL)
        key = c.name_cache_key(raw)
        if key not in cache:
            cache[key] = c.match_name(raw, index)
        out_rows.append({**row, **cache[key]})
    print(f"  Unique names: {len(cache):,}")

    fields = c.row_fields(out_rows)
    matched = [r for r in out_rows if r['match_type'] != 'UNMATCHED']
    non_company = [r for r in out_rows if r['is_non_company']]
    unmatched = [r for r in out_rows if r['match_type'] == 'UNMATCHED' and not r['is_non_company']]

    c.write_csv(f'{out_dir}/layer1_matched.csv', fields, matched)
    c.write_csv(f'{out_dir}/layer1_unmatched.csv', fields, unmatched)
    c.write_csv(f'{out_dir}/layer1_non_company.csv', fields, non_company)

    valid = len(out_rows) - len(non_company)
    by_type = defaultdict(int)
    for r in matched:
        by_type[(r['match_type'], r['match_source'])] += 1

    print("\n=== LAYER 1 (EXACT, primary + alt) ===")
    print(f"Total rows: {len(out_rows):,} | non-company: {len(non_company):,} | valid: {valid:,}")
    for mt in ('ND_ACTIVE', 'ND_INACTIVE', 'DEL_ACTIVE', 'DEL_INACTIVE'):
        print(f"  {mt:<13} primary {by_type[(mt, 'PRIMARY')]:>7,}   alt {by_type[(mt, 'ALT')]:>6,}")
    print(f"  Matched:   {len(matched):,} ({len(matched) / valid * 100:.1f}% of valid)")
    print(f"  Unmatched: {len(unmatched):,}")
    print(f"  delete_ind_flag=True: {sum(r['delete_ind_flag'] for r in matched):,}")
    print(f"  ambiguous=True:       {sum(r['ambiguous'] for r in out_rows):,}")
    return index


if __name__ == '__main__':
    run()
