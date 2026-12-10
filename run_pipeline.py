#!/usr/bin/env python3
"""Run the full company-matching pipeline end to end.

Usage:
    python3 run_pipeline.py                 # run everything (LLM layer capped)
    python3 run_pipeline.py --llm-limit 200 # send 200 names to the LLM
    python3 run_pipeline.py --skip-llm      # deterministic layers only, no API cost

Layers (each writes its own CSV to data/processed/, so any layer can be re-run alone):
    1   exact   incoming names vs primary + alt names in one pass -> layer1_*.csv
                (live N before deleted Y, active before inactive, primary before alt)
    2a  fuzzy   typos, live records only, >=95 score, >=8 chars     -> layer2a_*.csv
    2b/2c  LLM  retrieval shortlist + Claude rerank on the rest     -> layer2b/2c_*.csv
    end merge   every incoming row with its best result             -> final_all_rows.csv

Paths, column names and the FORCE_AMBIGUOUS_NAMES list live in src/pipeline/common.py.
"""

import argparse
import sys
import time

sys.path.insert(0, 'src/pipeline')

import common as c  # noqa: E402

OUT = c.OUT_DIR


def banner(text):
    print(f"\n{'=' * 62}\n{text}\n{'=' * 62}")


def merge_final(skip_llm):
    """Combine all layers into final_all_rows.csv (one row per incoming row)."""
    rows = []
    for name in ('layer1_matched', 'layer2a_matched', 'layer1_non_company'):
        try:
            rows += c.read_table(f'{OUT}/{name}.csv')
        except FileNotFoundError:
            pass

    llm = {}
    if not skip_llm:
        try:
            for r in c.read_table(f'{OUT}/layer2c_llm_matches.csv'):
                if r['match_company_id']:
                    llm[c.name_cache_key(r['company_name'])] = r
        except FileNotFoundError:
            pass

    for row in c.read_table(f'{OUT}/layer2a_unmatched.csv'):
        hit = llm.get(c.name_cache_key(row.get(c.INCOMING_NAME_COL)))
        if hit and row['ambiguous'] != 'True':
            row.update(match_company_id=hit['match_company_id'],
                       match_company_name=hit['db_match'], match_type='LLM_MATCH',
                       confidence=hit['confidence'], delete_ind_flag='False',
                       ambiguous='False', notes=f"LLM pick: {hit['reason']}")
        rows.append(row)

    fields = c.row_fields(rows)
    c.write_csv(f'{OUT}/final_all_rows.csv', fields, rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-llm', action='store_true',
                    help='run deterministic layers only (no API calls)')
    ap.add_argument('--llm-limit', type=int, default=100,
                    help='how many unique names to send to the LLM layer')
    args = ap.parse_args()
    started = time.time()

    banner('LAYER 1 - EXACT MATCH (primary + alt names, single pass)')
    import layer1_exact_match
    index = layer1_exact_match.run()

    banner('LAYER 2a - FUZZY MATCH (typos, live records only)')
    import layer2a_fuzzy_match
    layer2a_fuzzy_match.run(index=index)

    if args.skip_llm:
        banner('LAYER 2b/2c - SKIPPED (--skip-llm)')
    else:
        banner('LAYER 2b - FIND CANDIDATES (candidate shortlists)')
        import layer2b_find_candidates
        layer2b_find_candidates.run(limit=args.llm_limit, index=index)

        banner('LAYER 2c - LLM MATCH (Claude)')
        import layer2c_llm_match
        layer2c_llm_match.run(limit=args.llm_limit)

    banner('FINAL MERGE + SUMMARY')
    rows = merge_final(args.skip_llm)
    total = len(rows)
    counts = {}
    for r in rows:
        key = 'NON_COMPANY' if r['is_non_company'] == 'True' else r['match_type']
        counts[key] = counts.get(key, 0) + 1
    for k in sorted(counts, key=counts.get, reverse=True):
        print(f"  {k:<22} {counts[k]:>8,}  ({counts[k] / total * 100:.1f}%)")
    print(f"  {'TOTAL':<22} {total:>8,}")
    print(f"  delete_ind_flag=True   {sum(r['delete_ind_flag'] == 'True' for r in rows):>8,}  (reactivate before attaching)")
    print(f"  ambiguous=True         {sum(r['ambiguous'] == 'True' for r in rows):>8,}  (manual review)")
    print(f"\n  Saved: {OUT}/final_all_rows.csv  |  Elapsed: {time.time() - started:.1f}s")


if __name__ == '__main__':
    main()
