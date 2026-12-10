#!/usr/bin/env python3
"""Layer 2b - Find candidates: build a candidate shortlist per unmatched company.

Four cheap retrievers, each catching a different kind of near-match:
  - fuzzy (edit distance)  -> typos
  - token overlap          -> shared words ("dolby atmos" -> "dolby laboratories")
  - prefix                 -> same starting word ("southern cal..." -> "southern california edison")
  - acronym                -> initials ("rit" -> "rochester institute of technology")

Union the top hits into one shortlist. The LLM (next step) only judges this list,
never the full CRM. Only live (DELETE_IND = N) companies are candidates, one entry
per company id. The shortlist carries each candidate's id so the LLM's pick can be
mapped back to a company; the LLM itself only ever sees company names.
"""

import os
from collections import defaultdict

from rapidfuzz import process, fuzz

import common as c

SHORTLIST_SIZE = 20

# Filler words skipped when building one acronym variant, so "University of Rochester"
# indexes as both "uor" (of counted) and "ur" (of skipped) -> covers "UofR" and "UR" alike.
ACRONYM_FILLER_WORDS = {'of', 'and', 'the', 'for', 'at', 'in', 'a', 'an', '&'}


def acronyms_for(key):
    """Generate acronym variants for a normalized name, e.g.
    'rochester institute of technology' -> {'roit', 'rit'}
    (one variant counts every word's initial, one skips filler words).
    Only generated for names with 3+ words -- short names don't need this
    and would flood the acronym index with noise.
    """
    words = key.split()
    if len(words) < 3:
        return set()

    all_initials = ''.join(w[0] for w in words if w)
    no_filler_initials = ''.join(
        w[0] for w in words if w and w not in ACRONYM_FILLER_WORDS
    )

    variants = {all_initials, no_filler_initials}
    return {v for v in variants if len(v) >= 2}


def load_db(index):
    """Return (entries, token_index, acronym_index) from the combined CRM index.
    entries = list of (key, company_name, company_id); live companies only."""
    entries = []
    token_index = defaultdict(list)     # token -> [entry_idx]
    acronym_index = defaultdict(list)   # acronym -> [entry_idx]
    for key, cands in index.items():
        live = [x for x in cands.values() if x['delete_ind'] == c.NOT_DELETED_VALUE]
        for cand in live:
            idx = len(entries)
            entries.append((key, cand['company_name'], cand['id']))
            for tok in set(key.split()):
                token_index[tok].append(idx)
            for acr in acronyms_for(key):
                acronym_index[acr].append(idx)
    return entries, token_index, acronym_index


def fuzzy_candidates(query_key, keys, limit=10):
    """Top fuzzy matches -> list of entry indices."""
    results = process.extract(query_key, keys, scorer=fuzz.ratio, limit=limit)
    return [idx for _, _, idx in results]


def token_candidates(query_key, token_index, limit=10):
    """Entries sharing the most tokens with the query."""
    counts = defaultdict(int)
    for tok in set(query_key.split()):
        for idx in token_index.get(tok, []):
            counts[idx] += 1
    ranked = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    return [idx for idx, _ in ranked[:limit]]


def prefix_candidates(query_key, keys, entries, limit=5):
    """Entries whose key starts with the query's first token (same-start partials)."""
    toks = query_key.split()
    if not toks:
        return []
    head = toks[0]
    if len(head) < 3:
        return []
    hits = [i for i, k in enumerate(keys) if k.startswith(head)]
    return hits[:limit]


def acronym_candidates(query_key, acronym_index, limit=5):
    """Entries whose generated acronym matches the query directly.
    Only fires when the query itself looks like an acronym (short, single token,
    no spaces) -- e.g. 'rit' or 'ibm' -- not for ordinary multi-word names.
    """
    toks = query_key.split()
    if len(toks) != 1:
        return []
    query = toks[0]
    if not (2 <= len(query) <= 6):
        return []
    return acronym_index.get(query, [])[:limit]


def build_shortlist(query_key, keys, entries, token_index, acronym_index):
    """Union of the four retrievers -> [(company_name, company_id)], one per company, capped."""
    out, seen_ids = [], set()
    for idx in (fuzzy_candidates(query_key, keys)
                + token_candidates(query_key, token_index)
                + prefix_candidates(query_key, keys, entries)
                + acronym_candidates(query_key, acronym_index)):
        _, name, cid = entries[idx]
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        out.append((name.replace(' | ', ' / '), cid))
        if len(out) >= SHORTLIST_SIZE:
            break
    return out


def run(unmatched_path=None, out_dir=None, limit=None, index=None):
    out_dir = out_dir or c.OUT_DIR
    unmatched_path = unmatched_path or f'{out_dir}/layer2a_unmatched.csv'
    out_file = f'{out_dir}/layer2b_candidates.csv'
    os.makedirs(out_dir, exist_ok=True)

    if index is None:
        index = c.build_index()
    entries, token_index, acronym_index = load_db(index)
    keys = [e[0] for e in entries]
    print(f"  Live company entries: {len(entries):,}")

    # One shortlist per distinct name (constituents are re-attached at the end).
    names = {}
    for row in c.read_table(unmatched_path):
        if row.get('ambiguous') == 'True':  # manual review, never sent to the LLM
            continue
        k = c.name_cache_key(row.get(c.INCOMING_NAME_COL))
        if k not in names:
            names[k] = row
    print(f"Building shortlists for {len(names):,} unique names" + (f" (limit {limit})" if limit else "") + "...")

    rows, empty = [], 0
    for processed, row in enumerate(names.values(), 1):
        name = row[c.INCOMING_NAME_COL]
        shortlist = build_shortlist(c.prepare_key(name) or '', keys, entries, token_index, acronym_index)
        if not shortlist:
            empty += 1
        rows.append({
            'company_name': name,
            'industry': row.get(c.INCOMING_INDUSTRY_COL, ''),
            'country': row.get(c.INCOMING_COUNTRY_COL, ''),
            'candidates': ' | '.join(n for n, _ in shortlist),
            'candidate_ids': ' | '.join(i for _, i in shortlist),
        })
        if processed % 2000 == 0:
            print(f"  Processed {processed:,}...")
        if limit and processed >= limit:
            break

    c.write_csv(out_file, ['company_name', 'industry', 'country', 'candidates', 'candidate_ids'], rows)
    print(f"\n=== LAYER 2b (FIND CANDIDATES) ===\nCompanies processed: {len(rows):,}\nEmpty shortlists: {empty:,}\nSaved to: {out_file}")


if __name__ == '__main__':
    run()
