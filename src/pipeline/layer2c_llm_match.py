#!/usr/bin/env python3
"""Layer 2c - LLM match: judge each retriever shortlist.

For each unmatched company, the LLM sees its candidate shortlist plus industry/
country context and picks the best real match OR says NO_MATCH, with a confidence
score. It can only choose from the shortlist, so it can't hallucinate a match.
"""

import json
import os
import time
from dotenv import load_dotenv
from anthropic import Anthropic

import common as c

load_dotenv()
client = Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))

MODEL = os.getenv('LLM_MODEL', 'claude-sonnet-4-5')  # override with the LLM_MODEL env var
BATCH_SIZE = 10

SYSTEM_PROMPT = """You match alumni company names to a candidate list from our CRM database.

For each company you get: the alumni name, its industry/country, and a numbered list of
candidate DB names retrieved by string similarity.

Decide, for each company:
- If one candidate is clearly the SAME real-world company (allowing for typos, missing
  suffixes, abbreviations, punctuation, rebrands, or parent/subsidiary), return that exact
  candidate string.
- Otherwise return "NO_MATCH". Use industry to disambiguate (e.g. a bank vs a watchmaker).
- Only pick from the given candidates. Never invent a name.

Return ONLY a JSON array, one object per company, in the same order:
[{"company":"<alumni name>","match":"<exact candidate or NO_MATCH>","confidence":"HIGH|MEDIUM|LOW","reason":"<short>"}]
"""


def load_shortlists(path, limit=None, offset=0):
    rows = c.read_table(path)[offset:]
    return rows[:limit] if limit else rows


def batched(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def build_user_message(batch):
    lines = []
    for i, r in enumerate(batch, 1):
        cands = r['candidates'].split(' | ')
        cand_block = "\n".join(f"    {j}. {c}" for j, c in enumerate(cands, 1))
        lines.append(
            f"Company {i}: {r['company_name']}\n"
            f"  industry: {r.get('industry','') or 'unknown'}\n"
            f"  country: {r.get('country','') or 'unknown'}\n"
            f"  candidates:\n{cand_block}"
        )
    return "\n\n".join(lines) + "\n\nReturn the JSON array now."


def parse_response(text):
    start = text.find('[')
    end = text.rfind(']') + 1
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError:
        return None


def rerank_batch(batch):
    msg = build_user_message(batch)
    for attempt in range(3):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": msg}],
            )
            parsed = parse_response(resp.content[0].text)
            if parsed is not None:
                return parsed
            print("  Could not parse JSON, retrying...")
        except Exception as e:
            print(f"  API error: {e}. Retrying in 8s...")
            time.sleep(8)
    return None


def run(out_dir=None, limit=None, offset=0):
    out_dir = out_dir or c.OUT_DIR
    shortlist_file = f'{out_dir}/layer2b_candidates.csv'
    out_file = f'{out_dir}/layer2c_llm_matches.csv'
    rows = load_shortlists(shortlist_file, limit=limit, offset=offset)
    print(f"Loaded {len(rows)} companies with shortlists (offset {offset})\n")

    results = []
    for bnum, batch in enumerate(batched(rows, BATCH_SIZE), 1):
        print(f"Batch {bnum} ({len(batch)} companies)...")
        parsed = rerank_batch(batch)
        if parsed is None:
            print("  Failed, marking batch NO_MATCH")
            parsed = [{"company": r['company_name'], "match": "NO_MATCH",
                       "confidence": "LOW", "reason": "batch failed"} for r in batch]
        # align by position; map the chosen candidate string back to its company id
        for r, p in zip(batch, parsed):
            names = r['candidates'].split(' | ')
            ids = r['candidate_ids'].split(' | ')
            pick = p.get('match', 'NO_MATCH')
            cid = ids[names.index(pick)] if pick in names else ''
            results.append({
                'company_name': r['company_name'],
                'db_match': pick if cid else 'NO_MATCH',
                'match_company_id': cid,
                'confidence': p.get('confidence', 'LOW') if cid else 'LOW',
                'reason': p.get('reason', ''),
            })
        time.sleep(1)

    c.write_csv(out_file, ['company_name', 'db_match', 'match_company_id', 'confidence', 'reason'], results)

    matched = sum(1 for r in results if r['match_company_id'])
    high = sum(1 for r in results if r['confidence'] == 'HIGH' and r['match_company_id'])
    total = len(results) or 1
    print(f"\n=== LAYER 2c (LLM MATCH) ===")
    print(f"Total: {len(results)}\nMatched: {matched} ({matched / total * 100:.1f}%)")
    print(f"  of which HIGH confidence: {high}\nNO_MATCH: {len(results) - matched}\nSaved to: {out_file}")


if __name__ == '__main__':
    run(limit=20)
