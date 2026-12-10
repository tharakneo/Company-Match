#!/usr/bin/env python3
"""Shared config, name normalization and CRM lookup used by every layer.

Every name the CRM knows for a company (primary name + every alternate/former
name) goes into ONE lookup, normalized the same way as the incoming names.
When several company records share a name, the best one wins by:

  1. DELETE_IND  N before Y           (live record beats soft-deleted)
  2. Status      A before anything else
  3. Source      primary name before alternate name

ID_NUMBER values are opaque keys: nothing here depends on them being real
(they can be surrogate keys). Constituent ID_NUMBER + XSEQUENCE are carried
through untouched on every output row.
"""

import csv
import re
from collections import defaultdict

# ---------------- CONFIG (edit paths here, nowhere else) ----------------
RAW_DIR = 'data/raw'
OUT_DIR = 'data/processed'

PRIMARY_DB_FILE = f'{RAW_DIR}/primary_db_final.xlsx'
ALT_NAMES_FILE = f'{RAW_DIR}/alt_db_final.xlsx'
INCOMING_FILE = f'{RAW_DIR}/incoming_prod.xlsx'

PRIMARY_ID_COL = 'ID_NUMBER'
PRIMARY_NAME_COL = 'ORG_LONG_NAME1'
PRIMARY_STATUS_COL = 'RECORD_STATUS_CODE'
PRIMARY_DELETE_COL = 'DELETE_IND'

ALT_ID_COL = 'ID_NUMBER'
ALT_PRIMARY_NAME_COL = 'PRIMARY_NAME'
ALT_NAME_COL = 'ALT_NAME'  # raw alt name; ALT_NAME_CLEAN drops spaces and can't match
ALT_STATUS_COL = 'RECORD_STATUS_CODE'
ALT_TYPE_COL = 'NAME_TYPE_CODE'
ALT_DELETE_COL = 'DELETE_IND'

INCOMING_ID_COL = 'ID_NUMBER'
INCOMING_XSEQ_COL = 'XSEQUENCE'
INCOMING_NAME_COL = 'EMPLOYER_NAME1'
INCOMING_INDUSTRY_COL = 'INDUSTRY'  # optional; only used as LLM context if present
INCOMING_COUNTRY_COL = 'COUNTRY'    # optional

ACTIVE_STATUS_VALUE = 'A'
NOT_DELETED_VALUE = 'N'

# Names that must always go to review because the real active company is filed
# under a totally different name (e.g. J.P. Morgan -> JP Morgan Chase).
# Spacing and punctuation are ignored: 'J.P. Morgan' also catches 'JPMorgan'.
FORCE_AMBIGUOUS_NAMES = ['J.P. Morgan', 'J.P. Morgan Asset Management', 'Blue Rae']
# ------------------------------------------------------------------------

RESULT_FIELDS = ['is_non_company', 'match_company_id', 'match_company_name',
                 'matched_on_name', 'match_source', 'match_type', 'confidence',
                 'status', 'delete_ind_flag', 'ambiguous', 'notes']

JUNK_PATTERNS = [
    r'^self[\s-]?employed', r'^self$', r'^retired', r'^n/?a$', r'^none$',
    r'^unemployed', r'^unknown', r'^homemaker', r'^student', r'^freelance',
    r'^deceased', r'^\.+$', r'^-+$', r'^na$', r'^tbd$', r'^pending',
    r'^various(\s companies)?$', r'^multiple$', r'^independent$', r'^not employed',
    r'^stay.at.home', r'^disabled$', r'^volunteer$', r'^_+$', r'^\*+$',
]
BARE_URL = re.compile(r'^(https?://\S+|www\.\S+)$', re.I)

BUSINESS_SUFFIXES = [
    ' incorporated', ' inc.', ' inc', ' llc', ' pllc', ' llp',
    ' corp.', ' corp', ' corporation', ' ltd.', ' ltd', ' limited',
    ' co.', ' co', ' company', ' lp', ' l.p.', ' l.p',
]
# Institutional suffixes are part of the name, never stripped.
KEEP_SUFFIXES = [
    ' foundation', ' charity', ' trust', ' association', ' fund',
    ' government', ' department', ' agency', ' board', ' office',
    ' university', ' college', ' school', ' institute', ' academy',
]


# ---------------- cleaning / normalization ----------------

def is_non_company(name):
    """Self-employed, retired, stray punctuation, bare URLs. Edge quotes are
    stripped first so '"Retired"' is caught."""
    n = (name or '').strip().lower().strip('"\'')
    if len(n) <= 1:
        return True
    if BARE_URL.match(n):
        return True
    return any(re.match(p, n) for p in JUNK_PATTERNS)


def strip_business_suffix(name):
    """Drop one trailing business suffix (Inc, LLC, Corp...)."""
    name_lower = name.lower()
    if any(name_lower.endswith(s) for s in KEEP_SUFFIXES):
        return name
    for suffix in BUSINESS_SUFFIXES:
        if name_lower.endswith(suffix):
            return name[:-len(suffix)]
    return name


def prepare_key(raw_name):
    """The one key used for primary names, alt names and incoming names alike."""
    if not raw_name:
        return None
    name = str(raw_name).strip()
    key = strip_business_suffix(name).lower().strip().replace(',', '').replace('-', '')
    return key or None


def squash(name):
    """Letters+digits only, for the FORCE_AMBIGUOUS comparison."""
    return ''.join(ch for ch in str(name).lower() if ch.isalnum())


# ---------------- file I/O (.xlsx or .csv) ----------------

def read_table(path):
    """Read an .xlsx or .csv file into a list of dicts."""
    if path.lower().endswith('.csv'):
        with open(path, newline='', encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    import openpyxl  # only needed for Excel input
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = wb.active.iter_rows(values_only=True)
    headers = next(rows)
    return [dict(zip(headers, row)) for row in rows]


def write_csv(path, fields, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def row_fields(rows, extra=RESULT_FIELDS):
    """Output column order: constituent ID + XSEQUENCE first, then the rest, then results."""
    original = [k for k in rows[0].keys() if k not in extra] if rows else []
    leading = [f for f in (INCOMING_ID_COL, INCOMING_XSEQ_COL) if f in original]
    return leading + [f for f in original if f not in leading] + list(extra)


# ---------------- CRM lookup ----------------

def rank(c):
    """Lower is better: live before deleted, active before inactive, primary before alt."""
    return (c['delete_ind'] != NOT_DELETED_VALUE,
            c['status'] != ACTIVE_STATUS_VALUE,
            c['source'] != 'PRIMARY')


def add_candidate(index, key, cand):
    """index[key] holds one candidate per company id; keep that id's best-ranked entry."""
    if not key:
        return
    existing = index[key].get(cand['id'])
    if existing is None or rank(cand) < rank(existing):
        index[key][cand['id']] = cand


def build_index(primary_path=None, alt_path=None):
    """{name_key: {company_id: candidate}} from primary + alt tables."""
    index = defaultdict(dict)

    for row in read_table(primary_path or PRIMARY_DB_FILE):
        db_id, name = row.get(PRIMARY_ID_COL), row.get(PRIMARY_NAME_COL)
        if not db_id or not name:
            continue
        add_candidate(index, prepare_key(name), {
            'id': db_id, 'company_name': name, 'matched_on': name,
            'status': (row.get(PRIMARY_STATUS_COL) or '').strip(),
            'delete_ind': (row.get(PRIMARY_DELETE_COL) or '').strip(),
            'source': 'PRIMARY', 'name_type': '',
        })

    for row in read_table(alt_path or ALT_NAMES_FILE):
        db_id, alt_name = row.get(ALT_ID_COL), row.get(ALT_NAME_COL)
        if not db_id or not alt_name:
            continue
        add_candidate(index, prepare_key(alt_name), {
            'id': db_id, 'company_name': row.get(ALT_PRIMARY_NAME_COL) or alt_name,
            'matched_on': alt_name,
            'status': (row.get(ALT_STATUS_COL) or '').strip(),
            'delete_ind': (row.get(ALT_DELETE_COL) or '').strip(),
            'source': 'ALT', 'name_type': (row.get(ALT_TYPE_COL) or '').strip(),
        })

    return index


def empty_result():
    return {'is_non_company': False, 'match_company_id': '', 'match_company_name': '',
            'matched_on_name': '', 'match_source': '', 'match_type': 'UNMATCHED',
            'confidence': '', 'status': '', 'delete_ind_flag': False,
            'ambiguous': False, 'notes': ''}


def resolve_candidates(cands):
    """Pick the best company among those sharing a name key; return result fields."""
    ranked = sorted(cands.values(), key=rank)
    best = ranked[0]
    tied = [c for c in ranked if rank(c)[:2] == rank(best)[:2]]

    deleted = best['delete_ind'] != NOT_DELETED_VALUE
    active = best['status'] == ACTIVE_STATUS_VALUE
    match_type = f"{'DEL' if deleted else 'ND'}_{'ACTIVE' if active else 'INACTIVE'}"
    confidence = 'LOW' if deleted else ('HIGH' if active else 'MEDIUM')

    via = f"{best['source'].lower()} name '{best['matched_on']}'"
    if best['name_type']:
        via += f" (type {best['name_type']})"
    notes = f"Matched via {via}"
    if deleted:
        notes += '; soft-deleted, no live record exists for this name'
    if len(tied) > 1:
        notes += f"; {len(tied)} companies tie: {', '.join(c['id'] for c in tied)}"

    return dict(match_company_id=best['id'], match_company_name=best['company_name'],
                matched_on_name=best['matched_on'], match_source=best['source'],
                match_type=match_type, confidence=confidence, status=best['status'],
                delete_ind_flag=deleted,  # True = soft-deleted match, candidate for reactivation
                ambiguous=len(tied) > 1, notes=notes)


def match_name(raw_name, index):
    """Exact lookup of one employer name against the combined CRM index."""
    result = empty_result()

    if is_non_company(raw_name):
        result.update(is_non_company=True, notes='Flagged non-company, excluded from matching')
        return result

    forced = squash(raw_name) in {squash(n) for n in FORCE_AMBIGUOUS_NAMES}
    cands = index.get(prepare_key(raw_name))
    if not cands:
        if forced:
            result.update(ambiguous=True,
                          notes='On FORCE_AMBIGUOUS list - add the company ID manually')
        return result

    result.update(resolve_candidates(cands))
    if forced:
        result['ambiguous'] = True
        result['notes'] += '; on FORCE_AMBIGUOUS list - real company likely under a different name'
    return result


def name_cache_key(raw_name):
    """Rows with the same cache key get the same match (matched once, copied to all)."""
    return (raw_name or '').strip().lower()
