"""Contract for an English lexical query, independent of the semantic query."""
from __future__ import annotations

import re

CJK = re.compile(r'[\u3400-\u9fff]')
TERMS = re.compile(r'[A-Za-z][A-Za-z0-9_.+-]*')
NUMBERS = re.compile(r'\d+(?:\.\d+)?')
SPARSE_QUERY_INSTRUCTION = (
    'For retrieval also return sparse_query_en: a faithful English rendering of the standalone '
    'retrieval question for BM25 over English papers. Preserve the question topic, negation, '
    'comparison, all constraints, Latin paper/method/model names and numbers exactly. '
    'Keep numeric dates as digits; do not replace a numeric month with an English month name. '
    'Do not answer, infer mechanisms, add facts, expand acronyms or invent related keywords. '
    'Use only information in the query. For an already English query copy it unchanged. '
)


def english_sparse_query(query: str, value: object = None) -> str:
    """Keep English input intact; require an explicit translation for Chinese input."""
    if not CJK.search(query):
        return query
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Chinese retrieval query requires non-empty sparse_query_en')
    translated = value.strip()
    if CJK.search(translated) or not TERMS.search(translated):
        raise ValueError('sparse_query_en must be English')
    # Translation can inflect ordinary English words embedded in Chinese (token/tokens,
    # model/models). Lexical equality is not a semantic validation of a translation.
    names = {term.casefold() for term in TERMS.findall(query)
             if re.search(r"[A-Z]{2}|[a-z][A-Z]|[A-Za-z]-[A-Za-z]", term)}
    translated_terms = {term.casefold() for term in TERMS.findall(translated)}
    if not names <= translated_terms:
        raise ValueError('sparse_query_en must preserve model/method identifiers; '
                         f'missing identifiers: {sorted(names - translated_terms)}')
    original_numbers = set(NUMBERS.findall(query))
    translated_numbers = set(NUMBERS.findall(translated))
    if original_numbers != translated_numbers:
        raise ValueError(
            'sparse_query_en must preserve numbers without adding any; '
            f'missing digits: {sorted(original_numbers - translated_numbers)}, '
            f'added digits: {sorted(translated_numbers - original_numbers)}'
        )
    return translated
