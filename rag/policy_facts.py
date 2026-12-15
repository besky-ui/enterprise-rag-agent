"""Narrow extraction of typed facts from the cited synthetic demo vacation policy.
Unknown or changed wording is not interpreted heuristically; generic RAG remains
available. No defaults or model-generated numbers are used by this extractor.
"""
import re


def vacation_facts(sources):
    if not isinstance(sources, list) or len(sources) != 1:
        return None
    source = sources[0]
    if (not isinstance(source, dict) or type(source.get('id')) is not int
            or source['id'] != 2 or source.get('title') != 'Vacation Policy'
            or not isinstance(source.get('text'), str)):
        return None
    text = ' '.join(source['text'].split())
    match = re.fullmatch(
        r'Employees receive ([0-9]{1,3}) paid vacation days per year\.'
        r'( Holiday requests must be approved by their manager\.)?', text, re.I)
    if not match or not 0 <= int(match.group(1)) <= 366:
        return None
    return {'annual_days': int(match.group(1)), 'manager_approval': bool(match.group(2))}
