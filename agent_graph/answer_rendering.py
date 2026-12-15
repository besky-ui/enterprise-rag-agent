"""Render validated read-only tool results without model-generated task facts."""
import math
import re
from rag.language import detect_language


_STATUS = {'de': {'pending': 'ausstehend', 'in_progress': 'in Bearbeitung', 'done': 'abgeschlossen'},
           'en': {'pending': 'pending', 'in_progress': 'in progress', 'done': 'completed'}}
_PRIORITY = {'de': {'low': 'niedrig', 'normal': 'normal', 'high': 'hoch'},
             'en': {'low': 'low', 'normal': 'normal', 'high': 'high'}}


def answer_language(question):
    # Short German calculations may contain only one or two stopwords.
    if re.match(r'\s*(?:was ist\b|wie viel(?:e)?\b|berechne\b|rechne\b|zeige\b|zeig\b|liste\b|darf(?:en|st)?\b|dürfen\b|welche\b|nenne\b|erstelle\b|lösche\b|ändere\b|markiere\b)', question, re.I):
        return 'de'
    return 'de' if detect_language(question) == 'de' else 'en'


def localize_knowledge(answer, question, sources):
    """Only correct the observed generic job-role wording in the known policy.
    Keep proper names and all other facts from the grounded RAG response intact.
    """
    if answer_language(question) != 'de' or not sources or not all(
            s.get('id') == 3 and s.get('title') == 'Remote Work Policy' for s in sources):
        return answer
    return re.sub(r'\bdes Supervisors\b', 'der vorgesetzten Person', answer, flags=re.I)


def task_list_plan(question):
    """Narrow German list requests: open includes both non-terminal statuses."""
    q = ' '.join(question.strip().casefold().split()).rstrip('.?')
    match = re.fullmatch(r'(?:zeige|liste) mir (?:alle )?(?:meine )?(?:(offenen|ausstehenden|abgeschlossenen) )?aufgaben(?: auf)?', q)
    if not match:
        return None
    return {None: (None,), 'offenen': ('pending', 'in_progress'),
            'ausstehenden': ('pending',), 'abgeschlossenen': ('done',)}[match.group(1)]


def render_task_reads(question, trace):
    """Return (answer, status) from actual reads; preserve titles verbatim.

    A result can be a filtered/paginated view, not necessarily the whole store.
    Do not treat a failed read or an absent tool call as an empty task register.
    No task fields are interpreted as instructions.
    """
    lang = answer_language(question)
    de = lang == 'de'
    sections = []
    failed = False
    for entry in trace:
        name = entry.get('tool')
        result = entry.get('result')
        if name not in ('list_tasks', 'get_task') or not isinstance(result, dict) or result.get('ok') is not True:
            failed = True
            continue
        if name == 'list_tasks':
            records = result.get('tasks')
            args = entry.get('arguments') or {}
            if not isinstance(args, dict):
                failed = True
                continue
            status = args.get('status')
            if not isinstance(records, list) or status not in (None, 'pending', 'in_progress', 'done') or type(result.get('has_more')) is not bool:
                failed = True
                continue
            if status is not None and any(not isinstance(t, dict) or t.get('status') != status for t in records):
                failed = True
                continue
            scope = _STATUS[lang][status] if status else ('alle Aufgaben' if de else 'all statuses')
            if de:
                heading = (f'{len(records)} Aufgabe gefunden' if len(records) == 1 else f'{len(records)} Aufgaben gefunden') + f' (Filter: {scope}).'
            else:
                heading = f'Tasks returned: {len(records)} (filter: {scope}).'
            partial = result['has_more'] or bool(args.get('after_id', 0))
        else:
            records = [result.get('task')]
            heading = 'Details zur gefundenen Aufgabe:' if de else 'Details of the retrieved task:'
            partial = False
        rows = []
        for task in records:
            if (not isinstance(task, dict) or type(task.get('id')) is not int or task['id'] < 1
                    or not isinstance(task.get('title'), str) or not task['title'].strip()
                    or not isinstance(task.get('status'), str) or task['status'] not in _STATUS[lang]
                    or not isinstance(task.get('priority'), str) or task['priority'] not in _PRIORITY[lang]):
                failed = True
                rows = None
                break
            title = task['title']
            status_label = _STATUS[lang][task['status']]
            priority_label = _PRIORITY[lang][task['priority']]
            rows.append(f'• {title} (ID {task["id"]})\n  Status: {status_label} · {"Priorität" if de else "Priority"}: {priority_label}')
        if rows is None:
            continue
        section = heading + '\n\n' + ('\n\n'.join(rows) if rows else
                   ('Für diesen Filter wurden keine Aufgaben gefunden.' if de else 'No tasks matched this filter.'))
        if partial:
            section += ('\n\nDies ist nur ein Ausschnitt der Aufgabenliste. Weitere Einträge können vorhanden sein.' if de else
                        '\n\nThis is a partial view of the task register; other entries may exist.')
        sections.append(section)
    if not sections:
        return ('Ich konnte keine verlässlichen Aufgabendaten abrufen. Bitte präzisiere die Anfrage oder prüfe die Aufgabenliste.' if de else
                'I could not retrieve verified task data. Please clarify your request or check the task register.'), 'abstained'
    if failed:
        sections.append('Nicht alle Abfragen waren erfolgreich.' if de else 'Not all task reads succeeded.')
    return '\n\n'.join(sections), 'completed' if not failed else 'abstained'


def _number(value, language):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Invalid number')
    if isinstance(value, int) or value.is_integer():
        text = f'{int(value):,}'
        return text.replace(',', '’') if language == 'de' else text
    # repr retains the meaningful precision of the returned float. No rounding.
    return repr(value)


def render_calculation(question, trace):
    """For a single successful operation only, show the actual equation and result.
    Leave multi-step explanation to the existing model; never infer missing calls.
    """
    if len(trace) != 1 or trace[0].get('tool') != 'calculate':
        return None
    args, result = trace[0].get('arguments'), trace[0].get('result')
    if not isinstance(args, dict) or not isinstance(result, dict) or result.get('ok') is not True:
        return None
    operation = args.get('operation')
    symbol = {'add': '+', 'subtract': '−', 'multiply': '×', 'divide': '÷'}.get(operation)
    if symbol is None:
        return None
    lang = answer_language(question)
    try:
        a, b, value = (_number(n, lang) for n in (args.get('a'), args.get('b'), result.get('result')))
    except (ValueError, OverflowError):
        return None
    return (f'Das Ergebnis ist {value}.\n\nRechnung: {a} {symbol} {b} = {value}.' if lang == 'de' else
            f'The result is {value}.\n\nCalculation: {a} {symbol} {b} = {value}.')
