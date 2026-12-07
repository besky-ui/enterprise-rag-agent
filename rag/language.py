"""Lightweight English/German language hints for the local QA prototype.
Not a general language detector; ambiguous or short text may be unknown.
"""
import re

EN = set("a an the is are was were be been being do does did can could should would will i me my we our you your they their he she it its them us how what when where which who why of to in on at for from with by and or as this that these those have has had many much must not no yes per paid days week year only".split())
DE = set("der die das den dem des ein eine einer einem einen eines und oder ist sind war waren wie was wann wo warum wer welche welcher welches ich mir mich wir uns ihr sie ihnen mein meine dein deine mit von zu im am auf für darf dürfen kann können muss müssen soll sollen nicht nein ja pro bezahlt bezahlte bezahlten tage woche jahr nur vor werden wird haben hat viele".split())

AMBIGUOUS_NUMBER_REASON = "Ambiguous numeric query. Please specify what you want to know about this number."


def detect_language(text: str) -> str | None:
    words = set(re.findall(r"[^\W\d_]+", text.casefold()))
    if not words:
        return None
    if words == {"yes"} or words == {"no"}:
        return "en"
    if words == {"ja"} or words == {"nein"}:
        return "de"
    en = len(words & EN)
    de = len(words & DE) + int(any(c in text.casefold() for c in "äöüß"))
    if en >= 2 and en - de >= 2:
        return "en"
    if de >= 2 and de - en >= 2:
        return "de"
    return None


def is_numeric_only(text: str) -> bool:
    """In QA mode an isolated number requires clarification, not a guess."""
    return bool(re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?\s*\??", text.strip()))
