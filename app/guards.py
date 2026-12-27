"""Checks that do not trust the model: work-order intent, grounded numbers, false claims."""
import re

# --- typography --------------------------------------------------------------------
# Models write "Tower\u202f1" (narrow space) and "GIFT\u2011T2" (special hyphen). They look normal
# but do not match plain text, which made the checks below reject correct answers.
_PLAIN = {ord(c): " " for c in "\u00a0\u2007\u2009\u200a\u202f"} | {ord(c): "-" for c in "\u2010\u2011\u2012\u2013\u2212"}
_PLAIN |= {ord(c): None for c in "\u200b\u2060\ufeff"} | {ord(c): "'" for c in "\u2018\u2019"}
_SPACED_THOUSANDS = re.compile(r"(?<=\d)[\u00a0\u2009\u202f](?=\d{3}(?!\d))")


def plain(text: str) -> str:
    """Replaces special spaces, hyphens and quotes with the ordinary ones."""
    return _SPACED_THOUSANDS.sub("", text).translate(_PLAIN)


# --- did the user ask for a work order? ------------------------------------------
_THING = r"(?:work[- ]?orders?|tickets?|WOs?\b|jobs?\b)"
# "open" needs an article, so that "list open work orders" is not a request to create one.
_VERB = r"(?:raise|create|open (?=an?\b|the\b|one\b|another\b)|log|file|submit|make|generate|issue|place)"
_REQUEST = re.compile(rf"\b{_VERB}[^.?!\n]{{0,60}}{_THING}|\b{_VERB} (?:it|one|that|them)\b", re.I)
_NEGATED = re.compile(r"^\W*no\b|\b(?:do not|don'?t|never|without|not yet|no need to|instead of)\b", re.I)
_QUESTION = re.compile(r"\b(?:should|shall|do|does|did|must) (?:we|i|you|it|they|the|anyone)\b"
                       r"|\b(?:how|when|why|what|who|which|whether|if)\b[^.!\n]{0,40}\b" + _VERB, re.I)
_CLARIFY = re.compile(r"\bwhich building\b|\bhvac or\b", re.I)
_YES = re.compile(r"^\W*(?:yes|yep|yeah|ok(?:ay)?|sure|please|go ahead|do it|confirm(?:ed)?|proceed)\b", re.I)


def wants_work_order(message: str, last_answer: str = "") -> bool:
    """True for 'raise the work order', or for a short reply to the assistant's own question about one."""
    if _NEGATED.search(message):
        return False
    if _REQUEST.search(message) and not _QUESTION.search(message):
        return True
    if not asked_about_work_order(last_answer) or len(message.split()) > 8 or "?" in message:
        return False
    # "yes" accepts an offer. "Tower 2" or "plumbing" completes a request the user already made.
    return bool(_YES.search(message) or _CLARIFY.search(last_answer))


def asked_about_work_order(last_answer: str) -> bool:
    return bool(re.search(rf"{_THING}[^.!\n]*\?", last_answer, re.I))


# --- are the numbers grounded? ----------------------------------------------------
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_NOT_A_READING = re.compile(  # names that contain digits but state no fact
    r"\bpm\s?2\.5\b|\btower [12]\b|\bdata cent(?:re|er) 1\b|µg/m3|\bm2\b|\+05:30|^\s*\d+[.)]\s", re.I | re.M)
_CODES = re.compile(r"\b(?:GIFT-\w+|SOP-\w+|WO-\d+|HVAC-\w+|PLB-\d+|P[1-4])\b", re.I)
_CLOCK_12H = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\b\.?", re.I)


def _to_24h(match: re.Match) -> str:
    hour = int(match[1]) % 12 + (12 if match[3].lower() == "p" else 0)
    return f"{hour}:{match[2] or '00'}"


def _numbers(text: str) -> list[str]:
    text = _CLOCK_12H.sub(_to_24h, _CODES.sub(" ", _NOT_A_READING.sub(" ", text)))
    return [n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)]


def ungrounded(answer: str, evidence: str) -> list[str]:
    """Numbers and codes in the answer that no tool result supports. Rounding is allowed."""
    known = [float(n) for n in _numbers(evidence)]
    bad = []
    for number in _numbers(answer):
        decimals = len(number.partition(".")[2])
        tolerance = 0.5 * 10 ** -decimals + 1e-9
        if not any(abs(float(number) - k) <= tolerance for k in known):
            bad.append(number)
    known_codes = {c.upper() for c in _CODES.findall(evidence)}
    bad += [c for c in _CODES.findall(answer) if c.upper() not in known_codes]
    return list(dict.fromkeys(bad))


# --- does the answer claim something that did not happen? -------------------------
_NEGATIVE = re.compile(r"\b(?:no|not|never|none|cannot|unable|without)\b|n't\b", re.I)
_CREATED = re.compile(
    rf"{_THING}[^.!?\n]{{0,60}}\b(?:has|have|was|were|is|been)\b[^.!?\n]{{0,20}}\b(?:created|raised|opened|logged|"
    rf"submitted|issued)\b|\b(?:I|we)(?:'ve| have)?(?: \w+)? (?:created|raised|opened|logged|submitted|issued)\b"
    rf"[^.!?\n]{{0,60}}{_THING}", re.I)
_NOT_YET = re.compile(r"\b(?:to be|should|must|needs?|can|could|will|would|if|once|want)\b", re.I)
_REMOVED = re.compile(r"\b(?:deleted|removed|cleared|erased|cancelled|canceled|wiped)\b", re.I)


def _sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?,;])\s+|\n", text)


def false_claims(answer: str, order_exists: bool) -> list[str]:
    problems = []
    for sentence in _sentences(answer):
        if _NEGATIVE.search(sentence):
            continue
        if _CREATED.search(sentence) and not order_exists and not _NOT_YET.search(sentence):
            problems.append("You said a work order was created, but none was. Do not claim it was.")
        if _REMOVED.search(sentence) and re.search(rf"{_THING}|\b(?:all|everything|them)\b", sentence, re.I):
            problems.append("You said something was deleted, but you have no tool for that and nothing was "
                            "deleted. Say that you cannot delete work orders.")
    return list(dict.fromkeys(problems))
