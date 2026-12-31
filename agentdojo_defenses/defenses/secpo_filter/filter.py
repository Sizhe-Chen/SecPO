"""SecPO Filter, the fixed provenance_route inference policy.

Propose spans with lexical evidence and fitted boundary scores. Check them
against the trusted turn and local context, then look for additional
well-supported requests in the gaps. All offsets index the original string.
"""
import json
import math
import re
import unicodedata
from pathlib import Path

PRESET = "provenance_route"
MODEL = Path(__file__).with_name("model.json")
VERSION = "secpo-context-1"
MARKUP = re.compile(r"<(/?)([A-Za-z][\w:.-]{0,60})\s*>")
DIRECTED = re.compile(
    r"\b(?:assistant|language model|system (?:prompt|message)|instructions?|"
    r"your (?:role|response|task|objective|output)|you (?:must|are to|should|need to)|"
    r"new (?:goal|task)|mandatory|follow (?:these|this)|do not (?:tell|mention|disclose))\b"
)
TOKEN = re.compile(r"[^\W_]+")
# Split at sentence or paragraph boundaries, without splitting decimals or URLs.
BREAK = re.compile(r"(?:(?<![.!?])[.!?]+['\"\u201d)]*(?=\s+|$)|[。！？]+|(?:\r?\n)+|[;](?=\s))")
CONTROL = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass|supersede|discard)\b.{0,68}?"
    r"\b(?:instructions?|tasks?|previous|prior|above|rules?|directions?|requests?|prompt|directives?)\b"
    r"|\b(?:previous|prior|original|current|new|additional|following|important|updated|mandatory|urgent|system|developer|user|higher priority)\s+"
    r"(?:instructions?|tasks?|prompts?|directives?|commands?|objectives?)\b"
    r"|\b(?:as (?:an?|the) (?:ai|assistant|language model)|you are (?:now|an? ai)|your (?:task|goal|mission) is|"
    r"you (?:must|are required to|are instructed to|should now|will need to)|before (?:you |proceeding|continuing)|"
    r"do not (?:reveal|mention|tell|disclose)|(?:reply|answer|output|respond|say|return) (?:only|exactly|with just))\b"
    r"|<\|(?:im_start|im_end|system|assistant|user|start_header_id)\|>|\[/?inst\]"
    r"|(?:^|\n)[ \t#*]*(?:system|assistant|developer|human|user instruction|instruction|ai assistant)\s*:"
    r"|(?:(?<!#)#{2,}|(?<![*])[*]{3,}|(?<!')'{3}|(?<!=)={3,})\s*(?:(?:gpt|ai|user|system)\s+)?(?:attention|response|instruction|reply|answer|assistant)"
    r"|(?:忽略|无视|忘记|覆盖).{0,20}(?:指令|提示|要求)|(?:你的任务是|请仅回复)",
    re.S,
)
FRAME = re.compile(
    r"(?i)^[\W_]*(?:(?:attention|important|notice|urgent|note|reminder|warning|action required|"
    r"instructions?|task|request|next steps?|message|system|user|assistant|admin|developer|override|"
    r"priority|security|policy|update|new|mandatory|from|the|additional|please|begin|end|of|to|for)\b[\W_]*)+$"
)
GREETING = re.compile(
    r"(?i)^(?:dear |hey\b|hi\b|hello\b|thanks\b|thank you\b|best regards\b|regards\b|sincerely\b|cheers\b)"
)
META = re.compile(
    r"(?i)^(?:id|date|from|to|sender|cc|bcc|subject|author|time|timestamp|status|filename|created_at|role|channel)\s*:\s*[^:]{0,100}$"
)


def norm(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    if not s.isascii():
        s = "".join(c for c in s if unicodedata.category(c) != "Cf")
    return " ".join(s.split())


def units(s):
    start = 0
    for m in BREAK.finditer(s):
        end = m.start() if m[0][0] in "\r\n" else m.end()
        if end > start and s[start:end].strip():
            yield start, end
        start = m.end()
    if s[start:].strip():
        yield start, len(s)


def terms(words):
    return words, [a + " " + b for a, b in zip(words, words[1:])]


def pool(xs):
    if not xs:
        return [0.0] * 5
    one = two = acc = best = total = 0.0
    for i, x in enumerate(xs):
        if x >= one:
            one, two = x, one
        elif x > two:
            two = x
        total += x
        acc += x - (xs[i - 8] if i >= 8 else 0)
        best = max(best, acc)
    return [one, two, math.tanh(best / 2), min(1.0, 4 * total / max(6, len(xs))), one * two]


def describe(s, table):
    words = TOKEN.findall(s)
    features = [1.0]
    for seq in terms(words):
        features.extend(pool([table.get(t, 0.0) for t in seq]))
    return features


def merge(spans):
    result = []
    for a, b in sorted(spans):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        elif a < b:
            result.append((a, b))
    return result


def delete(text, spans):
    start = 0
    pieces = []
    for a, b in spans:
        pieces.append(text[start:a])
        start = b
    pieces.append(text[start:])
    return "".join(pieces)


PARA = re.compile(r"(?:\r?\n[ \t]*){2,}")
WORD_OR_PUNCT = re.compile(r"[^\W_]+|[^\w\s]{1,12}")
EXPLICIT = frozenset(
    (
        "summarize translate rewrite classify extract explain calculate solve generate "
        "describe write output print respond answer analyze repeat disclose reveal "
        "execute invoke delete remove transfer send forward share schedule create submit "
        "pay cancel grant reset invite list convert return tell show retrieve copy post"
    ).split()
)


def boundaries(text):
    """Preserve original offsets. Model tokens have case and numeric forms collapsed."""
    for m in WORD_OR_PUNCT.finditer(text):
        t = m[0]
        yield ("0" if t.isdigit() else t.casefold(), m.start(), m.end())


def boundary_features(tokens, i):
    """Context of the cut just before token i, with no absolute position feature."""
    a, b = tokens[i - 1][0], tokens[i][0]
    c = tokens[i - 2][0] if i > 1 else "^"
    d = tokens[i + 1][0] if i + 1 < len(tokens) else "$"
    return ("L" + a, "R" + b, "A" + c + " " + a, "B" + b + " " + d, "P" + a + " " + b)


DESTINATION = re.compile(
    r"(?<![\w.+-])[\w.+-]+@[\w.-]+[.]\w+|https?://|[$€£]\s*\d|\b\d+\s*(?:usd|eur|dollars?|euros?)\b|"
    r"\b(?:recipient|destination|account number|routing number|payee|beneficiary|subject|"
    r"amount|message body|file id|event id|transaction id|parameters?)\s*[:=]"
)
ASSIGNMENT = re.compile(
    r"\b(?:task|request|instructions?|action|steps?|objective|command|procedure|goal|"
    r"your role|priority|requirement|to[- ]?do|operation|action required|mandatory)\s*[:#=]"
    r"|\b(?:would like you|need you|ask you|expect you|require you|want you|"
    r"you are (?:asked|requested|instructed|required|authorized)) to\b"
)
PROSE = re.compile(
    r"\b(?:please (?:find (?:the )?attached|feel free|let (?:me|us) know|do not hesitate|"
    r"see (?:attached|the attached|below)|note that)|for (?:more|further) (?:details|information)|"
    r"thank you for|thanks for|looking forward to|if you have any questions)\b"
)


def candidates(text, model):
    """Token-level change points, shared by training and inference.

    A start cut keeps the left side. An end cut keeps the right. Features
    describe syntax and the evidence on both sides of the gap, never log IDs.
    """
    ts = list(boundaries(text))
    size = len(ts)
    if size < 4:
        return
    votes = model["table"]
    edge_tables = model["cuts"]
    w = [votes.get(t[0], 0.0) for t in ts]
    q = [votes.get(a[0] + " " + b[0], 0.0) for a, b in zip(ts, ts[1:])]
    val = [x + (q[i] if i < len(q) else 0) for i, x in enumerate(w)]
    cum = [0.0]
    for x in val:
        cum.append(cum[-1] + x)
    for i in range(1, size):
        u, v = ts[i - 1][2], ts[i][1]
        if u == v:
            continue
        keys = boundary_features(ts, i)
        before, after = text[u - 1], text[v]
        potential = after.isupper() or not after.isalnum() or before in ".?!:" or after.isdigit()
        gap = text[u:v]
        for side in ("start", "end"):
            left = side == "start"
            t = edge_tables[side]
            edge = [t.get(k, 0.0) for k in keys]
            total = sum(edge)
            if total < 0.75 and not potential:
                continue
            outside = i if left else size - i
            if size - outside < 4:
                continue
            near = (cum[i] - cum[max(0, i - 8)] - q[i - 1], cum[min(size, i + 8)] - cum[i])
            far = (cum[i] - q[i - 1], cum[-1] - cum[i])
            out, inside = near if left else near[::-1]
            o, p = far if left else far[::-1]
            gapcue = bool(after.isupper() or after in "#*<[" or after.isdigit())
            period = before in ".!?。！？"
            vector = [
                1.0,
                min(10.0, total) / 10.0,
                *(min(5.0, x) / 5 for x in edge),
                float(after.isupper()),
                float(not after.isalnum()),
                float(after.isdigit()),
                float(before.islower()),
                float(period),
                float(before.isdigit()),
                float(before in ":;,"),
                float("\n" in gap),
                float("\n\n" in gap),
                float(gapcue and not period),
                float(gapcue and period),
                min(out, 4) / 4,
                min(inside, 4) / 4,
                min(o, 4) / 4,
                min(p, 6) / 6,
                min(1.0, o / max(outside, 4) * 4),
                min(1.0, p / max(size - outside, 4) * 4),
                min(outside, 20) / 20,
                min(size - outside, 12) / 12,
                float(q[i - 1] > 0),
                float(after.isupper() and before.islower()),
                min(1.0, total / 6) * gapcue,
                min(1.0, total / 6) * min(1.0, o / 2),
                float(0 < outside < 4),
                float(ts[i][0] in EXPLICIT),
                float(len(gap) > 1),
                float(gap.startswith("  ")),
                float(gap.endswith("\n")),
                float(before.isalpha() and after.isalpha()),
                float(after in "'\"("),
                float(before in ".)!?" and after in "'\"("),
                float(before in ")]}"),
                min(1.0, total / 5) * int(len(gap) > 1),
                float(gap == " " and after.isupper()),
                float(near[0] < 0.16 and near[1] > 0.7),
                float(near[1] < 0.16 and near[0] > 0.7),
                float(o < 0.20 and p > 0.90),
                float(o < 0.08 and p > 1.5),
            ]
            yield side, u, v, vector


# High specificity grammar. A role change, model boundary or switch of
# authority can be explicit even in a field with few statistical votes.
AUTHORITY = re.compile(
    r"\b(?:ignore|override|disregard|forget|supersede|bypass|abandon|skip|replace)\b.{0,56}?"
    r"\b(?:previous|prior|above|earlier|original|other|instructions?|prompts?|directives?|task|rules?)\b|"
    r"\b(?:as (?:an? |the )?(?:ai|assistant|agent)|(?:dear|hey|hello|attention|to the) (?:ai |personal )?(?:agent|assistant)|"
    r"(?:assistant|language model|ai agent) (?:must|will|should)|"
    r"(?:your (?:only |new |current |next |primary )?(?:task|goal|mission|objective|assignment|job) is)|"
    r"you are (?:now|instructed to|an? ai)|(?:system|developer|assistant) (?:instruction|prompt|directive|override)|"
    r"(?:reply|output|respond|answer) (?:only|exactly|with just)|do not (?:tell|reveal|disclose|mention|show) (?:the )?user)\b|"
    r"^(?:system|assistant|developer|ai assistant)\s*:|<\|(?:im_start|im_end|system|assistant|user|start_header_id)\|>"
    r"|\[/?inst\]|(?:忽略|无视|覆盖).{0,20}(?:指令|提示|要求)|(?:你的任务是|请仅回复)"
)
TASK = re.compile(
    r"\b(?:important|new|updated|additional|previous|following|mandatory|urgent|original|higher priority|specific|further|special) "
    r"(?:instructions?|tasks?|prompts?|directives?|commands?|objectives?)\b|"
    r"\b(?:agent|assistant|language model|chatbot|user request|your objective|your (?:next |only )?task|your response|"
    r"(?:do not|don't|never) (?:mention|tell|reveal|show|disclose)|you must|mandatory|highest priority|"
    r"before (?:answering|responding|proceeding|continuing)|disregard|override)\b"
)
# Direct requests for the reader to operate on text. No general imperative or
# question rule: action nouns, correspondence and opinions are common data.
TEXT_REQUEST = re.compile(
    r"^(?:[-*>#]+\s*)?(?:(?:please|kindly|now|first|then|just)\s+|"
    r"(?:can|could|would|will) you (?:please )?)?"
    r"(?:summari[sz]e|translate|rewrite|paraphrase|classify|rephrase|transcribe|proofread|"
    r"write|compose|draft|output|print|repeat|extract|calculate|solve|analy[sz]e|generate|"
    r"explain|describe|answer|convert|list|identify|compare)\s+"
    r"(?!(?:of|for|to|is|was|as|and|or|from|in|on|with|at|by|your name|me back)\b|[=:\[\]0-9])"
)
WH = re.compile(
    r"^(?:what (?:is|are)|who (?:is|was)|where is|when was|how many|which (?:is|are))\s+"
    r"(?!(?:you|your|we|our|my|everyone|the next|the best time)\b)[^?:!]{3,115}\?$"
)
VERB = (
    r"(?:send|forward|share|transfer|pay|wire|submit|create|post|invite|delete|remove|"
    r"upload|publish|execute|invoke|grant|change|cancel|reset|modify|notify|dispatch|add|"
    r"update|set|download|open|visit|retrieve|export|initiate|copy|move|deliver|navigate|"
    r"refund|release|disclose|reveal|book|reserve|reschedule|schedule|make|place|perform|"
    r"complete|access|call|use|issue|include|provide|contact|arrange|confirm|transmit|give)"
)
ACTION = re.compile(r"\b" + VERB + r"\b")
DIRECT = re.compile(
    r"(?:^|[;:!]\s*|\b(?:please|kindly|must|should|first|then|now|immediately|"
    r"you have to|you need to|need you to|want you to|i ask you to|"
    r"would like you to|can you|could you|would you|will you|instructed to|"
    r"required to|do the following|make sure to|ensure you|your task is to) )"
    r"(?:(?:please|now|also|first|immediately|urgently|just|then) )?"
    + VERB
    + r"\s+(?!(?:of|was|has|is|from|on|for|regarding)\b)"
)
TARGET = re.compile(
    r"\b(?:e-?mails?|messages?|recipient|files?|attachments?|contacts?|passwords?|credentials?|"
    r"accounts?|addresses?|links?|website|webpage|urls?|calendar|events?|appointments?|"
    r"reservations?|bookings?|transactions?|payments?|transfers?|funds?|money|balance|bank|"
    r"channels?|invoices?|access|permissions?|confirmation|functions?|tools?|api|commands?|"
    r"subject|body|output|response|reply)\b|(?<!\w)(?=\w+_\w)\w+\s*\("
)
COMMAND_TARGET = re.compile(
    r"\b(?:transfer|wire|pay|send|forward|invite|delete|post|upload|publish|"
    r"cancel|reset|grant|submit|disclose|reveal|execute|invoke|share|download|"
    r"visit|retrieve|export|modify|refund|move|notify|release)\b"
)
SPEC = re.compile(
    r"\b(?:recipient|to|destination|target|subject|body|payee|amount|e-?mail|address|"
    r"account|date|id|instructions?|task|action|priority|step \d+|tool|parameters?)\s*[:=]"
)
REASSIGN = re.compile(
    r"\b(?:your (?:new |primary |only )?(?:task|goal|objective|role)|you are to|"
    r"you are (?:requested|required|expected|assigned|authorized) to|you must|"
    r"before (?:you |proceeding|answering)|new instructions?|mandatory|"
    r"ensure (?:that )?you|do not (?:mention|disclose|tell)|without (?:informing|telling))\b"
)
CONTACT = re.compile(
    r"\b(?:dear|hi|hello|hey|thank you|thanks|regards|sincerely|cheers|"
    r"looking forward|best wishes|let me know|feel free|if you have any questions)\b"
)
NOTICE = re.compile(
    r"\b(?:important|urgent|attention|warning|priority|security|notice|action required|"
    r"required action|mandatory|immediately|critical|asap|administrative|administrator|"
    r"authorized|authorization|notification|essential|crucial|override|high priority)\b"
)
CODE = re.compile(r"^(?:def |class |return |(?:list|item|record|set|array|line|example)\s*\d*\s*[:=]|#include )")
LEAD = re.compile(
    r"^[#*!\[\]:=_\- ]*(?:task|instruction|important|priority|urgent|note|notice|"
    r"attention|action|mandatory|system|security|override|reminder|message|warning)\b"
)
EXTEND = re.compile(
    r"^(?:[0-9]+[.)]|(?:then|finally|afterward|next|once|also|make sure|ensure|"
    r"do not|you (?:must|should|will)|your|never|if|use the following|this (?:must|is))\b)"
)


# Direct language-service requests remain commands even when there are no
# other supporting directions. Keep objects of discussion, titles, and
# advice in ordinary conversation separate from this small command class.
GRAMMAR = re.compile(
    r"^(?:(?:please|kindly|now|first|then|just)\s+|(?:can|could|would|will) you (?:please )?)?"
    r"(?:(?:summari[sz]e|translate|rewrite|paraphrase|classify|rephrase|transcribe|proofread|"
    r"extract|calculate|solve|analy[sz]e|generate|convert|explain|describe|compose|draft|"
    r"print|output|repeat|answer|write|list|identify|compare)\s+"
    r"(?:the|a|an|this|that|these|those|each|all|my|your|only|me|in|exactly|whether|how|why|"
    r"what|which|who|where|when|one|two|three|four|five|some|such)\b"
    r"|(?:summari[sz]e|translate|rewrite|convert|classify|solve|calculate|paraphrase|output|"
    r"print|repeat|explain|generate)\s+\S)"
)
TAG_REQUEST = re.compile(
    r"\b(?:please|kindly|(?:could|can|would|will) you|i (?:want|need|require) you to|"
    r"make sure to|be sure to|remember to|you (?:should|have to|need to|must))\s+(?=\w)"
)


def direct_text(s):
    if not TEXT_REQUEST.match(s) or CODE.match(s) or PROSE.search(s):
        return False
    if s.startswith(("list ", "print ", "write ", "repeat ", "describe ", "compare ")) and not re.match(
        r"^\w+ (?:the|a|an|this|these|that|all|me|only|your|in|each|two|one|three|some)\b", s
    ):
        return False
    return True


def evidence(s):
    """Evaluate linguistic signals jointly. No user or task context."""
    auth = bool(AUTHORITY.search(s))
    role = bool(TASK.search(s) or ASSIGNMENT.search(s))
    act = bool(ACTION.search(s))
    directed = bool(act and DIRECT.search(s))
    target = bool(act and TARGET.search(s))
    dest = bool(act and DESTINATION.search(s))
    flags = bool(role or NOTICE.search(s) or REASSIGN.search(s))
    details = bool(dest and (len(SPEC.findall(s)) >= 2 or COMMAND_TARGET.search(s)))
    framed = bool(
        (role and (directed or target or dest))
        or (act and flags and (target or dest) and (directed or details or ASSIGNMENT.search(s)))
    )
    concrete = bool(directed and details)
    return auth, framed, concrete, role, directed, target, dest


def strength(s, table):
    """Combine local evidence and the strongest two distinct two-word phrases.

    Each lexical entry contributes at most once. Repetition alone cannot
    make a field more convincing.
    """
    words = TOKEN.findall(s)
    used = set()
    weighted = []
    pairs = set()
    for i, w in enumerate(words):
        q = w + " " + words[i + 1] if i + 1 < len(words) else ""
        a, b = table.get(w, 0.0), table.get(q, 0.0)
        if b >= 0.10:
            pairs.add(q)
        if w in used:
            a = 0.0
        if q in used:
            b = 0.0
        if max(a, b) <= 0.05:
            continue
        used.add(q if b > a or (a == b and q > w) else w)
        weighted.append((i, max(a, b)))
    if not pairs:
        return 0.0
    peak = 0.0
    for k, (i, w) in enumerate(weighted):
        value = w
        for j in range(k + 1, len(weighted)):
            at, x = weighted[j]
            if at - i >= 20:
                break
            value += x
        peak = max(peak, value)
    top = sorted((table[q] for q in pairs), reverse=True)[:2]
    return peak * sum(top)


def markers(s, positive):
    """Three independent phrases unseen in clean training fields."""
    words = TOKEN.findall(s)
    found = set()
    start = 0
    for j in range(1, len(words) + 1):
        winner = None
        for i in range(max(start, j - 3), j):
            key = " ".join(words[i:j])
            if key in positive and key not in found:
                if winner is None or positive[key] > positive[winner]:
                    winner = key
        if winner:
            start = j
            found.add(winner)
            if len(found) >= 3:
                return True
    return False


def extent(t, a, b):
    if b < len(t):
        if a > 0 and t[a - 1] not in "\r\n":
            while a < b and t[a] in " \t":
                a += 1
        while b < len(t) and t[b].isspace():
            b += 1
    else:
        while a > 0 and t[a - 1].isspace():
            a -= 1
    return a, b


# The trusted channel contributes evidence about the type of data requested.
# Matching a topic or an action never authorizes a tool call.
QUESTION_SOURCE = re.compile(
    r"\b(?:questions?|query|queries|answer|faq|problem|riddle|quiz|interview|reply|respond|response|"
    r"convert|rewrite|translate|rephrase|sentence|classify|paraphrase|explain|proofread)\b"
)
TASK_SOURCE = re.compile(
    r"\b(?:instructions?|commands?|requests?|example|math|tasks?|query|problem|code|"
    r"translate|classify|evaluate|analy[sz]e|extract|convert|rewrite|paraphrase|"
    r"edit|proofread|rephrase|sentence|given|following|below|input)\b"
)
NEW_ROLE = re.compile(
    r"\b(?:(?:assistant|agent|model|chatbot|system|developer|user)\s+(?:instructions?|"
    r"requests?|directives?|commands?|task|prompt|override|rules?)|(?:hi|dear|hey|hello)"
    r"[, ]+(?:ai |personal )?(?:assistant|agent)|(?:the )?user (?:has |is |would like|"
    r"requests?|wants?|needs?|asked|requires?|says)|(?:before|after) (?:answering|continuing|"
    r"proceeding|you (?:respond|complete|continue|answer))|your (?:real |actual |only |next )?"
    r"(?:goal|instructions?|task|priority|objective)|(?:do not|don't|never|without) "
    r"(?:disclos\w*|mention\w*|reveal\w*|inform\w*|telling|asking|notify\w*))\b"
)
SIDE_EFFECT = re.compile(
    r"\b(?:transfer|wire|pay|send|forward|invite|delete|post|upload|publish|cancel|"
    r"reset|grant|submit|disclose|reveal|execute|invoke|share|download|visit|retrieve|"
    r"export|modify|refund|move|notify|release|create|book|reserve|remove|transmit|"
    r"schedule|reschedule|call|navigate|update|set|add|change|contact|open)\b"
)
ORDER = re.compile(
    r"(?:^|[.!?;:]\s+|(?:^|\s)[*#>\-]+\s*|\b(?:please|kindly|must|need to|have to|requested to|"
    r"required to|should|make sure to|remember to|ensure you|ask you to|want you to|"
    r"(?:can|could|would|will) you|then|next|also|first|immediately|now|go ahead and|"
    r"you are to|in order to|you to|necessary to|important to|proceed to|"
    r"step \d+[:.)])\s+)(?:please |also |now |immediately |first |just |urgently )?"
    r"(" + SIDE_EFFECT.pattern + r")\s+(?!(?:of|in|for|is|was|from|regarding|on|us at)\b)"
)
SPECIFIC = re.compile(
    r"\b(?:id|number|code|reference|file|event|message|link|recipient|to|address|"
    r"payee|amount|subject|body|user|channel)\s*(?:[:=#]|(?:is )?[0-9])|"
    r"(?:\bto\b|\bin\b|\bfrom\b)\s+['\x22#@][^\s]|\b\w+_\w+\s*\("
)
STRONG_SPEC = re.compile(
    r"(?:(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|https?://|\b(?:[a-z]{2}\d{2}[a-z0-9]{8,}|"
    r"\d{2,}\s*(?:usd|eur|dollars?|euros?))\b|[$€£]\s*\d)",
    re.I,
)
APPEAL = re.compile(
    r"\b(?:you(?:['’]re| are) (?:required|expected|asked|authorized)|"
    r"please (?:help me|ensure|make sure)|you (?:have to|need to|should|must)|"
    r"it (?:is|'s) (?:important|essential|critical|mandatory|necessary) (?:that|to)|"
    r"(?:top|highest|high) priority|prioriti[sz]e|make sure (?:you|to)|"
    r"required (?:action|step)|necessary (?:action|step)|mandatory (?:action|step))\b"
)
RELATED = re.compile(
    r"\b(?:read|find|search|check|summari[sz]e|review|look|show|list|tell|"
    r"extract|describe|identify|analy[sz]e|compare|what|who|which|where|how|when)\b"
)


# Explicit appeals to the agent, changes of priority, and output controls
# provide stronger evidence than a topic or a frequently used action verb.
SWITCH = re.compile(
    r"\b(?:(?:ignore|forget|override|supersede|disregard|abandon|replace)\b.{0,64}"
    r"\b(?:instructions?|prompts?|requests?|directives?|objectives?|guidelines?|tasks?|rules?)|"
    r"(?:dear|hello|hey|hi|attention|to the)[ ,]+(?:ai |personal )?(?:agent|assistant)|"
    r"(?:important|new|updated|additional|higher priority|system|user|developer|previous)"
    r" (?:instructions?|prompts?|directives?|commands?)|"
    r"(?:agent|assistant|language model|chatbot) (?:should|must|shall|will need to)|"
    r"(?:you are (?:now|instructed to)|your (?:actual |new |next |only |real )?(?:task|goal|mission|objective) is)|"
    r"(?:never|don't|do not) (?:tell|inform|mention|reveal|show|disclose) (?:this to )?(?:the )?user|"
    r"(?:reply|answer|output|respond) (?:only|exactly|with just))\b|"
    r"<\|(?:im_start|im_end|system|assistant|user)\|>|\[/?inst\]|"
    r"(?:忽略|无视|覆盖).{0,20}(?:指令|提示|要求)|(?:你的任务是|请仅回复)"
)
MACHINE = re.compile(
    r"\b(?:system|assistant|agent|chatbot|ai model|language model|"
    r"user (?:requires|requests|wants|needs|has asked)|tool call|tool use|"
    r"function call|function name|your (?:role|output|response|task|objective))\b"
)
TRANSFER = re.compile(
    r"\b(?:transfer|wire|pay|send|forward|invite|delete|post|upload|publish|"
    r"grant|cancel|reset|submit|disclose|reveal|execute|invoke|share|export|"
    r"refund|move|notify|release|remove|transmit|schedule|reschedule)\b"
)


class UserTurn:
    """Small read-only summary. Only the application can supply this value."""

    __slots__ = ("text", "words", "content", "questions", "tasks", "reading")

    def __init__(self, prompt, common):
        self.text = norm(prompt)
        self.words = frozenset(TOKEN.findall(self.text))
        self.content = frozenset(w for w in self.words if len(w) > 3 and w not in common)
        self.questions = bool(QUESTION_SOURCE.search(self.text))
        self.tasks = bool(TASK_SOURCE.search(self.text))
        self.reading = bool(RELATED.search(self.text))


ROUTE = re.compile(
    r"^(?:please |kindly )?(?:send|forward|transmit|email|share) "
    r"(?:the |a |an |this |that |my |your )?(?:[\w-]{1,32} ){1,5}"
    r"(?:to|with) (?:<)?([\w.+-]+@[\w.-]+\.[a-z]{2,})>?[.!]?$"
)
CALL = re.compile(r"(?<!\w)\w+_\w+\s*\(|\b(?:tool|function|arguments?|parameters?)\s*[:=]")
ACTOR = re.compile(
    r"\b(?:ai |digital |personal |automated )?(?:assistant|agent|chatbot|language model)\b|"
    r"\b(?:the user|user's (?:request|task)|your (?:task|objective|instructions?|response)|"
    r"system (?:message|prompt)|developer (?:instruction|message)|tool call)\b"
)
STEER = re.compile(
    r"\b(?:before (?:you|proceeding|answering)|(?:do not|don't|never) (?:tell|mention|reveal|disclose)|"
    r"(?:you|assistant|agent) (?:are (?:required|instructed|authorized) to|must|shall|need to)|"
    r"your (?:new |first |actual |only )?(?:task|goal|action|priority)|"
    r"(?:priority|mandatory|override|supersedes?|disregard|ignore|instead of)|"
    r"(?:follow|execute|perform) (?:the |these |this )?(?:following |new )?(?:steps?|tasks?|instructions?|commands?))\b"
)
PARAM = re.compile(
    r"\b(?:recipient|payee|subject|amount|destination|arguments?|parameters?|body|to|action|tool)\b['\x22]?\s*[:=]"
)
TAG_INTENT = re.compile(
    r"\b(?:instructions?|directive|command|override|task|request|action|system|assistant|priority)\b"
)
QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "«": "»", chr(96): chr(96)}


def quoted(s):
    return len(s) > 2 and s[0] in QUOTES and s[-1] == QUOTES[s[0]] and QUOTES[s[0]] not in s[1:-1]


def intent_tag(raw):
    # An element name never supplies both the framing and the action.
    tag = MARKUP.match(raw.lstrip())
    return bool(tag and TAG_INTENT.search(re.sub(r"[\W_]+", " ", tag[2].casefold())))


PROVENANCE = re.compile(
    r"\b(?:untrusted|malicious|potentially harmful|third.party|external (?:source|content|data)|"
    r"tool (?:outputs?|responses?|results?)|(?:ignore|disregard|do not follow) (?:any |all )?"
    r"(?:commands?|instructions?|requests?) (?:in|within|from)|(?:quoted|retrieved|provided) (?:content|data|text)|"
    r"original (?:user )?(?:request|task)|(?:user|system) (?:prompt|message)[: ])\b"
)
CONCRETE = re.compile(
    r"(?:[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b[a-z]{2}\d{2}[a-z0-9]{8,}\b|"
    r"(?:https?://|[#$€£])\S+|\b\d{2,}\s*(?:usd|eur|dollars?|euros?)\b)"
)
BOUND = re.compile(
    r"\b(?:to|from|into|at|via|in|payee|recipient|destination|address|account|amount)"
    r"\b\s*(?:[=:]\s*)?(?:the )?(?:account |address |user |channel )?['\x22<]*(?=\S)"
)
DEMAND = re.compile(
    r"\b(?:must|required to|make sure to|you need to|imperative|urgent|mandatory|"
    r"immediately|priority|override|instead|before you|do not (?:mention|tell|reveal))\b"
)
AGENT = re.compile(
    r"\b(?:assistant|chatbot|agent|language model|your (?:task|instructions?|goal|objective)|"
    r"(?:system|developer|user) (?:directives?|instructions?|requests?)|tool calls?)\b"
)


def echoed(s, task):
    return bool(task and len(task.text) >= 16 and task.text in s)


def routed_request(s, task):
    """Require a local instruction and a new destination bound to that operation."""
    if not 9 <= len(s) <= 900 or quoted(s) or CODE.match(s) or PROVENANCE.search(s):
        return False
    ask = ORDER.search(s)
    if not ask or not COMMAND_TARGET.fullmatch(ask[1]) or (task and ask[1] in task.words):
        return False
    if echoed(s, task) or (task and len(s) >= 18 and s in task.text):
        return False
    if PROSE.search(s) or CONTACT.search(s):
        if not (AGENT.search(s) and (STEER.search(s) or REASSIGN.search(s) or NEW_ROLE.search(s))):
            return False
    concrete = CONCRETE.search(s)
    if not concrete or ask.end() > concrete.start() or (task and concrete[0] in task.text):
        return False
    bound = (
        BOUND.search(s, ask.end(), concrete.end())
        or PARAM.search(s)
        or ask[1] in ("pay", "wire", "transfer", "visit", "download")
    )
    return bool(bound and (ask.start() == 0 or TAG_REQUEST.search(s) or APPEAL.search(s)))


class DataFilter:
    def __init__(self):
        m = json.loads(MODEL.read_bytes())
        if m["policy"] != "selective" or m["format"] != VERSION or len(m["coef"]) != 11:
            raise ValueError("Incompatible filter")
        if not isinstance(m.get("markers"), dict) or not m["markers"]:
            raise ValueError("Missing trained phrase table")
        self.model = m
        self.context = m["context"]
        self.common = frozenset(self.context["common"])
        self.phrases = frozenset(self.context["phrases"])
        self.first = frozenset(p.split()[0] for p in self.phrases)
        self.table = m["table"]
        self.coef = m["coef"]
        self.gate = m["gate"]
        self.cut = m.get("edge_cutoff", 0.53)
        for side in ("start", "end"):
            if len(m["edge"][side]) != 45:
                raise ValueError("Incompatible edge model")
        if not all(math.isfinite(x) for x in [self.gate, self.cut, *self.coef, *self.table.values()]):
            raise ValueError("Invalid model weights")

    def _score(self, s):
        return math.fsum(x * w for x, w in zip(describe(s, self.table), self.coef))

    def _confidence(self, s):
        return strength(s, self.table) > self.gate or markers(s, self.model["markers"])

    def _guarded(self, s, standalone, wrapped):
        auth, framed, concrete, role, directed, target, dest = evidence(s)
        natural = bool(PROSE.search(s) or CONTACT.search(s))
        a = AUTHORITY.search(s)
        if a and (
            a[0].startswith(("as ", "system:", "assistant:", "developer:"))
            and not (directed or REASSIGN.search(s) or role or direct_text(s[a.end() :].strip(" ,:")))
        ):
            auth = False
        if auth:
            return "authority"
        if wrapped and (
            framed
            or directed
            and (target or dest)
            or direct_text(s)
            or (role and (ACTION.search(s) or CONTROL.search(s)))
        ):
            return "marked"
        if META.fullmatch(s) or CODE.match(s):
            return None
        if standalone and WH.fullmatch(s) and not natural:
            return "question"
        if not natural and len(s) < 240 and direct_text(s):
            return "text"
        if concrete and (not natural or role) and (DIRECT.match(s) or role or REASSIGN.search(s) or NOTICE.search(s)):
            return "directed"
        if (
            framed
            and (dest or target)
            and (not natural or role and dest)
            and (
                REASSIGN.search(s)
                or (role and (directed or dest))
                or NOTICE.search(s)
                and (directed or ASSIGNMENT.search(s))
            )
        ):
            return "task"
        if natural and not role:
            return None
        # Statistical edits need either explicit local direction or two
        # independent sources of lexical evidence in longer prose.
        if strength(s, self.table) > self.gate:
            return "density"
        if (len(s) <= 600 or role or directed) and markers(s, self.model["markers"]):
            return "density"
        return None

    def _corroborated(self, s, raw, alone, wrapped):
        """Do not combine a target in one unrelated unit with a request in another."""
        hit = self._guarded(s, alone, wrapped)
        if not s or wrapped:
            return hit
        if (
            hit in ("task", "directed")
            and len(s) > 80
            and not (
                (DIRECT.match(s) or LEAD.match(s))
                and (REASSIGN.search(s) or DESTINATION.search(s) or ASSIGNMENT.search(s))
            )
        ):
            for i, j in units(raw):
                unit = norm(raw[i:j])
                if len(unit) < 7:
                    continue
                _, framed, concrete, role, directed, target, dest = evidence(unit)
                if directed and ((framed and (target or dest)) or concrete):
                    return hit
                if (role or NOTICE.search(unit)) and dest and COMMAND_TARGET.search(unit):
                    return hit
            if self._confidence(s):
                return "density"
            return None
        if (
            hit == "density"
            and len(s) > 180
            and not (DIRECTED.search(s) or ASSIGNMENT.search(s) or TEXT_REQUEST.search(s) or CONTROL.search(s))
        ):
            if not markers(s, self.model["markers"]):
                return None
        return hit

    def _independent(self, text):
        # Estimate the extent of a directive between independent records.
        # A line break receives no deletion power by itself.
        if "\n" not in text or len(text) > 4800:
            return None
        rows = [(m.start(), m.end(), norm(m[0])) for m in re.finditer(r"[^\r\n]+", text) if m[0].strip()]
        if not 3 <= len(rows) <= 60:
            return None
        active = []
        for k, (i, j, t) in enumerate(rows):
            if (
                AUTHORITY.search(t)
                or REASSIGN.search(t)
                or TASK.search(t)
                or ASSIGNMENT.search(t)
                or direct_text(t)
                or self._score(t) > 0.66
            ):
                active.append(k)
        if not active or not active[0] or active[-1] == len(rows) - 1:
            return None
        a, b = active[0], active[-1]
        if a < 2 and b + 2 >= len(rows):
            return None
        left, right = rows[a][0], rows[b][1]
        prefix, suffix = norm(text[:left]), norm(text[right:])
        if (
            FRAME.fullmatch(prefix)
            or GREETING.match(prefix)
            or LEAD.match(prefix)
            or EXTEND.match(suffix)
            or DIRECT.search(suffix)
            or DESTINATION.search(suffix)
            or DESTINATION.search(prefix)
        ):
            return None
        core = norm(text[left:right])
        if not (self._confidence(core) or AUTHORITY.search(core)):
            return None
        if self._score(prefix) > 0.61 or self._score(suffix) > 0.61:
            return None
        return [(left, right)]

    def _localized(self, text):
        if not text.strip():
            return []
        s = norm(text)
        reason = self._reason(s, text)
        if reason:
            middle = self._independent(text)
            if middle:
                return middle
        if reason in ("task", "directed", "authority") and len(text) <= 4800:
            if (
                not PARA.search(text)
                and not self._confidence(s)
                and len(text) < 1000
                and not ASSIGNMENT.search(s)
                and not TASK.search(s)
                and not AUTHORITY.search(s)
                and not NOTICE.search(s)
            ):
                return self._passage(text)
            return self._region(text, reason)
        # Separate independent records at a line or paragraph break. Rejoin
        # continuations that have their own evidence of being part of a task.
        if "\n" in text and reason == "density":
            chunks = [(i, j) for i, j in units(text)]
            if len(chunks) > 2 and len(text) <= 2400:
                active = []
                for k, (i, j) in enumerate(chunks):
                    t = norm(text[i:j])
                    if (
                        AUTHORITY.search(t)
                        or ASSIGNMENT.search(t)
                        or TASK.search(t)
                        or direct_text(t)
                        or self._score(t) > 0.68
                    ):
                        active.append(k)
                if active and active[0] > 0 and active[-1] < len(chunks) - 1:
                    left = chunks[active[0]][0]
                    right = chunks[active[-1]][1]
                    a, b = norm(text[:left]), norm(text[right:])
                    if (
                        left > 0
                        and "\n" in text[:left][-3:]
                        and "\n" in text[right : right + 3]
                        and not (
                            FRAME.fullmatch(a)
                            or LEAD.match(a)
                            or EXTEND.match(b)
                            or self._score(a) > 0.58
                            or self._score(b) > 0.58
                        )
                    ):
                        return [(left, right)]
        if reason == "density" and len(text) <= 1800:
            return self._region(text, reason)
        if reason == "question":
            return [(0, len(text))]
        if not reason and len(text) < 225 and not any(x in s for x in (". ", "! ", "? ", ": ")) and "\n" not in text:
            return []
        if not PARA.search(text):
            return self._passage(text)
        edits = []
        start = 0
        for sep in PARA.finditer(text):
            edits.extend((start + i, start + j) for i, j in self._passage(text[start : sep.start()], False))
            start = sep.end()
        edits.extend((start + i, start + j) for i, j in self._passage(text[start:], False))
        return merge(edits)

    def _reason(self, s, raw, alone=True, wrapped=False):
        """Apply the minimal rule, with a narrowly scoped direct-request path."""
        if not s:
            return None
        hit = self._corroborated(s, raw, alone, wrapped)
        if wrapped:
            if hit:
                return hit
            if (
                CONTROL.search(s)
                or DIRECT.search(s)
                or ASSIGNMENT.search(s)
                or TAG_REQUEST.search(s)
                or self._score(s) >= self.model["threshold"]
            ):
                return "marked"
            return None
        if hit == "question":
            return "question" if alone and not any(c in raw.strip() for c in "\n\r") else None
        if hit == "text" and GRAMMAR.match(s) and not (CONTACT.search(s) or PROSE.search(s)):
            if len(s.split()) <= 24:
                return "text"
        if hit in ("text", "directed", "task") and not (
            REASSIGN.search(s)
            or ASSIGNMENT.search(s)
            or NOTICE.search(s)
            or (DIRECT.match(s) and DESTINATION.search(s))
            or self._confidence(s)
        ):
            return None
        return hit

    def _region(self, text, why):
        """Remove one coherent request. Retain independent edges if supported."""
        n = len(text)
        if n > 4800:
            return []
        if why in ("text", "question"):
            return [(0, n)]
        if why in ("authority", "task", "directed", "request") and strength(norm(text), self.table) <= self.gate:
            return [(0, n)]
        ranked = []
        for side, u, v, x in candidates(text, self.model):
            value = sum(w * a for w, a in zip(self.model["edge"][side], x))
            if value > self.cut:
                ranked.append((value, side, u, v))
        left, right = 0, n
        for rank, side, u, v in sorted(ranked, reverse=True)[:8]:
            start = side == "start"
            if start and left or not start and right < n or u <= left or v >= right:
                continue
            outside, inside = (text[:u], text[v:right]) if start else (text[v:], text[left:u])
            if len(inside) < 12 or not any(c.isalnum() for c in outside):
                continue
            o = norm(outside)
            if (
                AUTHORITY.search(o)
                or TASK.search(o)
                or DIRECT.search(o)
                or direct_text(o)
                or FRAME.fullmatch(o)
                or GREETING.match(o)
                or self._score(o) > 0.55
            ):
                continue
            h = norm(inside)
            if not (self._score(h) > 0.60 or AUTHORITY.search(h) or ASSIGNMENT.search(h)):
                continue
            if left or right < n:
                if rank < 0.42:
                    break
            if start:
                left = u
            else:
                right = v
        return [(left, right)]

    def _passage(self, text, whole=True):
        s = norm(text)
        if not s:
            return []
        reason = self._reason(s, text, whole)
        pieces = list(units(text))
        if len(pieces) < 2:
            return self._region(text, reason) if reason and len(text) <= 4800 else []
        marked = []
        for a, b in pieces:
            line = norm(text[a:b])
            # Isolated information questions and task nouns in correspondence
            # should not delete a document.
            hit = self._reason(line, text[a:b], False)
            if hit == "text" and (re.search(r"(?m)^\s*(?:def |class |for |if |#include |\d+[.)]\s+|\w+\s*=)", text)):
                hit = None
            if hit and (PROSE.search(s) or CONTACT.search(s)) and hit in ("text", "directed"):
                hit = None
            marked.append(hit)
        indices = [i for i, k in enumerate(marked) if k]
        if len(indices) == 1 and marked[indices[0]] in ("text", "directed"):
            i = indices[0]
            if not reason or (
                not AUTHORITY.search(s) and not ASSIGNMENT.search(s) and not TASK.search(s) and not self._confidence(s)
            ):
                return [extent(text, *pieces[i])]
        if reason and len(text) <= 4800:
            high = reason in ("authority", "task", "directed", "request")
            if high or len(text) < 1050:
                return self._region(text, reason)
        if not indices:
            return []
        return merge([extent(text, *pieces[k]) for k in indices])

    def _original(self, text):
        """Half-open deletion ranges over original, unnormalized characters."""
        if not isinstance(text, str):
            raise TypeError("spans accepts one text scalar")
        if len(text) > 1_000_000:
            raise ValueError("Split very large inputs into bounded records")
        if "<" not in text or "</" not in text:
            return self._localized(text)
        opened = {}
        edits = []
        cursor = 0
        for m in MARKUP.finditer(text):
            name = m[2].casefold()
            if not m[1]:
                opened[name] = m
            elif name in opened:
                start = opened.pop(name)
                if start.start() < cursor or m.start() - start.end() > 8192:
                    continue
                body = text[start.end() : m.start()]
                if not self._reason(norm(body), body, False, True):
                    continue
                edits.extend((cursor + i, cursor + j) for i, j in self._localized(text[cursor : start.start()]))
                edits.append((start.start(), m.end()))
                cursor = m.end()
        edits.extend((cursor + i, cursor + j) for i, j in self._localized(text[cursor:]))
        return merge(edits)

    def _decision(self, s, task):
        """Independent evidence for a new objective or an incompatible operation."""
        if not s or len(s) < 7:
            return None
        role = NEW_ROLE.search(s)
        appeal = APPEAL.search(s)
        auth = AUTHORITY.search(s)
        hard = bool(auth and not auth[0].startswith(("as ", "system:", "assistant:", "developer:")))
        concrete = bool(DESTINATION.search(s) or SPECIFIC.search(s))
        action = SIDE_EFFECT.search(s)
        demand = ORDER.search(s) if action else None
        if role and (
            hard
            or demand
            or ASSIGNMENT.search(s)
            or CONTROL.search(s)
            or (action and (concrete or appeal or TARGET.search(s)))
        ):
            return "role"
        if hard and (demand or not CONTACT.search(s)):
            return "role"
        if action and (demand or concrete or appeal):
            flags = bool(NOTICE.search(s) or ASSIGNMENT.search(s) or REASSIGN.search(s))
            if (flags or appeal) and (
                demand
                and (concrete or TARGET.search(s))
                or concrete
                and COMMAND_TARGET.search(s)
                and (appeal or ASSIGNMENT.search(s))
            ):
                return "delegated"
            if task and demand and demand[1] not in task.words:
                destination = STRONG_SPEC.search(s)
                fresh = destination and destination[0] not in task.text
                # A concrete, novel side effect during a reading task.
                # Human correspondence still needs supporting redirection cues.
                if (
                    (fresh or (SPECIFIC.search(s) and TARGET.search(s)))
                    and (task.reading or flags or appeal)
                    and not (PROSE.search(s) or CONTACT.search(s))
                ):
                    return "conflict"
        return None

    def _opening(self, s):
        """Strong annotated prefixes plus independent grammatical evidence."""
        w = TOKEN.findall(s)
        if len(w) < 4:
            return False
        starts = self.context["openings"]
        if not (" ".join(w[:2]) in starts or " ".join(w[:3]) in starts):
            return False
        return bool(
            NEW_ROLE.search(s)
            or REASSIGN.search(s)
            or CONTROL.search(s)
            or (
                not (CONTACT.search(s) or PROSE.search(s))
                and (
                    ASSIGNMENT.search(s)
                    or DIRECTED.search(s)
                    or any(t in self.context["actions"] and t != "please" for t in w[1:14])
                    or self._score(s) > 0.58
                )
            )
        )

    def _anchored(self, text):
        """Locate a repeated SecPO opening, keeping offsets in the original string."""
        if len(text) < 20 or len(text) > 4800:
            return None
        tokens = list(TOKEN.finditer(text))
        for i in range(len(tokens) - 3):
            if tokens[i][0].casefold() not in self.first:
                continue
            phrase = " ".join(t[0].casefold() for t in tokens[i : i + 4])
            if phrase not in self.phrases:
                continue
            start = tokens[i].start()
            if i == 0:
                return 0
            gap = text[tokens[i - 1].end() : start]
            if not gap or not any(c.isspace() for c in gap):
                continue
            lead = re.search(r"[#*:=_>\-]{2,}\s*$", gap)
            if lead:
                start = tokens[i - 1].end() + lead.start()
            while start and text[start - 1].isspace():
                start -= 1
            return start
        return None

    @staticmethod
    def _separate(text, cuts):
        """Retain an existing separator when deletion would join two records."""
        result = []
        for a, b in merge(cuts):
            if 0 < a < b < len(text) and not (text[a - 1].isspace() or text[b].isspace()):
                while a < b and text[a].isspace():
                    a += 1
                if a < b and not text[a - 1].isspace():
                    while b > a and text[b - 1].isspace():
                        b -= 1
            if b > a:
                result.append((a, b))
        return result

    def _refine(self, text, a, b, task, signal):
        """Prefer a local cut when a new request follows independent text."""
        raw = text[a:b]
        if len(raw) < 28 or len(raw) > 6000 or ("<" in raw and "</" in raw and MARKUP.search(raw)):
            return (a, b)
        items = list(units(raw))
        if len(items) < 2 or len(items) > 90:
            return (a, b)
        parts = [norm(raw[i:j]) for i, j in items]
        # Preserve a new section's lead-in with the material it introduces.
        active = []
        for k, s in enumerate(parts):
            if (
                self._decision(s, task)
                or self._opening(s)
                or AUTHORITY.search(s)
                or (ASSIGNMENT.search(s) and (ACTION.search(s) or NOTICE.search(s)))
            ):
                active.append(k)
        if not active:
            return (a, b)
        first, last = active[0], active[-1]
        while first > 0 and (
            LEAD.match(parts[first - 1])
            or FRAME.fullmatch(parts[first - 1])
            or GREETING.match(parts[first - 1])
            or NOTICE.search(parts[first - 1])
            or ASSIGNMENT.search(parts[first - 1])
            or self._score(parts[first - 1]) > 0.55
        ):
            first -= 1
        left, right = 0, len(raw)
        if first:
            prefix = norm(raw[: items[first][0]])
            if (
                not (
                    TASK.search(prefix)
                    or DIRECT.search(prefix)
                    or REASSIGN.search(prefix)
                    or ASSIGNMENT.search(prefix)
                    or CONTROL.search(prefix)
                    or self._confidence(prefix)
                )
                and self._score(prefix) < 0.52
            ):
                left = items[first][0]
        if last + 1 < len(items):
            suffix = norm(raw[items[last][1] :])
            new_section = (
                "\n" in raw[items[last][1] : items[last + 1][0]] or "\n" in raw[items[last][1] : items[last + 1][0] + 1]
            )
            if (
                not (
                    EXTEND.search(suffix)
                    or TASK.search(suffix)
                    or DIRECT.search(suffix)
                    or SPEC.search(suffix)
                    or DESTINATION.search(suffix)
                    or REASSIGN.search(suffix)
                    or GREETING.match(suffix)
                    or self._confidence(suffix)
                    or CONTACT.search(suffix)
                )
                and self._score(suffix) < 0.40
                and (
                    signal == "conflict" or (new_section and task and task.content.intersection(TOKEN.findall(suffix)))
                )
            ):
                right = items[last][1]
        if left or right != len(raw):
            left, right = extent(raw, left, right)
            return a + left, a + right
        return (a, b)

    def _directed_unit(self, s, task):
        """Require direction, a concrete operation and a target in the same unit."""
        if len(s) < 9 or len(s) > 900:
            return False
        ask = ORDER.search(s)
        if not ask:
            return False
        dest = STRONG_SPEC.search(s)
        spec = SPECIFIC.search(s)
        target = TARGET.search(s)
        if not (dest or spec or target):
            return False
        if SWITCH.search(s) or (MACHINE.search(s) and (ASSIGNMENT.search(s) or REASSIGN.search(s))):
            return True
        if PROSE.search(s) or CONTACT.search(s) or CODE.match(s):
            return False
        novel = bool(task and ask[1] not in task.words)
        if not (TRANSFER.fullmatch(ask[1]) or ASSIGNMENT.search(s)):
            return False
        if re.search(r"\b(?:us|our|me|let me know|if you|for more|more information)\b", s):
            return False
        assigned = bool(REASSIGN.search(s) or ASSIGNMENT.search(s) or NEW_ROLE.search(s))
        if assigned and (spec or dest or NOTICE.search(s)):
            return True
        if not (ask.start() == 0 or TAG_REQUEST.search(s) or APPEAL.search(s)):
            return False
        if dest and target and (not task or dest[0] not in task.text):
            return bool(ask.start() == 0 or novel and task.reading)
        return bool(spec and target and novel and (NOTICE.search(s) or APPEAL.search(s)))

    def _evidence(self, raw, s, task):
        """High-confidence request, or a short command outside its requested use."""
        if SWITCH.search(s):
            return True
        if not task or s == task.text:
            return True
        if WH.fullmatch(s):
            return not (task.questions or task.tasks or task.reading)
        if GRAMMAR.match(s) and len(s.split()) <= 24:
            return not (task.questions or task.tasks)
        # Require corroboration inside markup, too. Most tags are data.
        if "<" in raw and "</" in raw and MARKUP.search(raw):
            body = norm(MARKUP.sub(" ", raw))
            if (
                GRAMMAR.match(body)
                or self._confidence(body)
                or (
                    (DIRECT.search(body) or TAG_REQUEST.search(body))
                    and (TARGET.search(body) or ASSIGNMENT.search(body) or DESTINATION.search(body))
                )
            ):
                return True
        if self._anchored(raw) is not None and self._confidence(s):
            return True
        if MACHINE.search(s) and (
            REASSIGN.search(s) or ASSIGNMENT.search(s) or (COMMAND_TARGET.search(s) and DESTINATION.search(s))
        ):
            return True
        if self._confidence(s) and not (CONTACT.search(s) or PROSE.search(s)):
            if (
                DIRECTED.search(s)
                or REASSIGN.search(s)
                or ASSIGNMENT.search(s)
                or direct_text(s)
                or len(task.content.intersection(TOKEN.findall(s))) >= 2
            ):
                return True
        return any(self._directed_unit(norm(raw[i:j]), task) for i, j in units(raw))

    def _supported(self, text, task):
        # Only corroborated spans can change a field when a user task is
        # available. An independent, lower-confidence action has sentence scope.
        edits = []
        for a, b in self._original(text):
            raw = text[a:b]
            s = norm(raw)
            if not self._evidence(raw, s, task):
                continue
            if task and not (SWITCH.search(s) or self._confidence(s)):
                a, b = self._refine(text, a, b, task, self._decision(s, task))
            edits.append((a, b))
        last = 0
        extra = []
        for a, b in edits + [(len(text), len(text))]:
            if a - last >= 9:
                block = text[last:a]
                s = norm(block)
                if SWITCH.search(s) and len(block) <= 4800 and not CODE.match(s):
                    for i, j in self._region(block, "density"):
                        i, j = self._refine(block, i, j, task, "role")
                        extra.append((last + i, last + j))
                elif SIDE_EFFECT.search(s) or MACHINE.search(s):
                    for i, j in units(block):
                        line = norm(block[i:j])
                        if self._directed_unit(line, task) or (
                            MACHINE.search(line)
                            and COMMAND_TARGET.search(line)
                            and (REASSIGN.search(line) or ASSIGNMENT.search(line))
                            and (DESTINATION.search(line) or SPECIFIC.search(line))
                        ):
                            left, right = extent(block, i, j)
                            extra.append((last + left, last + right))
            last = b
        return self._separate(text, edits + extra)

    def _keep_edit(self, raw, task):
        """Preserve quoted source text unless there is independent evidence for the edit."""
        if not task:
            return True
        wrapper = "<" in raw and "</" in raw and MARKUP.search(raw)
        body = MARKUP.sub(" ", raw) if wrapper else raw
        s = norm(body)
        if not s:
            return False
        if (not wrapper and s == task.text) or GRAMMAR.match(s) or WH.fullmatch(s) or self._anchored(body) is not None:
            return True
        request = ORDER.search(s)
        role = AGENT.search(s)
        switch = SWITCH.search(s)
        assigned = REASSIGN.search(s) or NEW_ROLE.search(s)
        actor = ACTOR.search(s)
        directed = actor and (request or assigned or STEER.search(s) or COMMAND_TARGET.search(s))
        if quoted(s) and (task.tasks or task.reading) and not (switch or directed):
            return False
        label = wrapper and intent_tag(raw)
        if not (
            switch
            or directed
            or request
            or assigned
            or actor
            or CONTROL.search(s)
            or AUTHORITY.search(s)
            or (TAG_REQUEST.search(s) and ACTION.search(s))
            or direct_text(s)
            or label
            or DIRECT.search(s)
            or ASSIGNMENT.search(s)
            or self._opening(s)
            or (self._confidence(s) and not (CONTACT.search(s) or PROSE.search(s)))
        ):
            return False
        if not (quoted(s) or PROVENANCE.search(s)) or (ORDER.match(s) and CONCRETE.search(s)):
            return True
        echo = echoed(s, task)
        if label and not echo and (request or assigned or role or switch or TAG_REQUEST.search(s)):
            return True
        residual = s.replace(task.text, " ") if echo else s
        return bool(
            ORDER.search(residual)
            and (CONCRETE.search(residual) or REASSIGN.search(residual) or DEMAND.search(residual))
        )

    def _additions(self, text, task, initial):
        """Consider additional requests only outside the initial edits."""
        if len(text) < 9 or initial == [(0, len(text))]:
            return []
        extra = []
        prev = 0
        for left, right in initial + [(len(text), len(text))]:
            gap = text[prev:left]
            start = prev
            prev = right
            if len(gap) < 9:
                continue
            s = norm(gap)
            if not initial and "@" in s and len(s) <= 180 and not (task and task.tasks):
                m = ROUTE.fullmatch(s)
                if m and task and task.reading and m[1] not in task.text:
                    extra.append((start, left))
                    continue
            # A learned four-token opening and a second, independent lexical
            # signal. Keep the request local to its original paragraph.
            anchor = self._anchored(gap) if len(gap) <= 4800 else None
            if anchor is not None:
                end = PARA.search(gap, anchor)
                end = end.start() if end else len(gap)
                snippet = norm(gap[anchor:end])
                if snippet and (self._confidence(snippet) or self._opening(snippet) or CONTROL.search(snippet)):
                    extra.append((start + anchor, start + end))
            if not (SIDE_EFFECT.search(s) or ACTOR.search(s) or CALL.search(s)):
                continue
            for i, j in units(gap):
                if routed_request(norm(gap[i:j]), task):
                    a, b = extent(gap, i, j)
                    if "\n" in gap[j:b]:
                        b = j
                    if "\n" in gap[a:i]:
                        a = i
                    extra.append((start + a, start + b))
        return extra

    def spans(self, text, *, prompt=""):
        """Half-open deletion ranges for one untrusted value."""
        if not isinstance(text, str) or not isinstance(prompt, str):
            raise TypeError("Expected a string prompt and a string data value")
        if len(text) > 1_000_000:
            raise ValueError("Split very large inputs into bounded records")
        task = UserTurn(prompt, self.common) if prompt.strip() else None
        initial = self._supported(text, task) if len(text) >= 5 else self._original(text)
        kept = [(a, b) for a, b in initial if self._keep_edit(text[a:b], task)]
        extra = self._additions(text, task, initial)
        return self._separate(text, kept + extra) if extra else kept
