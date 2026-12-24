"""Tell whether a comment asks to work on the issue it is on, in the words people use.

``/take`` always works, and a wrong assignment keeps others off an issue. So this reads one sentence at a time, wants
the writer as its subject and this issue as its object, and says no when in doubt.
"""

from __future__ import annotations

import re

# Text that is not the writer's own statement: code, quotes, and the message that an e-mail reply carries below it.
_CODE = re.compile(r"```.*?(?:```|\Z)|<!--.*?(?:-->|\Z)", re.DOTALL)
_QUOTE = re.compile(
    r"^[ \t]*>[^\n]*|^On [^\n]+(?:\n[^\n]+)?wrote:.*\Z", re.MULTILINE | re.DOTALL
)
_INLINE = re.compile(r"`[^`\n]*`")
_MENTION = re.compile(r"@[\w-]+(?:\[bot\])?")
# "@ada working on this" is about ada, not the writer.
_NAMED = re.compile(
    _MENTION.pattern
    + r"[^\S\n]*(?=(?:is |will |was )?(?:work|tak|pick|tackl|claim)ing\b)"
)
_END = re.compile(r"[.!?;:]+(?=\s|$)|\n+| [-\u2013]+ |\u2014")
# A claim comes early in its sentence, and the patterns below are slow on a long one.
_LONGEST = 300
_GREETING = re.compile(
    r"^(?:(?:hi+|hey+|hello|hlo|dear|sir|team|there|all|maintainers?|thanks|ok(?:ay)?|yes|sure)\b[\s,]*)+"
)
_OTHERS = r"you|they|he|she|someone|somebody|anyone|anybody|people"


def _gap(words: int, barred: str = "not") -> str:
    """Up to ``words`` words between two parts of a claim that neither deny it nor say it of someone else."""
    return (
        rf"(?: (?!(?:{barred}|not|\w+n't|never|no|nobody|if|but|about|and|with|that|which|was|had|{_OTHERS})\b)"
        rf"[\w'/-]+){{0,{words}}}?"
    )


_ME = r"\b(?:i|we)"
_TO = _gap(3, "a|an|the")  # Before a verb: "to help fix", not "to get a fix".
_CHANGE = r"(?:pr|prs|pull requests?|fix|patch)\b"
_WORK = (
    r"(?:(?:work|contribut)(?:e|ing)? (?:up)?(?:on|to|with)|volunteer(?:ing)? for"
    r"|(?:contribut|continu|complet|solv|resolv|investigat)(?:e|ing)"
    r"|tak(?:e|ing)(?: up| on| over)?|pick(?:ing)?(?: up)?|tackl(?:e|ing)|handl(?:e|ing)|implement(?:ing)?"
    r"|fix(?:ing)?|claim(?:ing)?|try(?:ing)?(?= (?:this|the) (?:one|issue|task)\b)"
    r"|do(?:ing)?(?= this (?:one|issue|task)\b)|hav(?:e|ing) a go(?= at\b)"
    r"|giv(?:e|ing)(?= (?:this|it)(?: \w+){0,2}? a (?:try|go|shot)\b))"
)
_THIS = (
    rf"(?: (?:this|it)\b| the{_gap(3)} (?:issue|task|feature|one)\b| (?:the|an?|my){_gap(3)} {_CHANGE}"
    r"| (?:issue )?#\d+)"
)
# The same after more words, or a part of the issue: "the HLSL half of this". "Take a look" and "take this as ..."
# take nothing.
_ISSUE = (
    r"(?! (?:a look|advantage|part in|(?:this|it) (?:as|that|to|into|further|approach|opportunity)\b"
    r"|(?:the|my) (?:title|description|example)\b)|[^,()]{0,40} (?:this|the) (?:project|repo|repository|library)\b)"
    rf"(?P<object>(?:(?! (?:but|if|because|when|while|and then)\b)[^,()]){{0,80}}?(?:{_THIS}"
    r"| the [^,()]{1,70}?\b(?:part|portion|half|side|target|backend|importer|generator|output|input|gaps?)\b))"
)
_WANT = (
    r"(?:like|love|want|wanna|wish|happy|glad|willing|interested|intrested|keen|eager|ready|up for|plan|planning|intend"
    r"|going|gonna|looking|opportunity)"
)

_CLAIMS = tuple(
    re.compile(pattern)
    for pattern in (
        rf"\bdibs\b|^ on it$|{_ME}(?:'ve| have)? got this(?: one)?$",
        rf"{_ME}(?:'m| am|'re| are) on (?:it|this)(?: now)?$",
        # I'd like to work on this. Interested in taking this issue. I'm new here and would like to fix this.
        rf"(?:{_ME}\b(?:'\w+)?{_gap(4)}|^{_gap(1)}"
        rf"|{_ME}(?:'m| am)\b(?:(?!\b(?:{_OTHERS})\b)[^,]){{0,60}}? and{_gap(1)})"
        rf" {_WANT}{_TO} {_WORK}{_ISSUE}",
        rf"{_ME} would(?: to)? work (?:up)?on{_ISSUE}",
        # Can I take this one? Mind if I pick this up? Let me take it.
        rf"\b(?:can|could|may|might) i{_TO} {_WORK}{_ISSUE}",
        r"\b(?:can|could|may) i(?: please)? (?:have|get) this (?:issue|task|one)\b",
        rf"\b(?:mind|ok|okay|fine|possible)(?: with \w+)? (?:if i|for me to){_gap(1)} {_WORK}{_ISSUE}",
        rf"\blet me(?: try to| try and)? {_WORK}{_ISSUE}",
        # I'll take this. I can pick this up.
        rf"(?:{_ME}(?:'ll| will| shall)(?! give){_TO}|^ will) {_WORK}{_ISSUE}",
        rf"{_ME}(?:'ll| will) work on the\b",
        rf"{_ME} (?:can|could){_gap(1)} (?:take|pick up|work on|tackle|handle|implement){_ISSUE}",
        # I'm working on this. I've started on a fix. Taking this one.
        rf"{_ME}(?:'m| am|'re| are|'ve been| have been){_gap(2)} (?:working (?:up)?on|starting(?: work)? on|picking up"
        rf"|(?:tak|tackl|pick|claim|fix|solv|handl|implement|investigat)ing){_THIS}",
        rf"{_ME}(?:'ve| have)?{_gap(1)} started (?:working )?on{_THIS}",
        rf"^(?: (?:now|currently|already|also))? (?:working on|starting(?: work)? on|picking up|picking|taking|tackling"
        rf"|claiming){_ISSUE}",
        # Please assign this to me. Can I be assigned this one?
        r"(?:\bassign|\bmind assigning) (?:(?:this|it|the|that|issue|task|project|work|#\d+)\b[^,]{0,40}? )?(?:to )?"
        r"(?:me|mee|us|mr)\b(?! (?:some|any|an?|new|other|another|issues|tasks)\b)",
        rf"\b(?:can|could|may) i(?: please)? (?:be|get) assigned\b|{_ME}\b(?:'\w+)?{_gap(4)} to (?:be|get) assigned\b",
        r"\b(?:this|it|issue|task|one)\b[^,]{0,30}? be assigned to me\b",
        # I have a fix, and will open a pull request. PR coming shortly.
        rf"(?:{_ME}(?: already| also)?(?:'ve got|'ve| have got| have| got)|^ got) (?:a|an|my){_gap(3)} {_CHANGE}"
        r"(?! (?:that|which)? ?(?:needs|depends|requires|is blocked))",
        rf"(?:{_ME}\b(?:(?!\b(?:{_OTHERS}|not|never|once|if)\b).)*?(?:'ll|\bwill|\bcan|\bto|\band){_gap(2)}"
        rf"|\b(?:can|could|may) i|^ will) (?:open|submit|send|raise|prepare|create|make|push|put up)"
        rf"(?: (?:a|an|the|my){_gap(4)})? {_CHANGE}",
        rf"(?:^|,)(?: opening)?(?: a)? {_CHANGE}(?: is)?"
        r" (?:coming|incoming|soon|shortly|to follow|on (?:its|the) way)\b",
        r"^(?: (?:i|we)(?:'ve| have)?)?(?: just)? opened (?:an? )?(?:draft )?(?:pr |pull request )?#\d+"
        r"\b.{0,30}?\b(?:for|fix\w*|address\w*|clos\w*|resolv\w*) (?:this|it)\b",
    )
)
# A question about the work, a vague intention, or a word on another issue.
_NO_CLAIM = re.compile(
    r"^ (?:so |and |but )?(?:how|where|when|why|what|which|who|do i|should i|must i)\b"
    r"|\b(?:maybe|perhaps|some ?day|eventually|wish (?:i|we))\b"
    r"|\b(?:different|another|separate|unrelated) (?:issue|bug|problem|one)\b"
)
# Someone who hands the issue on, or would take it but does not.
_DECLINES = re.compile(
    r"(?:\bnot|n't|\bun) ?(?:be )?able to (?:\w+ )?(?:take|work|continue|finish|get|fix|do)\b"
    r"|\bno longer (?:able|working|interested|have)\b|\bstep(?:ping)? (?:back|away|down)\b"
    r"|\bleav(?:e|ing) (?:it|this)(?: \w+){0,2}? (?:to|for) |\bunassign me\b|\bgiv(?:e|ing) (?:it|this) (?:up|back)\b"
    r"|(?:\bnot|n't|\bnever)(?: \w+){0,2}? assign\b"
    r"|\b(?:but|however|though|unfortunately),? (?:i|we)\b(?:'\w+)?(?: \w+)? ?(?:\w*n't|not|cannot|no)\b"
)
_NUMBER = re.compile(r"#(\d+)|/issues/(\d+)")


def sentences(body: str | None) -> list[str]:
    """The sentences the writer of ``body`` wrote, in lower case and without greetings, code and quotes."""
    text = (body or "").replace("\r\n", "\n").replace("\u2019", "'")
    text = _QUOTE.sub("", _CODE.sub("\n", text))
    text = _NAMED.sub("someone ", _INLINE.sub("code", text))
    text = _MENTION.sub(" ", text).lower()
    found = []
    for part in _END.split(text):
        part = re.sub(r"\s+", " ", part).strip(" ,*_")
        if part := _GREETING.sub("", part):
            found.append(part[:_LONGEST])
    return found


def asks(body: str | None, number: int) -> bool:
    """Whether the comment ``body`` on issue ``number`` asks for that issue, or says its writer is working on it."""
    said = [f" {sentence}" for sentence in sentences(body)]
    if any(_DECLINES.search(sentence) for sentence in said):
        return False
    return any(_claims(sentence, number) for sentence in said)


def _claims(sentence: str, number: int) -> bool:
    if _NO_CLAIM.search(sentence):
        return False
    # "I'd like to work on #12 and #13" is about those two, wherever it is written; "Opened #12 for this" is not.
    named = {int(a or b) for a, b in _NUMBER.findall(sentence)}
    for pattern in _CLAIMS:
        if found := pattern.search(sentence):
            wanted = found.groupdict().get("object") or found.group(0)
            if not named or number in named or re.search(r"\b(?:this|it)\b", wanted):
                return True
    return False
