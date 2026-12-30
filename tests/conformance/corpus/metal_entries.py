"""Recognize the translated Metal intersection function for a corpus entry."""

import re

from crosstl.backend.Metal.text_scanners import mask_comments_and_literals

# Both source stages use [[intersection]] in the Metal ray pipeline. The
# primitive and the generated external name distinguish the two callbacks.
HIT_STAGES = {
    "ray_any_hit": ("triangle", "anyhit"),
    "ray_intersection": ("bounding_box", "intersection"),
}


def _definitions(text):
    """Only unconditional file-scope definitions can establish an entry."""
    source = mask_comments_and_literals(re.sub(r"\\\r?\n", "", text))
    start = depth = conditionals = 0
    for match in re.finditer(r"^[ \t]*#[ \t]*(\w+).*|[{};]", source, re.M):
        directive = match[1]
        if directive in {"if", "ifdef", "ifndef"}:
            conditionals += 1
        elif directive == "endif":
            conditionals -= 1
        elif not conditionals:
            if match[0] == "{":
                if not depth:
                    yield source[start : match.start()].strip()
                depth += 1
            elif match[0] == "}":
                depth -= 1
        if not depth:
            start = match.end()


def has_hit_entry(text, stage, entry):
    """Require an unambiguous definition of this source entry, not just a compilable library."""
    if not entry:
        return False
    primitive, prefix = HIT_STAGES[stage]
    # A reserved name makes the generator append _2, _3 and so on.
    name = rf"{prefix}_{re.escape(entry)}(?:_(?:[2-9]|[1-9]\d+))?"
    signature = re.compile(
        rf"\[\[\s*intersection\s*\(\s*{primitive}\s*(?:,\s*\w+\s*)*\)\s*\]\]\s*"
        rf"[\w:]+\s+({name})\s*\([^()]*\)"
    )
    headers = list(_definitions(text))
    names = [m[1] for header in headers if (m := signature.fullmatch(header))]
    if len(names) != 1:
        return False
    # An undecorated overload of the same name is not a second dispatch entry.
    # Do not guess which definition implements the requested kernel.
    candidate = re.compile(rf"\b{re.escape(names[0])}\s*\(")
    return sum(bool(candidate.search(header)) for header in headers) == 1
