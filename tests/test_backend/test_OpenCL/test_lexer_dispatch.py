"""Compare OpenCL C dispatch against an independent ordered scan."""

import re

import pytest

from crosstl.backend.OpenCL.OpenCLLexer import TOKENS, OpenCLLexer
from crosstl.translator.refusals import OpenCLSyntaxError

_PROGRAM = r"""
// Address spaces and builtin names can also be prefixes of identifiers.
__kernel void kernel_helper(__global float *restrict outp, LOCAL_PTR int *v) {
    private half a = .5h + 0x1.ffcp15H + 1.e-3f16;
    float b = 0x1'ffu + 0x1.0p-24f + 1.0f + .25f + 1e+3;
    int i = get_local_id(0); /* next
    line */ v[i] >>= (i & 3);
    atom_add(v, i); atomic_fetch_add_explicit(v, i, order, scope);
    atomic_addition(v, i); atom_add2(v, i);
    work_group_barrier(CLK_LOCAL_MEM_FENCE);
    mem_fence(CLK_LOCAL_MEM_FENCE); outp[i] = a + b;
}
"""
_TABLE = tuple((name, re.compile(pattern)) for name, pattern in TOKENS)


def _first(text, pos):
    for kind, pattern in _TABLE:
        match = pattern.match(text, pos)
        if match:
            return match.end(), kind, match.group(0)
    return None


def test_opencl_patterns_keep_first_match_at_each_offset():
    # Include positions inside literals and identifiers, unknown leading bytes,
    # non-ASCII whitespace and digits, and the end of the input.
    text = _PROGRAM + "".join(map(chr, range(128))) + "\u00a0\u2028éλ٣"
    lexer = OpenCLLexer(text, preprocess=False)
    for pos in range(len(lexer.code) + 1):
        assert lexer._next_token(pos) == _first(lexer.code, pos)


@pytest.mark.parametrize("preprocess", (True, False))
def test_opencl_dispatch_preserves_values_and_positions(preprocess):
    source = "#define GLOBAL_AS __global\n" + _PROGRAM
    reference = OpenCLLexer(source, preprocess=preprocess)
    reference._next_token = lambda pos: _first(reference.code, pos)
    tokens = OpenCLLexer(source, preprocess=preprocess).tokenize()
    assert [vars(token) for token in tokens] == [
        vars(token) for token in reference.tokenize()
    ]
    assert any(token.value == "atomic_add" for token in tokens)


@pytest.mark.parametrize("invalid", ("@", "\x00", "λ"))
def test_opencl_illegal_character_preserves_diagnostic(invalid):
    source = _PROGRAM + "  " + invalid
    errors = []
    for reference in (True, False):
        lexer = OpenCLLexer(source, file_path="probe.cl", preprocess=False)
        if reference:
            lexer._next_token = lambda pos: _first(lexer.code, pos)
        with pytest.raises(OpenCLSyntaxError) as info:
            lexer.tokenize()
        span = info.value.span
        assert span is not None and span.file == "probe.cl"
        assert (span.line, span.column) == (lexer.line, lexer.column)
        errors.append((str(info.value), span.line, span.column))
    assert errors[0] == errors[1]
    assert errors[0][1:] == (source.count("\n") + 1, 3)


def test_opencl_adjacent_operators_keep_the_first_match():
    # Concatenating two valid spellings can form a longer operator or comment.
    symbols = (
        "<<< >>> # :: <<= >>= << >> += -= *= /= %= &= |= ^= && || <=> "
        "== != <= >= ... ++ -- -> . + - * / % = < > ! & | ^ ~ ? : { } ( ) [ ] ; ,"
    ).split()
    text = "\n".join(a + b for a in symbols for b in symbols)
    lexer = OpenCLLexer(text, preprocess=False)
    for pos in range(len(lexer.code)):
        assert lexer._next_token(pos) == _first(lexer.code, pos)
