from typing import List

import pytest

from crosstl.translator.lexer import Lexer


def tokenize_code(code: str) -> List:
    lexer = Lexer(code)
    return lexer.get_tokens()


def test_struct_tokenization():
    code = """
    struct VSInput {
        vec2 texCoord @ TEXCOORD0;
    };

    struct VSOutput {
        vec4 color @ COLOR;
    };

    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "STRUCT" for t in tokens), "Missing 'STRUCT' token"
    except SyntaxError:
        pytest.fail("Struct tokenization not implemented.")


def test_if_statement_tokenization():
    code = """
    if (a > b) {
        return a;
    } else {
        return b;
    }
    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "IF" for t in tokens), "Missing 'IF' token"
        assert any(t[0] == "ELSE" for t in tokens), "Missing 'ELSE' token"
    except SyntaxError:
        pytest.fail("if tokenization not implemented.")


def test_for_statement_tokenization():
    code = """
    for (int i = 0; i < 10; i = i + 1) {
        sum += i;
    }
    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "FOR" for t in tokens), "Missing 'FOR' token"
    except SyntaxError:
        pytest.fail("for tokenization not implemented.")


def test_do_while_statement_tokenization():
    code = """
    do {
        sum += 1;
    } while (sum < 10);
    """

    tokens = tokenize_code(code)

    assert any(t[0] == "DO" for t in tokens), "Missing 'DO' token"
    assert any(t[0] == "WHILE" for t in tokens), "Missing 'WHILE' token"


def test_range_tokenization():
    code = """
    for i in 0..4 {
        sum += i;
    }
    for j in 1..=limit {
        sum += j;
    }
    float trailingDot = 1.;
    """

    tokens = tokenize_code(code)
    token_types = [token[0] for token in tokens]

    assert ("NUMBER", "0") in tokens
    assert ("RANGE", "..") in tokens
    assert ("NUMBER", "4") in tokens
    assert ("NUMBER", "1") in tokens
    assert ("RANGE_INCLUSIVE", "..=") in tokens
    assert ("IDENTIFIER", "limit") in tokens
    assert ("FLOAT_NUMBER", "0.") not in tokens
    assert ("FLOAT_NUMBER", ".4") not in tokens
    assert ("FLOAT_NUMBER", "1.") in tokens
    assert token_types.index("RANGE_INCLUSIVE") > token_types.index("RANGE")


def test_scientific_float_literal_tokenization():
    code = """
    float tiny = 1e-3;
    float large = 2.0E+4;
    float signed = .5e+2f;
    """

    tokens = tokenize_code(code)

    assert ("FLOAT_NUMBER", "1e-3") in tokens
    assert ("FLOAT_NUMBER", "2.0E+4") in tokens
    assert ("FLOAT_NUMBER", ".5e+2f") in tokens
    assert ("IDENTIFIER", "e") not in tokens


def test_bfloat16_primitive_type_tokenization():
    tokens = tokenize_code("bfloat16 value;")

    assert ("BFLOAT16", "bfloat16") in tokens


def test_line_continuations_spliced_before_tokenization():
    # HLSL and GLSL preprocessors splice backslash-newline before tokenization.
    code = "\n".join(
        [
            "#define SCALE(x) \\",
            "    ((x) * 2)",
            "float f\\",
            "oo = .\\",
            "1\\",
            "25;",
        ]
    )

    tokens = tokenize_code(code)
    values = [token[1] for token in tokens]

    assert tokens[0] == ("PREPROCESSOR", "#define SCALE(x)     ((x) * 2)")
    assert "foo" in values
    assert ".125" in values
    assert "\\" not in values


def test_unsigned_integer_literal_tokenization():
    code = """
    uint a = 7u;
    uint b = 0xFu;
    uint c = 0b101U;
    uint d = 0o17u;
    """

    tokens = tokenize_code(code)

    assert ("NUMBER", "7u") in tokens
    assert ("HEX_NUMBER", "0xFu") in tokens
    assert ("BIN_NUMBER", "0b101U") in tokens
    assert ("OCT_NUMBER", "0o17u") in tokens
    assert ("IDENTIFIER", "u") not in tokens
    assert ("IDENTIFIER", "U") not in tokens


def test_else_statement_tokenization():
    code = """
    if (a > b) {
        return a;
    } else {
        return 0;
    }
    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "ELSE" for t in tokens), "Missing 'ELSE' token"
    except SyntaxError:
        pytest.fail("else tokenization not implemented.")


def test_else_if_statement_tokenization():
    code = """
    if (!a) {
        return b;
    }
    if (!b) {
        return a;
    } else if (a < b) {
        return b;
    } else if (a > b) {
        return a;
    } else {
        return 0;
    }
    """
    try:
        tokens = tokenize_code(code)
        assert tokens, "No tokens generated"
    except SyntaxError:
        pytest.fail("else if tokenization not implemented.")


def test_function_call_tokenization():
    code = """
shader main {

    // Perlin Noise Function
    float perlinNoise(vec2 p) {
        return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
    }

    fragment {
        vec4 main(VSOutput input) @ gl_FragColor {
            float brightness = texture(iChannel0, input.color.xy).r;
            float bloom = max(0.0, brightness - 0.5);
            bloom = perlinNoise(input.color.xy);
            vec3 texColor = texture(iChannel0, input.color.xy).rgb;
            vec3 colorWithBloom = texColor + vec3(bloom);

            return vec4(colorWithBloom, 1.0);
        }
    }
}
"""
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "SHADER" for t in tokens), "Missing 'SHADER' token"
        assert any(t[0] == "FRAGMENT" for t in tokens), "Missing 'FRAGMENT' token"
    except SyntaxError:
        pytest.fail("Function call tokenization not implemented.")


def test_comment_tokens_are_skipped_as_trivia():
    code = """
    // leading comment should not become parser input
    shader Comments {
        /* block comment
           with stage-like words: vertex fragment compute */
        compute {
            void main() { return; } // trailing comment
        }
    }
    """

    tokens = tokenize_code(code)
    token_types = [token[0] for token in tokens]
    token_values = [str(token[1]) for token in tokens]

    assert "COMMENT_SINGLE" not in token_types
    assert "COMMENT_MULTI" not in token_types
    assert "COMMENT_SINGLE" not in token_values
    assert "COMMENT_MULTI" not in token_values
    assert ("SHADER", "shader") in tokens
    assert ("COMPUTE", "compute") in tokens


def test_plain_source_skips_directive_matching_but_keeps_line_breaks(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from crosstl.translator import lexer

    def unexpected_match(line):
        pytest.fail(f"scanned a line without directives or macros: {line!r}")

    monkeypatch.setattr(
        lexer,
        "PREPROCESSOR_DIRECTIVE_RE",
        SimpleNamespace(match=unexpected_match),
    )
    code = "\ufefffloat a;\r\nfloat b;\rfloat c;\u2028\n"
    normalized = "float a;\nfloat b;\nfloat c;\n"
    for options in ({"defines": {}}, {"file_path": tmp_path / "plain.cgl"}):
        result = Lexer(code, **options)
        assert result.code == normalized
        assert result.get_tokens() == Lexer(normalized).get_tokens()


def test_plain_source_still_expands_a_supplied_define():
    assert (
        Lexer("float x = VALUE;\n", defines={"VALUE": "2.5"}).code == "float x = 2.5;"
    )


def test_preprocessor_directives_are_preserved_without_defines():
    code = """
    #ifdef USE_RED
    float selected = RED_VALUE;
    #endif
    """

    tokens = Lexer(code).get_tokens()

    assert ("PREPROCESSOR", "#ifdef USE_RED") in tokens
    assert ("IDENTIFIER", "RED_VALUE") in tokens


def test_define_preprocessing_selects_active_branch_and_expands_macros():
    code = """
    #define RED_VALUE 1.0
    #if USE_RED
    float selected = RED_VALUE;
    #else
    float selected = BLUE_VALUE;
    #endif
    """

    tokens = Lexer(
        code,
        defines={"BLUE_VALUE": "0.0", "USE_RED": "1"},
    ).get_tokens()

    assert ("PREPROCESSOR", "#if USE_RED") not in tokens
    assert ("FLOAT_NUMBER", "1.0") in tokens
    assert ("FLOAT_NUMBER", "0.0") not in tokens
    assert ("IDENTIFIER", "RED_VALUE") not in tokens
    assert ("IDENTIFIER", "BLUE_VALUE") not in tokens


def test_define_preprocessing_supports_elif_and_undefined_macros():
    code = """
    #if USE_RED
    float selected = 1.0;
    #elif USE_BLUE
    float selected = 2.0;
    #else
    float selected = 3.0;
    #endif
    """

    tokens = Lexer(code, defines={"USE_BLUE": "1"}).get_tokens()

    assert ("FLOAT_NUMBER", "1.0") not in tokens
    assert ("FLOAT_NUMBER", "2.0") in tokens
    assert ("FLOAT_NUMBER", "3.0") not in tokens


def test_define_preprocessing_expands_function_like_macros():
    code = """
    #define MIX(a, b) ((a) + (b))
    float selected = MIX(1.0, 2.0);
    """

    tokens = Lexer(code, defines={}).get_tokens()

    assert not any(kind == "PREPROCESSOR" for kind, _text in tokens)
    assert ("IDENTIFIER", "MIX") not in tokens
    assert "((1.0)+(2.0))" in "".join(text or "" for _kind, text in tokens)


def test_include_preprocessing_uses_file_path_and_include_dirs(tmp_path):
    shader = tmp_path / "main.cgl"
    include_dir = tmp_path / "includes"
    include_dir.mkdir()
    local_include = tmp_path / "local.cgl"
    shared_include = include_dir / "shared.cgl"

    local_include.write_text(
        """
        #define LOCAL_SCALE 2.0
        float localValue = LOCAL_SCALE;
        """,
        encoding="utf-8",
    )
    shared_include.write_text(
        """
        #ifdef ENABLE_SHARED
        float sharedValue = SHARED_SCALE;
        #endif
        """,
        encoding="utf-8",
    )
    shader.write_text(
        """
        #define SHARED_HEADER <shared.cgl>
        #include "local.cgl"
        #include SHARED_HEADER
        float combinedValue = localValue + sharedValue;
        """,
        encoding="utf-8",
    )

    tokens = Lexer(
        shader.read_text(encoding="utf-8"),
        file_path=str(shader),
        include_paths=[str(include_dir)],
        defines={"ENABLE_SHARED": "1", "SHARED_SCALE": "4.0"},
    ).get_tokens()

    assert ("PREPROCESSOR", '#include "local.cgl"') not in tokens
    assert ("PREPROCESSOR", "#include SHARED_HEADER") not in tokens
    assert ("IDENTIFIER", "LOCAL_SCALE") not in tokens
    assert ("IDENTIFIER", "localValue") in tokens
    assert ("IDENTIFIER", "sharedValue") in tokens
    assert ("FLOAT_NUMBER", "2.0") in tokens
    assert ("FLOAT_NUMBER", "4.0") in tokens


def test_include_preprocessing_preserves_unresolved_include(tmp_path):
    tokens = Lexer(
        """
        #include <missing.cgl>
        float keptValue = 1.0;
        """,
        include_paths=[str(tmp_path)],
    ).get_tokens()

    assert ("PREPROCESSOR", "#include <missing.cgl>") in tokens
    assert ("IDENTIFIER", "keptValue") in tokens


def test_include_preprocessing_preserves_conditionals_without_defines(tmp_path):
    shader = tmp_path / "main.cgl"
    shared_include = tmp_path / "shared.cgl"
    shared_include.write_text("float includedValue = 2.0;\n", encoding="utf-8")
    shader.write_text(
        """
        #ifdef USE_CONDITIONAL_VALUE
        float conditionalValue = 1.0;
        #endif
        #include "shared.cgl"
        """,
        encoding="utf-8",
    )

    tokens = Lexer(
        shader.read_text(encoding="utf-8"), file_path=str(shader)
    ).get_tokens()

    assert ("PREPROCESSOR", "#ifdef USE_CONDITIONAL_VALUE") in tokens
    assert ("PREPROCESSOR", "#endif") in tokens
    assert ("IDENTIFIER", "conditionalValue") in tokens
    assert ("IDENTIFIER", "includedValue") in tokens
    assert ("PREPROCESSOR", '#include "shared.cgl"') not in tokens


def test_include_preprocessing_rejects_cycles(tmp_path):
    first = tmp_path / "first.cgl"
    second = tmp_path / "second.cgl"
    first.write_text('#include "second.cgl"\n', encoding="utf-8")
    second.write_text('#include "first.cgl"\n', encoding="utf-8")

    with pytest.raises(SyntaxError, match="Cyclic #include"):
        Lexer(first.read_text(encoding="utf-8"), file_path=str(first))


def test_stage_and_ray_keywords_tokenization():
    code = """
    object { }
    amplification { }
    intersection { }
    anyhit { }
    closesthit { }
    miss { }
    callable { }
    """
    tokens = tokenize_code(code)
    token_types = [t[0] for t in tokens]
    assert "OBJECT" in token_types
    assert "AMPLIFICATION" in token_types
    assert "RAY_INTERSECTION" in token_types
    assert "RAY_ANY_HIT" in token_types
    assert "RAY_CLOSEST_HIT" in token_types
    assert "RAY_MISS" in token_types
    assert "RAY_CALLABLE" in token_types


def test_bitwise_operator_tokenization():
    code = """
    int a = 60; // 60 = 0011 1100
    int b = 13; // 13 = 0000 1101
    int c = 0;
    c = a & b;
    c = a | b;
    c = a ^ b;
    c = ~a;
    c = a << 2;
    c = a >> 2;
    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "BITWISE_AND" for t in tokens), "Missing '&' token"
        assert any(t[0] == "BITWISE_OR" for t in tokens), "Missing '|' token"
        assert any(t[0] == "BITWISE_XOR" for t in tokens), "Missing '^' token"
        assert any(t[0] == "BITWISE_NOT" for t in tokens), "Missing '~' token"
    except SyntaxError:
        pytest.fail("Bitwise operator tokenization not implemented.")


def test_data_types_tokenization():
    code = """
    int a;
    uint b;
    float c;
    double d;
    bool e;
    unsigned int f;
    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "INT" for t in tokens), "Missing 'INT' token"
        assert any(t[0] == "UINT" for t in tokens), "Missing 'UINT' token"
        assert any(t[0] == "FLOAT" for t in tokens), "Missing 'FLOAT' token"
        assert any(t[0] == "DOUBLE" for t in tokens), "Missing 'DOUBLE' token"
        assert any(t[0] == "BOOL" for t in tokens), "Missing 'BOOL' token"
        assert any(
            t[0] == "IDENTIFIER" and t[1] == "unsigned" for t in tokens
        ), "Missing 'unsigned' identifier token"
    except SyntaxError:
        pytest.fail("Data types tokenization not implemented.")


def test_operators_tokenization():
    code = """
    int a;
    a = 2 + 1;
    a = a - 2;
    a = a / 1;
    a = a * 2;
    a = a % 2;
    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "PLUS" for t in tokens), "Missing '+' token"
        assert any(t[0] == "MINUS" for t in tokens), "Missing '-' token"
        assert any(t[0] == "DIVIDE" for t in tokens), "Missing '/' token"
        assert any(t[0] == "MULTIPLY" for t in tokens), "Missing '*' token"
        assert any(t[0] == "MOD" for t in tokens), "Missing '%' token"
    except SyntaxError:
        pytest.fail("Operators tokenization not implemented.")


def test_logical_operators_tokenization():
    code = """
    if (0.8 > 0.7 || 0.6 > 0.7) {
        return 0;
    } else if(0.8 > 0.7 && 0.8> 0.7) {
        return 1;
    }
    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "LOGICAL_OR" for t in tokens), "Missing '||' token"
        assert any(t[0] == "LOGICAL_AND" for t in tokens), "Missing '&&' token"
    except SyntaxError:
        pytest.fail("Logical Operators tokenization not implemented.")


def test_assignment_shift_operators():
    code = """
    a >>= 1;
    b <<= 1;
    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "ASSIGN_SHIFT_RIGHT" for t in tokens), "Missing '>>=' token"
        assert any(t[0] == "ASSIGN_SHIFT_LEFT" for t in tokens), "Missing '<<=' token"
    except SyntaxError:
        pytest.fail("Shift operators tokenization failed.")


def test_longest_operator_tokenization():
    code = """
    float power = 2.0 ** exponent;
    int ordering = a <=> b;
    bool le = a <= b;
    bool ge = a >= b;
    """

    tokens = tokenize_code(code)

    assert ("POWER", "**") in tokens
    assert ("SPACESHIP", "<=>") in tokens
    assert ("LESS_EQUAL", "<=") in tokens
    assert ("GREATER_EQUAL", ">=") in tokens
    assert tokens.count(("MULTIPLY", "*")) == 0
    spaceship_index = tokens.index(("SPACESHIP", "<=>"))
    assert ("LESS_EQUAL", "<=") not in tokens[:spaceship_index]


def test_assignment_operators_tokenization():
    code = """
    int a = 1;
    a += 1;
    a *= 2;
    a /= a;
    a -= -1;
    a %= 2;
    a &= 1;
    a |= 1;
    a ^= 1;
    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "ASSIGN_ADD" for t in tokens), "Missing '+=' token"
        assert any(t[0] == "ASSIGN_MUL" for t in tokens), "Missing '*=' token"
        assert any(t[0] == "ASSIGN_DIV" for t in tokens), "Missing '/=' token"
        assert any(t[0] == "ASSIGN_SUB" for t in tokens), "Missing '-=' token"
        assert any(t[0] == "ASSIGN_MOD" for t in tokens), "Missing '%=' token"
        assert any(t[0] == "ASSIGN_AND" for t in tokens), "Missing '&=' token"
        assert any(t[0] == "ASSIGN_OR" for t in tokens), "Missing '|=' token"
        assert any(t[0] == "ASSIGN_XOR" for t in tokens), "Missing '^=' token"
    except SyntaxError:
        pytest.fail("Assignment operators tokenization not implemented.")


def test_const_tokenization():
    code = """
    const int a;
    """
    try:
        tokens = tokenize_code(code)
        assert any(t[0] == "CONST" for t in tokens), "Missing 'CONST' token"
    except SyntaxError:
        pytest.fail("Const keyword tokenization failed")


def test_illegal_character():
    code = "int a = 1 `"
    with pytest.raises(SyntaxError):
        tokenize_code(code)


def test_bitwise_not_tokenization():
    code = """
        int a = 5;
        int b = ~a;  // Bitwise NOT
    """
    tokens = tokenize_code(code)
    has_not = False
    for token in tokens:
        if token == ("BITWISE_NOT", "~"):
            has_not = True
            break
    assert has_not, "Bitwise NOT operator (~) not tokenized correctly"


if __name__ == "__main__":
    pytest.main()
