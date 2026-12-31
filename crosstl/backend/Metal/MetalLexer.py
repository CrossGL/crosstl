"""Lexer for importing Metal source into CrossGL Translator."""

from typing import Dict, Iterator, List, Optional, Tuple

from crosstl.translator.refusals import MetalSourceRefusal, MetalSyntaxError

from ...translator.token_dispatch import ordered_pattern_dispatch
from .preprocessor import MetalPreprocessor

# using sets for faster lookup
SKIP_TOKENS = {"WHITESPACE", "COMMENT_SINGLE", "COMMENT_MULTI"}

_DECIMAL_DIGITS = r"\d(?:'?\d)*"
_HEX_DIGITS = r"[0-9a-fA-F](?:'?[0-9a-fA-F])*"
_BINARY_DIGITS = r"[01](?:'?[01])*"
_FLOAT_SUFFIX = r"(?:[fFhH]|[bB][fF])?"
_HEX_FLOAT = (
    rf"0[xX](?:{_HEX_DIGITS}\.?(?:{_HEX_DIGITS})?|\.{_HEX_DIGITS})"
    rf"[pP][+-]?{_DECIMAL_DIGITS}{_FLOAT_SUFFIX}"
)
_NUMBER_PATTERN = (
    rf"{_HEX_FLOAT}|"
    rf"0[xX]{_HEX_DIGITS}[uUlL]*|"
    rf"0[bB]{_BINARY_DIGITS}[uUlL]*|"
    rf"(?:{_DECIMAL_DIGITS}\.(?:{_DECIMAL_DIGITS})?|\.{_DECIMAL_DIGITS})"
    rf"(?:[eE][+-]?{_DECIMAL_DIGITS})?{_FLOAT_SUFFIX}|"
    rf"{_DECIMAL_DIGITS}[eE][+-]?{_DECIMAL_DIGITS}{_FLOAT_SUFFIX}|"
    rf"{_DECIMAL_DIGITS}(?:[bB][fF]|[fFhHuUlL])*"
)

# Token definitions - order matters! More specific patterns should come first
TOKENS = tuple(
    [
        # Comments (must come first to avoid partial matches)
        ("COMMENT_SINGLE", r"//.*"),
        ("COMMENT_MULTI", r"/\*[\s\S]*?\*/"),
        # Preprocessor directives
        ("PREPROCESSOR", r"#[^\n]*"),
        # Metal attributes (must come before LBRACKET)
        ("ATTRIBUTE", r"\[\[[\s\S]*?\]\]"),
        # C++ raw string literals used by Metal JIT shader template headers.
        ("STRING", r'R"(?P<raw_delim>[^\s()\\]{0,16})\([\s\S]*?\)(?P=raw_delim)"'),
        # Keywords - struct and type qualifiers
        ("STRUCT", r"\bstruct\b"),
        ("CONSTANT", r"\bconstant\b"),
        ("DEVICE", r"\bdevice\b"),
        ("THREADGROUP", r"\bthreadgroup\b"),
        ("THREADGROUP_IMAGEBLOCK", r"\bthreadgroup_imageblock\b"),
        ("THREAD", r"\bthread\b"),
        ("CONST", r"\bconst\b"),
        ("CONSTEXPR", r"\bconstexpr\b"),
        ("STATIC", r"\bstatic\b"),
        ("VOLATILE", r"\bvolatile\b"),
        ("RESTRICT", r"\brestrict\b"),
        ("INLINE", r"\binline\b"),
        ("TYPEDEF", r"\btypedef\b"),
        ("ENUM", r"\benum\b"),
        ("CLASS", r"\bclass\b"),
        # Texture and sampler types
        ("TEXTURE1D", r"\btexture1d\b"),
        ("TEXTURE1D_ARRAY", r"\btexture1d_array\b"),
        ("TEXTURE2D", r"\btexture2d\b"),
        ("TEXTURE2D_MS", r"\btexture2d_ms\b"),
        ("TEXTURE2D_MS_ARRAY", r"\btexture2d_ms_array\b"),
        ("TEXTURE3D", r"\btexture3d\b"),
        ("TEXTURECUBE", r"\btexturecube\b"),
        ("TEXTURECUBE_ARRAY", r"\btexturecube_array\b"),
        ("TEXTURE2D_ARRAY", r"\btexture2d_array\b"),
        ("TEXTUREBUFFER", r"\btexture_buffer\b"),
        ("DEPTH2D", r"\bdepth2d\b"),
        ("DEPTH2D_ARRAY", r"\bdepth2d_array\b"),
        ("DEPTHCUBE", r"\bdepthcube\b"),
        ("DEPTHCUBE_ARRAY", r"\bdepthcube_array\b"),
        ("DEPTH2D_MS", r"\bdepth2d_ms\b"),
        ("DEPTH2D_MS_ARRAY", r"\bdepth2d_ms_array\b"),
        ("ACCELERATION_STRUCTURE", r"\bacceleration_structure\b"),
        ("INTERSECTION_FUNCTION_TABLE", r"\bintersection_function_table\b"),
        ("VISIBLE_FUNCTION_TABLE", r"\bvisible_function_table\b"),
        ("INDIRECT_COMMAND_BUFFER", r"\bindirect_command_buffer\b"),
        ("BUFFER", r"\bbuffer\b"),
        ("SAMPLER", r"\bsampler\b"),
        # Matrix types (must come before vector types)
        ("MATRIX", r"\b(float|half|double)[2-4]x[2-4]\b"),
        ("SIMD_MATRIX", r"\bsimd_float[2-4]x[2-4]\b"),
        # Vector types
        (
            "VECTOR",
            r"\b(float|half|double|int|uint|short|ushort|char|uchar|bool)[2-4]\b",
        ),
        (
            "PACKED_VECTOR",
            r"\bpacked_(char|uchar|short|ushort|int|uint|long|ulong|half|bfloat|float)[2-4]\b",
        ),
        ("SIMD_VECTOR", r"\bsimd_(float|int|uint)[2-4]\b"),
        # Scalar types
        ("FLOAT", r"\bfloat\b"),
        ("HALF", r"\bhalf\b"),
        ("DOUBLE", r"\bdouble\b"),
        ("LONG", r"\blong\b"),
        ("ULONG", r"\bulong\b"),
        ("INT8_T", r"\bint8_t\b"),
        ("UINT8_T", r"\buint8_t\b"),
        ("INT16_T", r"\bint16_t\b"),
        ("UINT16_T", r"\buint16_t\b"),
        ("INT32_T", r"\bint32_t\b"),
        ("UINT32_T", r"\buint32_t\b"),
        ("INT", r"\bint\b"),
        ("UINT", r"\buint\b"),
        ("SHORT", r"\bshort\b"),
        ("USHORT", r"\bushort\b"),
        ("CHAR", r"\bchar\b"),
        ("UCHAR", r"\buchar\b"),
        ("BOOL", r"\bbool\b"),
        ("VOID", r"\bvoid\b"),
        ("SIZE_T", r"\bsize_t\b"),
        ("PTRDIFF_T", r"\bptrdiff_t\b"),
        ("INT64_T", r"\bint64_t\b"),
        ("UINT64_T", r"\buint64_t\b"),
        ("ATOMIC_INT", r"\batomic_int\b"),
        ("ATOMIC_UINT", r"\batomic_uint\b"),
        ("ATOMIC_BOOL", r"\batomic_bool\b"),
        # Control flow keywords
        ("RETURN", r"\breturn\b"),
        ("ELSE_IF", r"\belse\s+if\b"),
        ("IF", r"\bif\b"),
        ("ELSE", r"\belse\b"),
        ("FOR", r"\bfor\b"),
        ("WHILE", r"\bwhile\b"),
        ("DO", r"\bdo\b"),
        ("SWITCH", r"\bswitch\b"),
        ("CASE", r"\bcase\b"),
        ("DEFAULT", r"\bdefault\b"),
        ("BREAK", r"\bbreak\b"),
        ("CONTINUE", r"\bcontinue\b"),
        ("DISCARD", r"\bdiscard\b"),
        # Function qualifiers
        ("KERNEL", r"\bkernel\b"),
        ("VERTEX", r"\bvertex\b"),
        ("FRAGMENT", r"\bfragment\b"),
        ("COMPUTE", r"\bcompute\b"),
        ("INTERSECTION", r"\bintersection\b"),
        ("ANYHIT", r"\banyhit\b"),
        ("CLOSESTHIT", r"\bclosesthit\b"),
        ("MISS", r"\bmiss\b"),
        ("CALLABLE", r"\bcallable\b"),
        ("MESH", r"\bmesh\b"),
        ("OBJECT", r"\bobject\b"),
        ("AMPLIFICATION", r"\bamplification\b"),
        ("SIZEOF", r"\bsizeof\b"),
        ("ALIGNOF", r"\balignof\b"),
        ("ALIGNAS", r"\balignas\b"),
        ("STATIC_ASSERT", r"\bstatic_assert\b"),
        ("READ", r"\bread\b"),
        ("WRITE", r"\bwrite\b"),
        ("READ_WRITE", r"\bread_write\b"),
        # Namespace
        ("USING", r"\busing\b"),
        ("NAMESPACE", r"\bnamespace\b"),
        ("METAL", r"\bmetal\b"),
        # Boolean literals
        ("TRUE", r"\btrue\b"),
        ("FALSE", r"\bfalse\b"),
        # Identifiers (must come after all keywords)
        ("IDENTIFIER", r"[^\W\d]\w*"),
        # Numeric literals (decimal/hex/binary with suffixes)
        ("NUMBER", _NUMBER_PATTERN),
        # Brackets and braces
        ("LBRACE", r"\{"),
        ("RBRACE", r"\}"),
        ("LPAREN", r"\("),
        ("RPAREN", r"\)"),
        ("LBRACKET", r"\["),
        ("RBRACKET", r"\]"),
        # Punctuation
        ("SEMICOLON", r";"),
        ("STRING", r'"(?:\\.|[^"\\])*"'),
        ("CHAR_LITERAL", r"'(?:[^'\\\n]|\\(?:[xX][0-9a-fA-F]+|[0-7]{1,3}|.))'"),
        ("COMMA", r","),
        ("SCOPE", r"::"),
        ("COLON", r":"),
        ("QUESTION", r"\?"),
        # Member access must be checked before the single-character minus token.
        ("ARROW", r"->"),
        ("ELLIPSIS", r"\.\.\."),
        ("DOT", r"\."),
        # Shift and assignment operators (multi-char first)
        ("ASSIGN_SHIFT_LEFT", r"<<="),
        ("ASSIGN_SHIFT_RIGHT", r">>="),
        ("SHIFT_LEFT", r"<<"),
        ("SHIFT_RIGHT", r">>"),
        # Comparison operators (multi-char first)
        ("LESS_EQUAL", r"<="),
        ("GREATER_EQUAL", r">="),
        ("EQUAL", r"=="),
        ("NOT_EQUAL", r"!="),
        ("LESS_THAN", r"<"),
        ("GREATER_THAN", r">"),
        # Logical operators
        ("AND", r"&&"),
        ("OR", r"\|\|"),
        ("NOT", r"!"),
        # Assignment operators (compound first)
        ("PLUS_EQUALS", r"\+="),
        ("MINUS_EQUALS", r"-="),
        ("MULTIPLY_EQUALS", r"\*="),
        ("DIVIDE_EQUALS", r"/="),
        ("ASSIGN_MOD", r"%="),
        ("ASSIGN_AND", r"&="),
        ("ASSIGN_OR", r"\|="),
        ("ASSIGN_XOR", r"\^="),
        ("EQUALS", r"="),
        # Bitwise operators
        ("BITWISE_NOT", r"~"),
        ("BITWISE_XOR", r"\^"),
        ("BITWISE_OR", r"\|"),
        ("BITWISE_AND", r"&"),
        # Arithmetic operators
        ("INCREMENT", r"\+\+"),
        ("DECREMENT", r"--"),
        ("PLUS", r"\+"),
        ("MINUS", r"-"),
        ("MULTIPLY", r"\*"),
        ("DIVIDE", r"/"),
        ("MOD", r"%"),
        # Whitespace (skipped)
        ("WHITESPACE", r"\s+"),
    ]
)

KEYWORDS = {
    "struct": "STRUCT",
    "constant": "CONSTANT",
    "device": "DEVICE",
    "threadgroup": "THREADGROUP",
    "threadgroup_imageblock": "THREADGROUP_IMAGEBLOCK",
    "thread": "THREAD",
    "const": "CONST",
    "constexpr": "CONSTEXPR",
    "static": "STATIC",
    "volatile": "VOLATILE",
    "restrict": "RESTRICT",
    "inline": "INLINE",
    "__inline__": "INLINE",
    "typedef": "TYPEDEF",
    "enum": "ENUM",
    "class": "CLASS",
    "texture1d": "TEXTURE1D",
    "texture1d_array": "TEXTURE1D_ARRAY",
    "texture2d": "TEXTURE2D",
    "texture2d_ms": "TEXTURE2D_MS",
    "texture2d_ms_array": "TEXTURE2D_MS_ARRAY",
    "texture3d": "TEXTURE3D",
    "texturecube": "TEXTURECUBE",
    "texturecube_array": "TEXTURECUBE_ARRAY",
    "texture2d_array": "TEXTURE2D_ARRAY",
    "texture_buffer": "TEXTUREBUFFER",
    "depth2d": "DEPTH2D",
    "depth2d_array": "DEPTH2D_ARRAY",
    "depthcube": "DEPTHCUBE",
    "depthcube_array": "DEPTHCUBE_ARRAY",
    "depth2d_ms": "DEPTH2D_MS",
    "depth2d_ms_array": "DEPTH2D_MS_ARRAY",
    "acceleration_structure": "ACCELERATION_STRUCTURE",
    "intersection_function_table": "INTERSECTION_FUNCTION_TABLE",
    "visible_function_table": "VISIBLE_FUNCTION_TABLE",
    "indirect_command_buffer": "INDIRECT_COMMAND_BUFFER",
    "buffer": "BUFFER",
    "sampler": "SAMPLER",
    "float": "FLOAT",
    "half": "HALF",
    "double": "DOUBLE",
    "long": "LONG",
    "ulong": "ULONG",
    "int8_t": "INT8_T",
    "uint8_t": "UINT8_T",
    "int16_t": "INT16_T",
    "uint16_t": "UINT16_T",
    "int32_t": "INT32_T",
    "uint32_t": "UINT32_T",
    "int": "INT",
    "uint": "UINT",
    "short": "SHORT",
    "ushort": "USHORT",
    "char": "CHAR",
    "uchar": "UCHAR",
    "bool": "BOOL",
    "void": "VOID",
    "size_t": "SIZE_T",
    "ptrdiff_t": "PTRDIFF_T",
    "int64_t": "INT64_T",
    "uint64_t": "UINT64_T",
    "atomic_int": "ATOMIC_INT",
    "atomic_uint": "ATOMIC_UINT",
    "atomic_bool": "ATOMIC_BOOL",
    "return": "RETURN",
    "if": "IF",
    "else": "ELSE",
    "for": "FOR",
    "while": "WHILE",
    "do": "DO",
    "switch": "SWITCH",
    "case": "CASE",
    "default": "DEFAULT",
    "break": "BREAK",
    "continue": "CONTINUE",
    "discard": "DISCARD",
    "kernel": "KERNEL",
    "vertex": "VERTEX",
    "fragment": "FRAGMENT",
    "compute": "COMPUTE",
    "intersection": "INTERSECTION",
    "anyhit": "ANYHIT",
    "closesthit": "CLOSESTHIT",
    "miss": "MISS",
    "callable": "CALLABLE",
    "mesh": "MESH",
    "object": "OBJECT",
    "amplification": "AMPLIFICATION",
    "sizeof": "SIZEOF",
    "alignof": "ALIGNOF",
    "alignas": "ALIGNAS",
    "static_assert": "STATIC_ASSERT",
    "read": "READ",
    "write": "WRITE",
    "read_write": "READ_WRITE",
    "using": "USING",
    "namespace": "NAMESPACE",
    "metal": "METAL",
    "true": "TRUE",
    "false": "FALSE",
}


class MetalToken(tuple):
    """Two-item token tuple carrying optional source position metadata."""

    def __new__(
        cls,
        token_type: str,
        text: str,
        *,
        line: Optional[int] = None,
        column: Optional[int] = None,
        offset: Optional[int] = None,
    ):
        token = tuple.__new__(cls, (token_type, text))
        token.line = line
        token.column = column
        token.offset = offset
        return token


class MetalLexer:
    """Tokenize Metal Shading Language source for the Metal parser."""

    def __init__(
        self,
        code: str,
        preprocess: bool = True,
        include_paths: Optional[List[str]] = None,
        defines: Optional[Dict[str, str]] = None,
        strict_preprocessor: bool = False,
        file_path: Optional[str] = None,
        max_template_specializations: Optional[int] = None,
        template_specialization_limit_source: Optional[str] = None,
        promote_derived_pointer_members: bool = False,
        cooperative_tensor_layout: Optional[str] = None,
    ):
        """Initialize the lexer with raw Metal source text."""
        if not isinstance(promote_derived_pointer_members, bool):
            raise MetalSourceRefusal(
                "Metal promote_derived_pointer_members must be a boolean"
            )
        code = code.lstrip("\ufeff")
        self._token_dispatch = ordered_pattern_dispatch(TOKENS)
        self._token_patterns = self._token_dispatch.patterns
        self._member_namespaces = {}
        if preprocess:
            preprocessor_kwargs = {
                "include_paths": include_paths,
                "defines": defines,
                "strict": strict_preprocessor,
            }
            if max_template_specializations is not None:
                preprocessor_kwargs["max_template_specializations"] = (
                    max_template_specializations
                )
            if template_specialization_limit_source is not None:
                preprocessor_kwargs["template_specialization_limit_source"] = (
                    template_specialization_limit_source
                )
            preprocessor_kwargs["promote_derived_pointer_members"] = (
                promote_derived_pointer_members
            )
            if cooperative_tensor_layout is not None:
                preprocessor_kwargs["cooperative_tensor_layout"] = (
                    cooperative_tensor_layout
                )
            preprocessor = MetalPreprocessor(**preprocessor_kwargs)
            code = preprocessor.preprocess(code, file_path=file_path)
            self._member_namespaces = preprocessor.lowered_member_namespaces
        self.code = code
        self._length = len(code)

    def tokenize(self) -> List[Tuple[str, str]]:
        """Return the full token stream as ``(token_type, text)`` tuples."""
        return list(self.token_generator())

    def token_generator(self) -> Iterator[Tuple[str, str]]:
        """Yield Metal tokens while skipping whitespace and comments."""
        pos = 0
        line = 1
        column = 1
        while pos < self._length:
            start_line = line
            start_column = column
            token = self._next_token(pos)
            if token is None:
                line_num = self.code[:pos].count("\n") + 1
                col_num = pos - self.code.rfind("\n", 0, pos)
                context = self.code[max(0, pos - 20) : min(self._length, pos + 20)]
                raise MetalSyntaxError(
                    f"Illegal character '{self.code[pos]}' at line {line_num}, column {col_num}\n"
                    f"Context: ...{context}..."
                )
            new_pos, token_type, text = token

            if token_type == "IDENTIFIER" and text in KEYWORDS:
                token_type = KEYWORDS[text]

            if token_type not in SKIP_TOKENS:
                token = MetalToken(
                    token_type,
                    text,
                    line=start_line,
                    column=start_column,
                    offset=pos,
                )
                if token_type == "IDENTIFIER" and text in self._member_namespaces:
                    token.member_namespace = self._member_namespaces[text]
                yield token

            line, column = self._advance_position(text, line, column)
            pos = new_pos

        yield MetalToken("EOF", "", line=line, column=column, offset=pos)

    def _advance_position(self, text: str, line: int, column: int) -> Tuple[int, int]:
        for char in text:
            if char == "\n":
                line += 1
                column = 1
            else:
                column += 1
        return line, column

    def _next_token(self, pos: int) -> Optional[Tuple[int, str, str]]:
        """Match the next token at ``pos`` and return its end offset."""
        if self.code.startswith("/*", pos):
            end_pos = self.code.find("*/", pos + 2)
            if end_pos == -1:
                line_num = self.code[:pos].count("\n") + 1
                col_num = pos - self.code.rfind("\n", 0, pos)
                raise MetalSyntaxError(
                    f"Unterminated block comment at line {line_num}, column {col_num}"
                )
        # Only patterns that can begin with this character are tried, in table
        # order, so the first matching pattern is the one the full table picks.
        for token_type, pattern in self._token_dispatch.candidates(self.code[pos]):
            match = pattern.match(self.code, pos)
            if match:
                return match.end(0), token_type, match.group(0)
        return None

    @classmethod
    def from_file(
        cls,
        filepath: str,
        preprocess: bool = True,
        include_paths: Optional[List[str]] = None,
        defines: Optional[Dict[str, str]] = None,
        strict_preprocessor: bool = False,
    ) -> "MetalLexer":
        """Create a lexer instance from a Metal source file."""
        with open(filepath, encoding="utf-8") as f:
            return cls(
                f.read(),
                preprocess=preprocess,
                include_paths=include_paths,
                defines=defines,
                strict_preprocessor=strict_preprocessor,
                file_path=filepath,
            )
