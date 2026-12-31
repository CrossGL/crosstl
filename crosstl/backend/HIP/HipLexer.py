"""Lexer for importing HIP source into CrossGL Translator."""

from typing import Dict, List, Optional

from crosstl.translator.diagnostics import SourceSpan
from crosstl.translator.refusals import HipSyntaxError
from crosstl.translator.token_dispatch import ordered_pattern_dispatch

from .preprocessor import HipPreprocessor


class Token:
    """Token object carrying HIP token type, text, and source location."""

    def __init__(self, token_type: str, value: str, line: int = 1, column: int = 1):
        self.type = token_type
        self.value = value
        self.line = line
        self.column = column

    def __repr__(self):
        return f"Token({self.type}, '{self.value}')"


SKIP_TOKENS = {"WHITESPACE", "COMMENT_SINGLE", "COMMENT_MULTI"}

# HIP token definitions - order matters for correct tokenization
TOKENS = tuple(
    [
        # Comments
        ("COMMENT_SINGLE", r"//.*"),
        ("COMMENT_MULTI", r"/\*[\s\S]*?\*/"),
        # HIP execution configuration (must come before operators)
        ("KERNEL_LAUNCH_START", r"<<<"),
        ("KERNEL_LAUNCH_END", r">>>"),
        # HIP keywords and qualifiers
        ("__GLOBAL__", r"\b__global__\b"),
        ("__DEVICE__", r"\b__device__\b"),
        ("__HOST__", r"\b__host__\b"),
        ("__SHARED__", r"\b__shared__\b"),
        ("__CONSTANT__", r"\b__constant__\b"),
        ("__RESTRICT__", r"\b__restrict(?:__)?\b"),
        ("__MANAGED__", r"\b__managed__\b"),
        ("__NOINLINE__", r"\b__noinline__\b"),
        ("__FORCEINLINE__", r"\b__forceinline__\b"),
        ("__LAUNCH_BOUNDS__", r"\b__launch_bounds__\b"),
        ("ASM", r"\b(?:asm|__asm__)\b"),
        # HIP built-in variables
        ("THREADIDX", r"\bthreadIdx\b"),
        ("BLOCKIDX", r"\bblockIdx\b"),
        ("GRIDDIM", r"\bgridDim\b"),
        ("BLOCKDIM", r"\bblockDim\b"),
        ("WARPSIZE", r"\bwarpSize\b"),
        ("HIPTHREADIDX", r"\bhipThreadIdx_x\b|hipThreadIdx_y\b|hipThreadIdx_z\b"),
        ("HIPBLOCKIDX", r"\bhipBlockIdx_x\b|hipBlockIdx_y\b|hipBlockIdx_z\b"),
        ("HIPBLOCKDIM", r"\bhipBlockDim_x\b|hipBlockDim_y\b|hipBlockDim_z\b"),
        ("HIPGRIDDIM", r"\bhipGridDim_x\b|hipGridDim_y\b|hipGridDim_z\b"),
        # HIP built-in functions
        ("SYNCTHREADS", r"\b__syncthreads\b|hipDeviceSynchronize\b"),
        ("SYNCWARP", r"\b__syncwarp\b"),
        ("ATOMICADD", r"\batomicAdd(?:_system)?\b|hipAtomicAdd\b|atomicAddNoRet\b"),
        ("ATOMICSUB", r"\batomicSub(?:_system)?\b|hipAtomicSub\b"),
        ("ATOMICMAX", r"\batomicMax(?:_system)?\b|hipAtomicMax\b"),
        ("ATOMICMIN", r"\batomicMin(?:_system)?\b|hipAtomicMin\b"),
        ("ATOMICEXCH", r"\batomicExch(?:_system)?\b|hipAtomicExch\b"),
        ("ATOMICCAS", r"\batomicCAS(?:_system)?\b|hipAtomicCAS\b"),
        ("ATOMICAND", r"\batomicAnd(?:_system)?\b|hipAtomicAnd\b"),
        ("ATOMICOR", r"\batomicOr(?:_system)?\b|hipAtomicOr\b"),
        ("ATOMICXOR", r"\batomicXor(?:_system)?\b|hipAtomicXor\b"),
        ("ATOMICINC", r"\batomicInc(?:_system)?\b|hipAtomicInc\b"),
        ("ATOMICDEC", r"\batomicDec(?:_system)?\b|hipAtomicDec\b"),
        # HIP error handling
        ("HIPERROR", r"\bhipError_t\b"),
        ("HIPSUCCESS", r"\bhipSuccess\b"),
        # Standard C/C++ keywords
        ("TYPEDEF", r"\btypedef\b"),
        ("STRUCT", r"\bstruct\b"),
        ("UNION", r"\bunion\b"),
        ("ENUM", r"\benum\b"),
        ("CLASS", r"\bclass\b"),
        ("NAMESPACE", r"\bnamespace\b"),
        ("TEMPLATE", r"\btemplate\b"),
        ("TYPENAME", r"\btypename\b"),
        ("EXTERN", r"\bextern\b"),
        ("STATIC", r"\bstatic\b"),
        ("THREAD_LOCAL", r"\bthread_local\b"),
        ("CONSTEXPR", r"\bconstexpr\b"),
        ("INLINE", r"\b(?:inline|__inline__)\b"),
        ("CONST", r"\bconst\b"),
        ("VOLATILE", r"\b(?:volatile|__volatile__)\b"),
        ("REGISTER", r"\bregister\b"),
        ("MUTABLE", r"\bmutable\b"),
        ("VIRTUAL", r"\bvirtual\b"),
        ("PUBLIC", r"\bpublic\b"),
        ("PRIVATE", r"\bprivate\b"),
        ("PROTECTED", r"\bprotected\b"),
        # Control flow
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
        ("RETURN", r"\breturn\b"),
        ("GOTO", r"\bgoto\b"),
        # HIP and C++ types
        ("VOID", r"\bvoid\b"),
        ("BOOL", r"\bbool\b"),
        ("CHAR", r"\bchar\b"),
        ("SHORT", r"\bshort\b"),
        ("INT", r"\bint\b"),
        ("LONG", r"\blong\b"),
        ("FLOAT", r"\bfloat\b"),
        ("DOUBLE", r"\bdouble\b"),
        ("SIGNED", r"\bsigned\b"),
        ("UNSIGNED", r"\bunsigned\b"),
        ("SIZE_T", r"\bsize_t\b"),
        # HIP vector types
        ("FLOAT2", r"\bfloat2\b"),
        ("FLOAT3", r"\bfloat3\b"),
        ("FLOAT4", r"\bfloat4\b"),
        ("DOUBLE2", r"\bdouble2\b"),
        ("DOUBLE3", r"\bdouble3\b"),
        ("DOUBLE4", r"\bdouble4\b"),
        ("INT2", r"\bint2\b"),
        ("INT3", r"\bint3\b"),
        ("INT4", r"\bint4\b"),
        ("UINT2", r"\buint2\b"),
        ("UINT3", r"\buint3\b"),
        ("UINT4", r"\buint4\b"),
        ("CHAR2", r"\bchar2\b"),
        ("CHAR3", r"\bchar3\b"),
        ("CHAR4", r"\bchar4\b"),
        ("UCHAR2", r"\buchar2\b"),
        ("UCHAR3", r"\buchar3\b"),
        ("UCHAR4", r"\buchar4\b"),
        ("SHORT2", r"\bshort2\b"),
        ("SHORT3", r"\bshort3\b"),
        ("SHORT4", r"\bshort4\b"),
        ("USHORT2", r"\bushort2\b"),
        ("USHORT3", r"\bushort3\b"),
        ("USHORT4", r"\bushort4\b"),
        ("LONG2", r"\blong2\b"),
        ("LONG3", r"\blong3\b"),
        ("LONG4", r"\blong4\b"),
        ("ULONG2", r"\bulong2\b"),
        ("ULONG3", r"\bulong3\b"),
        ("ULONG4", r"\bulong4\b"),
        ("LONGLONG2", r"\blonglong2\b"),
        ("LONGLONG3", r"\blonglong3\b"),
        ("LONGLONG4", r"\blonglong4\b"),
        ("ULONGLONG2", r"\bulonglong2\b"),
        ("ULONGLONG3", r"\bulonglong3\b"),
        ("ULONGLONG4", r"\bulonglong4\b"),
        # HIP texture types
        ("TEXTURE", r"\btexture\b"),
        ("SURFACE", r"\bsurface\b"),
        ("HIPARRAY", r"\bhipArray\b"),
        ("HIPARRAYT", r"\bhipArray_t\b"),
        # Boolean literals
        ("TRUE", r"\btrue\b"),
        ("FALSE", r"\bfalse\b"),
        ("NULL", r"\bNULL\b"),
        ("NULLPTR", r"\bnullptr\b"),
        # Identifiers and literals (must come after keywords)
        (
            "FLOAT",
            r"0[xX](?:(?:[0-9a-fA-F](?:'?[0-9a-fA-F])*)?\.(?:[0-9a-fA-F](?:'?[0-9a-fA-F])*)|(?:[0-9a-fA-F](?:'?[0-9a-fA-F])*)\.?)[pP][+-]?\d(?:'?\d)*[fFlL]?|(?:\d(?:'?\d)*\.(?:\d(?:'?\d)*)?|\.(?:\d(?:'?\d)*))(?:[eE][+-]?\d(?:'?\d)*)?[fFdDlL]*|\d(?:'?\d)*[eE][+-]?\d(?:'?\d)*[fFdDlL]*|\d(?:'?\d)*[fFdD]",
        ),
        (
            "INTEGER",
            r"(?:0[xX][0-9a-fA-F](?:'?[0-9a-fA-F])*|0[bB][01](?:'?[01])*|\d(?:'?\d)*)[lLuU]*",
        ),
        ("STRING", r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\([\s\S]*?\)\1"'),
        ("STRING", r'"([^"\\]|\\.)*"'),
        ("CHAR_LIT", r"(?:u8|u|U|L)?'(?:[^'\\\n]|\\.)+'"),
        ("IDENTIFIER", r"[a-zA-Z_][a-zA-Z0-9_]*"),
        # Preprocessor
        ("HASH", r"#"),
        # Operators (multi-character first)
        ("SCOPE", r"::"),
        ("LSHIFT_ASSIGN", r"<<="),
        ("RSHIFT_ASSIGN", r">>="),
        ("LSHIFT", r"<<"),
        ("RSHIFT", r">>"),
        ("PLUS_ASSIGN", r"\+="),
        ("MINUS_ASSIGN", r"-="),
        ("STAR_ASSIGN", r"\*="),
        ("SLASH_ASSIGN", r"/="),
        ("PERCENT_ASSIGN", r"%="),
        ("AND_ASSIGN", r"&="),
        ("OR_ASSIGN", r"\|="),
        ("XOR_ASSIGN", r"\^="),
        ("AND", r"&&"),
        ("OR", r"\|\|"),
        ("SPACESHIP", r"<=>"),
        ("EQ", r"=="),
        ("NE", r"!="),
        ("LE", r"<="),
        ("GE", r">="),
        ("ELLIPSIS", r"\.\.\."),
        ("INCREMENT", r"\+\+"),
        ("DECREMENT", r"--"),
        ("ARROW", r"->"),
        ("DOT", r"\."),
        # Single character operators
        ("PLUS", r"\+"),
        ("MINUS", r"-"),
        ("STAR", r"\*"),
        ("SLASH", r"/"),
        ("PERCENT", r"%"),
        ("ASSIGN", r"="),
        ("LT", r"<"),
        ("GT", r">"),
        ("NOT", r"!"),
        ("AMPERSAND", r"&"),
        ("PIPE", r"\|"),
        ("XOR", r"\^"),
        ("TILDE", r"~"),
        ("QUESTION", r"\?"),
        ("COLON", r":"),
        # Delimiters
        ("LBRACE", r"\{"),
        ("RBRACE", r"\}"),
        ("LPAREN", r"\("),
        ("RPAREN", r"\)"),
        ("LBRACKET", r"\["),
        ("RBRACKET", r"\]"),
        ("SEMICOLON", r";"),
        ("COMMA", r","),
        # Whitespace and newlines (must be last)
        ("NEWLINE", r"\n"),
        ("WHITESPACE", r"[ \t\r]+"),
    ]
)

# Keywords mapping for reserved word detection
KEYWORDS = {
    "__global__": "__GLOBAL__",
    "__device__": "__DEVICE__",
    "__host__": "__HOST__",
    "__shared__": "__SHARED__",
    "__constant__": "__CONSTANT__",
    "__restrict__": "__RESTRICT__",
    "__restrict": "__RESTRICT__",
    "__managed__": "__MANAGED__",
    "__noinline__": "__NOINLINE__",
    "__forceinline__": "__FORCEINLINE__",
    "__launch_bounds__": "__LAUNCH_BOUNDS__",
    "asm": "ASM",
    "__asm__": "ASM",
    "__volatile__": "VOLATILE",
    "__inline__": "INLINE",
    "constexpr": "CONSTEXPR",
    "register": "REGISTER",
    "and": "AND",
    "and_eq": "AND_ASSIGN",
    "bitand": "AMPERSAND",
    "bitor": "PIPE",
    "compl": "TILDE",
    "not": "NOT",
    "not_eq": "NE",
    "or": "OR",
    "or_eq": "OR_ASSIGN",
    "xor": "XOR",
    "xor_eq": "XOR_ASSIGN",
    "threadIdx": "THREADIDX",
    "blockIdx": "BLOCKIDX",
    "gridDim": "GRIDDIM",
    "blockDim": "BLOCKDIM",
    "warpSize": "WARPSIZE",
}


class HipLexer:
    """Tokenize HIP source for the HIP backend parser."""

    def __init__(
        self,
        code: str,
        preprocess: bool = True,
        include_paths: Optional[List[str]] = None,
        defines: Optional[Dict[str, str]] = None,
        strict_preprocessor: bool = False,
        max_expansion_depth: int = 64,
        file_path: Optional[str] = None,
    ):
        """Initialize the lexer and optionally preprocess HIP source text."""
        code = code.lstrip("\ufeff")
        if preprocess:
            preprocessor = HipPreprocessor(
                include_paths=include_paths,
                defines=defines,
                strict=strict_preprocessor,
                max_expansion_depth=max_expansion_depth,
            )
            code = preprocessor.preprocess(code, file_path=file_path)
        self._token_dispatch = ordered_pattern_dispatch(TOKENS)
        self.code = code
        self._length = len(code)
        self.reserved_keywords = KEYWORDS
        self.line = 1
        self.column = 1
        self.file_path = file_path

    def tokenize(self) -> List[Token]:
        """Return the full HIP token stream with source locations."""
        tokens = []
        pos = 0

        while pos < self._length:
            token = self._next_token(pos)
            if token is None:
                lines = self.code.splitlines()
                raise HipSyntaxError(
                    f"Illegal character '{self.code[pos]}'",
                    span=SourceSpan(self.file_path, self.line, self.column),
                    source_line=(
                        lines[self.line - 1] if self.line <= len(lines) else None
                    ),
                )
            new_pos, token_type, text = token

            if token_type == "IDENTIFIER" and text in self.reserved_keywords:
                token_type = self.reserved_keywords[text]

            if token_type not in SKIP_TOKENS:
                tokens.append(Token(token_type, text, self.line, self.column))

            self._advance_position(text)

            pos = new_pos

        return tokens

    def _advance_position(self, text: str):
        newline_count = text.count("\n")
        if newline_count == 0:
            self.column += len(text)
            return

        self.line += newline_count
        self.column = len(text.rsplit("\n", 1)[1]) + 1

    def _next_token(self, pos: int):
        # Only the patterns that can begin with this character are tried, in
        # table order, so the first match is the one the whole table picks.
        for token_type, pattern in self._token_dispatch.candidates(self.code[pos]):
            match = pattern.match(self.code, pos)
            if match:
                text = match.group(0)
                return match.end(), token_type, text
        return None


# For compatibility with existing test expectations
def parse_hip_code(code: str, file_path=None):
    """Parse HIP source text and return the backend AST."""
    from .HipParser import HipParser

    lexer = HipLexer(code)
    tokens = lexer.tokenize()
    parser = HipParser(tokens, file_path=file_path, source=code)
    return parser.parse()
