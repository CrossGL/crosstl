"""Lexer for importing HLSL source into CrossGL Translator."""

import os
import re
from enum import Enum, auto
from typing import Iterator, List, Optional, Tuple

from crosstl.translator.refusals import DirectXSyntaxError

from ...translator.token_dispatch import ordered_pattern_dispatch
from .half_width import (
    ENABLE_16_BIT_MACRO,
    binary32_half_token,
    resolve_native_16_bit_types,
)
from .min_precision_storage import native_16_bit_token
from .preprocessor import HLSLPreprocessor, Macro

# using sets for faster lookup
SKIP_TOKENS = {"WHITESPACE", "COMMENT_SINGLE", "COMMENT_MULTI"}
DEFAULT_PREPROCESSOR_DEFINES = {"HLSL": "1"}
DEFAULT_PREPROCESSOR_MACROS = (
    Macro("TEXTURE2D", params=["textureName"], replacement="Texture2D textureName"),
    Macro("SAMPLER", params=["samplerName"], replacement="SamplerState samplerName"),
    Macro("UNITY_SETUP_INSTANCE_ID", params=["input"], replacement=""),
    Macro("UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO", params=["output"], replacement=""),
    Macro(
        "SAMPLE_TEXTURE2D",
        params=["textureName", "samplerName", "coord2"],
        replacement="textureName.Sample(samplerName, coord2)",
    ),
)
SHADERLAB_PROGRAM_OPEN_MARKERS = frozenset(
    {"CGINCLUDE", "CGPROGRAM", "HLSLINCLUDE", "HLSLPROGRAM"}
)
SHADERLAB_PROGRAM_CLOSE_MARKERS = frozenset({"ENDCG", "ENDHLSL"})

# Token definitions - order matters! More specific patterns should come first
TOKENS = tuple(
    [
        # Comments (must come first to avoid partial matches)
        ("COMMENT_SINGLE", r"//.*"),
        ("COMMENT_MULTI", r"/\*[\s\S]*?\*/"),
        # Preprocessor directives (capture entire line)
        ("PREPROCESSOR", r"#.*"),
        # Keywords - struct and buffer types
        ("ENUM", r"\benum\b"),
        ("TYPEDEF", r"\btypedef\b"),
        ("STRUCT", r"\bstruct\b"),
        ("CBUFFER", r"\bcbuffer\b"),
        ("TBUFFER", r"\btbuffer\b"),
        ("GROUPSHARED", r"\bgroupshared\b"),
        ("STATIC", r"\bstatic\b"),
        ("CONST", r"\bconst\b"),
        ("INLINE", r"\binline\b"),
        ("EXTERN", r"\bextern\b"),
        ("EXPORT", r"\bexport\b"),
        ("VOLATILE", r"\bvolatile\b"),
        ("PRECISE", r"\bprecise\b"),
        ("GLOBALLYCOHERENT", r"\bgloballycoherent\b"),
        ("REORDERCOHERENT", r"\breordercoherent\b"),
        ("ROW_MAJOR", r"\brow_major\b"),
        ("COLUMN_MAJOR", r"\bcolumn_major\b"),
        # Interpolation modifiers
        ("NOINTERPOLATION", r"\bnointerpolation\b"),
        ("NOPERSPECTIVE", r"\bnoperspective\b"),
        ("LINEAR", r"\blinear\b"),
        ("CENTROID", r"\bcentroid\b"),
        ("SAMPLE", r"\bsample\b"),
        # Texture and sampler types
        ("TEXTURE1D", r"\bTexture1D\b"),
        ("TEXTURE1DARRAY", r"\bTexture1DArray\b"),
        ("TEXTURE2D", r"\bTexture2D\b"),
        ("TEXTURE2DARRAY", r"\bTexture2DArray\b"),
        ("TEXTURE2DMS", r"\bTexture2DMS\b"),
        ("TEXTURE2DMSARRAY", r"\bTexture2DMSArray\b"),
        ("TEXTURE3D", r"\bTexture3D\b"),
        ("TEXTURECUBE", r"\bTextureCube\b"),
        ("TEXTURECUBEARRAY", r"\bTextureCubeArray\b"),
        ("FEEDBACKTEXTURE2D", r"\bFeedbackTexture2D\b"),
        ("FEEDBACKTEXTURE2DARRAY", r"\bFeedbackTexture2DArray\b"),
        ("RWTEXTURE1D", r"\bRWTexture1D\b"),
        ("RWTEXTURE1DARRAY", r"\bRWTexture1DArray\b"),
        ("RWTEXTURE2D", r"\bRWTexture2D\b"),
        ("RWTEXTURE2DARRAY", r"\bRWTexture2DArray\b"),
        ("RWTEXTURE2DMS", r"\bRWTexture2DMS\b"),
        ("RWTEXTURE2DMSARRAY", r"\bRWTexture2DMSArray\b"),
        ("RWTEXTURE3D", r"\bRWTexture3D\b"),
        ("RWTEXTURECUBE", r"\bRWTextureCube\b"),
        ("RWTEXTURECUBEARRAY", r"\bRWTextureCubeArray\b"),
        ("RASTERIZERORDEREDTEXTURE1D", r"\bRasterizerOrderedTexture1D\b"),
        (
            "RASTERIZERORDEREDTEXTURE1DARRAY",
            r"\bRasterizerOrderedTexture1DArray\b",
        ),
        ("RASTERIZERORDEREDTEXTURE2D", r"\bRasterizerOrderedTexture2D\b"),
        (
            "RASTERIZERORDEREDTEXTURE2DARRAY",
            r"\bRasterizerOrderedTexture2DArray\b",
        ),
        ("RASTERIZERORDEREDTEXTURE3D", r"\bRasterizerOrderedTexture3D\b"),
        ("RASTERIZERORDEREDBUFFER", r"\bRasterizerOrderedBuffer\b"),
        (
            "RASTERIZERORDEREDSTRUCTUREDBUFFER",
            r"\bRasterizerOrderedStructuredBuffer\b",
        ),
        (
            "RASTERIZERORDEREDBYTEADDRESSBUFFER",
            r"\bRasterizerOrderedByteAddressBuffer\b",
        ),
        ("STRUCTUREDBUFFER", r"\bStructuredBuffer\b"),
        ("RWSTRUCTUREDBUFFER", r"\bRWStructuredBuffer\b"),
        ("APPENDSTRUCTUREDBUFFER", r"\bAppendStructuredBuffer\b"),
        ("CONSUMESTRUCTUREDBUFFER", r"\bConsumeStructuredBuffer\b"),
        ("BYTEADDRESSBUFFER", r"\bByteAddressBuffer\b"),
        ("RWBYTEADDRESSBUFFER", r"\bRWByteAddressBuffer\b"),
        ("RAYTRACING_ACCELERATION_STRUCTURE", r"\bRaytracingAccelerationStructure\b"),
        ("RAYQUERY", r"\bRayQuery\b"),
        ("BUFFER", r"\bBuffer\b"),
        ("RWBUFFER", r"\bRWBuffer\b"),
        ("SAMPLER_STATE", r"\bSamplerState\b"),
        ("SAMPLER_COMPARISON_STATE", r"\bSamplerComparisonState\b"),
        ("INPUTPATCH", r"\bInputPatch\b"),
        ("OUTPUTPATCH", r"\bOutputPatch\b"),
        ("POINTSTREAM", r"\bPointStream\b"),
        ("LINESTREAM", r"\bLineStream\b"),
        ("TRIANGLESTREAM", r"\bTriangleStream\b"),
        # Matrix types (must come before vector and scalar types)
        (
            "MATRIX",
            r"\b(float|half|fixed|double|int|uint|bool|min16float|min10float|"
            r"min16int|min12int|min16uint|float16_t|float32_t|int16_t|"
            r"float64_t|int32_t|int64_t|uint16_t|uint32_t|uint64_t|dword)[1-4]x[1-4]\b",
        ),
        # Vector types (must come before scalar types)
        (
            "FVECTOR",
            r"\b(float|half|fixed|double|min16float|min10float|float16_t|"
            r"float32_t|float64_t)[1-4]\b",
        ),
        ("IVECTOR", r"\b(int|min16int|min12int|int16_t|int32_t|int64_t)[1-4]\b"),
        ("UVECTOR", r"\b(uint|min16uint|uint16_t|uint32_t|uint64_t|dword)[1-4]\b"),
        ("BVECTOR", r"\bbool[1-4]\b"),
        # Scalar types
        ("FLOAT", r"\bfloat\b"),
        ("HALF", r"\bhalf\b"),
        ("FIXED", r"\bfixed\b"),
        ("DOUBLE", r"\bdouble\b"),
        ("INT", r"\bint\b"),
        ("UINT", r"\buint\b"),
        ("BOOL", r"\bbool\b"),
        ("VOID", r"\bvoid\b"),
        ("DWORD", r"\bdword\b"),
        ("MIN16FLOAT", r"\bmin16float\b"),
        ("MIN10FLOAT", r"\bmin10float\b"),
        ("MIN16INT", r"\bmin16int\b"),
        ("MIN12INT", r"\bmin12int\b"),
        ("MIN16UINT", r"\bmin16uint\b"),
        ("FLOAT16_T", r"\bfloat16_t\b"),
        ("FLOAT32_T", r"\bfloat32_t\b"),
        ("FLOAT64_T", r"\bfloat64_t\b"),
        ("INT16_T", r"\bint16_t\b"),
        ("INT32_T", r"\bint32_t\b"),
        ("UINT16_T", r"\buint16_t\b"),
        ("UINT32_T", r"\buint32_t\b"),
        ("INT64_T", r"\bint64_t\b"),
        ("UINT64_T", r"\buint64_t\b"),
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
        ("CLIP", r"\bclip\b"),
        # Register and semantic keywords
        ("REGISTER", r"\bregister\b"),
        ("PACKOFFSET", r"\bpackoffset\b"),
        # Input/output modifiers
        ("IN", r"\bin\b"),
        ("OUT", r"\bout\b"),
        ("INOUT", r"\binout\b"),
        ("UNIFORM", r"\buniform\b"),
        # Namespace/import-like directives
        ("NAMESPACE", r"\bnamespace\b"),
        ("USING", r"\busing\b"),
        # Boolean literals
        ("TRUE", r"\btrue\b"),
        ("FALSE", r"\bfalse\b"),
        # Identifiers (must come after all keywords)
        ("IDENTIFIER", r"[a-zA-Z_][a-zA-Z0-9_]*"),
        # Numeric literals (hex, binary, octal, float, int with suffixes)
        (
            "HEX_NUMBER",
            r"0[xX][0-9a-fA-F]+(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?)?",
        ),
        (
            "BINARY_NUMBER",
            r"0[bB][01]+(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?)?",
        ),
        (
            "OCT_NUMBER",
            r"0[0-7]+(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?)?",
        ),
        (
            "NUMBER",
            r"\d+\.\#(?i:inf|ind|qnan|snan)"
            r"|(?:"
            r"\d+\.(?!(?:[xyzwrgbaXYZWRGBA]{1,4})(?![a-zA-Z0-9_]))\d*"
            r"|\.\d+"
            r")(?:[eE][+-]?\d+)?[fFhHlL]?"
            r"|\d+[eE][+-]?\d+[fFhHlL]?"
            r"|\d+(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?|[fFhH])?",
        ),
        # Brackets and braces
        ("LBRACE", r"\{"),
        ("RBRACE", r"\}"),
        ("LPAREN", r"\("),
        ("RPAREN", r"\)"),
        ("LBRACKET", r"\["),
        ("RBRACKET", r"\]"),
        # Punctuation
        ("SEMICOLON", r";"),
        ("STRING", r'"([^"\\]|\\.)*"'),
        ("CHAR_LITERAL", r"'(?:[^'\\\n]|\\(?:[xX][0-9a-fA-F]+|[0-7]{1,3}|.))'"),
        ("COMMA", r","),
        ("COLON", r":"),
        ("QUESTION", r"\?"),
        # Assignment operators (compound first)
        ("ASSIGN_SHIFT_LEFT", r"<<="),
        ("ASSIGN_SHIFT_RIGHT", r">>="),
        ("PLUS_EQUALS", r"\+="),
        ("MINUS_EQUALS", r"-="),
        ("MULTIPLY_EQUALS", r"\*="),
        ("DIVIDE_EQUALS", r"/="),
        ("MOD_EQUALS", r"%="),
        ("ASSIGN_AND", r"&="),
        ("ASSIGN_OR", r"\|="),
        ("ASSIGN_XOR", r"\^="),
        # Shift operators (must come before comparison operators)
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
        ("LOGICAL_AND", r"&&"),
        ("LOGICAL_OR", r"\|\|"),
        ("LOGICAL_NOT", r"!"),
        # Assignment operator (single)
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
        # Member access
        ("DOT", r"\."),
        # Whitespace (skipped)
        ("WHITESPACE", r"\s+"),
    ]
)

KEYWORDS = {
    "enum": "ENUM",
    "typedef": "TYPEDEF",
    "struct": "STRUCT",
    "cbuffer": "CBUFFER",
    "tbuffer": "TBUFFER",
    "groupshared": "GROUPSHARED",
    "static": "STATIC",
    "const": "CONST",
    "inline": "INLINE",
    "extern": "EXTERN",
    "volatile": "VOLATILE",
    "precise": "PRECISE",
    "globallycoherent": "GLOBALLYCOHERENT",
    "reordercoherent": "REORDERCOHERENT",
    "row_major": "ROW_MAJOR",
    "column_major": "COLUMN_MAJOR",
    "nointerpolation": "NOINTERPOLATION",
    "noperspective": "NOPERSPECTIVE",
    "linear": "LINEAR",
    "centroid": "CENTROID",
    "sample": "SAMPLE",
    "Texture1D": "TEXTURE1D",
    "Texture1DArray": "TEXTURE1DARRAY",
    "Texture2D": "TEXTURE2D",
    "Texture2DArray": "TEXTURE2DARRAY",
    "Texture2DMS": "TEXTURE2DMS",
    "Texture2DMSArray": "TEXTURE2DMSARRAY",
    "Texture3D": "TEXTURE3D",
    "TextureCube": "TEXTURECUBE",
    "TextureCubeArray": "TEXTURECUBEARRAY",
    "FeedbackTexture2D": "FEEDBACKTEXTURE2D",
    "FeedbackTexture2DArray": "FEEDBACKTEXTURE2DARRAY",
    "RWTexture1D": "RWTEXTURE1D",
    "RWTexture1DArray": "RWTEXTURE1DARRAY",
    "RWTexture2D": "RWTEXTURE2D",
    "RWTexture2DArray": "RWTEXTURE2DARRAY",
    "RWTexture2DMS": "RWTEXTURE2DMS",
    "RWTexture2DMSArray": "RWTEXTURE2DMSARRAY",
    "RWTexture3D": "RWTEXTURE3D",
    "RWTextureCube": "RWTEXTURECUBE",
    "RWTextureCubeArray": "RWTEXTURECUBEARRAY",
    "RasterizerOrderedTexture1D": "RASTERIZERORDEREDTEXTURE1D",
    "RasterizerOrderedTexture1DArray": "RASTERIZERORDEREDTEXTURE1DARRAY",
    "RasterizerOrderedTexture2D": "RASTERIZERORDEREDTEXTURE2D",
    "RasterizerOrderedTexture2DArray": "RASTERIZERORDEREDTEXTURE2DARRAY",
    "RasterizerOrderedTexture3D": "RASTERIZERORDEREDTEXTURE3D",
    "RasterizerOrderedBuffer": "RASTERIZERORDEREDBUFFER",
    "RasterizerOrderedStructuredBuffer": "RASTERIZERORDEREDSTRUCTUREDBUFFER",
    "RasterizerOrderedByteAddressBuffer": "RASTERIZERORDEREDBYTEADDRESSBUFFER",
    "StructuredBuffer": "STRUCTUREDBUFFER",
    "RWStructuredBuffer": "RWSTRUCTUREDBUFFER",
    "AppendStructuredBuffer": "APPENDSTRUCTUREDBUFFER",
    "ConsumeStructuredBuffer": "CONSUMESTRUCTUREDBUFFER",
    "ByteAddressBuffer": "BYTEADDRESSBUFFER",
    "RWByteAddressBuffer": "RWBYTEADDRESSBUFFER",
    "RaytracingAccelerationStructure": "RAYTRACING_ACCELERATION_STRUCTURE",
    "RayQuery": "RAYQUERY",
    "Buffer": "BUFFER",
    "RWBuffer": "RWBUFFER",
    "SamplerState": "SAMPLER_STATE",
    "SamplerComparisonState": "SAMPLER_COMPARISON_STATE",
    "InputPatch": "INPUTPATCH",
    "OutputPatch": "OUTPUTPATCH",
    "PointStream": "POINTSTREAM",
    "LineStream": "LINESTREAM",
    "TriangleStream": "TRIANGLESTREAM",
    "float": "FLOAT",
    "half": "HALF",
    "fixed": "FIXED",
    "double": "DOUBLE",
    "int": "INT",
    "uint": "UINT",
    "bool": "BOOL",
    "void": "VOID",
    "dword": "DWORD",
    "min16float": "MIN16FLOAT",
    "min10float": "MIN10FLOAT",
    "min16int": "MIN16INT",
    "min12int": "MIN12INT",
    "min16uint": "MIN16UINT",
    "float16_t": "FLOAT16_T",
    "float32_t": "FLOAT32_T",
    "float64_t": "FLOAT64_T",
    "int16_t": "INT16_T",
    "int32_t": "INT32_T",
    "uint16_t": "UINT16_T",
    "uint32_t": "UINT32_T",
    "int64_t": "INT64_T",
    "uint64_t": "UINT64_T",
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
    "clip": "CLIP",
    "register": "REGISTER",
    "packoffset": "PACKOFFSET",
    "in": "IN",
    "out": "OUT",
    "inout": "INOUT",
    "uniform": "UNIFORM",
    "namespace": "NAMESPACE",
    "using": "USING",
    "true": "TRUE",
    "false": "FALSE",
}


class TokenType(Enum):
    """Token names emitted by the HLSL lexer."""

    COMMENT_SINGLE = auto()
    COMMENT_MULTI = auto()
    PREPROCESSOR = auto()
    ENUM = auto()
    TYPEDEF = auto()
    STRUCT = auto()
    CBUFFER = auto()
    TBUFFER = auto()
    GROUPSHARED = auto()
    STATIC = auto()
    CONST = auto()
    INLINE = auto()
    EXTERN = auto()
    VOLATILE = auto()
    PRECISE = auto()
    GLOBALLYCOHERENT = auto()
    REORDERCOHERENT = auto()
    ROW_MAJOR = auto()
    COLUMN_MAJOR = auto()
    NOINTERPOLATION = auto()
    NOPERSPECTIVE = auto()
    LINEAR = auto()
    CENTROID = auto()
    SAMPLE = auto()
    TEXTURE1D = auto()
    TEXTURE1DARRAY = auto()
    TEXTURE2D = auto()
    TEXTURE2DARRAY = auto()
    TEXTURE2DMS = auto()
    TEXTURE2DMSARRAY = auto()
    TEXTURE3D = auto()
    TEXTURECUBE = auto()
    TEXTURECUBEARRAY = auto()
    FEEDBACKTEXTURE2D = auto()
    FEEDBACKTEXTURE2DARRAY = auto()
    RWTEXTURE1D = auto()
    RWTEXTURE1DARRAY = auto()
    RWTEXTURE2D = auto()
    RWTEXTURE2DARRAY = auto()
    RWTEXTURE2DMS = auto()
    RWTEXTURE2DMSARRAY = auto()
    RWTEXTURE3D = auto()
    RWTEXTURECUBE = auto()
    RWTEXTURECUBEARRAY = auto()
    RASTERIZERORDEREDTEXTURE1D = auto()
    RASTERIZERORDEREDTEXTURE1DARRAY = auto()
    RASTERIZERORDEREDTEXTURE2D = auto()
    RASTERIZERORDEREDTEXTURE2DARRAY = auto()
    RASTERIZERORDEREDTEXTURE3D = auto()
    RASTERIZERORDEREDBUFFER = auto()
    RASTERIZERORDEREDSTRUCTUREDBUFFER = auto()
    RASTERIZERORDEREDBYTEADDRESSBUFFER = auto()
    STRUCTUREDBUFFER = auto()
    RWSTRUCTUREDBUFFER = auto()
    APPENDSTRUCTUREDBUFFER = auto()
    CONSUMESTRUCTUREDBUFFER = auto()
    BYTEADDRESSBUFFER = auto()
    RWBYTEADDRESSBUFFER = auto()
    RAYTRACING_ACCELERATION_STRUCTURE = auto()
    RAYQUERY = auto()
    BUFFER = auto()
    RWBUFFER = auto()
    SAMPLER_STATE = auto()
    SAMPLER_COMPARISON_STATE = auto()
    INPUTPATCH = auto()
    OUTPUTPATCH = auto()
    POINTSTREAM = auto()
    LINESTREAM = auto()
    TRIANGLESTREAM = auto()
    MATRIX = auto()
    FVECTOR = auto()
    IVECTOR = auto()
    UVECTOR = auto()
    BVECTOR = auto()
    FLOAT = auto()
    HALF = auto()
    FIXED = auto()
    DOUBLE = auto()
    INT = auto()
    UINT = auto()
    BOOL = auto()
    VOID = auto()
    DWORD = auto()
    MIN16FLOAT = auto()
    MIN10FLOAT = auto()
    MIN16INT = auto()
    MIN12INT = auto()
    MIN16UINT = auto()
    FLOAT16_T = auto()
    FLOAT32_T = auto()
    INT16_T = auto()
    INT32_T = auto()
    UINT16_T = auto()
    UINT32_T = auto()
    INT64_T = auto()
    UINT64_T = auto()
    RETURN = auto()
    ELSE_IF = auto()
    IF = auto()
    ELSE = auto()
    FOR = auto()
    WHILE = auto()
    DO = auto()
    SWITCH = auto()
    CASE = auto()
    DEFAULT = auto()
    BREAK = auto()
    CONTINUE = auto()
    DISCARD = auto()
    CLIP = auto()
    REGISTER = auto()
    PACKOFFSET = auto()
    IN = auto()
    OUT = auto()
    INOUT = auto()
    UNIFORM = auto()
    NAMESPACE = auto()
    USING = auto()
    TRUE = auto()
    FALSE = auto()
    IDENTIFIER = auto()
    HEX_NUMBER = auto()
    BINARY_NUMBER = auto()
    OCT_NUMBER = auto()
    NUMBER = auto()
    LBRACE = auto()
    RBRACE = auto()
    LPAREN = auto()
    RPAREN = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    SEMICOLON = auto()
    STRING = auto()
    CHAR_LITERAL = auto()
    COMMA = auto()
    COLON = auto()
    QUESTION = auto()
    ASSIGN_SHIFT_LEFT = auto()
    ASSIGN_SHIFT_RIGHT = auto()
    PLUS_EQUALS = auto()
    MINUS_EQUALS = auto()
    MULTIPLY_EQUALS = auto()
    DIVIDE_EQUALS = auto()
    MOD_EQUALS = auto()
    ASSIGN_AND = auto()
    ASSIGN_OR = auto()
    ASSIGN_XOR = auto()
    EQUALS = auto()
    SHIFT_LEFT = auto()
    SHIFT_RIGHT = auto()
    LESS_EQUAL = auto()
    GREATER_EQUAL = auto()
    EQUAL = auto()
    NOT_EQUAL = auto()
    LESS_THAN = auto()
    GREATER_THAN = auto()
    LOGICAL_AND = auto()
    LOGICAL_OR = auto()
    LOGICAL_NOT = auto()
    BITWISE_NOT = auto()
    BITWISE_XOR = auto()
    BITWISE_OR = auto()
    BITWISE_AND = auto()
    INCREMENT = auto()
    DECREMENT = auto()
    PLUS = auto()
    MINUS = auto()
    MULTIPLY = auto()
    DIVIDE = auto()
    MOD = auto()
    DOT = auto()
    WHITESPACE = auto()
    EOF = auto()


class Token:
    """Simple typed token object used by DirectX compatibility paths."""

    def __init__(self, token_type: TokenType, text: str):
        self.token_type = token_type
        self.text = text

    def __repr__(self):
        return f"Token({self.token_type}, '{self.text}')"


class HLSLLexer:
    """Tokenize High-Level Shading Language source for the DirectX parser."""

    def __init__(
        self,
        code: str,
        preprocess: bool = True,
        file_path: Optional[str] = None,
        include_paths: Optional[List[str]] = None,
        defines: Optional[dict] = None,
        strict_preprocessor: bool = False,
        enable_16bit_types: Optional[bool] = None,
    ):
        """Read ``code``. ``enable_16bit_types`` states whether the source is compiled with DXC's
        ``-enable-16bit-types``; ``None`` (the default) assumes it exactly when the source names a native 16-bit type.
        Without it ``half`` is ``float`` (:mod:`.half_width`).
        """
        code = code.lstrip("\ufeff")
        code = self._extract_shaderlab_program_blocks(code)
        self._token_dispatch = ordered_pattern_dispatch(TOKENS)
        self._token_patterns = self._token_dispatch.patterns
        self.file_path = file_path
        self.include_paths = include_paths or []
        if preprocess:
            preprocessor_defines = dict(DEFAULT_PREPROCESSOR_DEFINES)
            if enable_16bit_types:
                preprocessor_defines[ENABLE_16_BIT_MACRO] = "1"
            if defines:
                preprocessor_defines.update(defines)
            preprocessor = HLSLPreprocessor(
                include_paths=self.include_paths,
                defines=preprocessor_defines,
                strict=strict_preprocessor,
            )
            for macro in DEFAULT_PREPROCESSOR_MACROS:
                preprocessor.macros.setdefault(macro.name, macro)
            code = preprocessor.preprocess(code, file_path=file_path)
        code = code.replace("\ufeff", "")
        self.code = code
        self._length = len(code)
        self.native_16_bit_types = resolve_native_16_bit_types(code, enable_16bit_types)

    def _extract_shaderlab_program_blocks(self, code: str) -> str:
        """Return embedded HLSL/CG blocks from Unity ShaderLab source."""
        lines = code.splitlines()
        extracted_lines = []
        found_program_block = False
        in_program_block = False

        for line in lines:
            if in_program_block and not line:
                extracted_lines.append(line)
                continue

            cursor = 0
            while cursor < len(line):
                segment = line[cursor:]

                if not in_program_block:
                    match = self._find_shaderlab_program_marker(
                        segment, SHADERLAB_PROGRAM_OPEN_MARKERS
                    )
                    if match is None:
                        break
                    found_program_block = True
                    in_program_block = True
                    cursor += match.end()
                    continue

                match = self._find_shaderlab_program_marker(
                    segment, SHADERLAB_PROGRAM_CLOSE_MARKERS
                )
                if match is None:
                    extracted_lines.append(segment)
                    break

                before_marker = segment[: match.start()]
                extracted_lines.append(
                    before_marker.rstrip() if before_marker.strip() else ""
                )
                in_program_block = False
                cursor += match.end()

        if not found_program_block:
            if self._looks_like_shaderlab_source(code):
                return ""
            return code
        return "\n".join(extracted_lines)

    def _looks_like_shaderlab_source(self, code: str) -> bool:
        return re.search(r'(?m)^\s*Shader\s+"[^"]+"', code) is not None

    def _find_shaderlab_program_marker(self, text: str, markers):
        for match in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", text):
            if match.group(0).upper() not in markers:
                continue

            before = text[: match.start()].rstrip()
            after = text[match.end() : match.end() + 1]
            if before and before[-1] not in "{;}":
                continue
            if after and not (after.isspace() or after in "{};"):
                continue
            return match

        return None

    def tokenize(self) -> List[Tuple[str, str]]:
        """Return the full token stream as ``(token_type, text)`` tuples."""
        return list(self.token_generator())

    def token_generator(self) -> Iterator[Tuple[str, str]]:
        """Yield HLSL tokens while skipping whitespace and comments."""
        pos = 0
        while pos < self._length:
            if self.code.startswith("/*", pos) and "*/" not in self.code[pos + 2 :]:
                line_num = self.code[:pos].count("\n") + 1
                col_num = pos - self.code.rfind("\n", 0, pos)
                raise DirectXSyntaxError(
                    f"Unterminated comment starting at line {line_num}, column {col_num}"
                )
            token = self._next_token(pos)
            if token is None:
                # Provide more context in error message
                line_num = self.code[:pos].count("\n") + 1
                col_num = pos - self.code.rfind("\n", 0, pos)
                context = self.code[max(0, pos - 20) : min(self._length, pos + 20)]
                raise DirectXSyntaxError(
                    f"Illegal character '{self.code[pos]}' at line {line_num}, column {col_num}\n"
                    f"Context: ...{context}..."
                )
            new_pos, token_type, text = token

            if token_type == "IDENTIFIER" and text in KEYWORDS:
                token_type = KEYWORDS[text]
            if not self.native_16_bit_types:
                binary32 = binary32_half_token(token_type, text)
                if binary32 is not None:
                    token_type, text = binary32
            else:
                text = native_16_bit_token(text) or text
                token_type = KEYWORDS.get(text, token_type)

            if token_type not in SKIP_TOKENS:
                yield (token_type, text)

            pos = new_pos

        yield ("EOF", "")

    def _next_token(self, pos: int) -> Optional[Tuple[int, str, str]]:
        """Match the next token at ``pos`` and return its end offset."""
        # Only patterns that can begin with this character are tried, in table
        # order, so the first matching pattern is the one the full table picks.
        for token_type, pattern in self._token_dispatch.candidates(self.code[pos]):
            match = pattern.match(self.code, pos)
            if match:
                return match.end(0), token_type, match.group(0)
        return None

    @classmethod
    def from_file(cls, filepath: str) -> "HLSLLexer":
        """Create a lexer instance from a source file."""
        with open(filepath, "rb") as f:
            data = f.read()
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            code = data.decode("utf-16", errors="replace")
        else:
            code = data.decode("utf-8-sig", errors="replace")
        base_dir = os.path.dirname(filepath)
        return cls(code, file_path=filepath, include_paths=[base_dir])


class Lexer:
    """Compatibility wrapper around HLSLLexer for legacy code"""

    def __init__(self, input_str: str):
        self.lexer = HLSLLexer(input_str)
        self.tokens = self.lexer.tokenize()
        self.current_pos = 0

    def next(self) -> Tuple[str, str]:
        if self.current_pos < len(self.tokens):
            token = self.tokens[self.current_pos]
            self.current_pos += 1
            return token
        return ("EOF", "")

    def peek(self) -> Tuple[str, str]:
        if self.current_pos < len(self.tokens):
            return self.tokens[self.current_pos]
        return ("EOF", "")

    def reset(self):
        self.current_pos = 0
