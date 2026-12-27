"""``spirv_asm { ... }`` blocks as the expressions their instructions compute.

An instruction whose result has a counterpart in Slang becomes an operator or a call, and the block the expression of
its ``result``, which every target gets::

    spirv_asm { %t : $$float = OpFMul $x $x; result : $$float = OpExtInst glsl450 Sqrt %t; }        sqrt(x * x)

Instructions with an effect, and those without a counterpart, are refused by name.
"""

from __future__ import annotations

import copy
import re

from .slang_object_nodes import ObjectProblem, nodes_below
from .SlangAst import (
    ArrayAccessNode,
    ASTNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    UnaryOpNode,
)

__all__ = [
    "SpirvAssemblyNode",
    "has_counterparts",
    "lower_spirv_assembly",
    "parse_spirv_assembly",
]


def _pairs(text):
    return dict(item.split("=") for item in text.split())


_OPERATORS = {
    **dict.fromkeys("OpFAdd OpIAdd".split(), "+"),
    **dict.fromkeys("OpFSub OpISub".split(), "-"),
    **dict.fromkeys(
        "OpFMul OpIMul OpVectorTimesScalar OpMatrixTimesScalar".split(), "*"
    ),
    **dict.fromkeys("OpFDiv OpSDiv OpUDiv".split(), "/"),
    **dict.fromkeys("OpSRem OpUMod OpFRem".split(), "%"),
    **dict.fromkeys(["OpBitwiseAnd"], "&"),
    **dict.fromkeys(["OpBitwiseOr"], "|"),
    **dict.fromkeys(["OpBitwiseXor"], "^"),
    **dict.fromkeys(["OpShiftLeftLogical"], "<<"),
    **dict.fromkeys(["OpShiftRightArithmetic"], ">>"),
    **dict.fromkeys(["OpLogicalAnd"], "&&"),
    **dict.fromkeys(["OpLogicalOr"], "||"),
    **dict.fromkeys("OpIEqual OpFOrdEqual OpLogicalEqual".split(), "=="),
    **dict.fromkeys("OpINotEqual OpFUnordNotEqual OpLogicalNotEqual".split(), "!="),
    **dict.fromkeys("OpSLessThan OpULessThan OpFOrdLessThan".split(), "<"),
    **dict.fromkeys("OpSGreaterThan OpUGreaterThan OpFOrdGreaterThan".split(), ">"),
    **dict.fromkeys(
        "OpSLessThanEqual OpULessThanEqual OpFOrdLessThanEqual".split(), "<="
    ),
    **dict.fromkeys(
        "OpSGreaterThanEqual OpUGreaterThanEqual OpFOrdGreaterThanEqual".split(), ">="
    ),
}
_PREFIXES = _pairs("OpSNegate=- OpFNegate=- OpNot=~ OpLogicalNot=!")
_FUNCTIONS = _pairs(
    "OpDot=dot OpBitCount=countbits OpBitReverse=reversebits OpDPdx=ddx OpDPdy=ddy OpFwidth=fwidth "
    "OpDPdxFine=ddx_fine OpDPdyFine=ddy_fine OpDPdxCoarse=ddx_coarse OpDPdyCoarse=ddy_coarse OpIsNan=isnan "
    "OpIsInf=isinf OpAny=any OpAll=all OpTranspose=transpose OpSelect=select"
)
_CASTS = frozenset(
    "OpConvertFToS OpConvertFToU OpConvertSToF OpConvertUToF OpSConvert OpUConvert OpFConvert OpCompositeConstruct".split()
)
_EXTENDED = {
    **_pairs(
        "Round=round RoundEven=round Trunc=trunc FAbs=abs SAbs=abs FSign=sign SSign=sign Floor=floor Ceil=ceil "
        "Fract=frac Radians=radians Degrees=degrees Sin=sin Cos=cos Tan=tan Asin=asin Acos=acos Atan=atan Sinh=sinh "
        "Cosh=cosh Tanh=tanh Asinh=asinh Acosh=acosh Atanh=atanh Atan2=atan2 Pow=pow Exp=exp Log=log Exp2=exp2 "
        "Log2=log2 Sqrt=sqrt InverseSqrt=rsqrt Determinant=determinant FMin=min UMin=min SMin=min FMax=max UMax=max "
        "SMax=max FClamp=clamp UClamp=clamp SClamp=clamp FMix=lerp Step=step SmoothStep=smoothstep Fma=mad "
        "Length=length Distance=distance Cross=cross Normalize=normalize FaceForward=faceforward Reflect=reflect "
        "Refract=refract FindILsb=firstbitlow FindSMsb=firstbithigh FindUMsb=firstbithigh"
    )
}
_BUILTINS = {
    "SubgroupSize": "WaveGetLaneCount",
    "SubgroupLocalInvocationId": "WaveGetLaneIndex",
}


class SpirvAssemblyNode(ASTNode):
    """``instructions`` are pairs of a result (name, type) and the operands from the opcode on."""

    def __init__(self, instructions):
        self.instructions = instructions


class _Operand(ASTNode):
    """An operand: ``value`` is an expression for the kind ``value`` and a text for every other one."""

    def __init__(self, kind, value):
        self.kind = kind
        self.value = value


def parse_spirv_assembly(parser):
    """The block behind the word ``spirv_asm``."""
    parser.eat("IDENTIFIER")
    parser.eat("LBRACE")
    instructions = []
    while parser.current_token[0] != "RBRACE":
        if parser.current_token[0] == "SEMICOLON":
            parser.eat("SEMICOLON")
            continue
        instructions.append(_instruction(parser))
    parser.eat("RBRACE")
    return SpirvAssemblyNode(instructions)


def _instruction(parser):
    operands = []
    result = kind = None
    while parser.current_token[0] not in ("SEMICOLON", "RBRACE", "EOF"):
        token = parser.current_token[0]
        if token == "COLON":
            parser.eat("COLON")
            kind = _operand(parser).value
            result = operands.pop().value
        elif token == "EQUALS":
            parser.eat("EQUALS")
            if operands:
                result = operands.pop().value
        else:
            operands.append(_operand(parser))
    return result, kind, operands


def _operand(parser):
    token, text = parser.current_token
    if token == "DOLLAR":
        parser.eat("DOLLAR")
        if parser.current_token[0] == "DOLLAR":
            parser.eat("DOLLAR")
            return _Operand("type", parser.parse_type_name(allow_array_suffix=True))
        return _Operand("value", parser.parse_unary())
    if token == "MOD":
        parser.eat("MOD")
        text = "%" + parser.current_token[1]
        parser.eat(parser.current_token[0])
        return _Operand("id", text)
    parser.eat(token)
    if text == "builtin" and parser.current_token[0] == "LPAREN":
        parser.eat("LPAREN")
        name = parser.current_token[1]
        parser.eat("IDENTIFIER")
        parser.eat("COLON")
        parser.parse_type_name()
        parser.eat("RPAREN")
        return _Operand("builtin", name)
    if token == "NUMBER":
        return _Operand("number", text)
    return _Operand("id" if text == "result" else "word", text)


def _refuse(what):
    raise ObjectProblem(f"the SPIR-V instruction '{what}' of a 'spirv_asm' block")


class _Block:
    def __init__(self, node):
        self.values = {}
        for result, kind, operands in node.instructions:
            opcode, operands = operands[0].value, operands[1:]
            if kind is None and operands and operands[0].kind == "type":
                # The order of the binary form: the type, the result, the operands.
                kind = operands.pop(0).value
                if operands and operands[0].kind == "id":
                    result = operands.pop(0).value
            if result is None:
                _refuse(opcode)
            self.values[result] = self.computed(opcode, kind, operands)

    def value(self, operand, opcode):
        if operand.kind == "id" and operand.value in self.values:
            return copy.deepcopy(self.values[operand.value])
        if operand.kind == "value":
            return operand.value
        return _refuse(opcode)

    def computed(self, opcode, kind, operands):
        if opcode == "OpExtInst" and len(operands) > 1:
            name = operands[1].value
            if operands[0].value != "glsl450" or name not in _EXTENDED:
                _refuse(f"OpExtInst {name}")
            values = [self.value(item, opcode) for item in operands[2:]]
            return FunctionCallNode(_EXTENDED[name], values)
        if opcode == "OpLoad" and operands and operands[0].kind == "builtin":
            name = operands[0].value
            if name not in _BUILTINS:
                _refuse(f"OpLoad builtin({name})")
            return FunctionCallNode(_BUILTINS[name], [])
        if opcode == "OpCompositeExtract":
            made = self.value(operands[0], opcode)
            for index in operands[1:]:
                made = ArrayAccessNode(made, index.value)
            return made
        if opcode == "OpBitcast":
            word = re.fullmatch(r"(float|u?int)[1-4]?", str(kind))
            name = f"as{word[1]}" if word else f"bit_cast<{kind}>"
            return FunctionCallNode(name, [self.value(operands[0], opcode)])
        values = [self.value(item, opcode) for item in operands]
        if opcode == "OpCopyObject":
            return values[0]
        if opcode in _OPERATORS and len(values) == 2:
            return BinaryOpNode(values[0], _OPERATORS[opcode], values[1])
        if opcode in _PREFIXES and len(values) == 1:
            return UnaryOpNode(_PREFIXES[opcode], values[0])
        if opcode in _FUNCTIONS:
            return FunctionCallNode(_FUNCTIONS[opcode], values)
        if opcode in _CASTS:
            if len(values) == 1:
                return CastNode(kind, values[0])
            return FunctionCallNode(str(kind), values)
        return _refuse(opcode)


def _lowered(node):
    values = _Block(node).values
    if "result" not in values:
        raise ObjectProblem("a 'spirv_asm' block without a result")
    return values["result"]


def has_counterparts(statements):
    """Whether Slang can say what every ``spirv_asm`` block in the statements computes."""
    try:
        for node in nodes_below(statements):
            if isinstance(node, SpirvAssemblyNode):
                _lowered(node)
    except ObjectProblem:
        return False
    return True


def lower_spirv_assembly(ast):
    """Replace every ``spirv_asm`` block of the module."""
    roots = [
        vars(ast)[field] for field in vars(ast) if isinstance(vars(ast)[field], list)
    ]
    for root in roots:
        _replace(root)
        for node in nodes_below(root):
            for field, value in list(vars(node).items()):
                if isinstance(value, SpirvAssemblyNode):
                    setattr(node, field, _lowered(value))
                else:
                    _replace(value)


def _replace(items):
    if isinstance(items, list):
        for index, item in enumerate(items):
            if isinstance(item, SpirvAssemblyNode):
                items[index] = _lowered(item)
