"""Binary SPIR-V modules as the assembly text the SPIR-V reader takes.

A module is a header of five 32-bit words and a stream of instructions, each a word with its length and opcode and
then its operands (SPIR-V 1.6, sections 2.3 and 3). :func:`assembly_from_binary` writes one line for each, with the
names of ``binary_grammar.json``, which ``tools/spirv_binary_grammar.py`` takes from Khronos' grammar. The text is what
``spirv-dis --raw-id`` prints, so a binary module reads as its disassembly does.
"""

from __future__ import annotations

import json
import math
import struct
from functools import lru_cache
from pathlib import Path

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = [
    "SpirvBinaryError",
    "assembly_from_binary",
    "is_binary_module",
    "minimum_assembly_operands",
]

_MAGIC = {b"\x03\x02\x23\x07": "<", b"\x07\x23\x02\x03": ">"}
_HEADER_WORDS = 5
_ID_KINDS = {"IdRef", "IdScope", "IdMemorySemantics"}
_PAIRS = {
    "PairLiteralIntegerIdRef": ("SelectorLiteral", "IdRef"),
    "PairIdRefLiteralInteger": ("IdRef", "LiteralInteger"),
    "PairIdRefIdRef": ("IdRef", "IdRef"),
}


class SpirvBinaryError(TranslationDiagnostic):
    """A file that is no SPIR-V module, or one with an instruction Khronos' grammar does not have."""

    def __init__(self, message):
        self.missing_capabilities = ("spirv.import.binary",)
        super().__init__(
            message, target="cgl", code=f"{CODE_PREFIX}spirv-binary-invalid"
        )


@lru_cache(maxsize=1)
def _grammar():
    path = Path(__file__).with_name("binary_grammar.json")
    table = json.loads(path.read_text(encoding="utf-8"))
    table["masks"] = frozenset(table["masks"])
    table["opcodes"] = {
        int(number): (entry[0], entry[1].split() if len(entry) > 1 else [])
        for number, entry in table["instructions"].items()
    }
    return table


@lru_cache(maxsize=1)
def minimum_assembly_operands():
    """Required operands following each opcode, from the same grammar as the binary decoder.

    Text assembly places IdResult before the opcode. IdResultType still follows it. The decoder expands
    enumerants with parameters and variadic operands, so the fixed part gives only a lower bound.
    """
    return {
        name: sum(
            kind != "IdResult" and not kind.endswith(("?", "*")) for kind in operands
        )
        for name, operands in _grammar()["opcodes"].values()
    }


def is_binary_module(data):
    """Whether ``data`` starts with SPIR-V's magic number, in either byte order."""
    return bytes(data[:4]) in _MAGIC


def _words(data):
    if not is_binary_module(data):
        raise SpirvBinaryError("The file does not start with SPIR-V's magic number")
    if len(data) % 4 or len(data) < 4 * _HEADER_WORDS:
        raise SpirvBinaryError(
            f"A SPIR-V module is a header of {_HEADER_WORDS} words and whole words after it; this file has "
            f"{len(data)} bytes"
        )
    return struct.unpack(f"{_MAGIC[bytes(data[:4])]}{len(data) // 4}I", data)


def _shortest(value, pack):
    """The shortest decimal that reads back as ``value`` in the format of ``pack``, a float format of ``struct``."""
    for digits in range(1, 18):
        text = f"{value:.{digits}g}"
        try:
            if struct.pack(pack, float(text)) == struct.pack(pack, value):
                return text
        except OverflowError:
            continue
    return repr(value)


def _float_text(bits, width):
    pack, integer, exponent, fraction = {
        16: ("<e", "<H", 16, 10),
        32: ("<f", "<I", 128, 23),
        64: ("<d", "<Q", 1024, 52),
    }[width]
    value = struct.unpack(pack, struct.pack(integer, bits))[0]
    sign = "-" if bits >> (width - 1) else ""
    if math.isinf(value):
        return f"{sign}0x1p+{exponent}"
    if math.isnan(value):
        # The bits after the leading 1 are what tells one NaN from another; the last digit takes the missing ones.
        padding = -fraction % 4
        payload = (bits & ((1 << fraction) - 1)) << padding
        digits = f"{payload:0{(fraction + padding) // 4}x}".rstrip("0")
        return f"{sign}0x1.{digits}p+{exponent}"
    return _shortest(value, pack)


class _Instruction:
    """The operands of one instruction, read from its words."""

    def __init__(self, module, name, words):
        self.module = module
        self.name = name
        self.words = words
        self.place = 0
        self.result_type = None
        self.result = None
        self.first = None
        self.set = None
        self.text = []

    def refuse(self, detail):
        raise SpirvBinaryError(f"The SPIR-V module's {self.name} {detail}")

    def word(self):
        if self.place >= len(self.words):
            self.refuse("ends before its last operand")
        self.place += 1
        return self.words[self.place - 1]

    def read(self, kinds):
        for kind in kinds:
            if kind.endswith("*"):
                while self.place < len(self.words):
                    self.operand(kind[:-1])
            elif kind.endswith("?"):
                if self.place < len(self.words):
                    self.operand(kind[:-1])
            else:
                self.operand(kind)

    def operand(self, kind):
        if kind == "IdResult":
            self.result = self.word()
        elif kind == "IdResultType":
            self.result_type = self.word()
            self.text.append(f"%{self.result_type}")
        elif kind in _ID_KINDS:
            value = self.word()
            self.first = value if self.first is None else self.first
            self.text.append(f"%{value}")
        elif kind in _PAIRS:
            for part in _PAIRS[kind]:
                self.operand(part)
        elif kind == "LiteralString":
            self.text.append(self.string())
        elif kind == "LiteralInteger":
            self.text.append(str(self.word()))
        elif kind == "LiteralFloat":
            self.text.append(_float_text(self.word(), 32))
        elif kind == "LiteralContextDependentNumber":
            self.text.append(self.number(self.result_type))
        elif kind == "SelectorLiteral":
            self.text.append(self.number(self.module.value_types.get(self.first)))
        elif kind == "LiteralExtInstInteger":
            self.extended()
        elif kind == "LiteralSpecConstantOpInteger":
            self.specialized()
        else:
            self.enumerant(kind)

    def string(self):
        data = bytearray()
        while True:
            data += struct.pack("<I", self.word())
            if 0 in data[-4:]:
                break
        text = bytes(data[: data.index(0)]).decode("utf-8", errors="replace")
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'

    def number(self, type_id):
        kind, width, detail = self.module.number_types.get(type_id, (None, 0, None))
        if kind is None:
            self.refuse(f"has a literal of type %{type_id}, which is no number type")
        value = self.word()
        if width > 32:
            value |= self.word() << 32
        value &= (1 << width) - 1
        if kind == "float":
            # A type with another encoding than IEEE 754's is refused by name later.
            plain = detail is None and width in (16, 32, 64)
            return _float_text(value, width) if plain else hex(value)
        if detail and value >> (width - 1):
            value -= 1 << width
        return str(value)

    def extended(self):
        number = self.word()
        names = _grammar()["sets"].get(self.module.sets.get(int(self.text[-1][1:])))
        name = None if names is None else names.get(str(number))
        self.text.append(str(number) if name is None else name)

    def specialized(self):
        entry = _grammar()["opcodes"].get(self.word())
        if entry is None:
            self.refuse("names an operation that Khronos' grammar does not have")
        self.text.append(entry[0][2:])
        self.read(
            [kind for kind in entry[1] if kind not in ("IdResultType", "IdResult")]
        )

    def enumerant(self, kind):
        grammar = _grammar()
        names, value = grammar["kinds"].get(kind), self.word()
        if names is None:
            self.refuse(f"has an operand of the unknown kind {kind}")
        if kind in grammar["masks"] and value:
            parts = [str(1 << bit) for bit in range(32) if value >> bit & 1]
        else:
            parts = [str(value)]
        entries = [names.get(part) for part in parts]
        if None in entries:
            self.refuse(f"has the {kind} {value}, which Khronos' grammar does not have")
        self.text.append("|".join(entry[0] for entry in entries))
        for entry in entries:
            self.read(entry[1].split() if len(entry) > 1 else [])


class _Module:
    def __init__(self):
        self.sets = {}
        self.number_types = {}
        self.value_types = {}

    def record(self, instruction):
        """Keep what the literals of later instructions depend on."""
        result, words = instruction.result, instruction.words
        if result is None:
            return
        if instruction.result_type is not None:
            self.value_types[result] = instruction.result_type
        if instruction.name == "OpExtInstImport":
            self.sets[result] = instruction.text[0][1:-1]
        elif instruction.name == "OpTypeInt":
            self.number_types[result] = ("int", words[1], bool(words[2]))
        elif instruction.name == "OpTypeFloat":
            encoding = words[2] if len(words) > 2 else None
            self.number_types[result] = ("float", words[1], encoding)


def assembly_from_binary(data) -> str:
    """The SPIR-V assembly of the binary module ``data``."""
    words = _words(data)
    opcodes = _grammar()["opcodes"]
    module, lines, place = _Module(), [], _HEADER_WORDS
    version = words[1]
    lines += [
        "; SPIR-V",
        f"; Version: {version >> 16 & 0xFF}.{version >> 8 & 0xFF}",
        f"; Bound: {words[3]}",
    ]
    while place < len(words):
        length, opcode = words[place] >> 16, words[place] & 0xFFFF
        entry = opcodes.get(opcode)
        if entry is None:
            raise SpirvBinaryError(
                f"The SPIR-V module has the opcode {opcode}, which Khronos' grammar does not have"
            )
        if not length or place + length > len(words):
            raise SpirvBinaryError(
                f"The SPIR-V module ends inside an instruction, {entry[0]}"
            )
        name, kinds = entry
        instruction = _Instruction(module, name, words[place + 1 : place + length])
        instruction.read(kinds)
        if instruction.place != len(instruction.words):
            instruction.refuse("has more operands than Khronos' grammar gives it")
        module.record(instruction)
        text = " ".join([name, *instruction.text])
        if instruction.result is not None:
            text = f"%{instruction.result} = {text}"
        lines.append(text)
        place += length
    return "\n".join(lines) + "\n"
