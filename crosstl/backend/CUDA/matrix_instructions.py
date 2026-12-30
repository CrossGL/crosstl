"""The PTX instructions of NVIDIA's tensor cores in inline assembly, as CUDA source without them.

``ldmatrix``, ``movmatrix`` and ``mma`` work on matrices that the 32 threads of a warp hold together. Each thread has
some elements in registers (PTX ISA, "Matrix Multiply-Accumulate Operations using mma instruction" and "Warp-level
matrix load instruction: ldmatrix"). No other language has them, but every element can be read from the thread that
holds it with ``__shfl_sync``. :func:`matrix_instruction_call` turns an inline assembly statement with one such
instruction into a call, and :func:`matrix_instruction_definition` writes the function that it names, which
:mod:`.library_functions` reads with the program.

With ``group = lane / 4`` and ``member = lane % 4``, a register of ``p`` packed elements holds:

- of the ``m x k`` matrix A, the columns ``p * member + 4 * p * j`` and following of row ``group + 8 * i``, in register
  ``i + rows * j``;
- of the ``k x n`` matrix B, the rows ``p * member + 4 * p * j`` and following of column ``group``, in register ``j``;
- of the ``m x n`` matrices C and D, columns ``2 * member`` and ``2 * member + 1`` of row ``group + 8 * i``.

``ldmatrix`` reads matrix ``j`` of 8 x 8 halfwords by rows, whose addresses lanes ``8 * j`` to ``8 * j + 7`` pass.
"""

from __future__ import annotations

import re

from .CudaAst import FunctionCallNode

__all__ = ["matrix_instruction_call", "matrix_instruction_definition"]

_OPERAND = r"%(?:\d+|\[\w+\])"
_GROUP = rf"(?:\{{\s*{_OPERAND}(?:\s*,\s*{_OPERAND})*\s*\}}|{_OPERAND})"
_MMA = re.compile(
    rf"\s*mma\.sync(?:\.aligned)?\.m(8|16)n8k(8|16|32)\.row\.col"
    rf"\.(s32|f32|f16)\.(s8|u8|f16|bf16)\.(s8|u8|f16|bf16)\.(s32|f32|f16)"
    rf"\s+({_GROUP})\s*,\s*({_GROUP})\s*,\s*({_GROUP})\s*,\s*({_GROUP})\s*;\s*"
)
_LOAD = re.compile(
    rf"\s*ldmatrix\.sync(?:\.aligned)?\.m8n8\.x([124])(\.trans)?(?:\.shared)?\.b16"
    rf"\s+({_GROUP})\s*,\s*\[\s*({_OPERAND})\s*\]\s*;\s*"
)
_MOVE = re.compile(
    rf"\s*movmatrix\.sync(?:\.aligned)?\.m8n8\.trans\.b16\s+({_OPERAND})\s*,\s*({_OPERAND})\s*;\s*"
)
_NAME = re.compile(
    r"cgl_(?:mma_m(\d+)k(\d+)_(\w+?)_(\w+?)_(\w+)|ldmatrix_x([124])(_trans)?|(movmatrix_trans))"
)
# Packed elements in a 32-bit register, and an element as a number.
_PACKED = {"s8": 4, "u8": 4, "f16": 2, "bf16": 2}
_LANE = (
    "  const int lane = (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) & 31;\n"
    "  const int group = lane >> 2;\n"
    "  const int member = lane & 3;\n"
)


def _operands(text, node):
    """The operand nodes that ``{%0, %[name]}`` names, or ``None`` when one is missing."""
    found = []
    every = [*node.outputs, *node.inputs]
    for name in re.findall(_OPERAND, text):
        if name.startswith("%["):
            matches = [o for o in every if o.symbolic_name == name[2:-1]]
        else:
            matches = every[int(name[1:]) : int(name[1:]) + 1]
        if not matches or matches[0].expression is None:
            return None
        found.append(matches[0])
    return found


def _registers(shape, name):
    """The number of registers of D, A, B and C for an instruction of ``shape`` ``(m, k)`` with element types ``name``."""
    m, k = shape
    accumulator, left, right = name
    rows = m // 8
    blocks = k // (4 * _PACKED[left])
    if blocks == 0 or _PACKED[left] != _PACKED[right]:
        return None
    held = rows if accumulator == "f16" else 2 * rows
    return held, rows * blocks, blocks, held


def _is_multiplied(accumulator, left, right):
    if accumulator == "s32":
        return left in ("s8", "u8") and right in ("s8", "u8")
    if accumulator == "f16":
        return left == right == "f16"
    return left == right and left in ("f16", "bf16")


def matrix_instruction_call(node):
    """The call that stands for the inline assembly ``node``, or ``None`` when it holds anything else."""
    template = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', node.template))
    template = re.sub(r"\\[nrt]", " ", template)
    match = _MMA.fullmatch(template)
    if match:
        m, k = int(match[1]), int(match[2])
        types = match[3], match[4], match[5]
        if match[6] != match[3] or not _is_multiplied(*types):
            return None
        counts = _registers((m, k), types)
        groups = [_operands(match[index], node) for index in range(7, 11)]
        if counts is None or [len(g or ()) for g in groups] != [*counts]:
            return None
        name = f"cgl_mma_m{m}k{k}_{'_'.join(types)}"
        written, reads = groups[0], [o for group in groups[1:] for o in group]
    elif match := _LOAD.fullmatch(template):
        written, reads = _operands(match[3], node), _operands(match[4], node)
        if written is None or reads is None or len(written) != int(match[1]):
            return None
        name = f"cgl_ldmatrix_x{match[1]}{'_trans' if match[2] else ''}"
    elif match := _MOVE.fullmatch(template):
        written, reads = _operands(match[1], node), _operands(match[2], node)
        if written is None or reads is None:
            return None
        name = "cgl_movmatrix_trans"
    else:
        return None
    if any(operand not in node.outputs for operand in written):
        return None
    return FunctionCallNode(
        name, [operand.expression for operand in [*written, *reads]]
    )


def matrix_instruction_definition(name, types=()):
    """The CUDA source of the function ``name`` that :func:`matrix_instruction_call` calls, or ``None``.

    ``types`` holds the types of the operands as the program declares them. A register holds the bits of any of them.
    """
    match = _NAME.fullmatch(name)
    if match is None:
        return None
    if match[6]:
        return _load(name, int(match[6]), bool(match[7]), types)
    if match[8]:
        return _move(name, types)
    shape = int(match[1]), int(match[2])
    return _multiply(name, shape, (match[3], match[4], match[5]), types)


# Type -> its register as an unsigned number, and the value of a register.
_FLOAT = ("__float_as_uint({0})", "__uint_as_float({0})")
_HALVES = (
    "((unsigned int)__half_as_ushort({0}.x) | ((unsigned int)__half_as_ushort({0}.y) << 16))",
    "make_half2(__ushort_as_half((unsigned short)({0} & 0xFFFFu)), __ushort_as_half((unsigned short)({0} >> 16)))",
)
_BFLOATS = tuple(text.replace("half", "bfloat16") for text in _HALVES)
_BITS = {
    "float": _FLOAT,
    "half2": _HALVES,
    "__half2": _HALVES,
    "__nv_bfloat162": _BFLOATS,
    "nv_bfloat162": _BFLOATS,
}
_WORDS = ("int", "unsigned int", "unsigned", "uint32_t", "int32_t", "uint")


class _Function:
    """The function of an instruction: its parameters, and its registers as unsigned numbers."""

    def __init__(self, name, types):
        self.name = name
        self.types = [
            str(item).replace("const ", "").strip(" &") if item else None
            for item in types
        ]
        self.parameters = []
        self.lines = []

    def _declare(self, name, default, reference=""):
        index = len(self.parameters)
        kind = self.types[index] if index < len(self.types) else None
        if kind not in _BITS and kind not in _WORDS:
            kind = default
        self.parameters.append(f"{kind}{reference} {name}")
        return kind

    def output(self, name, default):
        """Declare the result ``name``; the function returned writes an expression of the type ``default`` to it."""
        kind = self._declare(name, default, "&")

        def write(value):
            if _is_same(kind, default):
                return f"  {name} = {value};\n"
            bits = f"{name}_bits"
            whole = (
                _BITS[default][0].format(f"({value})") if default in _BITS else value
            )
            read = _BITS[kind][1].format(bits) if kind in _BITS else bits
            return f"  const unsigned int {bits} = {whole};\n  {name} = {read};\n"

        return write

    def register(self, name):
        """Declare the operand ``name`` and give its bits a name of their own."""
        kind = self._declare(name, "unsigned int")
        bits = _BITS[kind][0].format(name) if kind in _BITS else f"(unsigned int){name}"
        self.lines.append(f"  const unsigned int {name}_word = {bits};\n")

    def number(self, name, default):
        """Declare the operand ``name`` that holds a value of the type ``default``, and return the value."""
        kind = self._declare(name, default)
        if _is_same(kind, default):
            return name
        bits = _BITS[kind][0].format(name) if kind in _BITS else f"(unsigned int){name}"
        return _BITS[default][1].format(bits) if default in _BITS else f"(int){bits}"

    def pointer(self, name):
        """Declare the address ``name``, and return the name of a pointer to its 32-bit words."""
        index = len(self.parameters)
        kind = self.types[index] if index < len(self.types) else None
        element = str(kind or "unsigned int*").strip()
        if not element.endswith("*"):
            element += "*"
        self.parameters.append(f"const {element} {name}")
        if element[:-1].strip() in _WORDS:
            return name
        self.lines.append(
            f"  const unsigned int* {name}_words = (const unsigned int*){name};\n"
        )
        return f"{name}_words"

    def shuffle(self, result, value, lane):
        self.lines.append(
            f"  const unsigned int {result} = __shfl_sync(0xFFFFFFFFu, {value}, {lane});\n"
        )

    def text(self):
        return (
            f"static __device__ void {self.name}({', '.join(self.parameters)}) {{\n"
            f"{_LANE}{''.join(self.lines)}}}\n"
        )


def _is_same(kind, default):
    return kind == default or (kind in _WORDS and default in _WORDS)


def _load(name, count, transposed, types):
    """Each row is four words. The lanes that pass its address read it, and the others take their words from them."""
    made = _Function(name, types)
    writes = [made.output(f"d{matrix}", "unsigned int") for matrix in range(count)]
    words = made.pointer("p")
    reads = " ".join(f"w{word} = (unsigned int){words}[{word}];" for word in range(4))
    made.lines += [
        "  unsigned int w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;\n",
        f"  if (lane < {8 * count}) {{ {reads} }}\n",
    ]
    # Without ``.trans``, word ``member`` of row ``group``. With it, halfword ``group`` of two rows.
    rows = ["group"] if not transposed else ["2 * member", "1 + 2 * member"]
    for word in range(4):
        for matrix in range(count):
            for half, row in enumerate(rows):
                made.shuffle(
                    f"r{matrix}_{half}{word}", f"w{word}", f"{8 * matrix} + {row}"
                )
    made.lines.append(
        f"  const int word = {'group >> 1' if transposed else 'member'};\n"
    )
    made.lines.append("  const int at = 16 * (group & 1);\n" if transposed else "")
    for matrix, write in enumerate(writes):
        for half in range(len(rows)):
            r = f"r{matrix}_{half}"
            made.lines.append(
                f"  const unsigned int s{matrix}_{half} = "
                f"word == 0 ? {r}0 : word == 1 ? {r}1 : word == 2 ? {r}2 : {r}3;\n"
            )
        made.lines.append(
            write(_two_halves(f"s{matrix}_0", f"s{matrix}_1"))
            if transposed
            else write(f"s{matrix}_0")
        )
    return made.text()


def _two_halves(low, high):
    return f"(({low} >> at) & 0xFFFFu) | (({high} >> at) << 16)"


def _move(name, types):
    """The transposed 8 x 8 matrix of halfwords: column ``group`` of the rows ``2 * member`` and the next one."""
    made = _Function(name, types)
    write = made.output("d", "unsigned int")
    made.register("x")
    made.shuffle("low", "x_word", "8 * member + (group >> 1)")
    made.shuffle("high", "x_word", "8 * member + 4 + (group >> 1)")
    made.lines.append("  const int at = 16 * (group & 1);\n")
    made.lines.append(write(_two_halves("low", "high")))
    return made.text()


def _element(kind, word, index):
    if kind == "s8":
        return f"((int)({word} << {24 - 8 * index}) >> 24)"
    if kind == "u8":
        return f"(int)(({word} >> {8 * index}) & 255u)"
    half = f"(unsigned short)(({word} >> {16 * index}) & 0xFFFFu)"
    if kind == "f16":
        return f"__half2float(__ushort_as_half({half}))"
    return f"__bfloat162float(__ushort_as_bfloat16({half}))"


def _multiply(name, shape, kinds, types):
    accumulator, left, right = kinds
    held, left_count, right_count, _ = _registers(shape, kinds)
    rows = shape[0] // 8
    natural = {"s32": "int", "f32": "float", "f16": "half2"}[accumulator]
    made = _Function(name, types)
    writes = [made.output(f"d{index}", natural) for index in range(held)]
    for register in [f"a{i}" for i in range(left_count)] + [
        f"b{i}" for i in range(right_count)
    ]:
        made.register(register)
    added = [made.number(f"c{index}", natural) for index in range(held)]
    for register in range(left_count):
        for member in range(4):
            made.shuffle(
                f"a{register}_{member}", f"a{register}_word", f"4 * group + {member}"
            )
    for register in range(right_count):
        for lane in range(8):
            made.shuffle(
                f"b{register}_{lane}", f"b{register}_word", f"8 * member + {lane}"
            )
    number = "int" if accumulator == "s32" else "float"
    for row in range(rows):
        for column in range(2):
            terms = [
                f"{_element(left, f'a{row + rows * block}_{member}', index)}"
                f" * {_element(right, f'b{block}_{4 * column + member}', index)}"
                for block in range(right_count)
                for member in range(4)
                for index in range(_PACKED[left])
            ]
            made.lines.append(
                f"  const {number} s{2 * row + column} = "
                + "\n      + ".join(terms)
                + ";\n"
            )
    if accumulator == "f16":
        for row, write in enumerate(writes):
            parts = [
                f"__float2half(__half2float({added[row]}.{part}) + s{2 * row + index})"
                for index, part in enumerate("xy")
            ]
            made.lines.append(write(f"make_half2({', '.join(parts)})"))
    else:
        made.lines += [write(f"{added[i]} + s{i}") for i, write in enumerate(writes)]
    return made.text()
