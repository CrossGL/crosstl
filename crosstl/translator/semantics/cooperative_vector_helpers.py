"""The functions that compute with cooperative vectors, as CrossGL source, for :mod:`.cooperative_vectors`.

A vector is a structure with one array, ``values``. Matrices lie in byte address buffers, whose words are read and
written with ``buffer_load`` and ``buffer_store``: components of 8 and 16 bits are taken out of their word, so no target
needs narrow storage. Training adds to words with a compare-exchange loop, because each addition of
``VK_NV_cooperative_vector`` is atomic.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["COMPONENTS", "Memory", "Vector", "component_of"]

PREFIX = "cgl_vector_"

# The component types a matrix, a bias or an input can name: the CrossGL type a component is computed in, and its bytes.
COMPONENTS = {
    "Float16": ("float", 2),
    "Float32": ("float", 4),
    "Float64": ("double", 8),
    "SignedInt8": ("int", 1),
    "SignedInt16": ("int", 2),
    "SignedInt32": ("int", 4),
    "SignedInt64": ("int64_t", 8),
    "UnsignedInt8": ("uint", 1),
    "UnsignedInt16": ("uint", 2),
    "UnsignedInt32": ("uint", 4),
    "UnsignedInt64": ("uint64_t", 8),
}
# The component type of each element type.
_COMPONENT_OF = {
    "half": "Float16",
    "float16": "Float16",
    "float16_t": "Float16",
    "float": "Float32",
    "float32_t": "Float32",
    "double": "Float64",
    "float64_t": "Float64",
    "int": "SignedInt32",
    "uint": "UnsignedInt32",
}
for _bits in (8, 16, 32, 64):
    for _short, _long, _sign in (
        ("i", "int", "SignedInt"),
        ("u", "uint", "UnsignedInt"),
    ):
        for _spelling in (f"{_short}{_bits}", f"{_long}{_bits}", f"{_long}{_bits}_t"):
            _COMPONENT_OF[_spelling] = f"{_sign}{_bits}"

# How CrossGL spells the narrow integer types.
_SPELLED = {
    "SignedInt8": "int8_t",
    "SignedInt16": "int16_t",
    "UnsignedInt8": "uint8_t",
    "UnsignedInt16": "uint16_t",
}

_LIMITS = {
    "SignedInt8": (-128, 127),
    "SignedInt16": (-32768, 32767),
    "UnsignedInt8": (0, 255),
    "UnsignedInt16": (0, 65535),
}


def component_of(element):
    """The component type that memory of ``element`` has, or ``None``."""
    return _COMPONENT_OF.get(element)


@dataclass(frozen=True)
class Vector:
    """A cooperative vector type: the CrossGL name of its elements and how many there are."""

    element: str
    count: int

    @property
    def struct(self):
        return f"CooperativeVector_{self.element}_{self.count}"

    @property
    def parts(self):
        return self.element, self.count

    @property
    def component(self):
        """The component type of the elements; ``bool`` has none."""
        return component_of(self.element)

    @property
    def is_float(self):
        return str(self.component).startswith("Float")

    @property
    def sum_type(self):
        """The type sums of products are computed in; ``half`` is rounded once, at the end."""
        return "float" if self.component == "Float16" else self.element


@dataclass(frozen=True)
class Memory:
    """Memory that a function reads: a name every function sees, or a parameter of type ``declared``.

    ``own`` says that only the functions of one stage see the name. ``element`` is the component type of the elements
    of a typed buffer; ``None`` stands for a byte address buffer.
    """

    key: str
    name: str
    declared: str | None = None
    own: bool = False
    element: str | None = None

    @property
    def is_words(self):
        """Whether an atomic exchange of a whole word is possible."""
        return self.element is None or COMPONENTS[self.element] in (
            ("uint", 4),
            ("int", 4),
        )

    def element_at(self, offset, size):
        return f"{self.name}[({offset}) / {size}u]"

    def word(self, offset):
        """The word at byte ``offset``, a multiple of four."""
        if self.element is None:
            return f"buffer_load({self.name}, {offset})"
        kind, size = COMPONENTS[self.element]
        if size == 4:
            convert = "floatBitsToUint" if kind == "float" else "uint"
            return f"{convert}({self.element_at(offset, size)})"
        mask = (1 << (8 * size)) - 1
        parts = (
            f"((uint({self.element_at(f'({offset}) + {byte}u', size)}) & {mask}u) << {8 * byte}u)"
            for byte in range(0, 4, size)
        )
        return f"({' | '.join(parts)})"

    def store_word(self, offset, value):
        """The statements that write the word ``value``, a name, at byte ``offset``, a multiple of four."""
        if self.element is None:
            return f"buffer_store({self.name}, {offset}, {value});"
        kind, size = COMPONENTS[self.element]
        if size == 4:
            convert = "uintBitsToFloat" if kind == "float" else kind
            return f"{self.element_at(offset, size)} = {convert}({value});"
        mask = (1 << (8 * size)) - 1
        top = 32 - 8 * size
        return " ".join(
            f"{self.element_at(f'({offset}) + {byte}u', size)} = "
            + (
                f"{_SPELLED[self.element]}(({value} >> {8 * byte}u) & {mask}u);"
                if kind == "uint"
                else f"{_SPELLED[self.element]}(int(({value} >> {8 * byte}u) << {top}u) >> {top});"
            )
            for byte in range(0, 4, size)
        )

    def exchange(self, offset, old, new):
        """The word that an atomic compare-exchange finds at byte ``offset``."""
        if self.element is None:
            return f"atomicCompareExchange({self.name}, {offset}, {old}, {new})"
        kind, size = COMPONENTS[self.element]
        place = self.element_at(offset, size)
        return f"uint(atomicCompSwap({place}, {kind}({old}), {kind}({new})))"

    def parameter(self):
        return f"{self.declared} {self.name}, " if self.declared else ""

    def argument(self):
        return f"{self.name}, " if self.declared else ""


def loop(count, body, index="i"):
    """A loop over ``count`` elements."""
    return f"for (uint {index} = 0u; {index} < {count}u; {index} += 1u) {{ {body} }}"


def elementwise(name, vector, parameters, expression):
    """A function that computes ``expression`` for each element ``i``; ``parameters`` are pairs of a type and a name."""
    declared = ", ".join(" ".join(parameter) for parameter in parameters)
    return (
        f"{vector.struct} {name}({declared}) {{ {vector.struct} r; "
        f"{loop(vector.count, f'r.values[i] = {expression};')} return r; }}"
    )


def read_component(name, memory, component):
    """A function that reads the ``component`` at byte ``o``."""
    kind, size = COMPONENTS[component]
    word = memory.word("o & 4294967292u")
    if component == memory.element:
        value = f"{kind}({memory.element_at('o', size)})"
    elif component == "Float32":
        value = f"uintBitsToFloat({word})"
    elif component == "Float16":
        value = f"unpackHalf2x16({word} >> ((o & 2u) * 8u)).x"
    elif component == "Float64":
        value = f"asdouble({word}, {memory.word('o + 4u')})"
    elif size == 8:
        high = memory.word("o + 4u")
        value = f"{kind}(uint64_t({word}) | (uint64_t({high}) << 32))"
    elif size == 4:
        value = f"{kind}({word})"
    else:
        shift = f"(o & {4 - size}u) * 8u"
        value = f"({word} >> ({shift})) & {(1 << (8 * size)) - 1}u"
        if kind == "int":
            top = 32 - 8 * size
            value = f"int({word} << ({top}u - {shift})) >> {top}"
    return f"{kind} {name}({memory.parameter()}uint o) {{ return {value}; }}"


def _joined(component, old, value):
    """The word ``old`` with the bits of ``value`` at byte ``o``."""
    _, size = COMPONENTS[component]
    if size == 4:
        return f"floatBitsToUint({value})" if component == "Float32" else value
    mask = f"{(1 << (8 * size)) - 1}u"
    shift = f"((o & {4 - size}u) * 8u)"
    bits = f"packHalf2x16(vec2({value}, 0.0))" if component == "Float16" else value
    return f"({old} & ~({mask} << {shift})) | (({bits} & {mask}) << {shift})"


def _from_word(component, word):
    """The value of ``component`` that ``word`` holds at byte ``o``; integers as ``uint``, whose sums wrap alike."""
    _, size = COMPONENTS[component]
    if component == "Float32":
        return f"uintBitsToFloat({word})"
    if component == "Float16":
        return f"unpackHalf2x16({word} >> ((o & 2u) * 8u)).x"
    return word if size == 4 else f"({word} >> ((o & {4 - size}u) * 8u))"


def _register(component):
    return "float" if component.startswith("Float") else "uint"


def write_component(name, memory, component):
    """A function that writes a value to the ``component`` at byte ``o``."""
    kind, size = COMPONENTS[component]
    if size == 8:
        low, high = (
            ("bits.x", "bits.y") if kind == "double" else ("uint(v)", "uint(v >> 32)")
        )
        bits = "uvec2 bits = unpackDouble2x32(v); " if kind == "double" else ""
        return (
            f"void {name}({memory.parameter()}uint o, {kind} v) {{ {bits}"
            f"uint low = {low}; uint high = {high}; "
            f"{memory.store_word('o', 'low')} {memory.store_word('o + 4u', 'high')} }}"
        )
    register = _register(component)
    word = "o & 4294967292u"
    if component == memory.element:
        stored = "half(v)" if component == "Float16" else f"{kind}(v)"
        if component in _SPELLED:
            stored = f"{_SPELLED[component]}(v)"
        step = f"{memory.element_at('o', size)} = {stored};"
        return f"void {name}({memory.parameter()}uint o, {register} v) {{ {step} }}"
    old = f"uint old = {memory.word(word)}; " if size < 4 else ""
    return (
        f"void {name}({memory.parameter()}uint o, {register} v) {{ {old}"
        f"uint next = {_joined(component, 'old', 'v')}; {memory.store_word(word, 'next')} }}"
    )


def add_component(name, memory, component):
    """A function that adds a value to the ``component`` at byte ``o``, atomically."""
    register = _register(component)
    value = f"{_from_word(component, 'old')} + v"
    word = "o & 4294967292u"
    exchange = memory.exchange(word, "old", "next")
    return (
        f"void {name}({memory.parameter()}uint o, {register} v) {{ "
        f"uint old = {memory.word(word)}; for (;;) {{ "
        f"uint next = {_joined(component, 'old', value)}; uint seen = {exchange}; "
        "if (seen == old) { break; } old = seen; } }"
    )


def interpreted(vector, component, packing):
    """The type and the value of input ``j``, converted to the ``component`` a product reads it as."""
    kind, _ = COMPONENTS[component]
    if packing > 1:
        byte = "(uint(x.values[j / 4u]) >> ((j & 3u) * 8u)) & 255u"
        return kind, f"int(({byte}) << 24u) >> 24" if kind == "int" else byte
    value = "x.values[j]"
    if component == vector.component:
        return (vector.sum_type if component == "Float16" else kind), value
    if component == "Float16":
        return kind, f"unpackHalf2x16(packHalf2x16(vec2(float({value}), 0.0))).x"
    if component in _LIMITS:
        low, high = _LIMITS[component]
        if vector.is_float:
            wide = vector.sum_type
            return kind, f"{kind}(clamp(roundEven({wide}({value})), {low}.0, {high}.0))"
        if vector.component.startswith("Unsigned"):
            return kind, f"{kind}(min({value}, {high}u))"
        return kind, f"{kind}(clamp({value}, {low}, {high}))"
    return kind, f"{kind}({value})"


def product(name, product):
    """The function that multiplies a matrix with a vector and adds a bias."""
    result, vector = product.result, product.input
    total = result.sum_type
    kind, value = interpreted(vector, product.input_component, product.packing)
    _, size = COMPONENTS[product.matrix_component]
    major, minor = ("j", "i") if product.by_column else ("i", "j")
    place = f"o + {major} * stride + {minor} * {size}u"
    term = (
        f"{total}({product.read}({product.matrix.argument()}{place})) * {total}(k[j])"
    )
    parameters = f"{vector.struct} x, {product.matrix.parameter()}uint o, "
    bias = ""
    if product.bias is not None:
        _, step = COMPONENTS[product.bias_component]
        at = f"bias_offset + i * {step}u"
        bias = f"sum += {total}({product.read_bias}({product.bias.argument()}{at})); "
        parameters += f"{product.bias.parameter()}uint bias_offset, "
    row = (
        f"{total} sum = {total}(0); {loop(product.columns, f'sum += {term};', 'j')} "
        f"{bias}r.values[i] = {result.element}(sum);"
    )
    return (
        f"{result.struct} {name}({parameters}uint stride) {{ {result.struct} r; "
        f"{kind} k[{product.columns}]; {loop(product.columns, f'k[j] = {value};', 'j')} "
        f"{loop(result.count, row)} return r; }}"
    )


@dataclass
class Product:
    """What :func:`product` writes: ``result = matrix * input + bias``.

    ``by_column`` says that the elements of a column of the matrix lie next to each other.
    """

    result: Vector
    input: Vector
    input_component: str
    packing: int
    columns: int
    matrix: Memory
    matrix_component: str
    read: str
    by_column: bool
    bias: Memory | None = None
    bias_component: str | None = None
    read_bias: str | None = None
