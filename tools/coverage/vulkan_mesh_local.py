"""Check the three disjoint writes of the local-invocation mesh fixture."""

from collections import deque

from . import vulkan_mesh_conversion as conversion
from .vulkan_mesh import _functions, _int, _values
from .vulkan_vertices import IndirectOutput

_INDEX = "index"
_BITS = ("low bit", "high bit")


def _require(ok, reason="Unexpected mesh invocation instructions"):
    if not ok:
        raise IndirectOutput(reason)


def _body(text, entry, definitions, index, language):
    functions = _functions(text)
    rows = conversion.instructions(functions.pop(entry))
    if not functions:
        return rows, index, None

    # DXC's unoptimized entry copies the group index to a temporary and
    # forwards it after two unused output arrays. No other calls are allowed.
    _require(
        language == "hlsl"
        and [op for _, op, _ in rows]
        == [
            "OpLabel",
            "OpVariable",
            "OpVariable",
            "OpVariable",
            "OpLoad",
            "OpStore",
            "OpFunctionCall",
            "OpLoad",
            "OpLoad",
            "OpReturn",
        ]
    )
    vertices, indices, lane = (row[0] for row in rows[1:4])
    _require(rows[4][2][1:] == [index] and rows[5][2] == [lane, rows[4][0]])
    _, callee, *args = rows[6][2]
    _require(
        args == [vertices, indices, lane]
        and rows[7][2][1:] == [vertices]
        and rows[8][2][1:] == [indices]
    )
    body = conversion.instructions(functions.pop(callee))
    _require(all(row[1] == "OpFunctionParameter" for row in body[:3]))
    converter = None
    if functions:
        ((converter, code),) = functions.items()
        conversion.check(code, definitions, local=True)
    return body[3:], body[2][0], converter


def _sections(rows):
    """Only the index-zero branch writes indices. Rust may check index < 3 first."""
    _require(rows[0][1] == "OpLabel" and rows[-1][1] == "OpReturn")
    rows = deque(rows[1:-1])
    while rows:
        key, op, args = rows.popleft()
        yield key, op, args, False
        if op not in ("OpULessThan", "OpIEqual"):
            continue
        merge, branch, label = (rows.popleft() for _ in range(3))
        test, yes, no = branch[2]
        end = merge[2][0]
        _require(
            merge[1:] == ("OpSelectionMerge", [end, "None"])
            and branch[1] == "OpBranchConditional"
            and test == key
            and label == (yes, "OpLabel", [])
        )
        jump = (None, "OpBranch", [end])
        finish = (end, "OpLabel", [])
        otherwise = (no, "OpLabel", [])
        if op == "OpULessThan":
            _require(
                [rows.popleft() for _ in range(4)]
                == [jump, otherwise, (None, "OpReturn", []), finish]
            )
            continue
        suffix = [jump, finish] if end == no else [jump, otherwise, jump, finish]
        for expected in reversed(suffix):
            _require(rows.pop() == expected)
        for key, op, args in rows:
            yield key, op, args, True
        return
    raise IndirectOutput("Missing the mesh lane-zero branch")


def _address(pointer, indices, definitions, writes, primitive):
    """A private mirror may copy a vertex but cannot satisfy an output write."""
    if primitive:
        path = (pointer, tuple(_int(key, definitions) for key in indices))
        _require(
            writes.pop(path, None) == "PrimitiveTriangleIndicesEXT",
            "Expected one triangle from lane zero",
        )
        return "indices"
    op, args = definitions[pointer]
    if op == "OpVariable" and args[1] == "Private":
        array = definitions[args[0]][1][1]
        _require(not indices and _int(definitions[array][1][1], definitions) == 3)
        return "shadow"
    member = tuple(_int(key, definitions) for key in indices)
    for lane in range(3):
        _require(
            writes.pop((pointer, (lane, *member)), None) == "Position",
            "Expected all three mesh positions",
        )
    return "position"


def _position(value, coordinates, definitions, visible):
    x, y, z, w = _values(value, definitions)

    def literal(key, expected):
        op, args = definitions[key]
        return op == "OpConstant" and float(args[1]) == expected

    _require(literal(z, 0) and literal(w, 1))
    if visible:
        # Either low bit may appear on either axis. The actual draw catches a
        # swapped winding or a collapsed triangle within this safe domain.
        _require(
            coordinates.get(x) in _BITS and coordinates.get(y) in _BITS,
            "Expected two bounded lane coordinates",
        )
    else:
        _require(
            coordinates.get(x) == _INDEX and literal(y, 0),
            "Expected the original mesh lane position",
        )


def _writes(rows, index, converter, definitions, writes, visible):
    """Follow only the lane index, its two low bits and the exact copies used by DXC.

    The load and store maps are deliberately separate. An unrecognized
    pointer, a second write or an expression losing its provenance must fail.
    """
    slots = {index: _INDEX}
    values = {}
    coordinates = {}
    addresses = {}
    started = False
    for key, op, args, primitive in _sections(rows):
        if op == "OpSetMeshOutputsEXT":
            _require(
                not started
                and not primitive
                and [_int(i, definitions) for i in args] == [3, 1]
            )
            started = True
        elif op in ("OpBitcast", "OpCompositeConstruct", "OpVariable"):
            continue
        elif op == "OpLoad":
            values[key] = slots[args[1]]
        elif op == "OpStore" and args[0] not in addresses:
            target, source = args
            variable, decl = definitions[target]
            _require(
                variable == "OpVariable"
                and decl[1:] == ["Function"]
                and target not in slots
            )
            slots[target] = values[source]
        elif op == "OpIAdd":
            _require(_int(args[1], definitions) == 0 and values[args[2]] == _INDEX)
            values[key] = _INDEX
        elif op in ("OpBitwiseAnd", "OpShiftRightLogical"):
            source, mask = args[1:]
            if op == "OpBitwiseAnd" and source not in values:
                # DXC masks a constant shift count with 31.
                _require(
                    (_int(source, definitions), _int(mask, definitions)) == (1, 31)
                )
                values[key] = 1
            else:
                _require(
                    values[source] == _INDEX
                    and (values[mask] if mask in values else _int(mask, definitions))
                    == 1
                )
                values[key] = _BITS[0 if op == "OpBitwiseAnd" else 1]
        elif op == "OpConvertUToF":
            coordinates[key] = values[args[1]]
        elif op == "OpFunctionCall" and args[1] == converter and len(args) == 3:
            coordinates[key] = slots[args[2]]
        elif op in ("OpULessThan", "OpIEqual"):
            expected = 3 if op == "OpULessThan" else 0
            _require(
                started
                and not primitive
                and values[args[1]] == _INDEX
                and _int(args[2], definitions) == expected,
                "Unexpected mesh invocation guard",
            )
        elif op in ("OpAccessChain", "OpInBoundsAccessChain"):
            _require(started)
            pointer, *indices = args[1:]
            if not primitive:
                _require(
                    values.get(indices.pop(0)) == _INDEX,
                    "Mesh position must use its own lane",
                )
            addresses[key] = _address(pointer, indices, definitions, writes, primitive)
        elif op == "OpStore":
            dest, value = args
            role = addresses.pop(dest)
            _require(primitive == (role == "indices"))
            if primitive:
                _require(
                    [_int(i, definitions) for i in _values(value, definitions)]
                    == [0, 1, 2],
                    "Expected complete mesh lane indices",
                )
            else:
                _position(value, coordinates, definitions, visible)
        else:
            raise IndirectOutput("Unexpected operation in local mesh writes")
    _require(not writes and not addresses, "Incomplete local mesh writes")


def check(text, entry, definitions, writes, index, language, visible):
    """Check each store against one of the two source projections before submission."""
    try:
        rows, slot, converter = _body(text, entry, definitions, index, language)
        _writes(rows, slot, converter, definitions, writes, visible)
    except (KeyError, ValueError, IndexError, TypeError) as error:
        raise IndirectOutput("Unproven mesh invocation operand") from error
