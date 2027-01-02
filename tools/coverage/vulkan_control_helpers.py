"""Trace the compiled helpers of a triangle hull shader.

Each invocation writes one position, either inline or through a helper.
Only invocation zero calls the patch-constant helper after the barrier.
Track integer indices, initialized aggregate fields and constant levels.
The device remains responsible for the observed floating-point values.
"""

import re

from . import vulkan_control as control
from . import vulkan_vertices as vertices
from .vulkan_control import _require

_POINTS = frozenset((i, 0) for i in range(3))


def _fields(target, definitions, *, patch, indexed_inner=False):
    """Scalar invocation ID, control point or patch constant leaves."""
    shape = definitions[target]
    if shape in vertices._INT:
        return {()}
    op, fields = shape
    if patch and op == "OpTypeArray":
        # HLSL materializes an InputPatch as three single-field structs.
        _require(vertices._output_index(fields[1], definitions) == "3")
        _require(_fields(fields[0], definitions, patch=False) == {(0,)})
        return _POINTS
    _require(op == "OpTypeStruct")
    if len(fields) == 1 and vertices._vec4(fields[0], definitions):
        return {(0,)}
    _require(
        len(fields) in (2, 3) and control._shape(fields[0], definitions) == "float[3]"
    )
    if indexed_inner:
        # Location-based exports use a one-element inner array. Keep the scalar ABI
        # separate and require all four initialized leaves on either path.
        _require(
            len(fields) == 2 and control._shape(fields[1], definitions) == "float[1]"
        )
        return {(0, 0), (0, 1), (0, 2), (1, 0)}
    _require(definitions[fields[1]] == ("OpTypeFloat", ["32"]))
    leaves = {(0, 0), (0, 1), (0, 2), (1,)}
    if len(fields) == 3:
        _require(vertices._vec4(fields[2], definitions))
        leaves.add((2,))
    return leaves


def _extract(data, path):
    """A leaf or a whole subaggregate of a fully initialized value."""
    _require(isinstance(data, dict))
    if path in data:
        return data[path]
    parts = {k[len(path) :]: v for k, v in data.items() if k[: len(path)] == path}
    _require(parts)
    return parts


def _functions(text, entry, *, language, wrapped, indexed_inner=False):
    """Only the entry can branch. All lanes meet once in its first block."""
    functions = {}
    for key, body in re.findall(
        r"^\s*(%\w+) = (OpFunction .*?^\s*OpFunctionEnd)", text, re.M | re.S
    ):
        params = re.findall(r"^\s*(%\w+) = OpFunctionParameter .*?$", body, re.M)
        body = re.sub(r"^\s*%\w+ = OpFunctionParameter .*?$", "", body, flags=re.M)
        blocks = control._blocks(key + " = " + body)
        if key == entry:
            first = next(iter(blocks.values()))
            _require(not params and any(op == "OpControlBarrier" for _, op, _ in first))
        else:
            _require(
                len(params) <= (2 if language == "hlsl" or wrapped else 1)
                and len(blocks) == 1
            )
        functions[key] = (params, blocks)
    # The compiled export of a SPIR-V input adds a one-field constructor
    # and the original point helper to the target compiler's wrapper.
    extra = 2 if wrapped and indexed_inner else 0
    _require(
        len(functions) == (2 if language == "slang" else 3) + extra
        and entry in functions
        and text.count("OpControlBarrier") == 1
    )
    return functions


class _Lane:
    """Trace one invocation. Check repeated constructor calls separately from SSA values."""

    def __init__(
        self, lane, ids, definitions, language, *, wrapped, indexed_inner=False
    ):
        self.indexed_inner = indexed_inner
        self.imported = wrapped and indexed_inner
        self.import_calls = 0
        self.constructor = None
        self.language = language
        self.wrapped = wrapped and not indexed_inner
        self.typed_patch = language in ("hlsl", "slang") or wrapped
        # Slang inlines the point wrapper. DXC calls it before the barrier.
        self.point_calls = 0 if language == "slang" else 1
        self.roles = {value: name for name, value in ids.items()}
        self.defs = definitions
        self.values = {
            key: int(args[1]) if definitions[args[0]] in vertices._INT else key
            for key, (op, args) in definitions.items()
            if op == "OpConstant"
        }
        self.readonly = {ids["InvocationId"]: lane}
        self.fields = {}
        self.memory = {}
        self.local = {}
        self.pointers = {}
        self.remaining = {("position", lane)}
        if lane == 0:
            self.remaining.update(
                (role, i) for role, n in control._LEVELS.items() for i in range(n)
            )
            if "extra" in ids:
                self.pointers[ids["extra"]] = ("extra", None)
                self.remaining.add(("extra", None))
        self.synced = False
        self.lane = lane
        self.calls = 0

    def number(self, key):
        value = self.values[key]
        _require(type(value) is int)
        return value

    def variable(self, key, args):
        op, (storage, target) = self.defs[args[0]]
        _require(
            args[1:] == ["Function"] and op == "OpTypePointer" and storage == "Function"
        )
        self.local[key] = (key, ())
        if (
            self.imported
            and self.language == "hlsl"
            and vertices._vec4(target, self.defs)
        ):
            # DXC copies a constructor argument into a function-local vector.
            self.fields[key] = {()}
        else:
            self.fields[key] = _fields(
                target,
                self.defs,
                patch=self.typed_patch,
                indexed_inner=self.indexed_inner,
            )
        self.memory[key] = {}

    def access(self, key, args):
        base = args[1]
        indices = tuple(self.number(i) for i in args[2:])
        if base in self.local:
            root, prefix = self.local[base]
            path = prefix + indices
            _require(any(field[: len(path)] == path for field in self.fields[root]))
            self.local[key] = (root, path)
        else:
            _require(len(indices) == 1)
            limits = {"input": 3, "position": 3, **control._LEVELS}
            self.pointers[key] = control._access(args, self.roles, self.values, limits)

    def load(self, key, args):
        """Read a previously initialized leaf, or an entire initialized structure."""
        _require(len(args) == 2)
        base = args[1]
        if self.language == "hlsl" and self.roles.get(base) == "input":
            _require(control._shape(args[0], self.defs) == "vec4[3]")
            return {(i,): key for i in range(3)}
        if base in self.readonly:
            return self.readonly[base]
        if base in self.pointers:
            _require(self.pointers[base][0] == "input")
            return key
        root, path = self.local[base]
        data = self.memory[root]
        if path in self.fields[root]:
            return data[path]
        _require((self.typed_patch or not path) and data.keys() == self.fields[root])
        return _extract(data, path)

    def construct(self, args):
        """Flatten a literal aggregate without interpreting its float values."""
        values = {}
        for i, key in enumerate(args[1:]):
            member = self.values[key]
            fields = member if isinstance(member, dict) else {(): member}
            values.update({(i, *indices): value for indices, value in fields.items()})
        if self.language == "slang" and control._shape(args[0], self.defs) in (
            "float[4]",
            "float[2]",
        ):
            return values
        _require(
            values.keys()
            == _fields(args[0], self.defs, patch=True, indexed_inner=self.indexed_inner)
        )
        return values

    def write_levels(self, role, src):
        # Slang writes entire arrays. The triangle uses only the first
        # three outer levels and the first inner level.
        _require(self.synced and self.lane == 0 and self.language == "slang")
        levels = self.values[src]
        _require(isinstance(levels, dict))
        count = control._LEVELS[role]
        _require(levels.keys() == {(i,) for i in range(count + 1)})
        if role == "TessLevelInner" and not self.indexed_inner:
            _require(levels[(1,)] == levels[(0,)])
        else:
            kind, value = self.defs[levels[(count,)]]
            _require(kind == "OpConstant" and value[1] == "0")
        for index in range(count):
            control._store(
                [role, levels[(index,)]],
                {role: (role, index)},
                self.remaining,
                self.defs,
            )

    def store(self, args):
        base, src = args
        value = self.values[src]
        if base not in self.local:
            _require((self.pointers[base][0] != "position") == self.synced)
            control._store([base, value], self.pointers, self.remaining, self.defs)
            return
        root, path = self.local[base]
        fields, data = self.fields[root], self.memory[root]
        if isinstance(value, dict):
            if path and (self.wrapped or self.imported):
                # The helper copies each initialized ControlPoint into its
                # own array slot. Never write through a pointer into a caller.
                _require(
                    len(path) == 1 and fields == _POINTS and value.keys() == {(0,)}
                )
                part = path + (0,)
                _require(part not in data)
                data[part] = value[(0,)]
                return
            _require(not path and not data and value.keys() == fields)
            data.update(value)
        else:
            _require(path in fields and path not in data)
            data[path] = value

    def imported_point(self, functions, caller, args):
        """A SPIR-V import constructs three points, then calls its original point helper.

        Check the constructor as a single copy, without reusing its local SSA IDs
        across the three calls. The point helper itself is traced in full.
        """
        result, fn, *actual = args
        _require(fn != caller and self.import_calls < 4)
        self.import_calls += 1
        if self.import_calls == 4:
            _require(fn != self.constructor and len(actual) == 2)
            return self.run(functions, fn, False, actual)
        if self.constructor is None:
            self.constructor = fn
        _require(fn == self.constructor and len(actual) == 1)
        _require(_fields(result, self.defs, patch=False) == {(0,)})
        (param,), blocks = functions[fn]
        (body,) = blocks.values()
        # Both compilers build a local one-field struct, write member zero
        # once, load the entire struct and return it. Only DXC passes a pointer.
        variable, *reads, address, store, load, ret = body
        local, op, (pointer, storage) = variable
        _require(op == "OpVariable" and storage == "Function")
        _require(self.defs[pointer] == ("OpTypePointer", ["Function", result]))
        value = actual[0]
        if self.language == "hlsl":
            (read,) = reads
            parameter, op, (vector, argument) = read
            _require(
                op == "OpLoad"
                and argument == param
                and vertices._vec4(vector, self.defs)
            )
            kind, (pointer, storage) = self.defs[value]
            _require(kind == "OpVariable" and storage == "Function")
            _require(self.defs[pointer] == ("OpTypePointer", ["Function", vector]))
            value = self.memory[value][()]
        else:
            _require(not reads and value in self.values)
            _require(vertices._vec4(self.defs[value][1][0], self.defs))
            parameter = param
        member, op, (_, base, index) = address
        _require(op == "OpAccessChain" and base == local and self.number(index) == 0)
        _require(store == (None, "OpStore", [member, parameter]))
        _require(load[1:] == ("OpLoad", [result, local]))
        _require(ret == (None, "OpReturnValue", [load[0]]))
        return {(0,): value}

    def run(self, functions, fn, main, actual):
        params, blocks = functions[fn]
        _require(len(params) == len(actual))
        if self.typed_patch:
            # The helper can read an initialized InputPatch or invocation ID.
            # The single-assignment rules also forbid changes through aliases.
            for index, (param, arg) in enumerate(zip(params, actual)):
                # SPIR-V and the imported Slang point helper pass the ID by value.
                if index == 1 and (
                    self.wrapped or (self.imported and self.language == "slang")
                ):
                    value = self.number(arg)
                    _require(0 <= value < 3)
                    self.values[param] = value
                    continue
                expected = _POINTS if index == 0 else {()}
                _require(self.fields[arg] == expected)
                if index == 1 and not self.memory[arg]:
                    # When a DXC control point ignores its ID, the caller can
                    # omit the store. Do not allow any use of this parameter.
                    _require(
                        all(
                            param not in args
                            for instructions in blocks.values()
                            for _, _, args in instructions
                        )
                    )
                    continue
                _require(self.memory[arg].keys() == expected)
                self.local[param] = self.local[arg]
        elif params:
            arg = actual[0]
            if arg in self.local:
                _require(self.fields[arg] == {()})
                self.readonly[params[0]] = self.memory[arg][()]
            else:
                self.values[params[0]] = self.number(arg)
        label = next(iter(blocks))
        seen = set()
        while label not in seen:
            seen.add(label)
            for key, op, args in blocks[label]:
                if op == "OpVariable":
                    self.variable(key, args)
                elif op == "OpAccessChain":
                    self.access(key, args)
                elif op == "OpLoad":
                    self.values[key] = self.load(key, args)
                elif op == "OpStore":
                    role = self.roles.get(args[0])
                    if not main and role in control._LEVELS:
                        self.write_levels(role, args[1])
                    else:
                        _require(main or args[0] in self.local)
                        self.store(args)
                elif self.typed_patch and op == "OpCompositeExtract":
                    self.values[key] = _extract(
                        self.values[args[1]], tuple(map(int, args[2:]))
                    )
                elif (
                    self.typed_patch
                    and op == "OpCompositeConstruct"
                    and not vertices._vec4(args[0], self.defs)
                ):
                    self.values[key] = self.construct(args)
                elif op == "OpBitcast":
                    _require(
                        self.defs[args[0]] in vertices._INT
                        and 0 <= self.number(args[1]) < 2**31
                    )
                    self.values[key] = self.number(args[1])
                elif op in ("OpCompositeConstruct", "OpVectorTimesScalar", "OpFMul"):
                    _require(
                        vertices._vec4(args[0], self.defs)
                        and all(k in self.values for k in args[1:])
                    )
                    self.values[key] = key
                elif op == "OpReturnValue":
                    _require(not main and len(args) == 1)
                    return self.values[args[0]]
                elif op == "OpFunctionCall":
                    # Slang builds the patch in the entry. DXC does so in the
                    # entry's control-point wrapper.
                    if (
                        self.imported
                        and not self.synced
                        and main == (self.language == "slang")
                    ):
                        self.values[key] = self.imported_point(functions, fn, args)
                        continue
                    _require(main and args[1] != fn)
                    # Both helpers receive the patch in DXC. Slang passes the
                    # patch to its sole helper. Only the point helper takes an ID.
                    # Imported SPIR-V passes a complete patch to the point
                    # helper and no arguments to the patch-level helper.
                    patch = self.typed_patch and not (self.wrapped and self.synced)
                    _require(len(args) == 2 + int(patch) + int(not self.synced))
                    if self.synced:
                        _require(self.calls == self.point_calls)
                    else:
                        _require(self.calls == 0 and self.point_calls)
                    self.calls += 1
                    self.values[key] = self.run(functions, args[1], False, args[2:])
                elif op == "OpControlBarrier":
                    _require(
                        main
                        and not self.synced
                        and [self.number(k) for k in args] == [2, 4, 0]
                    )
                    _require(
                        self.calls == self.point_calls
                        and (not self.imported or self.import_calls == 4)
                        and ("position", self.lane) not in self.remaining
                    )
                    self.synced = True
                elif op == "OpIEqual":
                    self.values[key] = self.number(args[1]) == self.number(args[2])
                elif op == "OpBranchConditional":
                    _require(
                        main and self.synced and type(self.values[args[0]]) is bool
                    )
                    label = args[1] if self.values[args[0]] else args[2]
                elif op == "OpBranch":
                    _require(main and self.synced)
                    label = args[0]
                elif op == "OpReturn":
                    _require(main or self.language == "slang")
                    _require(self.synced and not self.remaining)
                    _require(self.calls == self.point_calls + int(self.lane == 0))
                    return None
                else:
                    _require(op == "OpSelectionMerge")
        _require(False)


def check(
    text, entry, ids, definitions, *, language, wrapped=False, indexed_inner=False
):
    """Require bounded accesses, one uniform barrier and unique output writers."""
    try:
        functions = _functions(
            text, entry, language=language, wrapped=wrapped, indexed_inner=indexed_inner
        )
        for lane in range(3):
            _Lane(
                lane,
                ids,
                definitions,
                language,
                wrapped=wrapped,
                indexed_inner=indexed_inner,
            ).run(functions, entry, True, [])
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise vertices.IndirectOutput("Unrecognized triangle patch helper") from exc
