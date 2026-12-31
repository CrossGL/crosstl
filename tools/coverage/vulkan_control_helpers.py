"""Trace the two helpers of a compiled CrossGL triangle hull.

Each invocation calls the control-point helper and writes one position.
Only invocation zero calls the patch-constant helper after the barrier.
Track integer indices, initialized aggregate fields and constant levels.
The device remains responsible for the observed floating-point values.
"""

import re

from . import vulkan_control as control
from . import vulkan_vertices as vertices
from .vulkan_control import _require


def _fields(target, definitions):
    """Scalar invocation ID, control point or patch constant leaves."""
    shape = definitions[target]
    if shape in vertices._INT:
        return {()}
    op, fields = shape
    _require(op == "OpTypeStruct")
    if len(fields) == 1 and vertices._vec4(fields[0], definitions):
        return {(0,)}
    _require(
        len(fields) in (2, 3) and control._shape(fields[0], definitions) == "float[3]"
    )
    _require(definitions[fields[1]] == ("OpTypeFloat", ["32"]))
    leaves = {(0, 0), (0, 1), (0, 2), (1,)}
    if len(fields) == 3:
        _require(vertices._vec4(fields[2], definitions))
        leaves.add((2,))
    return leaves


def _functions(text, entry):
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
            _require(len(params) <= 1 and len(blocks) == 1)
        functions[key] = (params, blocks)
    _require(
        len(functions) == 3
        and entry in functions
        and text.count("OpControlBarrier") == 1
    )
    return functions


class _Lane:
    """Trace one invocation. Each helper runs at most once, so its SSA IDs stay unique."""

    def __init__(self, lane, ids, definitions):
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
        self.fields[key] = _fields(target, self.defs)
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
        if base in self.readonly:
            return self.readonly[base]
        if base in self.pointers:
            _require(self.pointers[base][0] == "input")
            return key
        root, path = self.local[base]
        data = self.memory[root]
        if path in self.fields[root]:
            return data[path]
        _require(not path and data.keys() == self.fields[root])
        return data.copy()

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
            _require(not path and not data and value.keys() == fields)
            data.update(value)
        else:
            _require(path in fields and path not in data)
            data[path] = value

    def run(self, functions, fn, main, actual):
        params, blocks = functions[fn]
        _require(len(params) == len(actual))
        if params:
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
                    _require(main or args[0] in self.local)
                    self.store(args)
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
                    _require(
                        main
                        and args[1] != fn
                        and len(args) == (2 if self.synced else 3)
                    )
                    _require(self.calls == (1 if self.synced else 0))
                    self.calls += 1
                    self.values[key] = self.run(functions, args[1], False, args[2:])
                elif op == "OpControlBarrier":
                    _require(
                        main
                        and not self.synced
                        and [self.number(k) for k in args] == [2, 4, 0]
                    )
                    _require(
                        self.calls == 1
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
                    _require(main and self.synced and not self.remaining)
                    _require(self.calls == (2 if self.lane == 0 else 1))
                    return None
                else:
                    _require(op == "OpSelectionMerge")
        _require(False)


def check(text, entry, ids, definitions):
    """Require bounded accesses, one uniform barrier and unique output writers."""
    try:
        functions = _functions(text, entry)
        for lane in range(3):
            _Lane(lane, ids, definitions).run(functions, entry, True, [])
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise vertices.IndirectOutput("Unrecognized triangle patch helper") from exc
