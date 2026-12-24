"""The constants of Rust's ``f32``, such as ``f32::MAX`` and ``core::f32::consts::PI``."""

# The values of core::f32 and core::f32::consts. CrossGL has names for the two that no literal can write.
_FLOAT_CONSTANTS = {
    "EPSILON": "1.1920929e-7",
    "INFINITY": "INFINITY",
    "MAX": "3.40282347e+38",
    "MIN": "(-3.40282347e+38)",
    "MIN_POSITIVE": "1.17549435e-38",
    "NAN": "NAN",
    "NEG_INFINITY": "(-INFINITY)",
    "consts::E": "2.718281828459045",
    "consts::FRAC_1_PI": "0.3183098861837907",
    "consts::FRAC_1_SQRT_2": "0.7071067811865476",
    "consts::FRAC_2_PI": "0.6366197723675814",
    "consts::FRAC_2_SQRT_PI": "1.1283791670955126",
    "consts::FRAC_PI_2": "1.5707963267948966",
    "consts::FRAC_PI_3": "1.0471975511965979",
    "consts::FRAC_PI_4": "0.7853981633974483",
    "consts::FRAC_PI_6": "0.5235987755982989",
    "consts::FRAC_PI_8": "0.39269908169872414",
    "consts::LN_10": "2.302585092994046",
    "consts::LN_2": "0.6931471805599453",
    "consts::LOG10_2": "0.3010299956639812",
    "consts::LOG10_E": "0.4342944819032518",
    "consts::LOG2_10": "3.321928094887362",
    "consts::LOG2_E": "1.4426950408889634",
    "consts::PI": "3.141592653589793",
    "consts::SQRT_2": "1.4142135623730951",
    "consts::TAU": "6.283185307179586",
}
# For a program that calls a constant of its own INFINITY or NAN.
_BITS = {
    "INFINITY": "asfloat(2139095040u)",
    "NAN": "asfloat(2143289344u)",
    "(-INFINITY)": "asfloat(4286578688u)",
}


class RustFloatConstantMixin:
    """Write the constants of ``f32`` in CrossGL.

    ``float_constants`` has the value of each path that names one. An import adds the paths it makes possible.
    """

    def reset_float_constants(self, ast):
        self.program_constants = {node.name for node in ast.global_variables}
        self.float_constants = {
            f"{module}f32::{name}": value
            for module in ("", "core::", "std::")
            for name, value in _FLOAT_CONSTANTS.items()
        }

    def import_float_constants(self, path, alias=None):
        """Add the paths of ``use path;`` or ``use path as alias;``."""
        path = path[: -len("::self")] if path.endswith("::self") else path
        module, _, name = path.rpartition("::")
        for known, value in list(self.float_constants.items()):
            if name == "*" and known.startswith(f"{module}::"):
                imported = known[len(module) + 2 :]
                # A constant of the program hides the one of a glob import.
                if imported not in self.program_constants:
                    self.float_constants[imported] = value
            elif known == path or known.startswith(f"{path}::"):
                self.float_constants[(alias or name) + known[len(path) :]] = value

    def declare_local_constant(self, name):
        """A constant that a function declares hides an imported one."""
        self.program_constants.add(name)
        self.float_constants.pop(name, None)

    def format_float_constant(self, path):
        value = self.float_constants.get(path) if isinstance(path, str) else None
        hidden = not self.program_constants.isdisjoint({"INFINITY", "NAN"})
        return _BITS[value] if hidden and value in _BITS else value
