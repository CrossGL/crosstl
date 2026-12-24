OpenCL input now recognizes `__constant` or `constant` written after the
element type (such as `float __constant table[4]`) as the declaration's
address-space qualifier instead of part of the type, importing program-scope
tables as uniform bindings (#3730).
