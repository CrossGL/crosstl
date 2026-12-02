SPIR-V input now refuses a scalar, vector or matrix type declaration whose
literal operands are missing, extra or out of range (for example
`OpTypeInt 321`, `OpTypeInt 32 2`, `OpTypeFloat 7` or `OpTypeVector %float 5`)
with `project.translate.spirv-invalid-module`, as `spirv-as` and `spirv-val`
do. Before, an `OpTypeInt` without its signedness operand crashed the importer
with an `AttributeError`, and an unsupported width imported as `int` or
`float`. Found by the nightly importer crash fuzzer.
