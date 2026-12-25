Project runs accept function constants and specialization constants whose number is an expression of literals and macros,
such as `[[function_constant(FC_BASE + 0)]]` in llama.cpp; they refused every such program. A Metal function constant
with a default keeps the default when its number is an expression.
