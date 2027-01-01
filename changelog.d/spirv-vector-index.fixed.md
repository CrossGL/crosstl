SPIR-V now evaluates each subscript once when selecting a component of a vector sum or difference. For example, `(rows[i++] + delta).xyz` now reads the intended row and increments `i` once.
