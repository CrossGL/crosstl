HLSL generation checks repeated structure fields of the same type once when
looking for bfloat16 storage. This avoids repeated walks through nested records.
