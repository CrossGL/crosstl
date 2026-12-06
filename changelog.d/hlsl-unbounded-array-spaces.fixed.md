HLSL output gives an unbounded resource array without a binding (`Texture2D layers[]`) a register space of its own,
above every space the program names, when a resource of its register class follows it. An unbounded array holds
every register of its class from its first one up, so DXC refused the resource numbered after it ("resource scale at
register 1 overlaps with resource layers at register 0, space 0"). An unbounded array that nothing of its class
follows keeps its register.
