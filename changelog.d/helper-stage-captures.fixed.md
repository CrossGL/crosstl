HLSL and Slang pass the original vertex or fragment input through helper calls even when an argument,
local or loop binding hides it. Overloads keep the input when only one of them reads it.
