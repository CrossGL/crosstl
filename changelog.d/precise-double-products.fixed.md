- HLSL output no longer rounds the product of a `double` and a `float` to 32 bits in precise functions. `sqrt`, `exp`
  and the other functions of doubles had only 7 correct digits.
