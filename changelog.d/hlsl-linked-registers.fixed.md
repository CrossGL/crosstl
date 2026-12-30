- HLSL output declares the inputs of a pixel, geometry, hull or domain shader in the order in which the stage before
  writes them, with the ones it does not read up to the last that it does, and system values such as `SV_IsFrontFace`
  behind them. Direct3D 12 requires the same register on both sides, and DXC numbers registers, and locations in SPIR-V,
  by declaration, so a pixel shader that read only some of the outputs could not be linked. An output states the
  interpolation of the input that reads it, because DXC packs values by it.
