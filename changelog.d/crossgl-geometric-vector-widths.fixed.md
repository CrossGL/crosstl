Reject mismatched vector widths in CrossGL geometric built-ins before code
generation. For example, a dot product of a two-component and a three-component
vector could silently lose the third component in HLSL. A vector used as the
ratio in a refraction also gets a typed diagnostic.
