Slang output places the members of a storage buffer marked `@buffer_layout(metal)` at the offsets of that layout. A Metal
`{ float3 a; float b; }` buffer was declared unchanged and read at other bytes than the host wrote; it is now read and
written as 32-bit words. A misplaced element the words cannot carry is refused.
