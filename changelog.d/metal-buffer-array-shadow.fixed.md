Metal can now bind an unsized buffer array when a local or helper parameter
shares its name. Reads and writes outside the local scope keep using the array.
