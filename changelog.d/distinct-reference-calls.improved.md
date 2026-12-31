Translating a shader whose helpers take writable references now avoids copying
their bodies for alias handling when no call passes the same location twice.
