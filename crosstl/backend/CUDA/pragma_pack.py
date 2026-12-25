"""The member alignment that ``#pragma pack`` sets for the structures after it, which CUDA's and HIP's compilers obey."""

from __future__ import annotations

import re

__all__ = ["PragmaPack"]

_PACK = re.compile(r"pack\((.*)\)", re.IGNORECASE)


class PragmaPack:
    """The state of the ``pack`` pragmas read so far."""

    def __init__(self):
        self.alignment = None
        self.stack = []

    def read(self, content):
        """Take in the pragma with the text ``content``, which has no ``#pragma``."""
        match = _PACK.fullmatch(re.sub(r"\s+", "", str(content)))
        if match is None:
            return
        arguments = [part for part in match.group(1).split(",") if part]
        command = arguments[0].lower() if arguments else ""
        if not command:
            self.alignment = None
        elif command == "push":
            self.stack.append(self.alignment)
            given = [part for part in arguments[1:] if part.isdigit()]
            if given:
                self.alignment = int(given[-1])
        elif command == "pop":
            self.alignment = self.stack.pop() if self.stack else None
        elif command.isdigit():
            self.alignment = int(command)

    def attributes(self):
        """The layout attributes that a structure declared here has."""
        return [] if self.alignment is None else [f"pragma_pack({self.alignment})"]
