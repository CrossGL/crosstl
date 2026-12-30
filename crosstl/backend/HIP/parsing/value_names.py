"""The names of variables, parameters and enumerators the parser has read, scope by scope.

``(N) - 1`` is a subtraction when ``N`` is a variable and a cast of ``-1`` when it is a type ([expr.cast]). The parser
takes a capitalized name it has no declaration of for a type of a header it does not see, so it must know the values.
"""

from contextlib import contextmanager
from functools import wraps


class ValueNames:
    """The declared values visible where the parser stands."""

    def __init__(self):
        self._scopes = [set()]
        self._namespaces = {}
        self._path = ()
        # The parameters read last: they are visible in the body that follows.
        self._parameters = set()

    def __contains__(self, name):
        return any(name in scope for scope in self._scopes)

    def declare(self, *names):
        self._scopes[-1].update(name for name in names if isinstance(name, str))

    @contextmanager
    def namespace(self, parts):
        """Reopening a namespace restores its declarations. An unnamed one leaves them visible."""
        parent = self._path
        depth = len(self._scopes)
        try:
            for part in parts:
                if part != "::":
                    self._path += (part,)
                    self._scopes.append(self._namespaces.setdefault(self._path, set()))
            yield
        finally:
            del self._scopes[depth:]
            self._path = parent

    def note_parameters(self, parameters):
        self._parameters = {parameter["name"] for parameter in parameters}
        return parameters

    def open(self):
        self._scopes.append(self._parameters)
        self._parameters = set()

    def close(self):
        self._scopes.pop()


def with_own_scope(method):
    """A parser method whose declarations end with it, such as a loop's."""

    @wraps(method)
    def parse(self, *arguments, **options):
        self.value_names.open()
        try:
            return method(self, *arguments, **options)
        finally:
            self.value_names.close()

    return parse
