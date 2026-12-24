"""Target-independent range contracts for source index normalization."""

from __future__ import annotations

import operator
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

from ..refusals import TargetRefusal

INDEX_RANGE_CONSTANT = "constant"
INDEX_RANGE_STATIC = "statically-bounded"
INDEX_RANGE_ASSERTED = "asserted"
INDEX_RANGE_UNPROVEN = "unproven"
INDEX_RANGE_OUT_OF_RANGE = "out-of-range"


def truncating_division_interval(dividend, divisor):
    """Bound integer division exactly, with truncation toward zero.

    A divisor interval containing zero establishes no bound. These are
    mathematical bounds; callers must also check source integer overflow.
    """
    if divisor[0] <= 0 <= divisor[1]:
        return None
    quotients = []
    for numerator in dividend:
        for denominator in divisor:
            quotient = abs(numerator) // abs(denominator)
            if (numerator < 0) != (denominator < 0):
                quotient = -quotient
            quotients.append(quotient)
    return min(quotients), max(quotients)


def nonnegative_remainder_interval(dividend, divisor):
    """Bound a non-negative remainder without assuming a constant divisor."""
    if dividend[0] < 0 or divisor[0] <= 0:
        return None
    if dividend[0] == dividend[1] and divisor[0] == divisor[1]:
        remainder = dividend[0] % divisor[0]
        return remainder, remainder
    return 0, min(dividend[1], divisor[1] - 1)


@dataclass(frozen=True)
class IntegerRange:
    """An inclusive integer interval and the proof that established it."""

    minimum: int
    maximum: int
    status: str = INDEX_RANGE_STATIC
    provenance: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.minimum, bool) or isinstance(self.maximum, bool):
            raise TargetRefusal("integer range bounds must be integers")
        if self.minimum > self.maximum:
            raise TargetRefusal("integer range minimum must not exceed maximum")

    @classmethod
    def exact(cls, value: int, *, provenance: str | None = None) -> IntegerRange:
        return cls(value, value, INDEX_RANGE_CONSTANT, provenance)

    @property
    def is_exact(self) -> bool:
        return self.minimum == self.maximum

    def is_within(self, other: IntegerRange) -> bool:
        return self.minimum >= other.minimum and self.maximum <= other.maximum

    def with_status(self, status: str, provenance: str | None = None) -> IntegerRange:
        return replace(
            self,
            status=status,
            provenance=self.provenance if provenance is None else provenance,
        )

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "minimum": self.minimum,
            "maximum": self.maximum,
            "status": self.status,
        }
        if self.provenance:
            payload["provenance"] = self.provenance
        return payload


@dataclass(frozen=True)
class IndexScalarType:
    """One scalar index representation accepted by a target profile."""

    name: str
    signed: bool
    bits: int

    @property
    def value_range(self) -> IntegerRange:
        if self.signed:
            return IntegerRange(-(1 << (self.bits - 1)), (1 << (self.bits - 1)) - 1)
        return IntegerRange(0, (1 << self.bits) - 1)


@dataclass(frozen=True)
class IndexTargetProfile:
    """Legal scalar index types for a concrete target language profile."""

    name: str
    scalar_types: tuple[IndexScalarType, ...]

    def scalar_type(self, *, signed: bool) -> IndexScalarType | None:
        return next(
            (scalar for scalar in self.scalar_types if scalar.signed is signed),
            None,
        )


OPENGL_INDEX_PROFILE = IndexTargetProfile(
    "OpenGL desktop GLSL",
    (
        IndexScalarType("int", True, 32),
        IndexScalarType("uint", False, 32),
    ),
)

WEBGL_INDEX_PROFILE = IndexTargetProfile(
    "WebGL 2 / GLSL ES 3.00",
    (
        IndexScalarType("int", True, 32),
        IndexScalarType("uint", False, 32),
    ),
)


@dataclass(frozen=True)
class IndexRangeAssertion:
    """A project-supplied range assertion for one source expression."""

    expression: str
    value_range: IntegerRange
    source: str = "*"
    function: str | None = None
    # The storage the expression indexes. A scoped assertion applies only
    # while an index into that storage is proved, so one function may carry
    # different ranges for subscripts of different arrays.
    indexed: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.expression, str) or not self.expression.strip():
            raise TargetRefusal("index range assertion expression must be non-empty")
        if not isinstance(self.source, str) or not self.source.strip():
            raise TargetRefusal("index range assertion source must be non-empty")
        for field_name in ("function", "indexed"):
            value = getattr(self, field_name)
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise TargetRefusal(
                    f"index range assertion {field_name} must be non-empty"
                )
            object.__setattr__(self, field_name, value.strip())
        object.__setattr__(self, "expression", self.expression.strip())
        object.__setattr__(self, "source", self.source.strip())

    def applies_to(
        self,
        expression: str,
        function: str | None,
        indexed: str | None = None,
    ) -> bool:
        if _normalize_expression(expression) != _normalize_expression(self.expression):
            return False
        if self.indexed is not None and self.indexed != indexed:
            return False
        return self.function is None or self.function == function

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source": self.source,
            "expression": self.expression,
            "minimum": self.value_range.minimum,
            "maximum": self.value_range.maximum,
        }
        if self.function is not None:
            payload["function"] = self.function
        if self.indexed is not None:
            payload["indexed"] = self.indexed
        return payload


@dataclass(frozen=True)
class IndexNarrowingDecision:
    """The result of checking a source index against a target profile."""

    action: str
    target_type: IndexScalarType | None
    range_status: str
    reason: str | None
    source_range: IntegerRange | None
    accepted_range: IntegerRange | None

    @property
    def accepted(self) -> bool:
        return self.action in {"identity", "convert"}


def decide_index_narrowing(
    *,
    source_signed: bool,
    source_bits: int,
    source_width: int,
    profile: IndexTargetProfile,
    value_range: IntegerRange | None,
    indexed_extent: int | None = None,
    target_signed: bool | None = None,
    base_range: IntegerRange | None = None,
) -> IndexNarrowingDecision:
    """Prove an index conversion, optionally relative to a checked pointer base."""

    if source_width != 1:
        return IndexNarrowingDecision(
            "reject",
            None,
            INDEX_RANGE_UNPROVEN,
            "vector-index-unsupported",
            value_range,
            None,
        )

    required_signedness = source_signed if target_signed is None else target_signed
    target_type = profile.scalar_type(signed=required_signedness)
    if target_type is None:
        return IndexNarrowingDecision(
            "reject",
            None,
            INDEX_RANGE_UNPROVEN,
            "target-signedness-unsupported",
            value_range,
            None,
        )

    target_range = target_type.value_range
    maximum_index = target_range.maximum
    if indexed_extent is not None:
        maximum_index = min(maximum_index, indexed_extent - 1)
    accepted_range = IntegerRange(0, maximum_index) if maximum_index >= 0 else None

    if base_range is not None:
        combined = (
            IntegerRange(
                base_range.minimum + value_range.minimum,
                base_range.maximum + value_range.maximum,
            )
            if value_range is not None
            else None
        )
        source_range = IndexScalarType("source", source_signed, source_bits).value_range
        checked_statuses = {INDEX_RANGE_CONSTANT, INDEX_RANGE_STATIC}
        if (
            combined is None
            or accepted_range is None
            or base_range.status not in checked_statuses
            or value_range.status not in checked_statuses
            or not base_range.is_within(target_range)
            or not value_range.is_within(source_range)
            or not value_range.is_within(target_range)
            or not combined.is_within(accepted_range)
        ):
            return IndexNarrowingDecision(
                "reject",
                target_type,
                INDEX_RANGE_UNPROVEN,
                "composed-pointer-index-range-unproven",
                combined,
                accepted_range,
            )
        # Negative relative offsets are valid only after the complete address
        # and both operands have been proved representable in the target.
        return IndexNarrowingDecision(
            (
                "identity"
                if source_signed == target_type.signed
                and source_bits <= target_type.bits
                else "convert"
            ),
            target_type,
            value_range.status,
            None,
            value_range,
            target_range,
        )

    # A source index that is already legal for the target needs no range proof.
    # Still reject an exact invalid subscript because constants are diagnosed
    # before target emission instead of relying on undefined target behavior.
    if source_signed == target_type.signed and source_bits <= target_type.bits:
        if value_range is not None and value_range.is_exact:
            if value_range.minimum < 0:
                return IndexNarrowingDecision(
                    "reject",
                    target_type,
                    INDEX_RANGE_OUT_OF_RANGE,
                    "negative-index",
                    value_range,
                    accepted_range,
                )
            if indexed_extent is not None and value_range.maximum >= indexed_extent:
                return IndexNarrowingDecision(
                    "reject",
                    target_type,
                    INDEX_RANGE_OUT_OF_RANGE,
                    "constant-index-out-of-range",
                    value_range,
                    accepted_range,
                )
        return IndexNarrowingDecision(
            "identity",
            target_type,
            value_range.status if value_range is not None else INDEX_RANGE_UNPROVEN,
            None,
            value_range,
            accepted_range,
        )

    if value_range is not None:
        if value_range.minimum < 0:
            always_negative = value_range.maximum < 0
            return IndexNarrowingDecision(
                "reject",
                target_type,
                INDEX_RANGE_OUT_OF_RANGE if always_negative else INDEX_RANGE_UNPROVEN,
                "negative-index" if always_negative else "index-range-may-be-negative",
                value_range,
                accepted_range,
            )
        if indexed_extent is not None and value_range.maximum >= indexed_extent:
            return IndexNarrowingDecision(
                "reject",
                target_type,
                INDEX_RANGE_OUT_OF_RANGE,
                (
                    "constant-index-out-of-range"
                    if value_range.is_exact
                    else "index-range-out-of-bounds"
                ),
                value_range,
                accepted_range,
            )
        if not value_range.is_within(target_range):
            return IndexNarrowingDecision(
                "reject",
                target_type,
                INDEX_RANGE_OUT_OF_RANGE,
                (
                    "constant-index-out-of-range"
                    if value_range.is_exact
                    else "index-range-out-of-target-range"
                ),
                value_range,
                accepted_range,
            )

    if value_range is None:
        return IndexNarrowingDecision(
            "reject",
            target_type,
            INDEX_RANGE_UNPROVEN,
            "index-range-unproven",
            None,
            accepted_range,
        )

    return IndexNarrowingDecision(
        "convert",
        target_type,
        value_range.status,
        None,
        value_range,
        accepted_range,
    )


INDEX_RANGE_POLICIES = ("assumed", "proved")


def check_index_ranges(policy) -> None:
    """Refuse an ``index_ranges`` policy that does not exist."""
    if policy not in INDEX_RANGE_POLICIES:
        raise TargetRefusal(
            f"index_ranges must be 'assumed' or 'proved', got {policy!r}"
        )


def parse_index_range_assertions(
    value: Any,
    *,
    field_name: str = "index_range_assertions",
) -> tuple[IndexRangeAssertion, ...]:
    """Validate assertion records from API objects or project configuration."""

    if value is None:
        return ()
    if isinstance(value, IndexRangeAssertion):
        return (value,)
    if isinstance(value, Mapping):
        records: Sequence[Any] = [
            (
                {"expression": expression, **dict(bounds)}
                if isinstance(bounds, Mapping)
                else bounds
            )
            for expression, bounds in value.items()
        ]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        records = value
    else:
        raise TargetRefusal(f"{field_name} must be an array of assertion tables")

    assertions = []
    for index, record in enumerate(records):
        record_path = f"{field_name}[{index}]"
        if isinstance(record, IndexRangeAssertion):
            assertions.append(record)
            continue
        if not isinstance(record, Mapping):
            raise TargetRefusal(f"{record_path} must be a table")
        expression = record.get("expression")
        source = record.get("source", "*")
        function = record.get("function")
        indexed = record.get("indexed")
        minimum = _range_bound(record, "minimum", "min", record_path)
        maximum = _range_bound(record, "maximum", "max", record_path)
        assertions.append(
            IndexRangeAssertion(
                expression=str(expression) if expression is not None else "",
                source=str(source) if source is not None else "",
                function=(str(function) if function is not None else None),
                indexed=(str(indexed) if indexed is not None else None),
                value_range=IntegerRange(
                    minimum,
                    maximum,
                    INDEX_RANGE_ASSERTED,
                    "project-config",
                ),
            )
        )
    return tuple(assertions)


def _range_bound(
    record: Mapping[str, Any], primary: str, alias: str, field_name: str
) -> int:
    if primary in record and alias in record:
        raise TargetRefusal(f"{field_name} must not define both {primary} and {alias}")
    if primary not in record and alias not in record:
        raise TargetRefusal(f"{field_name}.{primary} is required")
    value = record.get(primary, record.get(alias))
    if isinstance(value, bool):
        raise TargetRefusal(f"{field_name}.{primary} must be an integer")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TargetRefusal(f"{field_name}.{primary} must be an integer") from exc


def _normalize_expression(expression: str) -> str:
    return "".join(str(expression).split())
