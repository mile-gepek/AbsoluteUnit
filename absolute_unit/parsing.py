"""
This module is used for parsing user input from commands
"""

from __future__ import annotations

import abc
import enum
import operator
import re
import string
from collections import deque
from collections.abc import Callable, Generator, Sequence
from typing import ClassVar, Self, overload, override

import pint
import rich.repr
from pint.facets.plain.objects import PlainQuantity
from pint.util import UnitsContainer
from result import Err, Ok, Result

__all__ = [
    "EOL",
    "_EOL",
    "Error",
    "EvaluationError",
    "Parser",
    "ParsingError",
    "format_errors",
    "tokenize",
]


class _EOL:
    """
    Marker for end-of-line token/expression spans.

    Used when reporting errors such as expecting expressions after an operator.
    When printing out errors, this should be remapped to the length of the input.
    """

    # This is probably a dumb way to do this, but I didn't know how else to.

    @override
    def __repr__(self) -> str:
        return "EOF"


EOL = _EOL()


currency_code_map = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
}
# two way map so we can define currency symbols in the unit registry
for symbol, code in currency_code_map.copy().items():
    currency_code_map[code] = symbol


class CharStream:
    """
    A peekable iterator of characters from the given input string, also with a manual `advance` method.
    """

    def __init__(self, string: str) -> None:
        self._string: str = string
        self._i: int = 0

    @property
    def position(self) -> int:
        return self._i

    def peek_first(self) -> str | None:
        if self._i >= len(self._string):
            return None

        return self._string[self._i]

    def peek_second(self) -> str | None:
        if self._i + 1 >= len(self._string):
            return None
        return self._string[self._i + 1]

    def peek_third(self) -> str | None:
        if self._i + 2 >= len(self._string):
            return None
        return self._string[self._i + 2]

    def bump(self) -> str | None:
        char = self.peek_first()
        if char is None:
            return None
        self.advance()
        return char

    def advance(self) -> None:
        if self._i < len(self._string):
            self._i += 1

    def tokenize(self) -> Generator[Token]:
        """
        Peek into the stream and return a Token depending on the character.
        The token type is decided based on it's grammar, or UnknownToken if none of the match.
        """
        # I know keeping this much state about recognized / unrecognized ("unknown") tokens is a lot but I couldn't figure out
        # a better way to eat anything unrecognized without keeping track and checking on each character and yielding both
        token = None
        unknown_token = None
        while True:
            char = self.bump()
            char_index = self._i - 1
            if char is None:
                if unknown_token is not None:
                    yield unknown_token
                return None
            match char:
                case char if char.isdigit():
                    number = self.eat_number(char)
                    token = FloatToken(number, char_index)
                case "+":
                    token = OperatorToken(OperatorType.ADD, char_index)
                case "-":
                    token = OperatorToken(OperatorType.SUB, char_index)
                case "*":
                    if self.peek_first() == "*":
                        self.advance()
                        token = OperatorToken(OperatorType.EXP, char_index)
                    else:
                        token = OperatorToken(OperatorType.MUL, char_index)
                case "/":
                    token = OperatorToken(OperatorType.DIV, char_index)
                case "(":
                    token = ParenToken(ParenType.L_PAREN, char_index)
                case ")":
                    token = ParenToken(ParenType.R_PAREN, char_index)
                case "[":
                    token = ParenToken(ParenType.L_BRACKET, char_index)
                case "]":
                    token = ParenToken(ParenType.R_BRACKET, char_index)
                case "{":
                    token = ParenToken(ParenType.L_BRACE, char_index)
                case "}":
                    token = ParenToken(ParenType.R_BRACE, char_index)
                case char if char in string.ascii_letters + "°":
                    unit = self.eat_unit(char)
                    token = UnitToken(unit, char_index)
                case char if char in currency_code_map:
                    token = UnitToken(char, char_index)
                case char if char.isspace():
                    if unknown_token is not None:
                        yield unknown_token
                        unknown_token = None
                    self.eat_whitespace()
                case char:
                    if unknown_token is None:
                        unknown_token = UnknownToken(char, char_index)
                    else:
                        unknown_token.token += char

            if token is not None:
                if unknown_token is not None:
                    yield unknown_token
                    unknown_token = None
                yield token
                token = None

    def eat_number(self, first_digit: str) -> str:
        number_token = first_digit
        has_dot = False
        has_scientific_notation = False
        while (char := self.peek_first()) != None:
            if char.isdigit():
                number_token += char
                self.advance()
            elif char == ".":
                if has_dot:
                    break
                number_token += char
                has_dot = True
                self.advance()
            elif char == "e" and not has_scientific_notation:
                second = self.peek_second()
                if second is None:
                    break
                if second.isdigit():
                    number_token += char + second
                    self.advance()
                    self.advance()
                    has_scientific_notation = True
                elif second in "+-":
                    third = self.peek_third()
                    if third is None:
                        break
                    if third.isdigit():
                        number_token += char + second + third
                        self.advance()
                        self.advance()
                        self.advance()
                        has_scientific_notation = True
                    else:
                        break
                else:
                    break
            else:
                break
        return number_token

    def eat_unit(self, first_char: str) -> str:
        token = first_char
        while (char := self.peek_first()) != None:
            if char in string.ascii_letters:
                token += char
                self.advance()
            else:
                break
        return token

    def eat_whitespace(self) -> None:
        while (char := self.peek_first()) != None:
            if not char.isspace():
                break
            self.advance()

    def __iter__(self) -> Self:
        return self

    def __bool__(self) -> bool:
        return bool(self._string)


class Token(abc.ABC):
    """
    Base class for all Token types.

    Tokenization is implemented via the `consume` method (overriden if certain Tokens want to).
    Tokens are "registered" using the `__init_subclass__` hook, which stores all token types and a total alphabet (used for discovering unknown tokens).
    """

    def __init__(self, token: str, start: int) -> None:
        self.token: str = token
        self.start: int = start

    @property
    def end(self) -> int:
        return self.start + len(self.token)

    def span(self) -> tuple[int, int]:
        return (self.start, self.start + len(self.token))

    @override
    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.token}, {self.span()})"

    @override
    def __repr__(self) -> str:
        return str(self)

    @classmethod
    @abc.abstractmethod
    def repr_name(cls) -> str: ...


class FloatToken(Token):
    """
    Accepts numbers with the following forms:
    - '1'
    - '1.'
    - '1.2'
    - '.2'
    """

    def to_float(self) -> float:
        return float(self.token)

    @override
    @classmethod
    def repr_name(cls) -> str:
        return "number"


class UnitToken(Token):
    """
    Units to be used for the pint library.

    NOTE: The units are not checked during tokenization, these represent any ascii string
    """

    @override
    @classmethod
    def repr_name(cls) -> str:
        return "unit"


class ParenType(enum.Enum):
    L_PAREN = "("
    R_PAREN = ")"

    L_BRACKET = "["
    R_BRACKET = "]"

    L_BRACE = "{"
    R_BRACE = "}"

    def is_opening(self) -> bool:
        return self in [ParenType.L_PAREN, ParenType.L_BRACKET, ParenType.L_BRACE]

    def paren_name(self) -> str:
        match self:
            case ParenType.L_PAREN:
                return "opening parenthesis"
            case ParenType.R_PAREN:
                return "closing parenthesis"
            case ParenType.L_BRACKET:
                return "opening bracket"
            case ParenType.R_BRACKET:
                return "closing bracket"
            case ParenType.L_BRACE:
                return "opening brace"
            case ParenType.R_BRACE:
                return "closing brace"

    def is_pair(self, other: ParenType) -> bool:
        """
        Return True if `self` and `other` are pairs e.g. "[" forms a pair with "]", but not itself
        """
        match self:
            case ParenType.L_PAREN:
                return ParenType.R_PAREN == other
            case ParenType.R_PAREN:
                return ParenType.L_PAREN == other
            case ParenType.L_BRACKET:
                return ParenType.R_BRACKET == other
            case ParenType.R_BRACKET:
                return ParenType.L_BRACKET == other
            case ParenType.L_BRACE:
                return ParenType.R_BRACE == other
            case ParenType.R_BRACE:
                return ParenType.L_BRACE == other

    def to_pair(self) -> tuple[ParenType, ParenType]:
        """Return a tuple of the paren pairs matching self"""
        match self:
            case ParenType.L_PAREN | ParenType.R_PAREN:
                return (ParenType.L_PAREN, ParenType.R_PAREN)
            case ParenType.L_BRACKET | ParenType.R_BRACKET:
                return (ParenType.L_BRACKET, ParenType.R_BRACKET)
            case ParenType.L_BRACE | ParenType.R_BRACE:
                return (ParenType.L_BRACE, ParenType.R_BRACE)


class ParenToken(Token):
    def __init__(self, paren_type: ParenType, start: int) -> None:
        super().__init__(paren_type.value, start)
        self._paren_type: ParenType = paren_type

    @property
    def paren_type(self) -> ParenType:
        return self._paren_type

    @override
    @classmethod
    def repr_name(cls) -> str:
        return "group expression"


class OperatorType(enum.Enum):
    ADD = "+"
    SUB = "-"
    MUL = "*"
    DIV = "/"
    EXP = "**"


_BINARY_OP_MAP: dict[
    OperatorType,
    Callable[
        [PlainQuantity[float] | float, PlainQuantity[float] | float],
        PlainQuantity[float] | float,
    ],
] = {
    OperatorType.ADD: operator.add,
    OperatorType.SUB: operator.sub,
    OperatorType.MUL: operator.mul,
    OperatorType.DIV: operator.truediv,
    OperatorType.EXP: operator.pow,
}

_UNARY_OP_MAP: dict[
    OperatorType, Callable[[PlainQuantity[float] | float], PlainQuantity[float] | float]
] = {
    OperatorType.ADD: lambda x: x,
    OperatorType.SUB: lambda x: -x,
}


class OperatorToken(Token):
    def __init__(self, operator_type: OperatorType, start: int) -> None:
        super().__init__(operator_type.value, start)
        # Just like ParenToken, acceping a string instead of OperatorType directly is scuffed.
        self._op_type: OperatorType = operator_type

    @property
    def op_type(self) -> OperatorType:
        return self._op_type

    @override
    @classmethod
    def repr_name(cls) -> str:
        return "operator"


class UnknownToken(Token):
    """
    Any characters not "registered" by subclassing Token get interpreted as unknown.
    """

    @override
    @classmethod
    def repr_name(cls) -> str:
        return "unknown"


def tokenize(s: str) -> Generator[Token]:
    """
    A lazy iterator to generate tokens from a a given input string.
    """
    stream = CharStream(s)
    yield from stream.tokenize()


class Expression(abc.ABC):
    @abc.abstractmethod
    def start(self) -> int:
        """
        The start of this expression in the input string.
        """
        # TODO: Expressions (and tokens) currently don't hold a reference to the input string, this should be changed.

    @abc.abstractmethod
    def end(self) -> int:
        """
        The end of this expression in the input string.
        """
        # TODO: Expressions (and tokens) currently don't hold a reference to the input string, this should be changed.

    def span(self) -> tuple[int, int]:
        """
        Returns a tuple of the start and end of the expression.
        """
        return (self.start(), self.end())

    @abc.abstractmethod
    def dimensionality(
        self,
    ) -> Result[pint.util.UnitsContainer, list[EvaluationError]]: ...

    @abc.abstractmethod
    def dimensionless(self) -> bool: ...

    @abc.abstractmethod
    def evaluate(self) -> Result[PlainQuantity[float] | float, list[EvaluationError]]:
        """
        Evaluate this expression.
        """

    @override
    def __eq__(self, other: object) -> bool:
        return NotImplemented


class Binary(Expression):
    def __init__(
        self,
        left: Expression,
        op: OperatorType,
        right: Expression,
        *,
        implicit: bool = False,
    ) -> None:
        self.left: Expression = left
        self.right: Expression = right
        self.op: OperatorType = op

        self.implicit: bool = implicit
        """Whether this operation is implicit e.g. `5km`."""

    @classmethod
    def try_new(
        cls,
        left: Expression,
        op: OperatorType,
        right: Expression,
        implicit: bool = False,
    ) -> Result[Self, DimensionalityError | DivisionByZeroError]:
        """
        Try to create a new Binary expression.

        Returns a DimensionalityError when adding or subtracting expressions with different dimensionalities.
        """
        if (
            op in (OperatorType.ADD, OperatorType.SUB)
            and left.dimensionality() != right.dimensionality()
            or op == OperatorType.EXP
            and not right.dimensionless()
        ):
            return Err(DimensionalityError(left, op, right))
        elif op == OperatorType.DIV and isinstance(right, Float) and right.value == 0:
            return Err(DivisionByZeroError(right))
        return Ok(cls(left, op, right, implicit=implicit))

    @override
    def start(self) -> int:
        return self.left.start()

    @override
    def end(self) -> int:
        return self.right.end()

    @override
    def dimensionality(self) -> Result[pint.util.UnitsContainer, list[EvaluationError]]:
        left_dim = self.left.dimensionality()
        right_dim = self.right.dimensionality()
        match (left_dim, right_dim):
            case Ok(left_dim), Ok(right_dim):
                match self.op:
                    case OperatorType.MUL:
                        return Ok(left_dim * right_dim)
                    case OperatorType.DIV:
                        return Ok(left_dim / right_dim)
                    case OperatorType.EXP:
                        right_eval = self.right.evaluate()
                        if isinstance(right_eval, Err):
                            return right_eval
                        assert self.right.dimensionless()
                        right_eval = right_eval.ok()
                        if isinstance(right_eval, PlainQuantity):
                            right_eval = right_eval.magnitude
                        return Ok(left_dim**right_eval)
                    case _:
                        return Ok(left_dim)
            case _:
                left_err = left_dim.err() or []
                right_err = right_dim.err() or []
                return Err(left_err + right_err)

    @override
    def dimensionless(self) -> bool:
        return self.dimensionality() == Ok(UnitsContainer())

    @override
    def evaluate(self) -> Result[PlainQuantity[float] | float, list[EvaluationError]]:
        op = _BINARY_OP_MAP[self.op]
        errors: list[EvaluationError] = []

        left = self.left.evaluate()
        right = self.right.evaluate()
        if isinstance(left, Err):
            errors.extend(left.err())
        if isinstance(right, Err):
            errors.extend(right.err())

        elif self.op == OperatorType.DIV and right.ok() == 0:
            errors.append(DivisionByZeroError(self.right))

        if errors:
            return Err(errors)
        try:
            left = left.unwrap()
            right = right.unwrap()
            return Ok(op(left, right))
        # except OverflowError:
        #     return Err([EvaluationError("Overflow error.", self.span())])
        except pint.errors.PintError as e:
            return Err([EvaluationError(str(e), self.span())])

    def _as_str(self) -> str:
        """Neatly surrounds the expression with parentheses if it is implicit."""
        s = str(self)
        if self.implicit:
            return f"({s})"
        return s

    @override
    def __str__(self) -> str:
        if isinstance(self.left, Binary) and not self.implicit:
            left = self.left._as_str()
        else:
            left = str(self.left)
        if isinstance(self.right, Binary) and not self.implicit:
            right = self.right._as_str()
        else:
            right = str(self.right)

        if (
            isinstance(self.left, Float)
            and not self.right.dimensionless()
            and self.op == OperatorType.MUL
            and self.implicit
        ):
            if isinstance(self.right, Unit):
                s = f"{left}{right}"
            else:
                s = f"{left} {right}"
        elif not self.left.dimensionless() and not self.right.dimensionless():
            s = f"{left}{self.op.value}{right}"
        else:
            s = f"{left} {self.op.value} {right}"

        return s

    @override
    def __repr__(self) -> str:
        return f"Binary({self.op.value} ({self.left!r}, {self.right!r}))"

    def __rich_repr__(self) -> rich.repr.Result:
        yield "left", self.left
        yield "op", self.op.value
        yield "right", self.right
        yield "implicit", self.implicit, False

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Expression):
            raise TypeError(
                f"Can not compare {self.__class__.__qualname__} and {other.__class__.__qualname__}"
            )
        if not isinstance(other, Binary):
            return False
        return (
            self.left == other.left
            and self.op == other.op
            and self.right == other.right
        )


class Unary(Expression):
    def __init__(self, op: OperatorType, value: Expression, start: int) -> None:
        self.value: Expression = value
        self.op: OperatorType = op
        self._start: int = start

    @override
    def start(self) -> int:
        return self._start

    @override
    def end(self) -> int:
        return self.value.end()

    @override
    def dimensionality(self) -> Result[pint.util.UnitsContainer, list[EvaluationError]]:
        return self.value.dimensionality()

    @override
    def dimensionless(self) -> bool:
        return self.value.dimensionless()

    @override
    def evaluate(self) -> Result[PlainQuantity[float] | float, list[EvaluationError]]:
        value = self.value.evaluate()
        if isinstance(value, Err):
            return value
        op = _UNARY_OP_MAP[self.op]
        return Ok(op(value.ok()))

    @override
    def __str__(self) -> str:
        return f"{self.op.value}{self.value}"

    @override
    def __repr__(self) -> str:
        return f"Unary({self.op}{self.value!r})"

    def __rich_repr__(self) -> rich.repr.Result:
        yield "op", self.op.value
        yield "value", self.value

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Expression):
            raise TypeError(
                f"Can not compare {self.__class__.__qualname__} and {other.__class__.__qualname__}"
            )
        if not isinstance(other, Unary):
            return False
        return self.value == other.value and self.op == other.op


class Primary(Expression, abc.ABC):
    token_type: ClassVar[type]

    def __init__(self, start: int, end: int) -> None:
        self._start: int = start
        self._end: int = end

    @classmethod
    @abc.abstractmethod
    def from_token(
        cls, token: Token, unit_registry: pint.UnitRegistry
    ) -> Result[Self, ParsingError]: ...

    @override
    def start(self) -> int:
        return self._start

    @override
    def end(self) -> int:
        return self._end

    def __neg__(self) -> Primary:
        return -self


class Float(Primary):
    token_type: ClassVar[type] = FloatToken

    def __init__(self, value: float, start: int, end: int) -> None:
        super().__init__(start, end)
        self._value: float = value

    @override
    @classmethod
    def from_token(
        cls, token: Token, unit_registry: pint.UnitRegistry
    ) -> Result[Self, ParsingError]:
        match token:
            case FloatToken():
                return Ok(cls(token.to_float(), *token.span()))
            case _:
                return Err(UnexpectedTokenError(token, expected="number"))

    @property
    def value(self) -> float:
        return self._value

    @override
    def dimensionality(self) -> Result[pint.util.UnitsContainer, list[EvaluationError]]:
        return Ok(UnitsContainer())

    @override
    def dimensionless(self) -> bool:
        return True

    @override
    def evaluate(self) -> Result[float, list[EvaluationError]]:
        return Ok(self._value)

    @override
    def __str__(self) -> str:
        if self._value.is_integer():
            return str(int(self._value))
        return str(self._value)

    @override
    def __repr__(self) -> str:
        return f"Float({self._value})"

    def __rich_repr__(self) -> rich.repr.Result:
        yield self.value

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, (Expression, float)):
            raise TypeError(
                f"Can not compare {self.__class__.__qualname__} and {other.__class__.__qualname__}"
            )
        match other:
            case Float():
                return self._value == other._value
            case float():
                return self._value == other
            case _:
                return False


class Unit(Primary):
    token_type: ClassVar[type] = UnitToken

    def __init__(
        self, unit: PlainQuantity[float], as_str: str, start: int, end: int
    ) -> None:
        super().__init__(start, end)
        self.unit: PlainQuantity[float] = unit
        self._as_str: str = as_str

    @classmethod
    def try_new(
        cls, unit_token: UnitToken, unit_registry: pint.UnitRegistry
    ) -> Result[Self, UndefinedUnitError]:
        unit = unit_token.token
        unit = currency_code_map.get(unit, unit)
        try:
            unit = unit_registry.Quantity(unit)
        except pint.UndefinedUnitError:
            return Err(UndefinedUnitError(unit_token))
        return Ok(cls(unit, unit_token.token, unit_token.start, unit_token.end))

    @override
    @classmethod
    def from_token(
        cls, token: Token, unit_registry: pint.UnitRegistry
    ) -> Result[Self, ParsingError]:
        match token:
            case UnitToken():
                return cls.try_new(token, unit_registry)
            case _:
                return Err(UnexpectedTokenError(token, expected="number"))

    @override
    def dimensionality(self) -> Result[pint.util.UnitsContainer, list[EvaluationError]]:
        return Ok(self.unit.dimensionality)

    @override
    def dimensionless(self) -> bool:
        return self.unit.dimensionless

    @override
    def evaluate(self) -> Result[PlainQuantity[float], list[EvaluationError]]:
        return Ok(self.unit)

    @override
    def __str__(self) -> str:
        return self._as_str

    @override
    def __repr__(self) -> str:
        return f"Unit({self.unit})"

    def __rich_repr__(self) -> rich.repr.Result:
        yield self._as_str

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Expression):
            raise TypeError(
                f"Can not compare {self.__class__.__qualname__} and {other.__class__.__qualname__}"
            )
        if not isinstance(other, Unit):
            return False
        return self.unit == other.unit  # pyright: ignore [reportReturnType, reportUnknownVariableType]


class Group(Expression):
    def __init__(self, expr: Expression, paren_type: ParenType, start: int, end: int):
        self.paren_type: ParenType = paren_type
        self.expr: Expression = expr
        self._start: int = start
        self._end: int = end

    @override
    def start(self) -> int:
        return self._start

    @override
    def end(self) -> int:
        return self._end

    @override
    def dimensionality(self) -> Result[pint.util.UnitsContainer, list[EvaluationError]]:
        return self.expr.dimensionality()

    @override
    def dimensionless(self) -> bool:
        return self.expr.dimensionless()

    @override
    def evaluate(self) -> Result[PlainQuantity[float] | float, list[EvaluationError]]:
        return self.expr.evaluate()

    @override
    def __str__(self) -> str:
        opening, closing = self.paren_type.to_pair()
        if isinstance(self.expr, Binary) and self.expr.implicit:
            return str(self.expr)
        return f"{opening.value}{self.expr}{closing.value}"

    @override
    def __repr__(self) -> str:
        opening, closing = self.paren_type.to_pair()
        return f"Group({opening.value}{self.expr!r}{closing.value})"

    def __rich_repr__(self) -> rich.repr.Result:
        yield self.expr

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Expression):
            raise TypeError(
                f"Can not compare {self.__class__.__qualname__} and {other.__class__.__qualname__}"
            )
        if isinstance(other, Group):
            return self.expr == other.expr
        return self.expr == other


class Error(Exception):
    def __init__(self, message: str, span: tuple[int, int] | _EOL = EOL):
        super().__init__(message)
        self.span: tuple[int, int] | _EOL = span


class ParsingError(Error):
    pass


class UnexpectedTokenError(ParsingError):
    def __init__(self, token: Token, *, expected: str) -> None:
        super().__init__(f"Expected {expected}, got '{token.token}'.", token.span())


class UnexpectedEolError(ParsingError):
    def __init__(self, expected: str):
        super().__init__(expected)


def _format_expected(expected_token_types: tuple[type[Token], ...]) -> str:
    *expected, last = expected_token_types
    if not expected:
        return last.repr_name()
    if len(expected) == 1:
        first_str = expected[0].repr_name()
        last_str = last.repr_name()
        return f"{first_str} or {last_str}"
    return ", ".join(exp_class.repr_name() for exp_class in expected_token_types)


class UnmatchedParenError(ParsingError):
    def __init__(self, paren_token: ParenToken):
        name = paren_token.paren_type.paren_name()
        super().__init__(f"Unmatched {name}.", paren_token.span())


class EmptyGroupExpression(ParsingError):
    def __init__(self, span: tuple[int, int]) -> None:
        super().__init__("Empty group expression.", span)


class InvalidUnaryError(ParsingError):
    def __init__(self, operator_token: OperatorToken) -> None:
        super().__init__(
            f"Invalid unary operator: {operator_token.token}.", operator_token.span()
        )


class ExpectedPrimaryError(ParsingError):
    def __init__(
        self,
        *,
        message: str | None = None,
        span: tuple[int, int] | _EOL = EOL,
    ) -> None:
        if message is None:
            message = "Expected expression."
        super().__init__(message, span)


class UnexpectedPrimaryError(ParsingError):
    def __init__(self, token: Token):
        super().__init__(f"Expected expression, got: {token.token}.", token.span())


class UndefinedUnitError(ParsingError):
    def __init__(self, unit_token: UnitToken) -> None:
        super().__init__(f'Invalid unit "{unit_token.token}"', unit_token.span())


# Dimensionality errors should be caught during parsing
class DimensionalityError(ParsingError):
    def __init__(self, left: Expression, op: OperatorType, right: Expression) -> None:
        start = left.start()
        end = right.end()
        super().__init__(
            f"Invalid operation '{op.value}' for expressions with differing dimensions ({left.dimensionality()} {op.value} {right.dimensionality()}).",
            span=(start, end),
        )


# Evaluation errors


class EvaluationError(Error):
    pass


class DivisionByZeroError(ParsingError, EvaluationError):
    def __init__(self, expression: Expression) -> None:
        super().__init__(
            f"Tried dividing by zero (Expression '{expression}' evaluates to 0).",
            expression.span(),
        )


def format_errors(errors: Sequence[Error], input_len: int) -> str:
    """
    Formats a list of errors (from parsing or evaluating) into "error lines" to be added to the output embed.

    Error lines consists of padding, ^ characters, padding, and finally the message of the error.

    Examples of error lines.
    ------------------------
    ```
    "    ^^^         Division by zero (Expression: ..)"
    ```

    ```
    "          ^ Expected expression."
    ```
    """
    error_lines: list[str] = []
    if any(isinstance(e.span, _EOL) for e in errors):
        # Accounts for extra padding to show errors at the end of input (expected expressions and so on).
        line_length = input_len + 3
    else:
        line_length = input_len + 1

    for error in errors[:5]:
        if isinstance(error.span, _EOL):
            start, end = input_len + 1, input_len + 2
        else:
            start, end = error.span
        line = " " * start
        line += "^" * (end - start)
        line += " " * (line_length - end)
        line += str(error)
        error_lines.append(line)
    if len(errors) > 5:
        leftover = len(errors) - 5
        error_lines.append(" " * line_length + f"And {leftover} more errors.")
    return "\n".join(error_lines)


class ParserMode(enum.Enum):
    Adaptive = "adaptive"
    Strict = "strict"


class Parser:
    def __init__(
        self, unit_registry: pint.UnitRegistry, mode: ParserMode = ParserMode.Adaptive
    ) -> None:
        self.unit_registry: pint.UnitRegistry = unit_registry
        self._mode: ParserMode = mode
        self._token: Token | None = None
        self._previous_token: Token | None = None

    @staticmethod
    def preprocess_input(input: str) -> str:
        input = input.replace('"', "in")
        # '' Should have priority as inch, instead of making it `ft ft`
        input = input.replace("''", "in")
        input = input.replace("'", "ft")

        input = input.replace(" per ", " / ")

        # Swap any substring similar to `6 foot 3` to `6 foot 3 inch`
        input = re.sub(
            r"^(\d+(\.\d+)? *(foot|ft) *\d+(\.\d+)?)$",
            lambda m: m.group(0) + " inch",
            input,
        )
        return input

    def parse(self, input: str) -> Result[Expression, list[ParsingError]]:
        """
        Try to parse the given input expression.

        Errors
        ------
        - List of `ParsingError` for issues when parsing.
        """
        input = self.preprocess_input(input)
        tokens = list(tokenize(input))
        result = self._parse_expr(deque(tokens))
        return result

    def _expect_token[T: Token](
        self, tokens: deque[Token], expected: tuple[type[T], ...]
    ) -> Result[T, UnexpectedTokenError | UnexpectedEolError]:
        if not tokens:
            expected_str = _format_expected(expected)
            return Err(UnexpectedEolError(expected=expected_str))
        token = tokens[0]
        if not isinstance(token, expected):
            expected_str = _format_expected(expected)
            return Err(UnexpectedTokenError(token, expected=expected_str))
        return Ok(token)

    def _eat_token[T: Token](
        self, tokens: deque[Token], expected: tuple[type[T], ...]
    ) -> Result[T, UnexpectedTokenError | UnexpectedEolError]:
        token_res = self._expect_token(tokens, expected)
        if isinstance(token_res, Err):
            return token_res
        _ = tokens.popleft()
        token = token_res.ok()
        self._previous_token = self._token
        self._token = token
        return token_res

    def _expect_two[T1: Token, T2: Token](
        self,
        tokens: deque[Token],
        expect_first: tuple[type[T1], ...],
        expect_second: tuple[type[T2], ...],
    ) -> Result[tuple[T1, T2], UnexpectedTokenError | UnexpectedEolError]:
        first_res = self._expect_token(tokens, expect_first)
        if isinstance(first_res, Err):
            return first_res
        first = first_res.ok()

        self._bump(tokens)
        second_res = self._expect_token(tokens, expect_second)
        tokens.appendleft(first)
        if isinstance(second_res, Err):
            return second_res
        second = second_res.ok()
        return Ok((first, second))

    def _bump(self, tokens: deque[Token]) -> None:
        token = tokens.popleft()
        self._previous_token = self._token
        self._token = token

    def _parse_expr(
        self,
        tokens: deque[Token],
    ) -> Result[Expression, list[ParsingError]]:
        return self._parse_sum(tokens)

    def _parse_binary(
        self,
        tokens: deque[Token],
        ops: tuple[OperatorType, ...],
    ) -> Result[Expression, list[ParsingError]]:
        """
        A generic algorithm for parsing binary operations.

        The expression gets parsed in the following way:
        1. Decide what the term is.
            - If we're parsing a sum, we look for unary operations (see `_parse_unary`).
                - This way `-3 + 4` doesn't turn into `-(3 + 4)`, but we guarantee multiplication and exponentiation have higher precedence.
            - If we're parsing factors, look for smaller exponent expressions.
            - If we're parsing an exponentiation, look for "primary" terms (see `_parse_primary`).
        2. Parse one term (the starting left term).
        3. Repeatedly pop an operator and try to parse the `right` term. Then construct a Binary with the current terms.

        Errors
        ------
        - Any errors propagated from parsing primary terms in `_parse_primary`.

        - Errors get reported for all terms, hopefully this makes it easier to debug and use.
            - e.g. "(1 / 0) + (2 / 0)" will report errors for both parenthesis.
        """

        error_group: list[ParsingError] = []

        match ops[0]:
            case OperatorType.ADD | OperatorType.SUB:
                parse_term = self._parse_unary
            case OperatorType.MUL | OperatorType.DIV:
                parse_term = self._parse_exp
            case OperatorType.EXP:
                match self._mode:
                    case ParserMode.Adaptive:
                        parse_term = self._parse_primary
                    case ParserMode.Strict:
                        parse_term = self._parse_primary_single

        term = parse_term(tokens)
        if isinstance(term, Err):
            error_group.extend(term.err())

        while tokens:
            token_res = self._expect_token(tokens, (Token,))
            if isinstance(token_res, Err):
                error_group.append(token_res.err())
                continue
            token = token_res.ok()

            op_type = None
            if isinstance(token, UnknownToken):
                expected = "operator or group expression"
                error_group.append(UnexpectedTokenError(token, expected=expected))
                self._bump(tokens)
            elif isinstance(token, OperatorToken):
                if token.op_type not in ops:
                    break
                op_type = token.op_type
                self._bump(tokens)
            # Implicit multiplication
            elif (
                OperatorType.MUL in ops
                or OperatorType.EXP in ops
                and self._mode == ParserMode.Adaptive
            ):
                if isinstance(token, FloatToken) and isinstance(
                    self._token, FloatToken
                ):
                    message = "Expected operator or unit between numbers."
                    start = self._token.end
                    end = token.start
                    error_group.append(
                        ExpectedPrimaryError(message=message, span=(start, end))
                    )
                    self._bump(tokens)
                    continue
                op_type = OperatorType.MUL
            else:
                break

            right = parse_term(tokens)
            if isinstance(right, Err):
                error_group.extend(right.err())

            elif op_type is not None:
                right_val = right.ok()
                if (
                    isinstance(right_val, Float)
                    and right_val.value == 0
                    and op_type == OperatorType.DIV
                ):
                    error_group.append(DivisionByZeroError(right_val))
                elif isinstance(term, Ok):
                    match Binary.try_new(term.ok(), op_type, right_val):
                        case Err(err) if isinstance(err, DimensionalityError):
                            error_group.append(err)
                        case res:
                            term = Ok(
                                res.expect(
                                    "Can not be DivisionByZero because we check in the if above"
                                )
                            )

        if error_group:
            return Err(error_group)
        return term

    def _parse_sum(
        self,
        tokens: deque[Token],
    ) -> Result[Expression, list[ParsingError]]:
        return self._parse_binary(tokens, (OperatorType.ADD, OperatorType.SUB))

    def _parse_mul(
        self,
        tokens: deque[Token],
    ) -> Result[Expression, list[ParsingError]]:
        return self._parse_binary(tokens, (OperatorType.MUL, OperatorType.DIV))

    def _parse_exp(
        self,
        tokens: deque[Token],
    ) -> Result[Expression, list[ParsingError]]:
        return self._parse_binary(tokens, (OperatorType.EXP,))

    def _parse_unary(
        self,
        tokens: deque[Token],
    ) -> Result[Expression, list[ParsingError]]:
        """
        Parse a sequence of unary operations, the tree is created from the innermost operation.

        Example
        -------
        - `+-3` turns into `Unary(ADD, Unary(SUB, Float(3)))`.

        Errors
        ------
        - `InvalidUnaryError`
            - Any operator not found in the unary operator map `_UNARY_OP_MAP` is considered invalid.
        - Any errors propagated from parsing higher precedence terms, see `_parse_mul` and `_parse_exp`.
        """
        op_list: list[OperatorToken] = []
        while tokens:
            token_res = self._expect_token(tokens, (Token,))
            if isinstance(token_res, Err):
                return Err([token_res.err()])
            token = token_res.ok()

            if isinstance(token, UnknownToken):
                self._bump(tokens)
                return Err([UnexpectedTokenError(token, expected="expression")])
            if not isinstance(token, OperatorToken):
                value = self._parse_mul(tokens)
                if isinstance(value, Err):
                    return value
                break
            if token.op_type not in _UNARY_OP_MAP:
                return Err([InvalidUnaryError(token)])
            self._bump(tokens)
            op_list.append(token)
        else:
            return Err([ExpectedPrimaryError()])

        if not op_list:
            return value

        value = value.unwrap()
        while op_list:
            op = op_list.pop()
            value = Unary(op.op_type, value, op.start)
        return Ok(value)

    def _parse_primary(
        self,
        tokens: deque[Token],
    ) -> Result[Expression, list[ParsingError]]:
        """
        Parses a:
        - `Group`: any expression in parenthesis, brackets or braces gets parsed recursively.
        - `Float`: a floating point number.
        - `Unit`: a string/identifier, units.
        - "Primary chain": Series of Floats and Units which get parsed with implicit binary operations.
            - See `_parse_primary_chain` for details.

        Errors
        ------
        - `ExpectedPrimaryError`
            - We reached the end of the token stream, but we're expecting a primary or a group term.
            - Returned from `_parse_primary_chain` in some cases.
        - `UnmatchedParenError`
            - See `_parse_group`.
        - `UnexpectedPrimaryError`, `InvalidUnitError`
            - See `_parse_primary_chain`.
        """
        if not tokens:
            return Err([ExpectedPrimaryError()])

        token_res = self._eat_token(tokens, (ParenToken,))
        if isinstance(token_res, Ok):
            return self._parse_group(tokens, token_res.ok())
        return self._parse_primary_chain(tokens)

    def _parse_primary_single(
        self, tokens: deque[Token]
    ) -> Result[Primary | Group, list[ParsingError]]:
        if not tokens:
            return Err([ExpectedPrimaryError()])
        token_res = self._eat_token(tokens, (ParenToken, FloatToken, UnitToken))
        if isinstance(token_res, Err):
            return Err([token_res.err()])
        token = token_res.ok()

        if isinstance(token, ParenToken):
            return self._parse_group(tokens, token)
        elif isinstance(token, FloatToken):
            return Ok(Float(token.to_float(), *token.span()))
        else:
            res = Unit.from_token(token, self.unit_registry)
            if isinstance(res, Ok):
                return res
            return Err([res.err()])

    def _parse_group(
        self,
        tokens: deque[Token],
        opening_pair: ParenToken,
    ) -> Result[Group, list[ParsingError]]:
        """
        Parses a sequence of tokens surrounded by Paren tokens on the same level, handling nested groups as expected.
        e.g.
        ((5 + 3) + 7)
        Gets turned into one big Group expression, with a smaller one inside.

        Errors
        ------
        - Any error propagated from the inner expression.
        - `UnmatchedParenError`
            - Returned when the first paren is not an opening one, or when the opening paren isn't closed.
        """
        if not opening_pair.paren_type.is_opening():
            return Err([UnmatchedParenError(opening_pair)])

        group_tokens: deque[Token] = deque()
        pairs_open = 1
        while tokens:
            token_res = self._eat_token(tokens, (Token,))
            if isinstance(token_res, Err):
                return Err([token_res.err()])
            token = token_res.ok()

            if isinstance(token, ParenToken):
                if token.paren_type == opening_pair.paren_type:
                    pairs_open += 1
                elif token.paren_type.is_pair(opening_pair.paren_type):
                    pairs_open -= 1
            if pairs_open == 0:
                break
            group_tokens.append(token)
        else:
            return Err([UnmatchedParenError(opening_pair)])

        closing_pair = token
        if not group_tokens:
            start = opening_pair.start
            end = closing_pair.end
            if start == end:
                end += 1
            return Err([EmptyGroupExpression(span=(start, end))])

        # Since groups get parsed without any context of  the outer expression,
        # they can raise errors EOL errors even when it's not actually the end of the expression.
        # e.g.
        # `(9 / ) + (4 * )`
        #      ^        ^ No tokens left after the operators so they report EOL
        # We solve this by changing every EOL to a span between the last token and paren
        last_group_token = group_tokens[-1]
        expr = self._parse_expr(group_tokens)
        if isinstance(expr, Err):
            errors = expr.err()
            start = last_group_token.end
            end = closing_pair.start
            if end == start:
                end += 1
            for err in errors:
                if err.span == EOL:
                    err.span = (start, end)
            return expr

        return Ok(
            Group(
                expr.unwrap(),
                opening_pair.paren_type,
                opening_pair.start,
                closing_pair.end,
            )
        )

    def _parse_primary_chain(
        self,
        tokens: deque[Token],
    ) -> Result[Binary | Primary | Group, list[ParsingError]]:
        # TODO: DOCS.
        # TODO: this code is fucking disgusting.

        token_res = self._expect_token(tokens, (FloatToken, UnitToken))
        if isinstance(token_res, Err):
            return Err([token_res.err()])
        token = token_res.ok()

        error_group: list[ParsingError] = []
        previous_number_error = False
        previous_unit_error = False
        # Any series of the same error gets ignored, because too many errors will be a wall of text in discord.

        subexpressions: deque[Binary | Primary | Group] = deque()
        curr_subexpr: Float | Unit | Binary | None = None
        previous_unit: Unit | Binary | None = None

        while tokens:
            token_res = self._expect_token(tokens, (FloatToken, UnitToken))
            if isinstance(token_res, Err):
                break
            token = token_res.ok()

            if isinstance(token, FloatToken):
                number_res = self._parse_primary_expression(Float, tokens)
                if isinstance(number_res, Err):
                    error_group.extend(number_res.err())
                    curr_subexpr = None
                else:
                    if curr_subexpr is not None:
                        subexpressions.append(curr_subexpr)
                    curr_subexpr = number_res.ok()

                if isinstance(self._previous_token, FloatToken):
                    if not previous_number_error:
                        message = "Expected operator or unit between numbers."
                        start = self._previous_token.end
                        end = token.start
                        error_group.append(
                            ExpectedPrimaryError(message=message, span=(start, end))
                        )
                    previous_number_error = True
                    self._previous_token = token
                    continue

            else:
                unit_res = self._parse_primary_expression(Unit, tokens)
                if isinstance(unit_res, Err):
                    error_group.extend(unit_res.err())
                    curr_subexpr = None
                    previous_unit = None
                    continue
                unit = unit_res.ok()

                if (
                    isinstance(self._previous_token, UnitToken)
                    and previous_unit is not None
                    and previous_unit.dimensionality() == unit.dimensionality()
                ):
                    if not previous_unit_error:
                        message = (
                            "Expected a number between units of same dimensionality."
                        )
                        start = previous_unit.end()
                        end = unit.start()
                        error_group.append(
                            ExpectedPrimaryError(message=message, span=(start, end))
                        )
                    previous_unit_error = True
                    previous_unit = unit
                    continue

                if curr_subexpr is None:
                    curr_subexpr = unit
                else:
                    curr_subexpr = Binary(
                        curr_subexpr, OperatorType.MUL, unit, implicit=True
                    )

                previous_unit = unit

            previous_number_error = False
            previous_unit_error = False

        if curr_subexpr is not None:
            subexpressions.append(curr_subexpr)

        if error_group:
            return Err(error_group)

        while len(subexpressions) > 1:
            left = subexpressions.popleft()
            right = subexpressions.popleft()
            if left.dimensionality() == right.dimensionality():
                op = OperatorType.ADD
            else:
                op = OperatorType.MUL
            new_expr = Binary.try_new(left, op, right, implicit=True).unwrap()
            subexpressions.appendleft(new_expr)
        return Ok(subexpressions[0])

    @overload
    def _parse_primary_expression(
        self,
        primary: type[Float],
        tokens: deque[Token],
        exp: bool = False,
    ) -> Result[Float | Binary, list[ParsingError]]: ...

    @overload
    def _parse_primary_expression(
        self,
        primary: type[Unit],
        tokens: deque[Token],
        exp: bool = False,
    ) -> Result[Unit | Binary, list[ParsingError]]: ...

    def _parse_primary_expression(
        self,
        primary: type[Float | Unit],
        tokens: deque[Token],
        exp: bool = False,
    ) -> Result[Float | Unit | Binary, list[ParsingError]]:
        """
        Parses simple or complex float or unit expressions, such as "1", "1/2", "N / m**2", or "1 / 4**(2+3)".

        NOTE: implicit multiplication of units is not handled here,
        the input "N m" only returns the Unit "N", but "m" stays in `tokens`.

        Errors
        ------
        - `UndefinedUnitError`
            - All units which aren't defined in the registry are reported.
        - `ExpectedPrimaryError`
            - Returned when we run into a unit as an exponent. This would raise a pint.DimensionalityError when trying to evalute.
        - `DivisionByZeroError`
            - Returned when dividing by 0.
            - NOTE: the right operand must be exactly 0, it can not be e.g. "x / (1-1)."
        """
        error_group: list[ParsingError] = []

        if exp:
            op_res = self._eat_token(tokens, (FloatToken, UnitToken))
        else:
            op_res = self._expect_token(tokens, (FloatToken, UnitToken))
        if isinstance(op_res, Err):
            return Err([op_res.err()])
        op = op_res.ok()

        assert isinstance(op, primary.token_type)
        token_type = type(op)

        if exp:
            ops = (OperatorType.EXP,)
            right_token = primary.from_token(op, self.unit_registry)
            if isinstance(right_token, Err):
                error_group.append(right_token.err())
                # Type hint to avoid LSP complaints because `list` is invariant
                errors: list[ParsingError] = [right_token.err()]
                term = Err(errors)
            else:
                term = right_token
        else:
            ops = (OperatorType.DIV,)
            term = self._parse_primary_expression(primary, tokens, exp=True)
            if isinstance(term, Err):
                error_group.extend(term.err())

        while len(tokens) > 1:
            op_right_res = self._expect_two(
                tokens, (OperatorToken,), (FloatToken, UnitToken, ParenToken)
            )
            if isinstance(op_right_res, Err):
                break
            op, right_token = op_right_res.ok()
            if op.op_type not in ops:
                break
            if exp:
                self._bump(tokens)
                self._bump(tokens)
                if isinstance(right_token, UnitToken):
                    unit = Unit.try_new(right_token, self.unit_registry)
                    if isinstance(unit, Err):
                        error_group.append(UndefinedUnitError(right_token))
                        continue
                    unit = unit.ok()
                    if unit.dimensionless():
                        right = unit
                    else:
                        message = f"Expected a number or dimensionless group as an exponent, got unit '{right_token.token}'."
                        error_group.append(
                            ExpectedPrimaryError(
                                message=message, span=right_token.span()
                            )
                        )
                        continue
                elif isinstance(right_token, FloatToken):
                    right = Float(right_token.to_float(), *right_token.span())
                else:
                    right_res = self._parse_group(tokens, right_token)
                    if isinstance(right_res, Err):
                        error_group.extend(right_res.err())
                        continue
                    right = right_res.ok()
                    if not right.dimensionless():
                        message = f"Expected a number as an exponent, got an expression with dimension '{right.dimensionality()}'."
                        error_group.append(
                            ExpectedPrimaryError(
                                message=message, span=right_token.span()
                            )
                        )
            else:
                if not isinstance(right_token, token_type):
                    break
                self._bump(tokens)
                right_res = self._parse_primary_expression(primary, tokens, exp=True)
                if isinstance(right_res, Err):
                    error_group.extend(right_res.err())
                    continue
                right = right_res.ok()

            if (
                isinstance(right, Float)
                and right.value == 0
                and op.op_type == OperatorType.DIV
            ):
                error_group.append(DivisionByZeroError(right))
            elif isinstance(term, Ok):
                term = Ok(
                    Binary.try_new(term.ok(), op.op_type, right).expect(
                        "This could only fail if it was an exponentation with a unit (not constant), or division by zero, both of which we check for above"
                    )
                )

        if error_group:
            return Err(error_group)

        # if isinstance(term, Ok):
        #     print(primary, type(term.ok()))
        return term
