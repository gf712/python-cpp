# Every builtin exception generated from src/runtime/exceptions.def, with its
# CPython base class.
# Built in chunks: a module-level list literal of 31+ tuples exhausts the
# registers and fails to compile (see mlir-codegen-review.md §1.5).
generated = []
generated += [
    (KeyboardInterrupt, BaseException),
    (GeneratorExit, BaseException),
    (StopAsyncIteration, Exception),
    (ArithmeticError, Exception),
    (FloatingPointError, ArithmeticError),
    (OverflowError, ArithmeticError),
    (ZeroDivisionError, ArithmeticError),
    (AssertionError, Exception),
    (AttributeError, Exception),
    (BufferError, Exception),
    (EOFError, Exception),
    (LookupError, Exception),
    (IndexError, LookupError),
    (KeyError, LookupError),
    (NameError, Exception),
    (UnboundLocalError, NameError),
    (OSError, Exception),
    (ChildProcessError, OSError),
    (ConnectionError, OSError),
    (BrokenPipeError, ConnectionError),
]
generated += [
    (ConnectionAbortedError, ConnectionError),
    (ConnectionRefusedError, ConnectionError),
    (ConnectionResetError, ConnectionError),
    (FileExistsError, OSError),
    (FileNotFoundError, OSError),
    (InterruptedError, OSError),
    (IsADirectoryError, OSError),
    (NotADirectoryError, OSError),
    (PermissionError, OSError),
    (ProcessLookupError, OSError),
    (TimeoutError, OSError),
    (ReferenceError, Exception),
    (RuntimeError, Exception),
    (NotImplementedError, RuntimeError),
    (RecursionError, RuntimeError),
    (IndentationError, SyntaxError),
    (TabError, IndentationError),
    (SystemError, Exception),
    (TypeError, Exception),
    (ValueError, Exception),
]
generated += [
    (UnicodeError, ValueError),
    (Warning, Exception),
    (DeprecationWarning, Warning),
    (PendingDeprecationWarning, Warning),
    (RuntimeWarning, Warning),
    (SyntaxWarning, Warning),
    (UserWarning, Warning),
    (FutureWarning, Warning),
    (ImportWarning, Warning),
    (UnicodeWarning, Warning),
    (BytesWarning, Warning),
    (ResourceWarning, Warning),
]

for exc_type, base in generated:
    assert exc_type.__bases__ == (base,), exc_type
    assert exc_type.__mro__[-2:] == (BaseException, object), exc_type

    e = exc_type("message")
    assert type(e) is exc_type, exc_type
    assert e.args == ("message",), exc_type
    assert isinstance(e, base), exc_type

    class Sub(exc_type):
        pass

    s = Sub("sub")
    assert type(s) is Sub, exc_type
    assert s.args == ("sub",), exc_type

    try:
        raise Sub("raised")
    except base as caught:
        assert type(caught) is Sub, exc_type

# Exceptions raised from C++ go through the generated helpers.
try:
    [][1]
except LookupError as e:
    assert type(e) is IndexError

try:
    1 + "a"
except TypeError as e:
    assert type(e) is TypeError

try:
    chr(-1)
except ValueError as e:
    assert type(e) is ValueError

try:
    object().missing
except AttributeError as e:
    assert type(e) is AttributeError


def unbound():
    value = x
    x = 1


try:
    unbound()
except NameError as e:
    assert type(e) is UnboundLocalError


# SyntaxError keeps its own state; its generated subclasses inherit it.
e = IndentationError("bad indent", ("f.py", 3, 5, "  x = 1\n"))
assert type(e) is IndentationError
assert e.msg == "bad indent" and e.filename == "f.py" and e.lineno == 3 and e.offset == 5
assert str(e) == "bad indent (f.py, line 3)"

t = TabError("tabs")
assert isinstance(t, IndentationError) and isinstance(t, SyntaxError)
assert t.msg == "tabs" and t.lineno is None


class MySyntaxError(SyntaxError):
    pass


m = MySyntaxError("custom", ("g.py", 1, 1, "x"))
assert type(m) is MySyntaxError and m.filename == "g.py"

try:
    SyntaxError("x", kw=1)
    assert False
except TypeError:
    pass

# BaseException subclasses are not caught by `except Exception`.
for exc_type in (KeyboardInterrupt, GeneratorExit, SystemExit):
    try:
        try:
            raise exc_type()
        except Exception:
            assert False, exc_type
    except BaseException as e:
        assert type(e) is exc_type
