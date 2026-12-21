s = SystemExit(3)
assert type(s) is SystemExit and s.args == (3,)
assert isinstance(s, BaseException) and not isinstance(s, Exception)
class MyExit(SystemExit): pass
m = MyExit("bye")
assert type(m) is MyExit and m.args == ("bye",)
try:
    raise MyExit(1)
except SystemExit as e:
    assert type(e) is MyExit
assert ImportError("a", name="b").name == "b"
i = ImportError("a")
assert i.args == ("a",)
class I(ImportError): pass
j = I("m", name="foo")
assert type(j) is I and j.name == "foo" and j.args == ("m",)
try:
    import does_not_exist_xyz
except ImportError as e:
    assert type(e) is ModuleNotFoundError
