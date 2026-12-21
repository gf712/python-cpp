module;
#include "core.hpp"
#include "memory/allocate.hpp"

export module py.runtime:syntax_error;
import :baseexception;
import :builtin_exception;
import :dict;
import :exception;
import :object;
import :string;
import :tuple;
import :value;
import py.memory;
import std;

export namespace py {
class PyType;

// Where a syntax error happened, in CPython's (filename, lineno, offset, text)
// order -- the same order as the info tuple accepted by `SyntaxError(msg, info)`.
// `lineno` and `offset` are 1-based, and `offset` indexes into `text` (the source
// line), not into the file.
struct SyntaxErrorLocation
{
	std::string filename;
	std::size_t lineno;
	std::size_t offset;
	std::string text;
};

class SyntaxError : public BuiltinException<SyntaxError, Exception, "SyntaxError">
{
	friend class py::detail::Allocator;
	friend BaseException *syntax_error(std::string);
	friend BaseException *syntax_error(std::string, SyntaxErrorLocation);

  public:
	PyObject *m_msg;
	PyObject *m_filename;
	PyObject *m_text;
	PyObject *m_lineno;
	PyObject *m_offset;

  protected:
	SyntaxError(PyType *type);
	SyntaxError(PyType *type, PyTuple *args);

  private:
	static SyntaxError *create(std::string message);

	static SyntaxError *create(std::string message, SyntaxErrorLocation location);

  public:
	using BuiltinException::create;

	static PyResult<PyObject *> __new__(const PyType *type, PyTuple *args, PyDict *kwargs);

	PyResult<std::int32_t> __init__(PyTuple *args, PyDict *kwargs);

	PyResult<PyObject *> __str__() const;

	static std::unique_ptr<TypePrototype> register_type();

	static PyType *class_type();

	std::string format_exception_only() const override;

	void visit_graph(Visitor &) override;
};

inline BaseException *syntax_error(std::string message)
{
	return SyntaxError::create(std::move(message));
}

inline BaseException *syntax_error(std::string message, SyntaxErrorLocation location)
{
	return SyntaxError::create(std::move(message), std::move(location));
}

}// namespace py
