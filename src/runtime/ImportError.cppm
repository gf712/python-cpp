module;
#include "core.hpp"
#include "memory/allocate.hpp"

export module py.runtime:import_error;
import :builtin_exception;
import :exception;
import :object;
import std;

export namespace py {
class PyDict;
class PyTuple;
class PyType;

class ImportError : public BuiltinException<ImportError, Exception, "ImportError">
{
	friend class py::detail::Allocator;

  public:
	PyObject *m_name{ nullptr };

  protected:
	using BuiltinException::BuiltinException;

  public:
	static PyResult<PyObject *> __new__(const PyType *type, PyTuple *args, PyDict *kwargs);
	PyResult<std::int32_t> __init__(PyTuple *args, PyDict *kwargs);

	static std::unique_ptr<TypePrototype> register_type();

	static PyType *class_type();

	void visit_graph(Visitor &) override;
};

template<typename... Args>
inline BaseException *import_error(const std::string &message, Args &&...args)
{
	return ImportError::with_message(std::vformat(message, std::make_format_args(args...)));
}

}// namespace py
