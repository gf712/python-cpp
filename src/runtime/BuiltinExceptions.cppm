module;
#include "memory/allocate.hpp"

export module py.runtime:builtin_exceptions;
import :baseexception;
import :builtin_exception;
import :exception;
import :object;
import :syntax_error;
import std;

export namespace py {
class PyType;

#define PY_EXCEPTION(Cpp, snake, Base)                                                   \
	class Cpp : public BuiltinException<Cpp, Base, #Cpp>                                 \
	{                                                                                    \
		friend class py::detail::Allocator;                                              \
                                                                                         \
	  protected:                                                                         \
		using BuiltinException::BuiltinException;                                        \
                                                                                         \
	  public:                                                                            \
		static PyType *class_type();                                                     \
	};                                                                                   \
                                                                                         \
	template<> Cpp *as(PyObject *obj);                                                   \
	template<> const Cpp *as(const PyObject *obj);                                       \
                                                                                         \
	template<typename... Args>                                                           \
	inline BaseException *snake(const std::string &message, Args &&...args)              \
	{                                                                                    \
		return Cpp::with_message(std::vformat(message, std::make_format_args(args...))); \
	}
#include "runtime/exceptions.def"
#undef PY_EXCEPTION

}// namespace py
