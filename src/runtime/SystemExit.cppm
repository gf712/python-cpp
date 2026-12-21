module;
#include "memory/allocate.hpp"

export module py.runtime:system_exit;
import :baseexception;
import :builtin_exception;
import std;

export namespace py {
class PyType;

class SystemExit final : public BuiltinException<SystemExit, BaseException, "SystemExit">
{
	friend class py::detail::Allocator;
	using BuiltinException::BuiltinException;

  public:
	static PyType *class_type();
};

template<typename... Args>
inline BaseException *system_exit(const std::string &message, Args &&...args)
{
	return SystemExit::with_message(std::vformat(message, std::make_format_args(args...)));
}

}// namespace py
