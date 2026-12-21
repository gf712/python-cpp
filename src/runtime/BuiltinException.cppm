module;
#include "memory/allocate.hpp"

export module py.runtime:builtin_exception;
import :baseexception;
import :object;
import std;

export namespace py {
class PyDict;
class PyTuple;
class PyType;

// The Python-visible name of a builtin exception, as a template argument.
// Taking it as a template argument rather than a static member means a
// subclass cannot silently inherit its base's name.
template<std::size_t N> struct ExceptionName
{
	char value[N]{};

	consteval ExceptionName(const char (&name)[N]) { std::ranges::copy(name, value); }

	constexpr std::string_view view() const { return { value, N - 1 }; }
};

namespace detail {
	PyTuple *exception_message_args(std::string &&message);
	PyResult<PyObject *> allocate_exception(PyType *type);
}// namespace detail

// CRTP base for builtin exceptions that need their own C++ class, usually
// because they carry extra state. It provides everything that is otherwise
// copied between exception files: allocation, __new__, static_type and the
// type factory.
//
//   class SystemExit final
//       : public BuiltinException<SystemExit, BaseException, "SystemExit">
//   {
//       friend class py::detail::Allocator;
//       using BuiltinException::BuiltinException;
//     public:
//       static PyType *class_type();   // { return types::system_exit(); }
//   };
//
// A derived class must declare class_type(); this base deletes it, so a
// missing declaration is a compile error rather than a silent use of the
// base exception's type. To add properties or attributes, a derived class
// declares its own `static std::unique_ptr<TypePrototype> register_type()`
// and builds the prototype with klass<Derived>.
template<typename Derived, typename Base, ExceptionName Name> class BuiltinException : public Base
{
  protected:
	using Base::Base;

	BuiltinException(PyType *type) : Base(type, nullptr) {}

  public:
	static constexpr std::string_view python_name = Name.view();

	static PyType *class_type() = delete;

	static PyResult<Derived *> create(PyType *type, PyTuple *args)
	{
		auto obj = detail::allocate_exception(type);
		if (obj.is_err()) { return Err(obj.unwrap_err()); }
		auto *result = static_cast<Derived *>(obj.unwrap());
		result->m_args = args;
		return Ok(result);
	}

	static PyResult<Derived *> create(PyTuple *args) { return create(Derived::class_type(), args); }

	static BaseException *with_message(std::string message)
	{
		auto result = create(detail::exception_message_args(std::move(message)));
		if (result.is_err()) { return result.unwrap_err(); }
		return result.unwrap();
	}

	static PyResult<PyObject *> __new__(const PyType *type, PyTuple *args, PyDict *)
	{
		return create(const_cast<PyType *>(type), args);
	}

	PyType *static_type() const override { return Derived::class_type(); }

	static std::unique_ptr<TypePrototype> register_type()
	{
		return TypePrototype::create<Derived>(python_name, Base::class_type());
	}

	static std::function<std::unique_ptr<TypePrototype>()> type_factory()
	{
		return [] {
			static std::once_flag flag;
			static std::unique_ptr<TypePrototype> type = nullptr;
			std::call_once(flag, [] { type = Derived::register_type(); });
			return std::move(type);
		};
	}
};

}// namespace py
