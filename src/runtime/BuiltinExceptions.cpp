module;
#include "core.hpp"

module py.runtime;
import py.types;


namespace py {

#define PY_EXCEPTION(Cpp, snake, Base)                                               \
	PyType *Cpp::class_type()                                                        \
	{                                                                                \
		ASSERT(types::snake());                                                      \
		return types::snake();                                                       \
	}                                                                                \
                                                                                     \
	template<> Cpp *as(PyObject *obj)                                                \
	{                                                                                \
		if (obj->type() == types::snake()) { return static_cast<Cpp *>(obj); }       \
		return nullptr;                                                              \
	}                                                                                \
                                                                                     \
	template<> const Cpp *as(const PyObject *obj)                                    \
	{                                                                                \
		if (obj->type() == types::snake()) { return static_cast<const Cpp *>(obj); } \
		return nullptr;                                                              \
	}
#include "runtime/exceptions.def"
#undef PY_EXCEPTION

}// namespace py
