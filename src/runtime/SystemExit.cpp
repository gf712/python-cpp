module;
#include "core.hpp"

module py.runtime;
import py.types;


namespace py {

PyType *SystemExit::class_type()
{
	ASSERT(types::system_exit());
	return types::system_exit();
}

}// namespace py
