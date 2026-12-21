module;
#include "core.hpp"
#include <cstdint>

module py.runtime;
import py.types;


namespace py {

PyResult<PyObject *> ImportError::__new__(const PyType *type, PyTuple *args, PyDict *kwargs)
{
	auto result = ImportError::create(const_cast<PyType *>(type), args);
	if (result.is_err()) { return Err(result.unwrap_err()); }
	if (kwargs) {
		if (auto it = kwargs->map().find(String{ "name" }); it != kwargs->map().end()) {
			result.unwrap()->m_name = PyObject::from(it->second).unwrap();
		}
	}
	return Ok(static_cast<PyObject *>(result.unwrap()));
}

PyResult<int32_t> ImportError::__init__(PyTuple *args, PyDict *kwargs)
{
	m_args = args;
	if (kwargs) {
		if (auto it = kwargs->map().find(String{ "name" }); it != kwargs->map().end()) {
			m_name = PyObject::from(it->second).unwrap();
		}
	}
	return Ok(1);
}

PyType *ImportError::class_type()
{
	ASSERT(types::import_error());
	return types::import_error();
}

void ImportError::visit_graph(Visitor &visitor)
{
	Exception::visit_graph(visitor);
	if (m_name) visitor.visit(*m_name);
}

std::unique_ptr<TypePrototype> ImportError::register_type()
{
	return std::move(klass<ImportError>(python_name, Exception::class_type())
			.attr("name", &ImportError::m_name)
			.type);
}

}// namespace py
