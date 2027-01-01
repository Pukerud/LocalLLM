// Offline CPython experiment: build the GEN/BGEN token field in one ASCII buffer.
// No Python callbacks or borrowed references across GIL releases. An unsupported
// input returns None so the caller runs the original conversion, never a partial line.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <charconv>
#include <cstring>

#ifdef Py_GIL_DISABLED
#error The borrowed list references require the CPython GIL
#endif

static PyObject* render(PyObject* head, PyObject* tokens) {
    if (head && (!PyUnicode_CheckExact(head) || !PyUnicode_IS_COMPACT_ASCII(head) ||
                 PyUnicode_GET_LENGTH(head) > 65536)) Py_RETURN_NONE;
    const Py_ssize_t prefix = head ? PyUnicode_GET_LENGTH(head) + 1 : 0;
    if (!PyList_CheckExact(tokens)) Py_RETURN_NONE;
    const Py_ssize_t n = PyList_GET_SIZE(tokens);
    if (n == 0 || n > 1048576) Py_RETURN_NONE;
    // Each accepted ID has at most six digits, plus one separator.
    PyObject* text = PyUnicode_New(prefix + 7 * n, 127);
    if (!text) return nullptr;
    char* const base = reinterpret_cast<char*>(PyUnicode_1BYTE_DATA(text));
    if (head) {
        std::memcpy(base, PyUnicode_1BYTE_DATA(head), prefix - 1);
        base[prefix - 1] = ' ';
    }
    char* dest = base + prefix;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyList_GET_ITEM(tokens, i);
        if (!PyLong_CheckExact(item)) {
            Py_DECREF(text);
            Py_RETURN_NONE;
        }
        int overflow = 0;
        const long id = PyLong_AsLongAndOverflow(item, &overflow);
        if (overflow || id < 0 || id >= 248320) {
            Py_DECREF(text);
            if (PyErr_Occurred()) return nullptr;
            Py_RETURN_NONE;
        }
        if (i) *dest++ = ',';
        dest = std::to_chars(dest, dest + 6, static_cast<unsigned>(id)).ptr;
    }
    if (PyUnicode_Resize(&text, dest - base) < 0) {
        Py_XDECREF(text);
        return nullptr;
    }
    return text;
}

static PyObject* encode(PyObject*, PyObject* tokens) {
    return render(nullptr, tokens);
}

static PyObject* encode_line(PyObject*, PyObject* args) {
    PyObject *head, *tokens;
    if (!PyArg_UnpackTuple(args, "encode_line", 2, 2, &head, &tokens)) return nullptr;
    return render(head, tokens);
}

static PyMethodDef methods[] = {
    {"encode", encode, METH_O, "Decimal token list, or None for the reference path."},
    {"encode_line", encode_line, METH_VARARGS, "Command and tokens without newline, or None for the reference path."},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "prompt_csv", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_prompt_csv() { return PyModule_Create(&module); }
