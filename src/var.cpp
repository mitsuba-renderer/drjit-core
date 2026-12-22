/*
    src/var.cpp -- Operations for creating and querying variables

    Copyright (c) 2021 Wenzel Jakob <wenzel.jakob@epfl.ch>

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#include "var.h"
#include "internal.h"
#include "log.h"
#include "var.h"
#include "eval.h"
#include "util.h"
#include "op.h"
#include "coop_vec.h"
#include "registry.h"
#include "llvm.h"
#if defined(DRJIT_ENABLE_METAL)
#  include "metal.h"
#endif
#include <algorithm>
#include <string>
#include <unordered_set>

#if defined(DRJIT_ENABLE_METAL)
static bool jitc_metal_warn_float64_demotion = false;
static void jitc_metal_warn_float64_demotion_once() {
    if (jitc_metal_warn_float64_demotion)
        return;
    jitc_log(LogLevel::Warn,
             "The Metal backend does not support double precision (Float64) "
             "variables and demotes them to single precision (Float32). This "
             "warning is only shown once.\n");
    jitc_metal_warn_float64_demotion = true;
}
#endif

/// Descriptive names for the various variable types
const char *type_name[(int) VarType::Count]{
    "void",       "bool",    "base_int", "int8",   "uint8",  "int16",
    "uint16",     "int32",   "uint32",   "int64",  "uint64", "pointer",
    "base_float", "float16", "float32",  "float64"
};

/// Descriptive names for the various variable types (extra-short version)
const char *type_name_short[(int) VarType::Count] {
    "void ", "bool", "???", "i8", "u8",  "i16", "u16", "i32",
    "u32", "i64", "u64", "ptr", "???", "f16", "f32", "f64"
};

// ------- NameTable tables for the StringFormatter -------
// Note: entries must be shorter than 6 characters (or they
// will be truncated.)

/// CUDA PTX type names
const NameTable<(size_t) VarType::Count> type_name_ptx({
    "???", "pred", "???", "s8",  "u8",  "s16", "u16", "s32",
    "u32", "s64",  "u64", "u64", "???", "f16", "f32", "f64"
});

/// CUDA PTX type names (binary view, even for masks)
const NameTable<(size_t) VarType::Count> type_name_ptx_bin2({
    "???", "b8", "???", "b8",  "b8",  "b16", "b16", "b32",
    "b32", "b64",  "b64", "b64", "???", "b16", "b32", "b64"
});

/// CUDA PTX type names (binary view)
const NameTable<(size_t) VarType::Count> type_name_ptx_bin({
    "???", "pred", "???", "b8",  "b8",  "b16", "b16", "b32",
    "b32", "b64",  "b64", "b64", "???", "b16", "b32", "b64"
});

/// LLVM IR type names (does not distinguish signed vs unsigned)
const NameTable<(size_t) VarType::Count> type_name_llvm({
    "???", "i1",  "???", "i8",  "i8",   "i16",   "i16",   "i32",
    "i32", "i64", "i64", "i64", "???", "half", "float", "double"
});

/// Metal Shading Language type names (with Float64->Float32 promotion)
const NameTable<(size_t) VarType::Count> type_name_metal({
    "void",  "bool",  "???",   "char",  "uchar", "short", "ushort", "int",
    "uint",  "long",  "ulong", "ulong", "???",   "half",  "float",  "float"
});

/// Metal Shading Language binary view (used for bitcasts and bit-wise ops).
/// Bool is 1 byte but we treat it as ``uchar`` for binary access.
const NameTable<(size_t) VarType::Count> type_name_metal_bin({
    "???",   "uchar", "???",   "uchar", "uchar", "ushort", "ushort", "uint",
    "uint",  "ulong", "ulong", "ulong", "???",   "ushort", "uint",   "uint"
});

/// Double size integer arrays for mul_hi()
const NameTable<(size_t) VarType::Count> type_name_llvm_big({
    "???", "???",  "???", "i16",  "i16", "i32", "i32", "i64",
    "i64", "i128", "i128", "???", "???", "???", "???", "???"
});

/// Abbreviated LLVM IR type names
const NameTable<(size_t) VarType::Count> type_name_llvm_abbrev({
    "???", "i1",  "???", "i8",  "i8",  "i16", "i16", "i32",
    "i32", "i64", "i64", "i64", "???", "f16", "f32", "f64"
});

/// LLVM IR type names (binary view)
const NameTable<(size_t) VarType::Count> type_name_llvm_bin({
    "???", "i1",  "???", "i8",  "i8",  "i16", "i16", "i32",
    "i32", "i64", "i64", "i64", "???", "i16", "i32", "i64"
});

/// LLVM/CUDA register name prefixes
const NameTable<(size_t) VarType::Count> type_prefix({
    "%u", "%p", "???", "%b", "%b", "%w", "%w", "%r",
    "%r", "%rd", "%rd", "%rd", "???", "%h", "%f", "%d"
});

/// Maps types to byte sizes
const uint32_t type_size[(int) VarType::Count] {
    0, 1, 0, 1, 1, 2, 2, 4, 4, 8, 8, 8, 0, 2, 4, 8
};

/// String version of the above
const char *type_size_str[(int) VarType::Count] {
    "0", "1", "???", "1", "1", "2", "2", "4",
    "4", "8", "8", "8", "???", "2", "4", "8"
};

/// One-character type codes for mangling callable return-struct names. Lowercase
/// = signed integer or float, uppercase = unsigned integer; ordered to match
/// VarType. The resulting name encodes the type and order of active outputs, so
/// every callable definition and dispatch site agrees and identical structs
/// dedup.
const char type_mangle[(int) VarType::Count] = {
    'v' /* Void   */, 'b' /* Bool    */, '?' /* BaseInt  */, 'a' /* Int8    */,
    'A' /* UInt8  */, 's' /* Int16   */, 'S' /* UInt16   */, 'i' /* Int32   */,
    'I' /* UInt32 */, 'l' /* Int64   */, 'L' /* UInt64   */, 'p' /* Pointer */,
    '?' /* BaseFloat */, 'h' /* Float16 */, 'f' /* Float32 */, 'd' /* Float64 */
};

// Representation an all-1 bit vector
const uint64_t type_all_ones[(int) VarType::Count] {
    0, 1, 0, 0xff, 0xff, 0xffff, 0xffff, 0xffffffffu,
    0xffffffffu, 0xffffffffffffffffull,
    0xffffffffffffffffull, 0xffffffffffffffffull,
    0, 0xffff, 0xffffffffu, 0xffffffffffffffffull
};

// Representation of the value 1
const uint64_t type_one[(int) VarType::Count] {
    0, 1, 0, 1, 1, 1,      1,          1,
    1, 1, 1, 0, 0, 0x3c00, 0x3f800000, 0x3ff0000000000000ull
};

/// Smallest representable value (neg. infinity for FP values)
const uint64_t type_min[(int) VarType::Count] {
    0, 0, 0, 0x80, 0, 0x8000, 0, 0x80000000, 0,
    0x8000000000000000ull, 0, 0,
    0, 0xfc00, 0xff800000, 0xfff0000000000000
};

/// Largest representable value (infinity for FP values)
const uint64_t type_max[(int) VarType::Count] {
    0, 1, 0, 0x7f, 0xff, 0x7fff, 0xffff, 0x7fffffff, 0xffffffff,
    0x7fffffffffffffffull, 0xffffffffffffffffull, 0xffffffffffffffffull,
    0, 0x7c00, 0x7f800000, 0x7ff0000000000000ull
};

bool jitc_is_max(Variable *v) {
    return v->is_literal() && type_max[v->type] == v->literal;
}

bool jitc_is_min(Variable *v) {
    return v->is_literal() && type_min[v->type] == v->literal;
}

/// Label for each VarKind entry (used for trace messages in jitc_var_new)
const char *var_kind_name[(int) VarKind::Count] {
    "invalid",

    // An evaluated node representing data
    "evaluated",

    // Undefined memory
    "undefined",

    // A literal constant
    "literal",

    // A no-op (generates no code)
    "nop",

    // Common unary operations
    "neg", "not", "sqrt", "sqrt.approx", "abs",

    // Common binary arithmetic operations
    "add", "sub", "mul", "div", "div.approx", "mod",

    // High integer multiplication
    "mul_hi",

    // Wide integer multiplication
    "mul_wide",

    // Fused multiply-add (integers & floats)
    "fma",

    // Minimum, maximum (NaN-propagating)
    "min", "max",

    // Minimum, maximum (NaN-ignoring, floating point only)
    "fmin", "fmax",

    // Magnitude of the first operand with the sign of the second one
    "copysign",

    // Rounding operations
    "ceil", "floor", "round", "trunc",

    // Comparisons
    "eq", "neq", "lt", "le", "gt", "ge",

    // Ternary operator
    "select", "array_select",

    // Bit-level counting operations
    "popc", "clz", "ctz", "brev",

    // Bit-wise operations
    "and", "or", "xor",

    // Shifts
    "shl", "shr",

    // Fast approximations
    "rcp", "rcp.approx", "rsqrt.approx",

    // Multi-function generator (CUDA)
    "sin", "cos", "exp2", "log2", "tanh",

    // Casts
    "cast", "bitcast",

    // Ensure that an index is within the array bounds
    "bounds_check",

    // Memory-related operations
    "gather", "scatter", "scatter_inc", "scatter_cas", "scatter_xchg",

    // Gather multiple contiguous values at once
    "packet_gather",

    // Scatter multiple contiguous values at once
    "packet_scatter",

    // Reduce blocks of consecutive elements within SIMD groups
    "simd_reduce",

    // Counter node to determine the current lane ID
    "counter",

    // Default mask used to ignore out-of-range SIMD lanes (LLVM)
    "default_mask",

    // A polymorphic function call
    "call",

    // Specialized nodes for calls
    "call_mask", "call_self",

    // Getter implemented as a gather from the shared per-kernel call-data buffer
    "call_getter",

    // Input argument to a function call
    "call_input",

    // Output of a function call
    "call_output",

    // Perform a standard texture lookup (CUDA)
    "tex_lookup",

    // Load all texels used for bilinear interpolation (CUDA)
    "tex_fetch_bilerp",

    // Texture lookup at an explicit MIP level of detail
    "tex_lookup_lod",

    // Texture lookup with explicit screen-space derivatives
    "tex_lookup_grad",

    // Write to a hardware texture / surface (a side effect)
    "tex_write",

    // Memory read starting at different base pointers per lane (CUDA)
    "vector_load",

    // Perform a ray tracing call
    "trace_ray",

    // Extract a component from an operation that produced multiple results
    "extract",

    /// Retrieve the index of the current thread (LLVM mode)
    "thread_index",

    // Variable marking the start of a loop
    "loop_start",

    // Variable marking the loop condition
    "loop_cond",

    // Variable marking the end of a loop
    "loop_end",

    // SSA Phi variable at start of loop
    "loop_phi",

    // SSA Phi variable at end of loop
    "loop_output",

    // SSA Phi variable at end of loop (special version for array variables)
    "array_phi",

    // Variable marking the start of a conditional statement
    "cond_start",

    // Variable marking the 'false' branch of a conditional statement
    "cond_mid",

    // Variable marking the end of a conditional statement
    "cond_end",

    // SSA Phi variable marking an output of a conditional statement
    "cond_output",

    // Create an uninitialized variable array
    "array",

    // Initialize the entries of a variable array with a literal constant
    "array_init",

    // Read an element from a variable array
    "array_read",

    // Write an element to a variable array
    "array_write",

    // Cooperative vector API
    "coop_vec_literal",
    "coop_vec_pack",
    "coop_vec_unpack",
    "coop_vec_load",
    "coop_vec_cast",
    "coop_vec_unary_op",
    "coop_vec_binary_op",
    "coop_vec_ternary_op",
    "coop_vec_mat_vec",
    "coop_vec_accum",
    "coop_vec_outer_product_accum",

    // Shader execution reordering (OptiX)
    "reorder_thread"
};

/// Temporary string buffer for miscellaneous variable-related tasks
StringBuffer var_buffer(0);

static std::vector<uint32_t> free_todo;

/// Cleanup handler, called when the internal/external reference count reaches zero
JIT_NOINLINE void jitc_var_free(uint32_t index, Variable *v) noexcept {
    State &state_ = ::state;

    // Deallocate using a list to avoid overflowing the stack in long dependent calculations
    do {
        jitc_trace("jit_var_free(r%u)", index);

        if (v->kind == (uint32_t) VarKind::ReorderThread)
            state_.reorder_count--;

        if (v->is_evaluated()) {
            // Release memory referenced by this variable
            if (!v->retain_data) {
                jitc_free(v->data);

#ifndef NDEBUG
                // This warning should never be thrown, except if we forgot to
                // populate the mapping
                auto it = state.ptr_to_variable.find(v->data);
                if (it == state.ptr_to_variable.end()) {
                    jitc_log(
                        LogLevel::Warn,
                        "Pointr <%p> was mangaged by variable r%u, but this "
                        "was not recorded in the pointer to variable map!",
                        v->data, index);
                } else {
                    state.ptr_to_variable.erase_fast(it);
                }
#endif
            }
        } else {
            // Unevaluated variable, drop from CSE cache
            jitc_lvn_drop(index, v);
        }

        uint32_t dep[4];
        bool write_ptr = v->write_ptr;
        memcpy(dep, v->dep, sizeof(uint32_t) * 4);
        v->counter++;

        if (unlikely(v->extra)) {
            uint32_t index2 = v->extra;
            VariableExtra &extra = state_.extra[index2];
            char *label = extra.label;

            /* Notify callback that the variable was freed.
               Do this first, before freeing any dependencies */
            if (extra.callback) {
                if (extra.callback_internal) {
                    extra.callback(index, 1, extra.callback_data);
                } else {
                    unlock_guard guard(state_.lock);
                    extra.callback(index, 1, extra.callback_data);
                }
            }

            free(label);
            state_.unused_extra.push_back(index2);
        }

        // Drop this variable's 'jit_var_call_reduce()' cache entry, if any.
        if (unlikely(!call_reduce_cache.empty()))
            jitc_var_call_reduce_cache_remove(index);

        // Remove from unused variable list
        state_.unused_variables.push(index);

        index = 0;

        if (likely(!write_ptr)) {
            for (int i = 0; i < 4; ++i) {
                // Manually inlined version of jitc_var_dec_ref
                uint32_t index2 = dep[i];
                if (!index2)
                    continue;

                Variable *v2 = &state_.variables[index2];

                if (unlikely(v2->ref_count == 0))
                    jitc_fail("jit_var_dec_ref(): variable r%u has no references!", index2);

                jitc_trace("jit_var_dec_ref(r%u): %u", index2, (uint32_t) v2->ref_count - 1);
                v2->ref_count--;

                if (v2->ref_count == 0 && v2->ref_count_se == 0) {
                    if (!index)
                        index = index2; // free this variable next
                    else
                        free_todo.push_back(index2); // push on TODO list
                }
            }
        } else if (dep[3]) {
            // Manually inlined version of jitc_var_dec_ref_se
            uint32_t index2 = dep[3];
            Variable *v2    = &state_.variables[index2];

            if (unlikely(v2->ref_count_se == 0))
                jitc_fail("jit_var_dec_ref_se(): variable r%u has no side effect references!", index2);

            jitc_trace("jit_var_dec_ref_se(r%u): %u", index2, (uint32_t) v2->ref_count_se - 1);
            v2->ref_count_se--;

            if (v2->ref_count == 0 && v2->ref_count_se == 0)
                index = index2; // free this variable next
        }

        if (!index) {
            // Out of work, pull from todo list
            if (free_todo.empty())
                break;

            index = free_todo.back();
            free_todo.pop_back();
        }

        v = &state_.variables[index];
    } while (true);

    // Optional: intense internal sanitation instrumentation
#if defined(DRJIT_SANITIZE_INTENSE)
    jitc_sanitation_checkpoint();
#endif
}

/// Access a variable by ID, terminate with an error if it doesn't exist
Variable *jitc_var(uint32_t index) {
    std::vector<Variable> &variables = state.variables;
    Variable *v = variables.data() + index;

    if (unlikely(index == 0 || index >= variables.size() ||
                 (v->ref_count == 0 && v->ref_count_se == 0)))
        jitc_fail("jit_var(r%u): unknown variable!", index);

    return v;
}

/// Access a variable through a weak reference. May return ``nullptr``
Variable *jitc_var(WeakRef ref) {
    std::vector<Variable> &variables = state.variables;
    if (unlikely(ref.index >= variables.size()))
        jitc_fail("jit_var(r%u): unknown variable!", ref.index);

    Variable *v = variables.data() + ref.index;
    if (ref.index == 0 || v->counter != ref.counter)
        return nullptr;

    return v;
}

/// Increase the external reference count of a given variable
void jitc_var_inc_ref(uint32_t index, Variable *v) noexcept {
    (void) index; // jitc_trace may be disabled
    v->ref_count++;
    jitc_trace("jit_var_inc_ref(r%u): %u", index, (uint32_t) v->ref_count);
}

/// Temporarily stash the reference count of a variable used to make
/// copy-on-write (COW) decisions in jit_var_scatter. Returns a handle for
/// \ref jitc_var_unstash_ref().
uint64_t jitc_var_stash_ref(uint32_t index) {
    if (!index)
        return 0;

    Variable *v = jitc_var(index);
    if (v->ref_count_stashed || v->is_array())
        return 0;

    v->ref_count_stashed = (uint16_t) v->ref_count;
    jitc_trace("jit_var_stash_ref(r%u): %u", index, v->ref_count);
    return (((uint64_t) v->counter) << 32) | index;
}

/// Undo the change performed by jitc_var_stash_ref
void jitc_var_unstash_ref(uint64_t handle) {
    if (!handle)
        return;

    uint32_t index = (uint32_t) handle;

    Variable *v = jitc_var(WeakRef(index, (uint32_t) (handle >> 32)));
    if (v) {
        v->ref_count_stashed = 0;
        jitc_trace("jit_var_unstash_ref(r%u)", index);
    } else {
        jitc_trace("jit_var_unstash_ref(r%u): expired.", index);
    }
}

/// Increase the external reference count of a given variable
void jitc_var_inc_ref(uint32_t index) noexcept {
    if (index)
        jitc_var_inc_ref(index, jitc_var(index));
}

/// Increase the side effect reference count of a given variable
void jitc_var_inc_ref_se(uint32_t index, Variable *v) noexcept {
    (void) index; // jitc_trace may be disabled
    v->ref_count_se++;
    jitc_trace("jit_var_inc_ref_se(r%u): %u", index, (uint32_t) v->ref_count_se);
}

/// Increase the side effect reference count of a given variable
void jitc_var_inc_ref_se(uint32_t index) noexcept {
    if (index)
        jitc_var_inc_ref_se(index, jitc_var(index));
}

/// Decrease the external reference count of a given variable
void jitc_var_dec_ref(uint32_t index, Variable *v) noexcept {
    jitc_assert(v->ref_count != 0,
                "jit_var_dec_ref(): reference count underflow in variable r%u!",
                index);

    jitc_trace("jit_var_dec_ref(r%u): %u", index, (uint32_t) v->ref_count - 1);
    v->ref_count--;

    if (v->ref_count || v->ref_count_se)
        return;

    jitc_var_free(index, v);
}

/// Decrease the external reference count of a given variable
void jitc_var_dec_ref(uint32_t index) noexcept {
    if (index == 0)
        return;
    jitc_var_dec_ref(index, jitc_var(index));
}

/// Decrease the side effect reference count of a given variable
void jitc_var_dec_ref_se(uint32_t index, Variable *v) noexcept {
    if (unlikely(v->ref_count_se == 0))
        jitc_fail("jit_var_dec_ref_se(): variable r%u has no side effect references!", index);

    jitc_trace("jit_var_dec_ref_se(r%u): %u", index, (uint32_t) v->ref_count_se - 1);
    v->ref_count_se--;

    if (v->ref_count || v->ref_count_se)
        return;

    jitc_var_free(index, v);
}

/// Decrease the side effect reference count of a given variable
void jitc_var_dec_ref_se(uint32_t index) noexcept {
    if (index != 0)
        jitc_var_dec_ref_se(index, jitc_var(index));
}

/// Remove a variable from the cache used for common subexpression elimination
void jitc_lvn_drop(uint32_t index, const Variable *v) {
    LVNMap &cache = state.lvn_map;
    LVNMap::iterator it = cache.find(VariableKey(*v));
    if (it != cache.end() && it->second == index)
        cache.erase_fast(it);
}

/// Register a variable with cache used for common subexpression elimination
void jitc_lvn_put(uint32_t index, const Variable *v) {
    state.lvn_map.try_emplace(VariableKey(*v), index);
}

/// Query the type of a given variable
VarType jitc_var_type(uint32_t index) {
    return (VarType) jitc_var(index)->type;
}

/// Query the descriptive label associated with a given variable
const char *jitc_var_label(uint32_t index) {
    if (index) {
        const Variable *v = jitc_var(index);
        if (v->extra) {
            const char *label = state.extra[v->extra].label;
            if (label) {
                const char *delim = strrchr(label, '/');
                return delim ? (delim + 1) : label;
            }
        }
    }
    return nullptr;
}

void jitc_var_set_label(uint32_t index, const char *label) {
    if (unlikely(index == 0))
        return;

    size_t len = label ? strlen(label) : 0;

    for (size_t i = 0; i < len; ++i) {
        if (label[i] == '\n' || label[i] == '/')
            jitc_raise("jit_var_set_label(): invalid string (may not "
                       "contain newline or '/' characters)");
    }

    Variable *v = jitc_var(index);
    ThreadState *ts = thread_state(v->backend);
    VariableExtra *e = jitc_var_extra(v);
    free(e->label);

    if (!ts->prefix) {
        if (!label) {
            e->label = nullptr;
        } else {
            e->label = (char *) malloc_check(len + 1);
            memcpy(e->label, label, len + 1);
        }
    } else {
        size_t prefix_len = strlen(ts->prefix);
        char *combined = (char *) malloc_check(prefix_len + len + 1);
        memcpy(combined, ts->prefix, prefix_len);
        if (len)
            memcpy(combined + prefix_len, label, len);
        combined[prefix_len + len] = '\0';
        e->label = combined;
    }

    jitc_log(Debug, "jit_var_set_label(): r%u.label = \"%s\"", index,
             label ? label : "(null)");
}

// Print a value variable to 'var_buffer' (for debug/GraphViz output)
void jitc_value_print(const Variable *v, bool graphviz = false) {
    #define JIT_LITERAL_PRINT(type, ptype, fmtstr)  {  \
            type value;                                \
            memcpy((void*)&value, &v->literal, sizeof(type)); \
            var_buffer.fmt(fmtstr, (ptype) value);     \
        }                                              \
        break;

    switch ((VarType) v->type) {
        case VarType::Float16: JIT_LITERAL_PRINT(drjit::half, float, "%g");
        case VarType::Float32: JIT_LITERAL_PRINT(float, float, "%g");
        case VarType::Float64: JIT_LITERAL_PRINT(double, double, "%g");
        case VarType::Bool:    JIT_LITERAL_PRINT(bool, int, "%i");
        case VarType::Int8:    JIT_LITERAL_PRINT(int8_t, int, "%i");
        case VarType::Int16:   JIT_LITERAL_PRINT(int16_t, int, "%i");
        case VarType::Int32:   JIT_LITERAL_PRINT(int32_t, int, "%i");
        case VarType::Int64:   JIT_LITERAL_PRINT(int64_t, long long int, "%lli");
        case VarType::UInt8:   JIT_LITERAL_PRINT(uint8_t, unsigned, "%u");
        case VarType::UInt16:  JIT_LITERAL_PRINT(uint16_t, unsigned, "%u");
        case VarType::UInt32:  JIT_LITERAL_PRINT(uint32_t, unsigned, "%u");
        case VarType::UInt64:  JIT_LITERAL_PRINT(uint64_t, long long unsigned int, "%llu");
        case VarType::Pointer: JIT_LITERAL_PRINT(uintptr_t, uintptr_t, (graphviz ? ("0x%" PRIxPTR) : (DRJIT_PTR)));
        default:
            jitc_fail("jit_value_print(): unsupported type!");
    }

    #undef JIT_LITERAL_PRINT
}

// Interned source file names for use in debug symbols
static std::unordered_set<std::string> source_files;
static const char *source_file = nullptr;
static uint32_t source_line = 0;

void jitc_set_source_location(const char *fname, size_t lineno) noexcept {
    if (!fname) {
        source_file = nullptr;
        source_line = 0;
        return;
    }

    source_line = (uint32_t) lineno;

    // Consecutive events usually come from the same file
    if (!source_file || strcmp(source_file, fname) != 0)
        source_file = source_files.emplace(fname).first->c_str();
}

/// Append the given variable to the instruction trace and return its ID
uint32_t jitc_var_new(Variable &v, bool disable_lvn) {
    State &st = ::state;

    // Look up the per-thread data structure once
    ThreadLocal &tl = jitc_thread_local();

    // Use the default backend if the variable doesn't specify one
    if (unlikely(v.backend == (uint32_t) JitBackend::None))
        v.backend = (uint32_t) tl.def_backend;

#if defined(DRJIT_ENABLE_METAL)
    // Metal does not support double precision
    if (jitc_is_metal(v.backend) &&
        v.type == (uint32_t) VarType::Float64) {
        jitc_metal_warn_float64_demotion_once();
        if (v.is_literal()) {
            double d;
            memcpy(&d, &v.literal, sizeof(double));
            float f = (float) d;
            uint64_t new_lit = 0;
            memcpy(&new_lit, &f, sizeof(float));
            v.literal = new_lit;
        }
        // Only demote non-evaluated variables (lazy IR nodes).
        // Evaluated variables have data buffers with float64 layout
        // that can't be safely reinterpreted as float32.
        if (!v.is_evaluated())
            v.type = (uint32_t) VarType::Float32;
    }
#endif

    ThreadState *ts;
    switch ((JitBackend) v.backend) {
#if defined(DRJIT_ENABLE_CUDA)
        case JitBackend::CUDA:  ts = tl.ts_cuda;  break;
#endif
#if defined(DRJIT_ENABLE_METAL)
        case JitBackend::Metal: ts = tl.ts_metal; break;
#endif
        case JitBackend::LLVM:  ts = tl.ts_llvm;  break;
        default:                ts = nullptr;      break;
    }
    if (unlikely(!ts))
        ts = jitc_init_thread_state((JitBackend) v.backend);
    uint32_t flags = tl.flags;

    bool lvn = !disable_lvn && (VarType) v.type != VarType::Void &&
               !v.is_evaluated() && (flags & (uint32_t) JitFlag::ValueNumbering);

    // Plain data buffers are dependency-free leaves; pin them to SCOPE_BUFFER so
    // their loads sort ahead of computation. Arrays keep their scope (set elsewhere).
    v.scope = (v.is_evaluated() && !v.is_array()) ? SCOPE_BUFFER : ts->scope;

    // Allocate a variable slot and move 'v' into it. This is done speculatively
    // assuming that the LVN lookup below misses, which permits overlapping the
    // OoO latency of the two steps. In the case of a hit, return the slot.
    bool reuse_indices = flags & (uint32_t) JitFlag::ReuseIndices;
    FreeSlots &unused = st.unused_variables;

    uint32_t index;
    bool from_unused;
    if (unlikely(unused.empty() || !reuse_indices)) {
        index = (uint32_t) st.variables.size();
        st.variables.emplace_back();
        from_unused = false;
    } else {
        index = unused.pop();
        from_unused = true;
    }

    Variable *vo = &st.variables[index];
    jitc_assert(vo->ref_count == 0 && vo->ref_count_se == 0,
                "jit_var_new(): selected entry of variable r%u "
                "is already used.", index);

    // Snapshot the LVN key before overwriting the slot. Hash it here rather
    // than inside the table's insert so that the hash dependency chain
    // overlaps the slot write below.
    VariableKey key(v);
    size_t key_hash = lvn ? VariableKeyHasher()(key) : 0;
    v.counter = vo->counter;
    *vo = v;

    bool cse_hit = false;
    if (lvn) {
        auto [it, inserted] = st.lvn_map.try_emplace_hash(key_hash, key, index);

        if (unlikely(!inserted)) {
            // CSE hit: undo the speculative allocation and reuse the existing
            // variable. The slot's contents do not matter while it is unused
            // (its generation 'counter' was preserved by the write above).
            cse_hit = true;
            if (from_unused)
                unused.push(index);
            else
                st.variables.pop_back();

            if (likely(!v.write_ptr)) {
                for (int i = 0; i < 4; ++i)
                    jitc_var_dec_ref(v.dep[i]);
            } else {
                jitc_var_dec_ref_se(v.dep[3]);
            }

            index = it.value();
            vo = &st.variables[index];
            jitc_assert(VariableKey(*vo) == key,
                        "jit_var_new(): LVN data structure is out of sync! (1)");
            jitc_assert(vo->ref_count != 0 || vo->ref_count_se != 0,
                        "jit_var_new(): LVN data structure is out of sync! (2)");
        }
    }

    // If a new variable was created, attach an optional prefix and source location
    if (likely(!cse_hit)) {
        bool has_prefix = ts->prefix != nullptr,
             has_loc = (flags & (uint32_t) JitFlag::Debug) && source_file;

        if (unlikely(has_prefix || has_loc)) {
            VariableExtra *extra = jitc_var_extra(vo);
            if (has_prefix) {
                size_t size = strlen(ts->prefix) + 1;
                extra->label = (char *) malloc_check(size);
                memcpy(extra->label, ts->prefix, size);
            }
            if (has_loc) {
                extra->src_file = source_file;
                extra->src_line = source_line;
            }
        }

        st.variable_counter++;
    }

    if (unlikely(jitc_log_active(LogLevel::Debug))) {
        var_buffer.clear();
        var_buffer.fmt("jit_var_new(): %s r%u", type_name[v.type], index);
        if (v.size > 1)
            var_buffer.fmt("[%u]", v.size);

        var_buffer.put(" = ");

        if (v.is_node() || v.is_undefined()) {
            var_buffer.fmt("%s(", var_kind_name[v.kind]);
            for (int i = 0; i < 4; ++i) {
                if (!v.dep[i])
                    break;
                if (i > 0)
                    var_buffer.put(", ");
                var_buffer.fmt("r%u", v.dep[i]);
            }
            var_buffer.put(")");
        } else if (v.is_literal()) {
            jitc_value_print(&v);
        } else if (v.is_evaluated()) {
            var_buffer.put("data(");
            var_buffer.fmt(DRJIT_PTR, (uintptr_t) v.data);
            var_buffer.put(")");
        }

        bool lvn_hit = cse_hit,
             show_lit = v.is_node() && !v.is_undefined() &&
                        (VarKind) v.kind != VarKind::BoundsCheck &&
                        (VarType) v.type != VarType::Void && v.literal;
        if (v.symbolic || lvn_hit || show_lit) {
            var_buffer.put(" [");
            bool prev = false;
            if (v.symbolic) {
                var_buffer.put("symbolic");
                prev = true;
            }
            if (show_lit) {
                if (prev)
                    var_buffer.put(", ");
                prev = true;
                var_buffer.fmt("#%llu", (unsigned long long) v.literal);
            }
            if (lvn_hit) {
                if (prev)
                    var_buffer.put(", ");
                var_buffer.put("lvn hit");
            }
            var_buffer.put("]");
        }

        jitc_log(Debug, "%s", var_buffer.get());
    }

    jitc_var_inc_ref(index, vo);

    // Optional: intense internal sanitation instrumentation
#if defined(DRJIT_SANITIZE_INTENSE)
    jitc_sanitation_checkpoint();
#endif

#if !defined(NDEBUG)
    if (v.is_evaluated())
        state.ptr_to_variable.insert({ v.data, index });
#endif

    return index;
}

uint32_t jitc_var_literal(JitBackend backend, VarType type, const void *value,
                          size_t size, int eval) {
    if (unlikely(size == 0))
        return 0;

    jitc_check_size("jit_var_literal", size);

    // Metal: promote Float64 literal to Float32 (no hardware FP64).
#if defined(DRJIT_ENABLE_METAL)
    float f32_value;
    if (jitc_is_metal(backend) && type == VarType::Float64) {
        jitc_metal_warn_float64_demotion_once();
        double d;
        memcpy(&d, value, sizeof(double));
        f32_value = (float) d;
        value = &f32_value;
        type = VarType::Float32;
    }
#endif

    if (!eval) {
        Variable v;
        memcpy(&v.literal, value, type_size[(uint32_t) type]);
        v.kind = (uint32_t) VarKind::Literal;
        v.type = (uint32_t) type;
        v.size = (uint32_t) size;
        v.backend = (uint32_t) backend;

        return jitc_var_new(v);
    } else {
        uint32_t isize = type_size[(int) type];
        void *data = jitc_malloc(backend, size * (size_t) isize);
        jitc_memset_async(backend, data, (uint32_t) size, isize, value);
        return jitc_var_mem_map(backend, type, data, size, 1);
    }
}

uint32_t jitc_var_bool(JitBackend backend, bool value) {
    Variable v;
    memcpy(&v.literal, &value, sizeof(bool));
    v.kind = (uint32_t) VarKind::Literal;
    v.type = (uint32_t) VarType::Bool;
    v.size = 1;
    v.backend = (uint32_t) backend;
    return jitc_var_new(v);
}

uint32_t jitc_var_u32(JitBackend backend, uint32_t value) {
    Variable v;
    memcpy(&v.literal, &value, sizeof(uint32_t));
    v.kind = (uint32_t) VarKind::Literal;
    v.type = (uint32_t) VarType::UInt32;
    v.size = 1;
    v.backend = (uint32_t) backend;
    return jitc_var_new(v);
}

uint32_t jitc_var_pointer(JitBackend backend, const void *value,
                          uint32_t dep, int write, bool written,
                          bool disable_lvn) {
    Variable v;
    v.kind = (uint32_t) VarKind::Literal;
    v.type = (uint32_t) VarType::Pointer;
    v.size = 1;
    v.literal = (uint64_t) (uintptr_t) value;
    v.backend = (uint32_t) backend;

    /* A value variable (especially a pointer to some memory region) can
       specify an optional dependency to keep that memory region alive. The
       last entry (v.dep[3]) is strategically chosen as jitc_var_traverse()
       will ignore it given that preceding entries (v.dep[0-2]) are all
       zero, keeping the referenced variable from being merged into
       programs that make use of this value. */
    v.dep[3] = dep;

    // Write pointers create a special type of reference to indicate pending writes
    v.write_ptr = write != 0;
    v.written = write != 0 || written;
    if (write)
        jitc_var_inc_ref_se(dep);
    else
        jitc_var_inc_ref(dep);

    /// Pointer variables live in a global scope with ID '1'
    ThreadState *ts = thread_state(backend);
    uint32_t scope_backup = 1;
    std::swap(scope_backup, ts->scope);
    uint32_t result = jitc_var_new(v, disable_lvn);
    std::swap(scope_backup, ts->scope);

    jitc_log(Debug, "jit_var_pointer(): pointer r%u = " DRJIT_PTR " (r%u, write=%i)",
             result, (uintptr_t) value, dep, write);

    return result;
}

uint32_t jitc_var_resource_pointer(uint32_t backing, ResourceKind kind,
                                   int write) {
    const Variable *v = jitc_var(backing);
    uint32_t handle = jitc_var_pointer((JitBackend) v->backend, v->data, backing,
                                       write);
    jitc_var(handle)->set_resource_kind(kind);
    return handle;
}

uint32_t jitc_var_undefined(JitBackend backend, VarType type, size_t size) {
    if (size == 0)
        return 0;

    jitc_check_size("jit_var_undefined", size);
    Variable v;
    v.kind = (uint32_t) VarKind::Undefined;
    v.backend = (uint32_t) backend;
    v.type = (uint32_t) type;
    v.size = (uint32_t) size;
    v.literal = (uint64_t) -1;
    return jitc_var_new(v);
}

uint32_t jitc_var_counter(JitBackend backend, size_t size,
                          bool simplify_scalar) {
    if (size == 1 && simplify_scalar && !jit_flag(JitFlag::SymbolicScope)) {
        uint32_t zero = 0;
        return jitc_var_literal(backend, VarType::UInt32, &zero, 1, 0);
    }

    jitc_check_size("jit_var_counter", size);
    Variable v;
    v.kind = (uint32_t) VarKind::Counter;
    v.backend = (uint32_t) backend;
    v.type = (uint32_t) VarType::UInt32;
    v.size = (uint32_t) size;
    return jitc_var_new(v);
}

uint32_t jitc_var_call_input(uint32_t index) {
    if (index == 0)
        jitc_raise("jit_var_call_input(): invoked with an "
                   "uninitialized variable!");

    const Variable *v = jitc_var(index);

    Variable v2;
    v2.backend = v->backend;
    v2.type = v->type;
    v2.size = 1;

    bool optimize = jitc_flags() & (uint32_t) JitFlag::OptimizeCalls;
    bool disable_lvn = !optimize;

    if (v->is_literal() && optimize) {
        v2.kind = (uint32_t) VarKind::Literal;
        v2.literal = v->literal;
        /* Temporarily stash the size here (subsequently read in call.cpp).
           Value numbering *must* be disabled for this to work reliably. */
        v2.scratch = v->size;
        return jitc_var_new(v2, /* disable_lvn = */ true);
    } else {
        v2.kind = (uint32_t) VarKind::CallInput;
        v2.symbolic = 1;
        v2.dep[0] = index;
        jitc_var_inc_ref(index);
    }

    return jitc_var_new(v2, disable_lvn);
}

uint32_t jitc_var_placeholder(JitBackend backend, VarType type) {
    Variable v;
    v.kind = (uint32_t) VarKind::CallInput;
    v.backend = (uint32_t) backend;
    v.type = (uint32_t) type;
    v.size = 1;
    v.symbolic = 1;

    // Placeholders of one type must stay distinct
    return jitc_var_new(v, /* disable_lvn = */ true);
}

uint32_t jitc_record_begin(JitBackend backend, const char *name) {
    ThreadState *ts = thread_state(backend);
    std::vector<std::string> &stack = ts->record_stack;

    // Potentially signal failure to limit recursion depth
    if (name && std::count(stack.begin(), stack.end(), name) > 1)
        return uint32_t(-1);
    stack.push_back(name ? name : std::string());

    if (name)
        jitc_log(Debug, "jit_record_begin(\"%s\")", name);
    else
        jitc_log(Debug, "jit_record_begin()");

    uint32_t result = (uint32_t) ts->side_effects_symbolic.size();
    if (jitc_flag(JitFlag::SymbolicScope))
        result |= 0x80000000u;
    jitc_set_flag(JitFlag::SymbolicScope, true);

    return result;
}

void jitc_record_end(JitBackend backend, uint32_t value, int cleanup) {
    jitc_log(Debug, "jit_record_end()");

    ThreadState *ts = thread_state(backend);
    std::vector<std::string> &stack = ts->record_stack;

    if (unlikely(stack.empty()))
        jitc_fail("jit_record_end(): stack underflow!");

    stack.pop_back();

    // Set recording flag to previous value
    jitc_set_flag(JitFlag::SymbolicScope, (value & 0x80000000u) != 0);
    value &= 0x7fffffff;

    if (cleanup) {
        std::vector<uint32_t> &se = ts->side_effects_symbolic;
        if (value > se.size())
            jitc_raise("jit_record_end(): position lies beyond the end of the queue!");

        while (value < se.size()) {
            uint32_t index = se.back();
            se.pop_back();
            jitc_log(Debug, "jit_record_end(): deleting side effect r%u", index);
            jitc_var_dec_ref(index);
        }
    }
}

/// This function is called when the scope counter overflows, which can happen
/// in very long-running computations. In this case, it is necessary to compact
/// the scopes into a contiguous range.
static void jitc_compact_scopes() {
    std::vector<uint32_t> scopes;

    auto collect = [&](uint32_t s) { if (s >= SCOPE_DYNAMIC) scopes.push_back(s); };
    for (size_t i = 1; i < state.variables.size(); ++i) {
        const Variable &v = state.variables[i];
        if (v.ref_count || v.ref_count_se)
            collect(v.scope);
    }
    for (ThreadState *ts : state.tss)
        collect(ts->scope);
    for (ThreadState *ts : state.record_tss)
        collect(ts->scope);

    std::sort(scopes.begin(), scopes.end());
    scopes.erase(std::unique(scopes.begin(), scopes.end()), scopes.end());

    auto remap = [&](uint32_t s) -> uint32_t {
        if (s < SCOPE_DYNAMIC)
            return s;
        return SCOPE_DYNAMIC +
               (uint32_t) (std::lower_bound(scopes.begin(), scopes.end(), s) -
                           scopes.begin());
    };

    for (size_t i = 1; i < state.variables.size(); ++i) {
        Variable &v = state.variables[i];
        if (v.ref_count || v.ref_count_se)
            v.scope = remap(v.scope);
    }
    for (ThreadState *ts : state.tss)
        ts->scope = remap(ts->scope);
    for (ThreadState *ts : state.record_tss)
        ts->scope = remap(ts->scope);

    // Rebuild the LVN cache: the key embeds the scope, but membership is unchanged.
    LVNMap fresh;
    fresh.reserve(state.lvn_map.size());
    for (auto &kv : state.lvn_map)
        fresh.insert({ VariableKey(state.variables[kv.second]), kv.second });
    state.lvn_map = std::move(fresh);

    state.scope_ctr = SCOPE_DYNAMIC - 1 + (uint32_t) scopes.size();
    jitc_log(Info, "jitc_compact_scopes(): compacted %zu live scopes following wraparound.",
             scopes.size());
}

/// Allocate the next scope ID, compacting if the counter is about to overflow
uint32_t jitc_scope_next() {
    if (unlikely(state.scope_ctr == 0xFFFFFFFFu))
        jitc_compact_scopes();
    return ++state.scope_ctr;
}

uint32_t jitc_new_scope(JitBackend backend) {
    uint32_t scope_index = jitc_scope_next();
    jitc_trace("jit_new_scope(%u)", scope_index);
    thread_state(backend)->scope = scope_index;
    return scope_index;
}

uint32_t jitc_advance_scope(JitBackend backend, uint32_t n) {
    ThreadState *ts = thread_state(backend);
    uint32_t v = state.scope_ctr + n;
    if (v < state.scope_ctr)
        v = 0xFFFFFFFFu;
    state.scope_ctr = v;
    ts->scope = v;
    return v;
}

/**
 * \brief Create a new IR node
 *
 * The following functions build on `jitc_var_new()`. They additionally
 *
 * - increase the reference count of operands.
 *
 * - ensure that no operands have pending side effects. Otherwise, they are
 *   evaluated, and the function checks that this worked as expected.
 */
uint32_t jitc_var_new_node_0(JitBackend backend, VarKind kind, VarType vt,
                             uint32_t size, bool symbolic, uint64_t payload) {

    Variable v;
    v.literal = payload;
    v.size = size;
    v.kind = (uint32_t) kind;
    v.backend = (uint32_t) backend;
    v.type = (uint32_t) vt;
    v.symbolic = symbolic;

    return jitc_var_new(v);
}

uint32_t jitc_var_new_node_1(JitBackend backend, VarKind kind, VarType vt,
                             uint32_t size, bool symbolic,
                             uint32_t a0, Variable *v0, uint64_t payload) {

    if (unlikely(v0->is_dirty())) {
        jitc_eval(thread_state(backend));

        v0 = jitc_var(a0);
        if (v0->is_dirty())
            jitc_raise_dirty_error(a0);
    }

    Variable v;
    v.dep[0] = a0;
    v.literal = payload;
    v.size = size;
    v.kind = (uint32_t) kind;
    v.backend = (uint32_t) backend;
    v.type = (uint32_t) vt;
    v.symbolic = symbolic;

    jitc_var_inc_ref(a0, v0);

    return jitc_var_new(v);
}

uint32_t jitc_var_new_node_2(JitBackend backend, VarKind kind, VarType vt,
                             uint32_t size, bool symbolic,
                             uint32_t a0, Variable *v0,
                             uint32_t a1, Variable *v1, uint64_t payload) {

    if (unlikely(v0->is_dirty() || v1->is_dirty())) {
        jitc_eval(thread_state(backend));

        v0 = jitc_var(a0);
        if (v0->is_dirty())
            jitc_raise_dirty_error(a0);

        v1 = jitc_var(a1);
        if (v1->is_dirty())
            jitc_raise_dirty_error(a1);
    }

    Variable v;
    v.dep[0] = a0;
    v.dep[1] = a1;
    v.literal = payload;
    v.size = size;
    v.kind = (uint32_t) kind;
    v.backend = (uint32_t) backend;
    v.type = (uint32_t) vt;
    v.symbolic = symbolic;

    jitc_var_inc_ref(a0, v0);
    jitc_var_inc_ref(a1, v1);

    return jitc_var_new(v);
}

uint32_t jitc_var_new_node_3(JitBackend backend, VarKind kind, VarType vt,
                             uint32_t size, bool symbolic,
                             uint32_t a0, Variable *v0, uint32_t a1, Variable *v1,
                             uint32_t a2, Variable *v2, uint64_t payload) {
    if (unlikely(v0->is_dirty() || v1->is_dirty() || v2->is_dirty())) {
        jitc_eval(thread_state(backend));

        v0 = jitc_var(a0);
        if (v0->is_dirty())
            jitc_raise_dirty_error(a0);

        v1 = jitc_var(a1);
        if (v1->is_dirty())
            jitc_raise_dirty_error(a1);

        v2 = jitc_var(a2);
        if (v2->is_dirty())
            jitc_raise_dirty_error(a2);
    }

    Variable v;
    v.dep[0] = a0;
    v.dep[1] = a1;
    v.dep[2] = a2;
    v.literal = payload;
    v.size = size;
    v.kind = (uint32_t) kind;
    v.backend = (uint32_t) backend;
    v.type = (uint32_t) vt;
    v.symbolic = symbolic;

    jitc_var_inc_ref(a0, v0);
    jitc_var_inc_ref(a1, v1);
    jitc_var_inc_ref(a2, v2);

    return jitc_var_new(v);
}

uint32_t jitc_var_new_node_4(JitBackend backend, VarKind kind, VarType vt,
                             uint32_t size, bool symbolic,
                             uint32_t a0, Variable *v0, uint32_t a1, Variable *v1,
                             uint32_t a2, Variable *v2, uint32_t a3, Variable *v3,
                             uint64_t payload) {
    if (unlikely(v0->is_dirty() || v1->is_dirty() || v2->is_dirty() || v3->is_dirty())) {
        jitc_eval(thread_state(backend));

        v0 = jitc_var(a0);
        if (v0->is_dirty())
            jitc_raise_dirty_error(a0);

        v1 = jitc_var(a1);
        if (v1->is_dirty())
            jitc_raise_dirty_error(a1);

        v2 = jitc_var(a2);
        if (v2->is_dirty())
            jitc_raise_dirty_error(a2);

        v3 = jitc_var(a3);
        if (v3->is_dirty())
            jitc_raise_dirty_error(a3);
    }

    Variable v;
    v.dep[0] = a0;
    v.dep[1] = a1;
    v.dep[2] = a2;
    v.dep[3] = a3;
    v.literal = payload;
    v.size = size;
    v.kind = (uint32_t) kind;
    v.backend = (uint32_t) backend;
    v.type = (uint32_t) vt;
    v.symbolic = symbolic;

    jitc_var_inc_ref(a0, v0);
    jitc_var_inc_ref(a1, v1);
    jitc_var_inc_ref(a2, v2);
    jitc_var_inc_ref(a3, v3);

    return jitc_var_new(v);
}

void jitc_var_set_callback(uint32_t index,
                           void (*callback)(uint32_t, int, void *),
                           void *data,
                           bool is_internal) {
    Variable *v = jitc_var(index);

    jitc_log(Debug, "jit_var_set_callback(r%u): " DRJIT_PTR " (" DRJIT_PTR ")",
            index, (uintptr_t) callback, (uintptr_t) data);

    VariableExtra *extra = jitc_var_extra(v);
    if (unlikely(callback && extra->callback))
        jitc_fail("jit_var_set_callback(): a callback was already set!");

    extra->callback = callback;
    extra->callback_data = data;
    extra->callback_internal = is_internal;
}

/// Query the device associated with a variable
int jitc_var_device(uint32_t index) {
    const Variable *v = jitc_var(index);

    if (v->is_evaluated())
        return jitc_malloc_device(v->data);

    return thread_state(v->backend)->device;
}

/// Mark a variable as a scatter operation that writes to 'target'
void jitc_var_mark_side_effect(uint32_t index) {
    if (index == 0)
        return;

    Variable *v = jitc_var(index);
    v->side_effect = true;

    jitc_log(Debug, "jit_var_mark_side_effect(r%u)%s", index,
             v->symbolic ? " [symbolic]" : "");

    ThreadState *ts = thread_state(v->backend);
    std::vector<uint32_t> &output =
        v->symbolic ? ts->side_effects_symbolic : ts->side_effects;
    output.push_back(index);
}

/// Return a human-readable summary of the contents of a variable
const char *jitc_var_str(uint32_t index) {
    const Variable *v = jitc_var(index);

    if (!v->is_literal() && (!v->is_evaluated() || v->is_dirty())) {
        jitc_var_eval(index);
        v = jitc_var(index);

        if (v->is_dirty())
            jitc_raise_dirty_error(index);
    }

    size_t size            = v->size,
           isize           = type_size[v->type],
           limit_remainder = std::min(5u, (state.print_limit + 3) / 4) * 2;
    VarType vt = (VarType) v->type;
    JitBackend backend = (JitBackend) v->backend;
    bool is_evaluated = v->is_evaluated();
    const void *v_data = v->data;

    uint8_t dst[8] { };

    if (v->is_literal())
        memcpy(dst, &v->literal, isize);

    var_buffer.clear();
    var_buffer.put('[');
    for (uint32_t i = 0; i < size; ++i) {
        if (size > state.print_limit && i == limit_remainder / 2) {
            var_buffer.fmt(".. %zu skipped .., ", size - limit_remainder);
            i = (uint32_t) (size - limit_remainder / 2 - 1);
            continue;
        }

        if (is_evaluated) {
            const uint8_t *src_offset = (const uint8_t *) v_data + i * isize;
            jitc_memcpy((JitBackend) backend, dst, src_offset, isize);
        }

        const char *comma = i + 1 < (uint32_t) size ? ", " : "";
        switch (vt) {
            case VarType::Bool:    var_buffer.fmt("%"   PRIu8  "%s", *(( uint8_t *) dst), comma); break;
            case VarType::Int8:    var_buffer.fmt("%"   PRId8  "%s", *((  int8_t *) dst), comma); break;
            case VarType::UInt8:   var_buffer.fmt("%"   PRIu8  "%s", *(( uint8_t *) dst), comma); break;
            case VarType::Int16:   var_buffer.fmt("%"   PRId16 "%s", *(( int16_t *) dst), comma); break;
            case VarType::UInt16:  var_buffer.fmt("%"   PRIu16 "%s", *((uint16_t *) dst), comma); break;
            case VarType::Int32:   var_buffer.fmt("%"   PRId32 "%s", *(( int32_t *) dst), comma); break;
            case VarType::UInt32:  var_buffer.fmt("%"   PRIu32 "%s", *((uint32_t *) dst), comma); break;
            case VarType::Int64:   var_buffer.fmt("%"   PRId64 "%s", *(( int64_t *) dst), comma); break;
            case VarType::UInt64:  var_buffer.fmt("%"   PRIu64 "%s", *((uint64_t *) dst), comma); break;
            case VarType::Float16: var_buffer.fmt("%g%s", float(*((drjit::half *) dst)), comma); break;
            case VarType::Float32: var_buffer.fmt("%g%s", *((float *) dst), comma); break;
            case VarType::Float64: var_buffer.fmt("%g%s", *((double *) dst), comma); break;
            default: jitc_fail("jit_var_str(): unsupported type!");
        }
    }
    var_buffer.put(']');
    return var_buffer.get();
}

void jitc_raise_dirty_error(uint32_t index) {
    jitc_raise(
        "Variable r%u remains dirty despite an attempt to evaluate it.\n"
        "This normally indicates the following situation:\n"
        "\n"
        "1. You executed an operation causing a *side effect*, e.g., a\n"
        "\n"
        "    - Scatter: dr.scatter(), dr.scatter_reduce(), etc., or\n"
        "\n"
        "    - Reduction (via the 'symbolic' strategy): dr.reduce(), \n"
        "      dr.block_reduce(), dr.all(), dr.sum(), dr.min(), etc.\n"
        "\n"
        "    - Indirect assignment: a[index_vector] = ...\n"
        "\n"
        "2. You did so within a symbolic operation such as dr.switch(),\n"
        "   dr.if_stmt(), dr.while_loop(), etc. Or perhaps you are using\n"
        "   @dr.syntax-decorated functions that automatically inserts\n"
        "   calls to such symbolic operations. You can read more about\n"
        "   symbolic execution here:\n"
        "   https://drjit.readthedocs.io/en/latest/cflow.html#symbolic-versus-evaluated-modes\n"
        "\n"
        "3. You then tried to evaluate the modified array, while still\n"
        "   inside the symbolic operation.\n"
        "\n"
        "This is not permitted. Side effects inside symbolic regions are\n"
        "tracked by Dr.Jit, but they cannot be materialized until the\n"
        "program has exited the outermost symbolic operation.\n"
        "\n"
        "Here is an example of a histogram routine with this flaw:\n"
        "\n"
        "from drjit.auto import UInt32, Float\n"
        "\n"
        "@dr.syntax\n"
        "def histogram(index: UInt32, bin_count: int = 10) -> Float:\n"
        "    hist = dr.zeros(Float, bin_count)\n"
        "    if index < bin_count:\n"
        "        dr.scatter_add(hist, 1, index)\n"
        "        hist /= len(index) # <-- oops\n"
        "    return hist\n"
        "\n"
        "This example can be fixed by dedenting the commented line so that\n"
        "it is no longer contained within the symbolic 'if' statement.\n",
        index
    );
}


static void jitc_raise_symbolic_error(const char *func, uint32_t index) {
    jitc_raise(
        "%s(r%u): not permitted.\n\n"
        "You performed an operation that tried to evalute a *symbolic*\n"
        "variable which is not permitted.\n\n"
        "Tracing operations like dr.while_loop(), dr.if_stmt(), dr.switch(),\n"
        "dr.dispatch(), etc., employ such symbolic variables to call code with\n"
        "abstract inputs and record the resulting computation. It is also\n"
        "possible that you used ordinary Python loops/if statements together\n"
        "with the @dr.syntax decorator, which automatically rewrites code to\n"
        "use such tracing operations. The following operations cannot be \n"
        "performed on symbolic variables:\n"
        "\n"
        " - You cannot use dr.eval() or dr.schedule() to evaluate them.\n"
        "\n"
        " - You cannot print() their contents. (But you may use dr.print() to\n"
        "   print them *asynchronously*)\n"
        "\n"
        " - You cannot perform reductions that would require evaluation of the\n"
        "   entire input array (e.g. dr.all(x > 0, axis=None) to check if the\n"
        "   elements of an array are positive).\n"
        "\n"
        " - you cannot convert them to NumPy/PyTorch/TensorFlow/JAX arrays.\n"
        "\n"
        " - You cannot access specific elements of 1D arrays using indexing\n"
        "   operations (this would require the contents to be known.)\n"
        "\n"
        "The common pattern of these limitation is that the contents of symbolic\n"
        "of variables are *simply not known*. Any attempt to access or otherwise\n"
        "reveal their contents is therefore doomed to fail.\n"
        "\n"
        "Symbolic variables can be inconvenient for debugging, which often\n"
        "requires adding print() statements or stepping through a program while\n"
        "investigating intermediate results. If you wish to do this, then you\n"
        "should switch Dr.Jit from *symbolic* into *evaluated* mode.\n"
        "\n"
        "This mode tends to be more expensive in terms of memory storage and\n"
        "bandwidth, which is why it is not enabled by default. Please see the\n"
        "Dr.Jit documentation for more information on symbolic and evaluated\n"
        "evaluation modes:\n\n"
        "https://drjit.readthedocs.io/en/latest/cflow.html#symbolic-versus-evaluated-modes",
        func, index);
}

static void jitc_raise_consumed_error(const char *func, uint32_t index) {
    jitc_raise("%s(r%u): the provided variable of kind \"%s\" can only be "
               "evaluated once and was consumed by a prior operation",
               func, index, var_kind_name[jitc_var(index)->kind]);
}

/// Force-evaluate a variable of type 'literal' or 'undefined'
uint32_t jitc_var_eval_force(uint32_t index, Variable &v_, void **ptr_out) {
    Variable v = v_;
    uint32_t isize = type_size[v.type];

    void *ptr = jitc_malloc((JitBackend) v.backend, v.size * (size_t) isize);

    if (v.is_literal()) {
        jitc_memset_async((JitBackend) v.backend, ptr, v.size, isize,
                          &v.literal);
    }

    uint32_t result = jitc_var_mem_map((JitBackend) v.backend, (VarType) v.type,
                                       ptr, v.size, 1);

    if (v.is_undefined()) {
        // Notify the thread_state that this allocation should not be
        // initialized for recording.
        ThreadLocal &tl = jitc_thread_local();
        if (tl.ts_llvm)
            tl.ts_llvm->notify_init_undefined(result);
#if defined(DRJIT_ENABLE_CUDA)
        if (tl.ts_cuda)
            tl.ts_cuda->notify_init_undefined(result);
#endif
#if defined(DRJIT_ENABLE_METAL)
        if (tl.ts_metal)
            tl.ts_metal->notify_init_undefined(result);
#endif
    }

    jitc_log(Debug,
             "jit_var_eval(): %s r%u[%u] = data(" DRJIT_PTR ") [copy of r%u]",
             type_name[v.type], result, v.size, (uintptr_t) ptr, index);

    *ptr_out = ptr;

    return result;
}

uint32_t jitc_var_data(uint32_t index, bool eval_dirty, void **ptr_out) {
    if (index == 0) {
        *ptr_out = nullptr;
        return 0;
    }

    Variable *v = jitc_var(index);
    if (v->is_literal() || v->is_undefined()) {
        return jitc_var_eval_force(index, *v, ptr_out);
    } else if (v->is_evaluated()) {
        if (v->is_dirty() && eval_dirty) {
            jitc_eval(thread_state(v->backend));
            v = jitc_var(index);

            if (unlikely(v->is_dirty()))
                jitc_raise_dirty_error(index);
        }
    } else if (v->is_node()) {
        jitc_var_eval(index);
        v = jitc_var(index);
        if (unlikely(!v->is_evaluated()))
            jitc_fail("jitc_var_data(): evaluation of variable r%u failed!", index);
    } else {
        jitc_fail("jitc_var_data(): unhandled variable r%u!", index);
    }

    *ptr_out = v->data;
    jitc_var_inc_ref(index, v);

    return index;
}

VarState jitc_var_state(uint32_t index) {
    if (index == 0)
        return VarState::Invalid;
    const Variable *v = jitc_var(index);
    if (v->symbolic)
        return VarState::Symbolic;
    else if (v->is_dirty())
        return VarState::Dirty;
    else if (v->is_evaluated())
        return VarState::Evaluated;
    else if (v->is_literal())
        return VarState::Literal;
    else if (v->is_undefined())
        return VarState::Undefined;
    else
        return VarState::Unevaluated;
}

VarInfo jitc_var_info(uint32_t index) {
    VarInfo info{};

    Variable *var = jitc_var(index);

    info.backend = (JitBackend)var->backend;
    info.type = (VarType)var->type;
    info.state = jitc_var_state(index);
    info.size = var->size;
    info.is_array = var->is_array();
    info.is_coop_vec = var->coop_vec;
    info.unaligned = var->unaligned;
    if (info.state == VarState::Literal)
        info.literal = var->literal;
    else if (info.state == VarState::Evaluated)
        info.data = var->data;

    return info;
}

/// Schedule a variable \c index for future evaluation via \ref jit_eval()
int jitc_var_schedule(uint32_t index) {
    if (index == 0)
        return 0;

    Variable *v = jitc_var(index);
    if (unlikely(v->symbolic))
        jitc_raise_symbolic_error("jit_var_schedule", index);

    if (unlikely(v->consumed))
        jitc_raise_consumed_error("jit_var_schedule", index);

    if (v->is_node()) {
        thread_state(v->backend)->scheduled.emplace_back(index, v->counter);
        jitc_log(Debug, "jit_var_schedule(r%u)", index);
        return 1;
    } else if (v->is_dirty()) {
        return 1;
    }

    return 0;
}

/// More aggressive version of the above
uint32_t jitc_var_schedule_force(uint32_t index, int *rv) {
    if (index == 0) {
        *rv = 0;
        return 0;
    }

    Variable *v = jitc_var(index);

    if (unlikely(v->symbolic))
        jitc_raise_symbolic_error("jit_var_schedule_force", index);

    if (unlikely(v->consumed))
        jitc_raise_consumed_error("jit_var_schedule_force", index);

    if (v->is_evaluated()) {
        *rv = v->is_dirty();
    } else {
        jitc_log(Debug, "jit_var_schedule_force(r%u)", index);

        if (v->is_literal() || v->is_undefined()) {
            *rv = 0;
            void *unused = nullptr;
            return jitc_var_eval_force(index, *v, &unused);
        } else if (v->is_node()) {
            thread_state(v->backend)->scheduled.emplace_back(index, v->counter);
            *rv = 1;
        } else {
            *rv = 0;
        }
    }

    jitc_var_inc_ref(index, v);

    return index;
}


/// Evaluate the variable \c index right away if it is unevaluated/dirty.
int jitc_var_eval(uint32_t index, bool raise_dirty_error) {
    if (!jitc_var_schedule(index))
        return 0;

    Variable *v = jitc_var(index);
    jitc_eval(thread_state(v->backend));

    v = jitc_var(index);
    if (unlikely(v->is_dirty() && raise_dirty_error))
        jitc_raise_dirty_error(index);
    else if (unlikely(!v->is_evaluated() || !v->data))
        jitc_raise("jit_var_eval(): invalid/uninitialized variable r%u!", index);

    return 1;
}

/// Read a single element of a variable and write it to 'dst'
void jitc_var_read(uint32_t index, size_t offset, void *dst) {
    jitc_var_eval(index);

    const Variable *v = jitc_var(index);
    if (v->size == 1)
        offset = 0;
    else if (unlikely(offset >= (size_t) v->size))
        jitc_raise("jit_var_read(): attempted to access entry %zu in an array of "
                   "size %u!", offset, v->size);

    uint32_t isize = type_size[v->type];
    if (v->is_literal() || v->is_undefined()) {
        memcpy(dst, &v->literal, isize);
    } else if (v->is_evaluated()) {
        if (jitc_flags() & (uint32_t) JitFlag::FreezingScope) {
            const char *hint = "";
            if (!(jitc_flags() & (uint32_t) JitFlag::SymbolicLoops))
                hint = " This could also be caused by an evaluated loop, whose "
                       "loop condition is read in the same way. In that case, "
                       "setting ``JitFlag::SymbolicLoops`` to true might solve "
                       "the issue.";

            jitc_raise(
                "jit_var_read(): reading the contents of an evaluated variable "
                "while recording a frozen function is not permitted, as this "
                "operation cannot be recorded. See "
                "https://drjit.readthedocs.io/en/latest/freeze.html for "
                "details.%s", hint);
        }

        jitc_memcpy((JitBackend) v->backend, dst,
                    (const uint8_t *) v->data + offset * isize, isize);
    } else {
        jitc_fail("jit_var_read(): unhandled variable type!");
    }
}

/// Reverse of jitc_var_read(). Copy 'dst' to a single element of a variable
uint32_t jitc_var_write(uint32_t index_, size_t offset, const void *src) {
    void *ptr = nullptr;
    Ref index = steal(jitc_var_data(index_, true, &ptr));
    Variable *v = jitc_var(index);

    // Check if it is safe to write directly
    if (v->ref_count > 2) { // 1 from original array, 1 from jitc_var_data() above
        index = steal(jitc_var_copy(index));

        // The above operation may have invalidated 'v'
        v = jitc_var(index);
    }

    if (unlikely(offset >= (size_t) v->size))
        jitc_raise("jit_var_write(): attempted to access entry %zu in an array of "
                   "size %u!", offset, v->size);

    uint32_t isize = type_size[v->type];
    uint8_t *dst = (uint8_t *) v->data + offset * isize;

    jitc_poke((JitBackend) v->backend, dst, src, isize);

    return index.release();
}

/// Register an existing variable with the JIT compiler
uint32_t jitc_var_mem_map(JitBackend backend, VarType type, void *ptr,
                          size_t size, int free) {
    if (unlikely(size == 0))
        return 0;

    jitc_check_size("jit_var_mem_map", size);

    // Metal: Float64 buffers cannot be zero-copy mapped — the host layout
    // (IEEE 754 double) does not match the device layout (Float32, since Apple
    // GPUs lack hardware FP64). Delegate to jitc_var_mem_copy, which converts
    // the host doubles to Float32.
#if defined(DRJIT_ENABLE_METAL)
    if (jitc_is_metal(backend) && type == VarType::Float64) {
        return jitc_var_mem_copy(backend, VarType::Float64, ptr, size,
                                 /*from_host=*/true);
    }
#endif

    Variable v;
    v.kind = (uint32_t) VarKind::Evaluated;
    v.type = (uint32_t) type;
    v.backend = (uint32_t) backend;
    v.data = ptr;
    v.size = (uint32_t) size;
    v.retain_data = free == 0;

    if (jitc_is_llvm(backend)) {
        uintptr_t align =
            std::min(64u, jitc_llvm_vector_width * type_size[(int) type]);
        v.unaligned = uintptr_t(ptr) % align != 0;
    }

    return jitc_var_new(v, true);
}

/// Copy a memory region onto the device and return its variable index
uint32_t jitc_var_mem_copy(JitBackend backend, VarType vtype, const void *ptr,
                           size_t size, bool from_host) {
    if (unlikely(size == 0))
        return 0;

    jitc_check_size("jit_var_mem_copy", size);

    std::unique_ptr<float[]> f32_buf;
#if defined(DRJIT_ENABLE_METAL)
    // Metal does not support double precision
    if (jitc_is_metal(backend) && vtype == VarType::Float64 && from_host) {
        jitc_metal_warn_float64_demotion_once();
        const double *src = (const double *) ptr;
        f32_buf.reset(new float[size]);
        for (size_t i = 0; i < size; i++)
            f32_buf[i] = (float) src[i];
        ptr = f32_buf.get();
        vtype = VarType::Float32;
    }
#endif

    size_t total_size = (size_t) size * (size_t) type_size[(int) vtype];
    void *target_ptr;

    if (from_host) {
        if (jitc_is_gpu(backend)) {
            // Stage through a pinned/Shared host buffer, releasing the lock
            // only around the host memcpy; jitc_memcpy_async() then enqueues
            // the device copy with the lock held.
            target_ptr = jitc_malloc(backend, total_size);
            void *host_ptr = jitc_malloc(backend, total_size, /*shared=*/true);
            {
                unlock_guard guard(state.lock);
                memcpy(host_ptr, ptr, total_size);
            }
            jitc_memcpy_async(backend, target_ptr, host_ptr, total_size);
            jitc_free(host_ptr);
        } else {
            // LLVM: target is host-accessible; memcpy synchronously.
            target_ptr =
                jitc_malloc(JitBackend::LLVM, total_size, /*shared=*/true);
            unlock_guard guard(state.lock);
            std::memcpy(target_ptr, ptr, total_size);
        }
    } else {
        // Async device-to-device copy on `backend`'s stream.
        target_ptr = jitc_malloc(backend, total_size);
        jitc_memcpy_async(backend, target_ptr, ptr, total_size);
    }

    uint32_t index = jitc_var_mem_map(backend, vtype, target_ptr, size, true);
    jitc_log(Debug,
             "jit_var_mem_copy(): %s r%u[%zu] = copy_from(%s, " DRJIT_PTR ")",
             type_name[(int) vtype], index, size,
             from_host ? "host" : "device", (uintptr_t) ptr);
    return index;
}

uint32_t jitc_var_copy(uint32_t index) {
    if (index == 0)
        return 0;

    Variable *v = jitc_var(index);
    if (v->is_dirty()) {
        jitc_var_eval(index);
        v = jitc_var(index);
        if (unlikely(v->is_dirty()))
            jitc_raise_dirty_error(index);
    }

    if (unlikely(v->consumed))
        jitc_raise_consumed_error("jitc_var_copy", index);

    uint32_t result;
    VarType vt = (VarType) v->type;
    uint32_t size = v->size;

    if (v->is_evaluated()) {
        JitBackend backend = (JitBackend) v->backend;
        result = jitc_var_mem_copy(backend, vt, v->data, size,
                                   /*from_host=*/false);
    } else {
        Variable v2;
        v2.type = (uint32_t) vt;
        v2.backend = v->backend;
        v2.symbolic = v->symbolic;
        v2.size = size;

        if (v->is_literal() || v->is_undefined()) {
            v2.kind = v->kind;
            v2.literal = v->literal;
        } else {
            v2.kind = (uint32_t) VarKind::Bitcast;
            v2.dep[0] = index;
            jitc_var_inc_ref(index, v);
        }

        result = jitc_var_new(v2, true);
    }

    jitc_log(Debug, "jit_var_copy(): %s r%u[%u] = r%u", type_name[(int) vt],
             result, size, index);

    return result;
}

uint32_t jitc_var_copy_opaque(uint32_t index) {
    if (index == 0)
        return 0;

    Variable *v = jitc_var(index);

    if (unlikely(v->symbolic))
        jitc_raise_symbolic_error("jitc_var_copy_opaque", index);

    if (unlikely(v->consumed))
        jitc_raise_consumed_error("jitc_var_copy_opaque", index);

    // Materializing a literal or undefined variable already yields a fresh
    // allocation, no further copy needed
    if (v->is_literal() || v->is_undefined()) {
        void *unused = nullptr;
        return jitc_var_eval_force(index, *v, &unused);
    }

    // Evaluate 'index' itself rather than a duplicate of its computation
    // graph, so that both it and the copy end up backed by memory
    jitc_var_eval(index);

    v = jitc_var(index);
    JitBackend backend = (JitBackend) v->backend;
    VarType vt = (VarType) v->type;
    uint32_t size = v->size;
    void *data = v->data;

    uint32_t result = jitc_var_mem_copy(backend, vt, data, size,
                                        /*from_host=*/false);

    jitc_log(Debug, "jit_var_copy_opaque(): %s r%u[%u] = r%u",
             type_name[(int) vt], result, size, index);

    return result;
}

uint32_t jitc_var_shrink(uint32_t index, size_t size) {
    if (index == 0 || size == 0)
        return 0;
    Variable *v = jitc_var(index);
    if ((size_t) v->size == size) {
        jitc_var_inc_ref(index, v);
        return index;
    }
    if ((size_t) v->size < size)
        jitc_raise("jit_var_shrink(r%u): requested size (%zu) exceeds current "
                   "size (%u)!", index, size, v->size);

    VarType vt = (VarType) v->type;
    JitBackend backend = (JitBackend) v->backend;

    uint32_t result;
    if (v->is_literal()) {
        result = jitc_var_literal(backend, vt, &v->literal, size, 0);
    } else {
        void *dst_addr = nullptr;
        Ref dst = steal(jitc_var_data(index, false, &dst_addr));

        result = jitc_var_mem_map(backend, vt, dst_addr, size, false);
        jitc_var(result)->dep[3] = index;
        jitc_var_inc_ref(index);
    }

    jitc_log(Debug, "jit_var_shrink(): %s r%u[%zu] = shrink(r%u)",
             type_name[(int) vt], result, size, index);

    return result;
}

uint32_t jitc_var_resize(uint32_t index, size_t size) {
    if (index == 0 && size == 0)
        return 0;

    jitc_check_size("jit_var_resize", size);

    Variable *v = jitc_var(index);
    VarType vt = (VarType) v->type;
    if (unlikely(v->consumed))
        jitc_raise_consumed_error("jitc_var_resize", index);

    if (v->size == size) {
        jitc_var_inc_ref(index, v);
        return index; // Nothing to do
    } else if (v->size != 1 && !v->is_literal()) {
        jitc_raise("jit_var_resize(): variable %u must be scalar or a literal constant!", index);
    }

    if (v->is_dirty()) {
        jitc_eval(thread_state(v->backend));
        v = jitc_var(index);
        if (v->is_dirty())
            jitc_raise_dirty_error(index);
    }

    uint32_t result;
    if (v->is_literal()) {
        result = jitc_var_literal((JitBackend) v->backend, (VarType) v->type,
                                  &v->literal, size, 0);
    } else {
        Variable v2;
        v2.kind = (uint32_t) VarKind::Bitcast;
        v2.type = v->type;
        v2.backend = v->backend;
        v2.symbolic = v->symbolic;
        v2.size = (uint32_t) size;
        v2.dep[0] = index;
        v2.coop_vec = v->coop_vec;
        v2.array_length = v->array_length;
        jitc_var_inc_ref(index, v);
        result = jitc_var_new(v2, true);
    }

    jitc_log(Debug, "jit_var_resize(): %s r%u[%zu] = resize(r%u)",
             type_name[(int) vt], result, size, index);

    return result;
}

/// Migrate a variable to a different backend
uint32_t jitc_var_migrate(uint32_t src_index, JitBackend dst_backend) {
    if (src_index == 0)
        return 0;

    Variable *v = jitc_var(src_index);
    JitBackend backend = (JitBackend) v->backend;

    if (v->is_literal() || v->is_undefined()) {
        size_t size = v->size;
        void *ptr = jitc_malloc(dst_backend, type_size[v->type] * size);
        v = jitc_var(src_index);

        if (v->is_literal()) {
            if (dst_backend == JitBackend::None) {
                switch (type_size[v->type]) {
                    case 1: {
                        uint8_t *p = (uint8_t *) ptr, q = (uint8_t) v->literal;
                        for (size_t i = 0; i < size; ++i)
                            p[i] = q;
                        break;
                    }
                    case 2: {
                        uint16_t *p = (uint16_t *) ptr, q = (uint16_t) v->literal;
                        for (size_t i = 0; i < size; ++i)
                            p[i] = q;
                        break;
                    }
                    case 4: {
                        uint32_t *p = (uint32_t *) ptr, q = (uint32_t) v->literal;
                        for (size_t i = 0; i < size; ++i)
                            p[i] = q;
                        break;
                    }
                    case 8: {
                        uint64_t *p = (uint64_t *) ptr, q = (uint64_t) v->literal;
                        for (size_t i = 0; i < size; ++i)
                            p[i] = q;
                        break;
                    }
                    default:
                        jitc_fail("jit_var_migrate(): invalid element size!");
                }
            } else {
                jitc_memset_async(dst_backend, ptr, (uint32_t) size,
                                  type_size[v->type], &v->literal);
            }
        }

        return jitc_var_mem_map(backend, (VarType) v->type, ptr, v->size, 1);
    }

    if (!v->is_evaluated() || v->is_dirty()) {
        jitc_var_eval(src_index);
        v = jitc_var(src_index);
    }
    JitBackend src_backend = JitBackend::None;
    void *src_ptr = v->data,
         *dst_ptr;

    auto it = state.alloc_used.find((uintptr_t) v->data);
    if (unlikely(it == state.alloc_used.end())) {
        /* Cannot resolve pointer to allocation, it was likely
           created by another framework */
#if defined(DRJIT_ENABLE_CUDA)
        if (jitc_is_cuda(v->backend)) {
            int type;
            ThreadState *ts = thread_state(v->backend);
            scoped_set_context guard(ts->context);
            cuda_check(cuPointerGetAttribute(
                &type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (CUdeviceptr) v->data));
            if (type == CU_MEMORYTYPE_HOST) {
                src_backend = JitBackend::None;
            } else {
                src_backend = JitBackend::CUDA;
            }
        } else
#endif
        if (jitc_is_metal(v->backend)) {
            src_backend = JitBackend::Metal;
        } else {
            src_backend = JitBackend::None;
        }

        size_t size = (size_t) type_size[v->type] * v->size;
        dst_ptr = jitc_malloc(dst_backend, size);
        jitc_memcpy_async(backend, dst_ptr, src_ptr, size);
    } else {
        auto [size, sb, ss, device] = alloc_info_decode(it->second);
        (void) size; (void) ss; (void) device;
        src_backend = sb;
        dst_ptr = jitc_malloc_migrate(src_ptr, dst_backend, 0);
    }

    uint32_t dst_index = src_index;

    v = jitc_var(src_index);
    if (src_ptr != dst_ptr) {
        Variable v2 = *v;
        memset(v2.dep, 0, sizeof(v2.dep));
        v2.kind = (uint32_t) VarKind::Evaluated;
        v2.data = dst_ptr;
        v2.retain_data = false;
        v2.ref_count = 0;
        v2.ref_count_se = 0;
        v2.extra = 0;
        dst_index = jitc_var_new(v2);
    } else {
        jitc_var_inc_ref(dst_index, v);
    }

    jitc_log(Debug,
             "jit_var_migrate(r%u <- r%u, " DRJIT_PTR " <- " DRJIT_PTR
             ", %s <- %s)",
             dst_index, src_index, (uintptr_t) dst_ptr, (uintptr_t) src_ptr,
             jitc_backend_name(dst_backend),
             jitc_backend_name(src_backend));

    return dst_index;
}

uint32_t jitc_var_mask_default(JitBackend backend, size_t size) {
    jitc_check_size("jit_var_mask_default", size);

    if (jitc_is_gpu(backend)) {
        bool value = true;
        return jitc_var_literal(backend, VarType::Bool, &value, size, 0);
    } else {
        // Ignore SIMD lanes that lie beyond the end of the range
        Ref counter = steal(jitc_var_counter(backend, size, false));
        Variable *v_counter = jitc_var(counter);
        return jitc_var_new_node_1(backend, VarKind::DefaultMask, VarType::Bool,
                                   v_counter->size, v_counter->symbolic,
                                   counter, v_counter);
    }
}

/// Return the 'VariableExtra' record associated with a variable (or create it)
VariableExtra *jitc_var_extra(Variable *v) {
    State &st = ::state;

    uint32_t index = v->extra;
    if (!index) {
        std::vector<uint32_t> &unused = st.unused_extra;
        if (unused.empty()) {
            index = (uint32_t) st.extra.size();
            st.extra.emplace_back();
        } else {
            index = unused.back();
            unused.pop_back();
        }
        v->extra = index;
        st.extra[index] = VariableExtra();
    }

    return &st.extra[index];
}

uint32_t jitc_var_mask_peek(JitBackend backend) {
    std::vector<uint32_t> &stack = thread_state(backend)->mask_stack;

    if (stack.empty()) {
        return 0;
    } else {
        uint32_t index = stack.back();
        jitc_var_inc_ref(index);
        return index;
    }
}

void jitc_var_mask_push(JitBackend backend, uint32_t index) {
    jitc_log(Debug, "jit_var_mask_push(r%u)", index);
    jitc_var_inc_ref(index);
    thread_state(backend)->mask_stack.push_back(index);
}

uint32_t jitc_var_mask_apply(uint32_t index, uint32_t size) {
    const Variable *v = jitc_var(index);
    JitBackend backend = (JitBackend) v->backend;

    if ((VarType) v->type != VarType::Bool)
        jitc_raise("jit_var_mask_apply(): the mask parameter was not a boolean array!");

    std::vector<uint32_t> &stack = thread_state(backend)->mask_stack;
    Ref mask;
    if (!stack.empty()) {
        uint32_t index_2 = stack.back(),
                 size_2  = jitc_var(index_2)->size;

        // Use mask from the mask stack if its size is compatible
        if (size == 1 || size_2 == 1 || size_2 == size)
            mask = borrow(index_2);
    }

    if (jitc_is_llvm(backend)) {
        Ref default_mask = steal(jitc_var_mask_default(backend, size));
        if (!mask) {
            mask = borrow(default_mask);
        } else if (jitc_var(mask)->is_evaluated() && size == 1) {
            // Scalar evaluated parameters get broadcasted, we need to re-apply the default mask
            mask = steal(jitc_var_and(mask, default_mask));
        }
    }

    uint32_t result;
    // Combine given mask with mask stack
    if (mask) {
        result = jitc_var_and(mask, index);
    } else {
        result = jitc_var_resize(index, size);
    }

    return result;
}

void jitc_var_mask_pop(JitBackend backend) {
    std::vector<uint32_t> &stack = thread_state(backend)->mask_stack;
    if (unlikely(stack.empty()))
        jitc_raise("jit_var_mask_pop(): stack underflow!");

    jitc_log(Debug, "jit_var_mask_pop()");

    uint32_t index = stack.back();
    stack.pop_back();
    jitc_var_dec_ref(index);
}

/// Return an implicit mask for operations within a virtual function call
uint32_t jitc_var_call_mask(JitBackend backend) {
    if (jitc_is_llvm(backend)) {
        return jitc_var_new_node_0(backend, VarKind::CallMask, VarType::Bool, 1, 1);
    } else {
        bool value = true;
        return jitc_var_literal(backend, VarType::Bool, &value, 1, 0);
    }
}

uint32_t jitc_simd_width(JitBackend backend) {
    switch (backend) {
        case JitBackend::CUDA: return 32;
        case JitBackend::LLVM: return jitc_llvm_vector_width;
#if defined(DRJIT_ENABLE_METAL)
        case JitBackend::Metal: return thread_state(backend)->metal_simd_width;
#endif
        default: return 1;
    }
}

static bool jitc_can_simd_reduce(JitBackend backend, VarType vt, ReduceOp op) {
    bool is_float = jitc_is_float(vt),
         is_bool = vt == VarType::Bool;
    if (!(is_float || is_bool || jitc_is_int(vt)))
        return false;

    switch (op) {
        case ReduceOp::Add:
        case ReduceOp::Mul:
            // The reduction kernels accumulate half precision inputs in single
            // precision, which an in-register pre-reduction would forgo
            if (vt == VarType::Float16 || is_bool)
                return false;
            break;

        case ReduceOp::Min:
        case ReduceOp::Max:
            if (is_bool)
                return false;
            break;

        case ReduceOp::And:
        case ReduceOp::Or:
            if (is_float)
                return false;
            break;

        default:
            return false;
    }

    uint32_t tsize = type_size[(int) vt];
    if (jitc_is_cuda(backend)) {
#if defined(DRJIT_ENABLE_CUDA)
        const ThreadState *ts = thread_state(backend);
        return (tsize >= 4 || is_bool) && ts->ptx_version >= 63 &&
               ts->compute_capability >= 70;
#else
        return false;
#endif
    } else if (jitc_is_metal(backend)) {
#if defined(DRJIT_ENABLE_METAL)
        // SIMD-group operations appear to be buggy on older Metal drivers
        return tsize <= 4 && state.metal_devices[thread_state(backend)->device].supports_metal4;
#else
        return false;
#endif
    } else {
        return true;
    }
}

uint32_t jitc_var_simd_reduce_block(ReduceOp op, uint32_t index, uint32_t block_size) {
    if (block_size == 0)
        jitc_raise("jit_var_simd_reduce(): 'block_size' must be positive!");
    if (!index)
        return 1;

    const Variable *v = jitc_var(index);
    JitBackend backend = (JitBackend) v->backend;

    // Kernels are assembled in creation order, so a pending reordering would
    // precede the reduction and leave the lanes with non-consecutive entries
    if (v->size == 1 || v->symbolic || v->is_literal() || v->is_evaluated() ||
        jit_flag(JitFlag::SymbolicScope) || state.reorder_count ||
        !jitc_can_simd_reduce(backend, (VarType) v->type, op))
        return 1;

    // Largest power of two dividing the block size, capped at the SIMD width
    return std::min(block_size & (0u - block_size), jitc_simd_width(backend));
}

uint32_t jitc_var_simd_reduce(ReduceOp op, uint32_t index, uint32_t *block_size) {
    uint32_t eff = jitc_var_simd_reduce_block(op, index, *block_size);
    *block_size = eff;

    if (eff == 1) {
        jitc_var_inc_ref(index);
        return index;
    }

    const Variable *v = jitc_var(index);
    JitBackend backend = (JitBackend) v->backend;
    VarType vt = (VarType) v->type;

    uint32_t size = v->size,
             reduced = ceil_div(size, eff);

    void *target_addr = jitc_malloc(backend, (size_t) reduced * type_size[(int) vt]);
    thread_state(backend)->notify_simd_reduce_target(target_addr, eff);

    Ref target = steal(jitc_var_mem_map(backend, vt, target_addr, reduced, 1)),
        ptr    = steal(jitc_var_pointer(backend, target_addr, target, 1)),
        mask   = steal(jitc_var_mask_default(backend, size));

    uint64_t literal = (((uint64_t) eff) << 32) | (uint64_t) op;
    uint32_t node = jitc_var_new_node_3(
        backend, VarKind::SimdReduce, VarType::Void, size, false,
        ptr, jitc_var(ptr), index, jitc_var(index), mask, jitc_var(mask), literal);

    jitc_log(Debug, "jit_var_simd_reduce(r%u, op=%s, block_size=%u): r%u (se=r%u)",
             index, red_name[(int) op], eff, (uint32_t) target, node);

    jitc_var_mark_side_effect(node);

    return target.release();
}

/// Evaluate a boolean array for jitc_any()/jitc_all(). These reduce booleans
/// as 32-bit words and pad the input in place to a multiple of 4 bytes, which
/// is only valid for memory allocated by Dr.Jit. Copy mapped memory
/// (``jit_var_mem_map(.., free=0)``, e.g. a zero-copy NumPy array) when its
/// size or alignment would require this.
static Ref jitc_var_reduce_bool_input(uint32_t index) {
    jitc_var_eval(index);
    const Variable *v = jitc_var(index);
    if (v->retain_data &&
        (v->size % 4 != 0 || (uintptr_t) v->data % 4 != 0))
        return steal(jitc_var_copy(index));
    return borrow(index);
}

bool jitc_var_any(uint32_t index) {
    if (!index)
        return false;

    const Variable *v = jitc_var(index);

    if (unlikely((VarType) v->type != VarType::Bool))
        jitc_raise("jit_var_any(r%u): requires a boolean array as input!", index);

    if (v->kind == (uint32_t) VarKind::DefaultMask)
        return true;

    if (v->is_literal())
        return (bool) v->literal;

    Ref input = jitc_var_reduce_bool_input(index);
    v = jitc_var(input);

    return jitc_any((JitBackend) v->backend, (uint8_t *) v->data, v->size);
}

uint32_t jitc_var_any_async(JitBackend backend, uint32_t index) {
    if (!index)
        return jitc_var_bool(backend, false);

    const Variable *v = jitc_var(index);

    if (unlikely((VarType) v->type != VarType::Bool ||
                 (JitBackend) v->backend != backend))
        jitc_raise("jit_var_any_async(r%u): invalid input!", index);

    if (v->is_literal())
        return jitc_var_bool(backend, (bool) v->literal);

    if (v->kind == (uint32_t) VarKind::DefaultMask)
        return jitc_var_bool(backend, true);

    uint8_t *mem = (uint8_t *) jitc_malloc(backend, 4);

    Ref input = jitc_var_reduce_bool_input(index);
    v = jitc_var(input);

    jitc_any_async(backend, (uint8_t *) v->data, v->size, mem);

    return jitc_var_mem_map(backend, VarType::Bool, mem, 1, 1);
}

bool jitc_var_all(uint32_t index) {
    if (!index)
        return true;

    const Variable *v = jitc_var(index);

    if (unlikely((VarType) v->type != VarType::Bool))
        jitc_raise("jit_var_all(r%u): requires a boolean array as input!", index);

    if (v->is_literal())
        return (bool) v->literal;

    Ref input = jitc_var_reduce_bool_input(index);
    v = jitc_var(input);

    return jitc_all((JitBackend) v->backend, (uint8_t *) v->data, v->size);
}

uint32_t jitc_var_all_async(JitBackend backend, uint32_t index) {
    if (!index)
        return jitc_var_bool(backend, true);

    const Variable *v = jitc_var(index);

    if (unlikely((VarType) v->type != VarType::Bool ||
                 (JitBackend) v->backend != backend))
        jitc_raise("jit_var_all_async(r%u): invalid input!", index);

    if (v->is_literal())
        return jitc_var_bool(backend, (bool) v->literal);

    uint8_t *mem = (uint8_t *) jitc_malloc(backend, 4);

    Ref input = jitc_var_reduce_bool_input(index);
    v = jitc_var(input);

    jitc_all_async(backend, (uint8_t *) v->data, v->size, mem);

    return jitc_var_mem_map(backend, VarType::Bool, mem, 1, 1);
}

uint32_t jitc_var_compress(uint32_t index) {
    if (!index)
        return 0;

    const Variable *v = jitc_var(index);
    JitBackend backend = (JitBackend) v->backend;

    if (unlikely((VarType) v->type != VarType::Bool))
        jitc_raise("jit_var_compress(r%u): requires a boolean array as input!", index);

    if (v->is_literal() && v->literal != 0) {
        return jitc_var_counter(backend, v->size, true);
    } else if ((v->is_literal() && v->literal == 0) || v->is_undefined()) {
        return 0;
    } else {
        if (jitc_var_eval(index))
            v = jitc_var(index);

        const uint32_t size_in = v->size;
        const uint8_t *ptr = (const uint8_t *) v->data;

        uint32_t *indices_out = (uint32_t *) jitc_malloc(
            backend, size_in * sizeof(uint32_t));

        uint32_t size_out = jitc_compress(backend, ptr, size_in, indices_out);
        if (size_out > 0) {
            return jitc_var_mem_map(backend, VarType::UInt32, indices_out, size_out, 1);
        } else {
            jitc_free(indices_out);
            return 0;
        }
    }
}

template <typename T> static void jitc_var_reduce_scalar_add(uint32_t size, void *ptr) {
    T value;
    memcpy(&value, ptr, sizeof(T));
    value = T(value * T(size));
    memcpy(ptr, &value, sizeof(T));
}

template <typename T> static void jitc_var_reduce_scalar_mul(uint32_t size, void *ptr) {
    T value;
    memcpy(&value, ptr, sizeof(T));
    value = T(std::pow((double) value, (double) T(size)));
    memcpy(ptr, &value, sizeof(T));
}

void jitc_reduce_scalar_add(VarType vt, uint32_t size, void *ptr) {
    using half = drjit::half;
    switch (vt) {
        case VarType::Int8:    jitc_var_reduce_scalar_add<int8_t>  (size, ptr); break;
        case VarType::UInt8:   jitc_var_reduce_scalar_add<uint8_t> (size, ptr); break;
        case VarType::Int16:   jitc_var_reduce_scalar_add<int16_t> (size, ptr); break;
        case VarType::UInt16:  jitc_var_reduce_scalar_add<uint16_t>(size, ptr); break;
        case VarType::Int32:   jitc_var_reduce_scalar_add<int32_t> (size, ptr); break;
        case VarType::UInt32:  jitc_var_reduce_scalar_add<uint32_t>(size, ptr); break;
        case VarType::Int64:   jitc_var_reduce_scalar_add<int64_t> (size, ptr); break;
        case VarType::UInt64:  jitc_var_reduce_scalar_add<uint64_t>(size, ptr); break;
        case VarType::Float16: jitc_var_reduce_scalar_add<half>    (size, ptr); break;
        case VarType::Float32: jitc_var_reduce_scalar_add<float>   (size, ptr); break;
        case VarType::Float64: jitc_var_reduce_scalar_add<double>  (size, ptr); break;
        default: jitc_raise("jit_var_reduce(): unsupported operand type!");
    }
}

void jitc_reduce_scalar_mul(VarType vt, uint32_t size, void *ptr) {
    using half = drjit::half;
    switch (vt) {
        case VarType::Int8:    jitc_var_reduce_scalar_mul<int8_t>  (size, ptr); break;
        case VarType::UInt8:   jitc_var_reduce_scalar_mul<uint8_t> (size, ptr); break;
        case VarType::Int16:   jitc_var_reduce_scalar_mul<int16_t> (size, ptr); break;
        case VarType::UInt16:  jitc_var_reduce_scalar_mul<uint16_t>(size, ptr); break;
        case VarType::Int32:   jitc_var_reduce_scalar_mul<int32_t> (size, ptr); break;
        case VarType::UInt32:  jitc_var_reduce_scalar_mul<uint32_t>(size, ptr); break;
        case VarType::Int64:   jitc_var_reduce_scalar_mul<int64_t> (size, ptr); break;
        case VarType::UInt64:  jitc_var_reduce_scalar_mul<uint64_t>(size, ptr); break;
        case VarType::Float16: jitc_var_reduce_scalar_mul<half>    (size, ptr); break;
        case VarType::Float32: jitc_var_reduce_scalar_mul<float>   (size, ptr); break;
        case VarType::Float64: jitc_var_reduce_scalar_mul<double>  (size, ptr); break;
        default: jitc_raise("jit_var_reduce(): unsupported operand type!");
    }
}

uint32_t jitc_var_block_reduce(ReduceOp op, uint32_t index, uint32_t block_size, int symbolic) {
    if (index == 0) {
        return 0;
    } else if (block_size == 0) {
        jitc_raise("jitc_var_block_reduce(): block_size cannot be 0!");
    } else if (block_size == 1) {
        jitc_var_inc_ref(index);
        return index;
    }

    const Variable *v = jitc_var(index);
    JitBackend backend = (JitBackend) v->backend;
    VarType vt = (VarType) v->type;
    uint32_t size = v->size,
             reduced = ceil_div(size, block_size);

    if (v->is_literal()) {
        uint64_t value_header = v->literal,
                 value_trailer = v->literal;

        uint32_t trailer_size = size - (reduced - 1) * block_size;

        switch (op) {
            case ReduceOp::Add:
                jitc_reduce_scalar_add(vt, block_size, &value_header);
                jitc_reduce_scalar_add(vt, trailer_size, &value_trailer);
                break;

            case ReduceOp::Mul:
                jitc_reduce_scalar_mul(vt, block_size, &value_header);
                jitc_reduce_scalar_mul(vt, trailer_size, &value_trailer);
                break;

            default:
                break; // Nothing to do for the other reducion types
        }

        Ref result = steal(jitc_var_literal((JitBackend) v->backend, (VarType) v->type, &value_header, reduced, 0));

        if (reduced * block_size != size) {

            Ref trailer = steal(jitc_var_literal((JitBackend) v->backend, (VarType) v->type, &value_trailer, reduced, 0)),
                counter = steal(jitc_var_counter(backend, reduced, true)),
                limit = steal(jitc_var_u32(backend, reduced - 1)),
                mask = steal(jitc_var_lt(counter, limit));
            result = steal(jitc_var_select(mask, result, trailer));
        }

        return result.release();
    }

    if (symbolic == -1) {
        bool can_scatter_reduce = jitc_can_scatter_reduce(backend, vt, op),
             is_evaluated = v->is_evaluated(),
             can_evaluate = !v->symbolic;

        if (can_scatter_reduce != can_evaluate)
            symbolic = can_scatter_reduce; // one strategy admissible
        else if (!can_scatter_reduce) // no strategy
            jitc_raise("jit_var_block_reduce(): neither evaluated nor symbolic "
                       "strategies are available. Please see "
                       "https://drjit.readthedocs.io/en/latest/"
                       "reference.html#drjit.block_reduce for details");
        else if (is_evaluated)
            symbolic = false;
        else // choose based on size
            symbolic = size * type_size[(int) vt] >= 1024u * 1024u * 1024u; // 1 GiB
    }

    if (symbolic == 1) {
        uint64_t identity = jitc_reduce_identity(vt, op);

        uint64_t bsize_u64 = block_size, one_u64 = 1;

        Ref counter = steal(jitc_var_counter(backend, size, true)),
            bsize   = steal(jitc_var_literal(backend, VarType::UInt32, &bsize_u64, 1, 0)),
            offset  = steal(jitc_var_div(counter, bsize)),
            t_mask  = steal(jitc_var_literal(backend, VarType::Bool, &one_u64, 1, 0)),
            target  = steal(jitc_var_literal(backend, vt, &identity, reduced, 0));

        return jitc_var_scatter(target, index, offset, t_mask, op, ReduceMode::Auto);
    } else if (symbolic == 0) {
        jitc_var_eval(index);

        jitc_log(Debug, "jit_var_block_reduce(r%u, block_size=%u)", index, block_size);

        void *out =
            jitc_malloc(backend, reduced * (size_t) type_size[(int) vt]);
        Ref out_v = steal(jitc_var_mem_map(backend, vt, out, reduced, 1));
        jitc_block_reduce(backend, vt, op, size, block_size, jitc_var(index)->data, out);

        return out_v.release();
    } else {
        jitc_raise("jit_var_block_reduce(): 'symbolic' must equal -1, 0, or -1");
    }
}

uint32_t jitc_var_tile(uint32_t index, uint32_t block_size) {
    if (index == 0)
        return 0;

    const Variable *v = jitc_var(index);

    JitBackend backend = (JitBackend) v->backend;
    size_t size = v->size,
           out_size = size * block_size;

    jitc_check_size("jit_var_tile", out_size);

    uint64_t vsize_u64 = size, one_u64 = 1;
    Ref counter = steal(jitc_var_counter(backend, out_size, true)),
        vsize   = steal(jitc_var_literal(backend, VarType::UInt32, &vsize_u64, 1, 0)),
        offset  = steal(jitc_var_mod(counter, vsize)),
        t_mask  = steal(jitc_var_literal(backend, VarType::Bool, &one_u64, 1, 0));

    return jitc_var_gather(index, offset, t_mask);
}

uint32_t jitc_var_repeat(uint32_t index, uint32_t block_size, size_t max_size) {
    if (index == 0)
        return 0;

    const Variable *v = jitc_var(index);

    JitBackend backend = (JitBackend) v->backend;
    size_t size = v->size,
           out_size = size * block_size;

    // Apply max_size limit if specified
    if (max_size > 0 && out_size > max_size)
        out_size = max_size;

    jitc_check_size("jitc_var_repeat", out_size);

    uint64_t bsize_u64 = block_size, one_u64 = 1;
    Ref counter = steal(jitc_var_counter(backend, out_size, true)),
        bsize   = steal(jitc_var_literal(backend, VarType::UInt32, &bsize_u64, 1, 0)),
        offset  = steal(jitc_var_div(counter, bsize)),
        t_mask  = steal(jitc_var_literal(backend, VarType::Bool, &one_u64, 1, 0));

    return jitc_var_gather(index, offset, t_mask);
}

void jitc_var_set_self(JitBackend backend, uint32_t value, uint32_t index) {
    ThreadState *ts = thread_state(backend);

    if (ts->call_self_index) {
        jitc_var_dec_ref(ts->call_self_index);
        ts->call_self_index = 0;
    }

    ts->call_self_value = value;

    if (value) {
        if (index) {
            jitc_var_inc_ref(index);
            ts->call_self_index = index;
        } else {
            Variable v;
            v.kind = (uint32_t) VarKind::CallSelf;
            v.backend = (uint32_t) backend;
            v.size = 1u;
            v.type = (uint32_t) VarType::UInt32;
            v.symbolic = true;
            ts->call_self_index = jitc_var_new(v, true);
        }
    }
}

void jitc_var_self(JitBackend backend, uint32_t *value, uint32_t *index) {
    ThreadState *ts = thread_state(backend);
    *value = ts->call_self_value;
    *index = ts->call_self_index;
}

/// Return the identity element for different horizontal reductions
uint64_t jitc_reduce_identity(VarType vt, ReduceOp op) {
    switch (op) {
        case ReduceOp::Or:
        case ReduceOp::Add: return 0; break;
        case ReduceOp::And: return type_all_ones[(int) vt]; break;
        case ReduceOp::Mul: return type_one[(int) vt]; break;
        case ReduceOp::Min: return type_max[(int) vt]; break;
        case ReduceOp::Max: return type_min[(int) vt]; break;
        default: jitc_fail("jitc_reduce_identity(): unsupported reduction type!");
    }
}

uint32_t jitc_var_reduce(JitBackend backend, VarType vt, ReduceOp op,
                         uint32_t index) {
    if (unlikely(op == ReduceOp::And || op == ReduceOp::Or))
        jitc_raise("jit_var_reduce(): does not support And/Or operation!");

    if (unlikely(index == 0)) {
        if (backend == JitBackend::None || vt == VarType::Void)
            jitc_raise("jit_var_reduce(): missing backend/type information!");

        uint64_t identity = jitc_reduce_identity(vt, op);
        return jitc_var_literal(backend, vt, &identity, 1, 0);
    }

    const Variable *v = jitc_var(index);

    if (vt == VarType::Void)
        vt = (VarType) v->type;
    if (backend == JitBackend::None)
        backend = (JitBackend) v->backend;

#if defined(DRJIT_ENABLE_METAL)
    // Metal does not support double precision
    if (jitc_is_metal(backend) && vt == VarType::Float64)
        vt = VarType::Float32;
#endif

    if ((VarType) v->type != vt || (JitBackend) v->backend != backend)
        jitc_raise("jit_var_reduce(): variable mismatch!");

    if (v->is_literal()) {
        uint64_t value = v->literal;
        uint32_t size = v->size;

        if (size > 1) {
            switch (op) {
                case ReduceOp::Add: jitc_reduce_scalar_add(vt, size, &value); break;
                case ReduceOp::Mul: jitc_reduce_scalar_mul(vt, size, &value); break;
                default: break; // Nothing to do for the other reducion types
            }
        }

        return jitc_var_literal(backend, vt, &value, 1, 0);
    }

    jitc_log(Debug, "jit_var_reduce(r%u, op=%s)", index,
             red_name[(int) op]);

    if (jitc_var_eval(index))
        v = jitc_var(index);

    uint8_t *values = (uint8_t *) v->data;
    uint32_t size = v->size;

    void *data = jitc_malloc(backend, (size_t) type_size[(int) vt]);
    jitc_block_reduce(backend, vt, op, size, size, values, data);

    return jitc_var_mem_map(backend, vt, data, 1, 1);
}

uint32_t jitc_var_reduce_dot(uint32_t index_1, uint32_t index_2) {
    if (index_1 == 0 && index_2 == 0)
        return 0;

    if ((index_1 == 0) != (index_2 == 0))
        jitc_raise("jitc_var_reduce_dot(): one of the operands is empty!");

    const Variable *v1 = jitc_var(index_1),
                   *v2 = jitc_var(index_2);

    VarType vt = (VarType) v1->type;
    JitBackend backend = (JitBackend) v1->backend;

    if (v1->backend != v2->backend)
        jitc_raise("jitc_var_reduce_dot(): incompatible backends!");

    if (v1->type != v2->type)
        jitc_raise("jitc_var_reduce_dot(): incompatible types!");

    if (jitc_is_float(v1) && v1->size == v2->size &&
        (v1->is_evaluated() || v2->is_evaluated())) {
        uint32_t size = v1->size;

        // Fast path
        bool eval = jitc_var_eval(index_1);
        eval |= (bool)jitc_var_eval(index_2);
        if (eval) {
            v1 = jitc_var(index_1);
            v2 = jitc_var(index_2);
        }

        void *ptr_1 = v1->data,
             *ptr_2 = v2->data,
             *data = jitc_malloc(backend, (size_t) type_size[(int) vt]);

        jitc_reduce_dot(backend, vt, ptr_1, ptr_2, size, data);

        return jitc_var_mem_map(backend, vt, data, 1, 1);
    } else {
        // General case
        Ref tmp = steal(jitc_var_mul(index_1, index_2));
        return jitc_var_reduce(backend, vt, ReduceOp::Add, tmp);
    }
}

uint32_t jitc_var_batched_gemm(uint32_t index_A, uint32_t index_B,
                         bool At, bool Bt,
                         uint32_t M, uint32_t N, uint32_t K,
                         const GemmBatch *batch) {
    if (index_A == 0 || index_B == 0)
        jitc_raise("jitc_var_batched_gemm(): operands must be non-empty!");

    const Variable *vA = jitc_var(index_A),
                   *vB = jitc_var(index_B);

    if (vA->backend != vB->backend)
        jitc_raise("jitc_var_batched_gemm(): operand backends do not match!");
    if (vA->type != vB->type)
        jitc_raise("jitc_var_batched_gemm(): operand types do not match!");

    JitBackend backend = (JitBackend) vA->backend;
    VarType vt = (VarType) vA->type;

    // Output only has grid dims; reduce dims are summed inside the kernel.
    // Validate up-front so a malformed batch fails before we allocate.
    if (batch && batch->n_bdims + batch->n_rdims > DRJIT_GEMM_MAX_BDIMS)
        jitc_raise("jitc_var_batched_gemm(): n_bdims + n_rdims exceeds "
                   "DRJIT_GEMM_MAX_BDIMS.");
    uint32_t grid_count, reduce_count;
    jitc_gemm_batch_counts(batch, grid_count, reduce_count);
    (void) reduce_count;

    // Force evaluation of both operands and retrieve device pointers.
    void *ptr_A = nullptr, *ptr_B = nullptr;
    Ref A_ev = steal(jitc_var_data(index_A, true, &ptr_A));
    Ref B_ev = steal(jitc_var_data(index_B, true, &ptr_B));

    // Allocate output storage and immediately wrap it in a variable that
    // owns the buffer, so a throw from jitc_batched_gemm below does not leak it.
    // JIT variable sizes are 32-bit; reject outputs that wouldn't fit rather
    // than truncating silently inside jitc_var_mem_map().
    size_t out_size = (size_t) grid_count * M * N;
    if (out_size > (size_t) UINT32_MAX)
        jitc_raise("jitc_var_batched_gemm(): output element count %zu "
                   "exceeds the maximum JIT variable size (2^32 - 1). "
                   "Split the batch into smaller chunks.", out_size);
    void *ptr_C = jitc_malloc(backend, out_size * type_size[(int) vt]);
    Ref C = steal(jitc_var_mem_map(backend, vt, ptr_C, out_size, 1));

    jitc_batched_gemm(backend, vt, At, Bt, M, N, K, batch, ptr_A, ptr_B, ptr_C);

    return C.release();
}

uint32_t jitc_var_block_prefix_reduce(ReduceOp op,
                                      uint32_t index,
                                      uint32_t block_size,
                                      bool exclusive,
                                      bool reverse) {
    if (!index)
        return index;

    const Variable *v = jitc_var(index);
    VarType vt = (VarType) v->type;
    JitBackend backend = (JitBackend) v->backend;
    uint32_t size = v->size;

    if (v->is_literal()) {
        if (op == ReduceOp::Max || op == ReduceOp::Min) {
            jitc_var_inc_ref(index);
            return index;
        } else if (op == ReduceOp::Add) {
            Ref ctr = steal(jitc_var_counter(backend, size, true));
            if (block_size != size) {
                Ref bsize = steal(jitc_var_u32(backend, block_size));
                ctr = steal(jitc_var_mod(ctr, bsize));
            }

            if (reverse) {
                Ref size_v = steal(jitc_var_u32(backend, block_size - 1));
                ctr = steal(jitc_var_sub(size_v, ctr));
            }

            if (!exclusive) {
                Ref one = steal(jitc_var_u32(backend, 1));
                ctr = steal(jitc_var_add(ctr, one));
            }

            if (vt != VarType::UInt32)
                ctr = steal(jitc_var_cast(ctr, vt, false));

            return jitc_var_mul(ctr, index);
        }
    }

    if (!v->is_evaluated() || v->is_dirty()) {
        jitc_var_eval(index);
        v = jitc_var(index);
    }

    const void *data_in = v->data;

    void *data_out =
        jitc_malloc(backend, (size_t) type_size[(int) vt] * size);

    Ref result = steal(jitc_var_mem_map(backend, vt, data_out, size, 1));

    jitc_block_prefix_reduce(backend, vt, op, size, block_size,
                             exclusive, reverse, data_in, data_out);

    return result.release();
}

std::pair<uint32_t, uint32_t> jitc_var_expand(uint32_t index, ReduceOp op) {
    Variable *v = jitc_var(index);
    VarType vt = (VarType) v->type;
    JitBackend backend = (JitBackend) v->backend;

    uint32_t tsize = ::type_size[v->type], size = v->size;

    // LLVM uses ``workers`` (~pool_size) accumulators, with each accumulator
    // region padded to a cache line to avoid false sharing — so the per-thread
    // index stride is ``replication_per_worker * size`` and only every
    // ``replication_per_worker``-th slot is actually written.
    uint32_t replication_per_worker = 1, workers = 1;
    if (jitc_is_llvm(backend)) {
        std::tie(workers, replication_per_worker) =
            jitc_llvm_expand_replication_factor(size, tsize);
    } else {
        jitc_raise("jit_var_expand(): drjit.ReduceMode.Expand is not "
                   "supported by this backend.");
    }

    uint32_t index_scale = replication_per_worker * size;

    if (workers == 1) {
        jitc_var_inc_ref(index);
        return { index, 1 };
    }

    if (v->expanded && v->reduce_op() == op) {
        jitc_var_inc_ref(index);
        return { index, index_scale };
    }

    size_t new_size = size * (size_t) replication_per_worker * (size_t) workers;
    if (new_size > 0xffffffffull)
        jitc_raise("jitc_var_expand(): scatter with drjit.ReduceMode.Expand is "
                   "not possible, as this would expand the array size beyond 4 "
                   "billion entries!");

    uint64_t identity = jitc_reduce_identity(vt, op);

    Ref dst;
    void *dst_addr = nullptr;
    dst = steal(jitc_var_literal(backend, vt, &identity, new_size, 0));
    dst = steal(jitc_var_data(dst, false, &dst_addr));

    Ref src;
    v = jitc_var(index);
    if (!v->is_literal() || v->literal != identity) {
        void *src_addr = nullptr;
        src = steal(jitc_var_data(index, true, &src_addr));
        jitc_memcpy_async(backend, dst_addr, src_addr,
                          (size_t) size * tsize);
    }

    Variable *v2 = jitc_var(dst);
    v2->set_reduce_op(op);
    v2->expanded = 1;
    v2->size = size;

    jitc_log(Debug, "jit_var_expand(): %s r%u[%zu] = expand(r%u, factor=%zu)",
             type_name[(int) vt], (uint32_t) dst, new_size, index,
             new_size / size);

    uint32_t dst_index = dst.release();
    thread_state_llvm->notify_expand(dst_index);

    return { dst_index, index_scale };
}

void jitc_var_reduce_expanded(uint32_t index) {
    Variable *v = jitc_var(index);

    if (!v->expanded)
        return;

    JitBackend backend = (JitBackend) v->backend;
    uint32_t tsize = type_size[v->type], size = v->size;

    // Recompute the same expansion factor that ``jitc_var_expand`` chose —
    // both functions must agree, and the factor is not stored on the
    // Variable.
    uint32_t exp = 1;
    if (jitc_is_llvm(backend)) {
        auto [workers, replication_per_worker] =
            jitc_llvm_expand_replication_factor(size, tsize);
        exp = replication_per_worker * workers;
    } else {
        jitc_raise("jit_var_reduce_expanded(): unsupported backend.");
    }

    jitc_reduce_expanded(
        (VarType) v->type,
        v->reduce_op(),
        v->data,
        exp,
        size
    );

    jitc_var(index)->expanded = 0;
}

void jitc_var_scatter_flush(uint32_t index, ReduceOp op, ReduceMode mode) {
    const Variable *v = jitc_var(index);
    if (!v->is_dirty())
        return;

    bool conflict_free =
        mode == ReduceMode::Permute || mode == ReduceMode::NoConflicts;

    if (v->reduce_op() == op && (op != ReduceOp::Identity || conflict_free))
        return;

    jitc_var_eval(index, !jit_flag(JitFlag::SymbolicScope));
}

#if defined(DRJIT_ENABLE_METAL)
// Metal lacks FP16 atomics, so FP16 scatter-reductions reduce
// into an FP32 shadow buffer before being narrowed back.

// Release the FP32 shadow, narrowing it back into the FP16 target first when
// ``narrow`` is set (otherwise it is discarded, e.g. on a rolled-back trace).
void jitc_var_shadow_narrow(uint32_t index, bool narrow) {
    Variable *v = jitc_var(index);
    uint32_t shadow = v->dep[3];
    if (!shadow)
        return;

    Variable *sv = jitc_var(shadow);
    jitc_assert(sv->type == (uint32_t) VarType::Float32 &&
                v->type == (uint32_t) VarType::Float16,
                "jit_var_shadow_narrow(): invalid input types!");

    if (narrow) {
        jitc_log(Debug, "jit_var_shadow_narrow(r%u <- r%u): f16[%u] = (half) f32",
                 index, shadow, v->size);
        thread_state((JitBackend) v->backend)
            ->narrow_f32_to_f16(v->data, sv->data, v->size);
    } else {
        jitc_log(Debug, "jit_var_shadow_narrow(r%u): dropping shadow r%u",
                 index, shadow);
    }

    v->dep[3] = 0;
    jitc_var_dec_ref(shadow);
    jitc_var_dec_ref_se(index);
}

uint32_t jitc_var_shadow_make(uint32_t target, bool &fresh) {
    // Allocate (or reuse) an FP32 shadow for an evaluated FP16 ``target`` and
    // return a new write-pointer into it. The shadow is parked in
    // ``target->dep[3]`` and the target kept dirty until narrowed; ``fresh``
    // flags a new allocation, so the caller registers
    // jitc_var_shadow_setup_narrow().
    fresh = false;
    Variable *tv = jitc_var(target);
    JitBackend backend = (JitBackend) tv->backend;
    uint32_t shadow = tv->dep[3];
    void *shadow_addr = nullptr;
    if (shadow) {
        shadow_addr = jitc_var(shadow)->data;
    } else {
        Ref s = steal(jitc_var_cast(target, VarType::Float32, 0));
        s = steal(jitc_var_data(s, false, &shadow_addr));
        shadow = s.release();
        jitc_var(target)->dep[3] = shadow;
        jitc_var_inc_ref_se(target);
        fresh = true;
    }
    return jitc_var_pointer(backend, shadow_addr, shadow, 1);
}

void jitc_var_shadow_setup_narrow(uint32_t se_node, uint32_t target) {
    WeakRef wr(target, jitc_var(target)->counter);
    uintptr_t wr_i = 0;
    memcpy(&wr_i, &wr, sizeof(wr));
    jitc_var_set_callback(
        se_node,
        [](uint32_t, int free, void *p) {
            WeakRef wr;
            uintptr_t pi = (uintptr_t) p;
            memcpy(&wr, &pi, sizeof(wr));
            if (!jitc_var(wr))
                return;
            jitc_var_shadow_narrow(wr.index, /* narrow = */ !free);
        },
        (void *) wr_i, true);
}
#endif // defined(DRJIT_ENABLE_METAL)

uint32_t jitc_var_reverse(uint32_t index) {
    if (index == 0)
        return 0;

    const Variable *v = jitc_var(index);
    uint32_t size = v->size;
    JitBackend backend = (JitBackend) v->backend;

    Ref i0 = steal(jitc_var_u32(backend, size - 1)),
        i1 = steal(jitc_var_counter(backend, size, true)),
        i2 = steal(jitc_var_sub(i0, i1)),
        mask = steal(jitc_var_bool(backend, true));

    return jitc_var_gather(index, i2, mask);
}

/// Return a human-readable summary of registered variables
const char *jitc_var_whos() {
    var_buffer.clear();
    var_buffer.put("\n  ID       Type       Status     Refs       Size      Storage   Label");
    var_buffer.put("\n  ========================================================================\n");

    size_t mem_size_evaluated = 0,
           mem_size_unevaluated = 0,
           variable_counter = 0;

    for (size_t index = 1; index < state.variables.size(); ++index) {
        const Variable &v = state.variables[index];
        if (v.ref_count == 0 && v.ref_count_se == 0)
            continue;

        size_t mem_size = (size_t) v.size * (size_t) type_size[v.type];

        var_buffer.fmt("  %-8zu %-5s %-5s ", index,
                       jitc_backend_name((JitBackend) v.backend),
                       type_name_short[v.type]);

        if (v.is_literal()) {
            var_buffer.put("const.     ");
        } else if (v.is_evaluated()) {
            auto it = state.alloc_used.find((uintptr_t) v.data);
            if (unlikely(it == state.alloc_used.end())) {
                if (!v.retain_data)
                    jitc_raise("jit_var_whos(): Cannot resolve pointer to actual allocation!");
                else
                    var_buffer.put("mapped mem.");
            } else {
                auto [size, bk, sh, device] = alloc_info_decode(it->second);
                (void) size;

                if (jitc_is_gpu(bk) && !sh)
                    var_buffer.fmt("device %-4i", (int) device);
                else if (sh)
                    var_buffer.fmt("%s shared ", jitc_backend_name(bk));
                else
                    var_buffer.fmt("%-11s", jitc_backend_name(bk));
            }
        } else {
            var_buffer.put("           ");
        }

        const char *label = jitc_var_label((uint32_t) index);

        var_buffer.fmt(" %3u %10u %12s   %s\n", (uint32_t) v.ref_count,
                       v.size, v.is_evaluated() ? jitc_mem_string(mem_size).c_str() : "",
                       label ? label : "");

        if (v.is_evaluated())
            mem_size_evaluated += mem_size;
        else
            mem_size_unevaluated += mem_size;

        variable_counter++;
    }
    if (variable_counter == 0)
        var_buffer.put("                       -- No variables registered --\n");

    constexpr size_t LVNBucketSize = sizeof(tsl::detail_robin_hash::bucket_entry<LVNMap::value_type, false>);

    var_buffer.put("  ========================================================================\n\n");
    var_buffer.put("  JIT compiler\n");
    var_buffer.put("  ============\n");
    var_buffer.fmt("   - Storage           : %s on device, ",
               jitc_mem_string(mem_size_evaluated).c_str());
    var_buffer.fmt("%s unevaluated.\n",
               jitc_mem_string(mem_size_unevaluated).c_str());
    var_buffer.fmt("   - Variables created : %zu (peak: %zu, table size: %s).\n",
               state.variable_counter, state.variables.size(),
               jitc_mem_string(
                   state.variables.capacity() * sizeof(Variable)+
                   state.lvn_map.bucket_count() * LVNBucketSize).c_str());
    var_buffer.fmt("   - Kernel launches   : %zu (%zu cache hits, "
               "%zu soft, %zu hard misses).\n\n",
               state.kernel_launches, state.kernel_hits,
               state.kernel_soft_misses, state.kernel_hard_misses);

    var_buffer.put("  Backend memory\n");
    var_buffer.put("  ==============\n");
    for (int i = 0; i < (int) JitBackend::Count; ++i) {
        if (state.alloc_allocated[i] != 0 || state.alloc_watermark[i] != 0)
            var_buffer.fmt("   - %-5s buffers  : %s/%s used (peak: %s).\n",
                       jitc_backend_name((JitBackend) i),
                       jitc_mem_string(state.alloc_usage[i]).c_str(),
                       jitc_mem_string(state.alloc_allocated[i]).c_str(),
                       jitc_mem_string(state.alloc_watermark[i]).c_str());
        if (state.texture_watermark[i] != 0)
            var_buffer.fmt("   - %-5s textures : %s in %zu texture%s (peak: %s).\n",
                       jitc_backend_name((JitBackend) i),
                       jitc_mem_string(state.texture_usage[i]).c_str(),
                       state.texture_count[i],
                       state.texture_count[i] == 1 ? "" : "s",
                       jitc_mem_string(state.texture_watermark[i]).c_str());
    }

    return var_buffer.get();
}

/// Return a GraphViz representation of registered variables
const char *jitc_var_graphviz() {
    var_buffer.clear();
    var_buffer.put("digraph {\n"
                   "    rankdir=TB;\n"
                   "    graph [dpi=50 fontname=\"Ubuntu Mono\"];\n"
                   "    node [shape=record fontname=\"Ubuntu Mono\"];\n"
                   "    edge [fontname=\"Ubuntu Mono\"];\n");

    size_t current_hash = 0, current_depth = 1;

    for (size_t index = 1; index < state.variables.size(); ++index) {
        const Variable &v = state.variables[index];
        if (v.ref_count == 0 && v.ref_count_se == 0)
            continue;

        const char *label = nullptr;
        if (v.extra)
            label = state.extra[v.extra].label;

        const char *label_without_prefix = label;

        size_t prefix_hash = 0;
        if (label) {
            const char *sep = strrchr(label, '/');
            if (sep) {
                prefix_hash = hash(label, sep - label);
                label_without_prefix = sep + 1;
            }
        }

        if (prefix_hash != current_hash) {
            for (size_t i = current_depth - 1; i > 0; --i) {
                var_buffer.put(' ', 4 * i);
                var_buffer.put("}\n");
            }

            current_hash = prefix_hash;
            current_depth = 1;

            const char *p = label;
            while (true) {
                const char *pn = p ? strchr(p, '/') : nullptr;
                if (!pn)
                    break;

                var_buffer.put(' ', 4 * current_depth);
                var_buffer.fmt("subgraph cluster_%08llx {\n",
                               (unsigned long long) hash(label, pn - label));
                current_depth++;
                var_buffer.put(' ', 4 * current_depth);
                var_buffer.put("label=\"");
                var_buffer.put(p, pn - p);
                var_buffer.put("\";\n");
                var_buffer.put(' ', 4 * current_depth);
                var_buffer.put("color=gray95;\n");
                var_buffer.put(' ', 4 * current_depth);
                var_buffer.put("style=filled;\n");

                p = pn + 1;
            }
        }

        var_buffer.put(' ', 4 * current_depth);
        var_buffer.put_u32((uint32_t) index);
        var_buffer.put(" [label=\"{");

        auto print_escape = [](const char *s) {
            char c;
            while (c = *s++, c != '\0') {
                bool escape = false;
                switch (c) {
                    case '$':
                        if (s[0] == 'n') {
                            s++;
                            var_buffer.put("\\l");
                            continue;
                        }
                        break;

                    case '\n':
                        var_buffer.put("\\l");
                        continue;

                    case '"':
                    case '|':
                    case '{':
                    case '}':
                    case '<':
                    case '>':
                        escape = true;
                        break;
                    default:
                        break;
                }
                if (escape)
                    var_buffer.put('\\');
                var_buffer.put(c);
            }
        };

        const char *color = nullptr;
        bool labeled = false;
        if (label_without_prefix && strlen(label_without_prefix) != 0) {
            var_buffer.put("Label: \\\"");
            print_escape(label_without_prefix);
            var_buffer.put("\\\"|");
            labeled = true;
        }

        if (v.is_literal()) {
            var_buffer.put("Literal: ");
            jitc_value_print(&v, true);
            color = "gray90";
        } else if (v.is_evaluated()) {
            if (v.is_dirty()) {
                var_buffer.put("Evaluated (dirty)");
                color = "salmon";
            } else {
                var_buffer.put("Evaluated");
                color = "lightblue2";
            }
        } else {
            const char *name = var_kind_name[v.kind];
            var_buffer.put(name, strlen(name));
        }

        if (v.symbolic && !color)
            color = "yellow";
        if (labeled && !color)
            color = "wheat";

        var_buffer.fmt("|{Type: %s %s|Size: %u}|{r%zu|Refs: %u}}",
            jitc_backend_name((JitBackend) v.backend),
            type_name_short[v.type], v.size, index,
            (uint32_t) v.ref_count);

        var_buffer.put("}\"");
        if (color)
            var_buffer.fmt(" fillcolor=%s style=filled", color);
        var_buffer.put("];\n");
    }

    for (size_t i = current_depth - 1; i > 0; --i) {
        var_buffer.put(' ', 4 * i);
        var_buffer.put("}\n");
    }

    for (size_t index = 1; index < state.variables.size(); ++index) {
        const Variable &v = state.variables[index];
        if (v.ref_count == 0 && v.ref_count_se == 0)
            continue;

        int n_dep = 0;
        for (uint32_t i = 0; i < 4; ++i)
            n_dep += v.dep[i] ? 1 : 0;

        uint32_t edge_index = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            if (!v.dep[i])
                continue;

            var_buffer.fmt("    %u -> %zu", v.dep[i], index);
            bool special = i == 3 && v.dep[2] == 0;
            if (n_dep > 1 || special) {
                var_buffer.put(" [");
                if (n_dep > 1)
                    var_buffer.fmt("label=\" %u\"", ++edge_index);
                if (special)
                    var_buffer.fmt("%sstyle=dashed", n_dep > 1 ? " " : "");
                var_buffer.put("]");
            }
            var_buffer.put(";\n");
        }

        switch ((VarKind) v.kind) {
            case VarKind::CoopVecPack: {
                    CoopVecPackData *cvid = (CoopVecPackData *) v.data;
                    for (uint32_t index2 : cvid->indices)
                        var_buffer.fmt("    %u -> %zu", index2, index);
                }
                break;

            default:
                break;
        }
    }

    var_buffer.put(
        "    subgraph cluster_legend {\n"
        "        label=\"Legend\";\n"
        "        l5 [style=filled fillcolor=yellow label=\"Symbolic\"];\n"
        "        l4 [style=filled fillcolor=yellowgreen label=\"Special\"];\n"
        "        l3 [style=filled fillcolor=salmon label=\"Dirty\"];\n"
        "        l2 [style=filled fillcolor=lightblue2 label=\"Evaluated\"];\n"
        "        l1 [style=filled fillcolor=wheat label=\"Labeled\"];\n"
        "        l0 [style=filled fillcolor=gray90 label=\"Constant\"];\n"
        "    }\n"
        "}\n");

    return var_buffer.get();
}

// Intense internal instrumentation to catch undefined behavior
#if defined(DRJIT_SANITIZE_INTENSE)
JIT_EXPORT void jitc_sanitation_checkpoint() {
    std::vector<Variable> variables_copy(state.variables);
    state.variables = std::move(variables_copy);
}
#endif
