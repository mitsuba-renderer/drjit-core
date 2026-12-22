/*
    src/eval.h -- Main computation graph evaluation routine

    Copyright (c) 2021 Wenzel Jakob <wenzel.jakob@epfl.ch>

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#pragma once

#include "internal.h"
#include "strbuf.h"
#include "unit.h"
#include <vector>

/// A single variable that is scheduled to execute for a launch with 'size' entries
struct ScheduledVariable {
    uint32_t size;
    uint32_t index;
    uint32_t scope;
    void *data;

    ScheduledVariable() = default;

    ScheduledVariable(uint32_t size, uint32_t scope, uint32_t index)
        : size(size), index(index), scope(scope), data(nullptr) { }
};

/// Start and end index of a group of variables that will be merged into the same kernel
struct ScheduledGroup {
    uint32_t size;
    uint32_t start;
    uint32_t end;

    ScheduledGroup(uint32_t size, uint32_t start, uint32_t end)
        : size(size), start(start), end(end) { }
};

/// Hash code of the last generated kernel
extern XXH128_hash_t kernel_hash;

/// Name of the last generated kernel
extern char kernel_name[52];

/// Are we recording an OptiX kernel?
extern bool uses_optix;

/// Does this kernel use Metal 4 language features (e.g., matmul2d)?
extern bool uses_metal4;

/// Size and alignment of auxiliary buffer needed by virtual function calls
extern int32_t alloca_size;
extern int32_t alloca_align;

/// Specifies the nesting level of virtual calls being compiled
extern uint32_t callable_depth;

/// Ordered list of variables that should be computed
extern std::vector<ScheduledVariable> schedule;

/* Generation counter used to detect already-visited variables during graph
   traversal (see the detailed comment in eval.cpp). The same counter is shared
   by jit_eval() scheduling and jitc_var_call_analyze(); a single monotonic
   counter guarantees stamps from one phase can never be misread by the other. */
extern uint32_t visit_gen;

/// Begin a fresh visit generation, invalidating all prior Variable::scratch stamps
extern void jitc_visit_new_gen();

/// Track kernel parameter metadata (writability, GPU resource kind)
extern std::vector<KernelParamInfo> kernel_param_info;

/// Evaluate all computation that is queued on the current thread
extern void jitc_eval(ThreadState *ts);

/// Used by jitc_eval() to generate PTX source code
extern void jitc_cuda_assemble(ThreadState *ts, ScheduledGroup group,
                               uint32_t n_regs, uint32_t n_params);

/// Used by jitc_eval() to generate LLVM IR source code
extern void jitc_llvm_assemble(ThreadState *ts, ScheduledGroup group);

/// Saves the kernel schedule and the per-variable code generation state
/// while a nested function body is assembled, and restores both on scope exit
struct ScopedScheduleBackup {
    struct Record {
        ScheduledVariable sv;
        uint32_t param_type : 2;
        uint32_t output_flag : 1;
        uint32_t reg_index;
        uint32_t param_offset;
    };

    std::vector<Record> backup;

    ScopedScheduleBackup();
    ~ScopedScheduleBackup();
};

/// Saves the pending stack allocation request of the function being assembled
struct ScopedAllocaBackup {
    int32_t size, align;

    ScopedAllocaBackup() : size(alloca_size), align(alloca_align) {
        alloca_size = alloca_align = -1;
    }

    ~ScopedAllocaBackup() {
        alloca_size = size;
        alloca_align = align;
    }
};

/// Used by jitc_call() to generate source code for calls
struct CallData;
extern XXH128_hash_t jitc_assemble_func(const CallData *call, uint32_t inst,
                                        uint32_t in_size, uint32_t in_align,
                                        uint32_t out_size, uint32_t out_align);

/// Used by jitc_call() to generate LLVM IR source code for callables
extern void jitc_llvm_assemble_func(const CallData *call, uint32_t inst);

/// Generate the LLVM IR of an intersection function
extern void jitc_llvm_assemble_isect(const CallData *call);

/// Used by jitc_call() to generate PTX source code for callables
extern void jitc_cuda_assemble_func(const CallData *call, uint32_t inst,
                                    uint32_t in_size, uint32_t in_align,
                                    uint32_t out_size, uint32_t out_align,
                                    uint32_t n_regs);

/// Generate the PTX of an OptiX intersection program
extern void jitc_cuda_assemble_isect(const CallData *call, uint32_t n_regs);

#if defined(DRJIT_ENABLE_METAL)
struct Kernel;

/// Used by jitc_eval() to generate Metal Shading Language source code. Declared
/// here (rather than in metal_eval.h) so that eval.cpp does not pull in that
/// header's MSL codegen macros. Mirrors the CUDA/LLVM assemble entry points.
extern void jitc_metal_assemble(ThreadState *ts, ScheduledGroup group,
                                uint32_t n_regs, uint32_t n_params);

/// Used by jitc_call() to generate MSL source code for callables
extern void jitc_metal_assemble_func(const CallData *call, uint32_t inst,
                                     uint32_t in_size, uint32_t in_align,
                                     uint32_t out_size, uint32_t out_align,
                                     uint32_t n_regs);

/// Generate the MSL of an intersection function
extern void jitc_metal_assemble_isect(const CallData *call);

/// Reset per-kernel Metal assembly state at the start of jitc_eval()
extern void jitc_metal_assemble_reset();

/// Append an indented copy of the unformatted MSL in ``src`` to ``out``
/// (used by the PrintIR / console IR dump and the kernel history)
extern void jitc_metal_format(const char *src, size_t size, StringBuffer &out);

/// Args index of the bindless slot reserved for the kernel's visible function
/// table, or -1 if the kernel performs no calls. Set by jitc_assemble().
extern int metal_vft_arg_index;

/// Dynamic threadgroup scratch bytes for CoopVec SIMD-group matrix accumulation
extern uint32_t metal_coop_tg_bytes;

/// Emit the shared Metal unit prologue (#include etc.) into 'buffer'
extern void jitc_metal_render_prologue();
#endif

#if defined(DRJIT_ENABLE_CUDA)
/// Emit the shared PTX unit prologue (.version/.target) into 'buffer'
extern void jitc_cuda_render_prologue(ThreadState *ts);

/// Emit a global declaration for the callable function table
extern void jitc_cuda_render_callable_export(XXH128_hash_t hash);
#endif

/// Emit the shared LLVM unit epilogue (attributes, metadata) into 'buffer'
extern void jitc_llvm_render_epilogue();
