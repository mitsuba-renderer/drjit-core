/**
 * This file contains the logic that assembles a LLVM IR representation from a
 * recorded Dr.Jit computation graph. It implements a small template engine
 * involving plentiful use of the 'fmt' formatting routine.
 *
 * Its format interface supports the following format string characters. Note
 * that it uses the '$' (dollar) escape character, since '%' is used for LLVM
 * register prefixes (otherwise, lots of escaping would be needed).
 *
 *  Format  Input          Example result    Description
 * --------------------------------------------------------------------------
 *  $u      uint32_t      `1234`             Decimal number (32 bit)
 * --------------------------------------------------------------------------
 *  $s      const char *  `foo`              Zero-terminated string
 * --------------------------------------------------------------------------
 *  $t      Variable      `float`            Scalar variable type
 *  $T      Variable      `<8 x float>`      Vector variable type
 *  $h      Variable      `f32`              Type abbreviation for intrinsics
 * --------------------------------------------------------------------------
 *  $b      Variable      `i32`              Scalar variable type (as int)
 *  $B      Variable      `<8 x i32>`        Vector variable type (as int)
 * --------------------------------------------------------------------------
 *  $d      Variable      `i64`              Double-size variable type
 *  $D      Variable      `<8 x i64>`        Vector double-size variable type
 * --------------------------------------------------------------------------
 *  $m      Variable      `i8`               Scalar variable type
 *                                           (masks promoted to 8 bits)
 *  $M      Variable      `<8 x i8>`         Vector variable type
 *                                           (masks promoted to 8 bits)
 *  $H      Variable      `f32`              Type abbreviation for intrinsics
 *                                           (masks promoted to 8 bits)
 * --------------------------------------------------------------------------
 *  $v      Variable      `%p1234`           Variable name
 * --------------------------------------------------------------------------
 *  $V      Variable      `<8 x i1> %p1234`  Type-qualified vector var. name
 * --------------------------------------------------------------------------
 *  $a      Variable      `4`                Scalar variable alignment
 *  $A      Variable      `64`               Vector variable alignment
 * --------------------------------------------------------------------------
 *  $o      Variable      `5`                Variable offset in param. array
 * --------------------------------------------------------------------------
 *  $l      Variable      `1`                Literal value of variable
 * --------------------------------------------------------------------------
 *  $w      (none)        `16`               Vector width of LLVM backend
 *  $z      (none)        `zeroinitializer`  Zero initializer string
 * --------------------------------------------------------------------------
 *
 * Another syntax pattern used in a few places is `$<foo$>`. It expands to
 * `foo` at the top level and `<16 x foo>` when the generated code is part
 * of a subroutine (where 16 is the vector width in this example).
 */

#include "eval.h"
#include "internal.h"
#include "llvm.h"
#include "log.h"
#include "cond.h"
#include "var.h"
#include "call.h"
#include "loop.h"
#include "op.h"
#include "trace.h"
#include "llvm_scatter.h"
#include "llvm_array.h"
#include "llvm_eval.h"
#include "llvm_packet.h"
#include "llvm_coop_vec.h"
#include "llvm_orcv2.h"
#include "isect.h"

// Forward declaration
static void jitc_llvm_render(Variable *v);

static void jitc_llvm_render_trace(const Variable *v,
                                   const Variable *func,
                                   const Variable *scene);

// Helper function to detect inputs that are not padded to the packet size.
static bool jitc_llvm_is_unpadded(const Variable *v);

// Helper functions to record DWARF line table metadata in debug mode.
static void jitc_llvm_dbg_function_begin(const char *name, bool new_module);
static void jitc_llvm_dbg_function_end();
static uint32_t jitc_llvm_dbg_location(const Variable *v);

/// Innermost module, or null when debug info is disabled
struct LLVMDebugInfo;
static LLVMDebugInfo *llvm_dbg = nullptr;

/// RAII helper: attaches debug locations to everything a variable renders
struct LLVMDebugScope {
    size_t start;
    uint32_t loc = 0;

    LLVMDebugScope(const Variable *v) {
        if (unlikely(llvm_dbg)) {
            start = buffer.size();
            loc = jitc_llvm_dbg_location(v);
        }
    }

    ~LLVMDebugScope() {
        if (unlikely(loc))
            buffer.annotate_llvm(start, loc);
    }
};

void jitc_llvm_assemble(ThreadState *ts, ScheduledGroup group) {
    (void) ts;
    bool print_labels = jitc_log_active(LogLevel::Trace) ||
                        (jitc_flags() & (uint32_t) JitFlag::PrintIR);

    put("define void @drjit_^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^(i64 %start, i64 "
        "%end, i32 %thread_id, ptr noalias %params) #0");
    jitc_llvm_dbg_function_begin("drjit_kernel", true);
    put(" {\n"
        "entry:\n");

    for (uint32_t gi = group.start; gi != group.end; ++gi) {
        uint32_t index = schedule[gi].index;
        Variable *v = jitc_var(index);
        VarKind kind = (VarKind) v->kind;

        if (!(kind == VarKind::Array || (kind == VarKind::Evaluated && v->is_array())))
            break;

        jitc_llvm_render_array(v, v->dep[0] ? jitc_var(v->dep[0]) : nullptr);
    }

    put("    br label %body\n"
        "\n"
        "body:\n"
        "    %index = phi i64 [ %index_next, %suffix ], [ %start, %entry ]\n");

    for (uint32_t gi = group.start; gi != group.end; ++gi) {
        uint32_t index = schedule[gi].index;
        Variable *v = jitc_var(index);
        uint32_t vti = v->type;
        VarType vt = (VarType) vti;
        VarKind kind = (VarKind) v->kind;
        ParamType ptype = (ParamType) v->param_type;
        uint32_t size = v->size;

        if (unlikely(print_labels && v->extra)) {
            const char *label = jitc_var_label(index);
            if (label && *label && vt != VarType::Void && kind != VarKind::CallOutput)
                fmt("    ; $s\n", label);
        }

        LLVMDebugScope dbg_scope(v);

        /// Determine source/destination address of input/output parameters
        if (ptype == ParamType::Input && size == 1 && vt == VarType::Pointer) {
            // Case 1: load a pointer address from the parameter array
            fmt("    $v_p1 = getelementptr inbounds ptr, ptr %params, i32 $o\n"
                "    $v = load ptr, ptr $v_p1, align 8, !alias.scope !2, !noalias !2, !invariant.load !4\n",
                v, v, v, v);
        } else if (v->is_array()) {
            if (ptype == ParamType::Input)
                jitc_llvm_render_array_memcpy_in(v);
        } else if (ptype != ParamType::Register) {
            // Case 3: read a regular input/output parameter

            fmt("    $v_p1 = getelementptr inbounds ptr, ptr %params, i32 $o\n"
                "    $v_p2 = load ptr, ptr $v_p1, align 8, !alias.scope !2, !noalias !2, !invariant.load !4\n",
                v, v, v, v);

            // For output parameters and non-scalar inputs
            if (ptype != ParamType::Input || size != 1)
                fmt("    $v_p3 = getelementptr inbounds $m, ptr $v_p2, i64 %index\n",
                    v, v, v);
        }

        if (likely(ptype == ParamType::Input)) {
            if (v->is_literal() || v->is_array())
                continue;

            if (size != 1) {
                // Load a packet of values

                // See  https://github.com/llvm/llvm-project/issues/102611
                const char *nontemporal =
                    vt == VarType::Float16 ? "" : ", !nontemporal !3";

                const char *suffix = vt == VarType::Bool ? "_0" : "";

                if (!jitc_llvm_is_unpadded(v)) {
                    fmt("    $v$s = load $M, ptr $v_p3, align $A, !alias.scope !2, !noalias !2$s\n",
                        v, suffix, v, v, v, nontemporal);
                } else {
                    // Full packets use a regular load (kept on the
                    // straight-line path via llvm.expect). The final, partial
                    // packet uses a masked load that does not touch memory
                    // beyond '%end'. A masked load in every iteration would be
                    // simpler, but targets without native masked loads (SSE4.2,
                    // NEON, and AVX2 for 8/16-bit types) scalarize it into one
                    // branch per lane, which made kernels up to 100x slower.
                    // '$v_rem' fits into 32 bits, since sizes are 32-bit.
                    fmt_intrinsic("declare i1 @llvm.expect.i1(i1, i1)");
                    fmt_intrinsic("declare $M @llvm.masked.load.v$w$H.p0(ptr, i32, <$w x i1>, $M)",
                                  v, v, v);
                    uint32_t l = v->reg_index;
                    fmt("    $v_rem = sub i64 %end, %index\n"
                        "    $v_full_0 = icmp uge i64 $v_rem, $w\n"
                        "    $v_full = call i1 @llvm.expect.i1(i1 $v_full_0, i1 1)\n"
                        "    br i1 $v_full, label %l_$u_full, label %l_$u_tail\n\n",
                        v, v, v, v, v, v, l, l);
                    fmt("l_$u_full:\n"
                        "    $v_f = load $M, ptr $v_p3, align $A, !alias.scope !2, !noalias !2$s\n"
                        "    br label %l_$u_done\n\n",
                        l, v, v, v, v, nontemporal, l);
                    fmt("l_$u_tail:\n"
                        "    $v_r0 = trunc i64 $v_rem to i32\n"
                        "    $v_r1 = insertelement <$w x i32> undef, i32 $v_r0, i32 0\n"
                        "    $v_r2 = shufflevector <$w x i32> $v_r1, <$w x i32> undef, <$w x i32> $z\n"
                        "    $v_m = icmp ugt <$w x i32> $v_r2, $s\n"
                        "    $v_t = call $M @llvm.masked.load.v$w$H.p0(ptr $v_p3, i32 $A, <$w x i1> $v_m, $M $z), !alias.scope !2, !noalias !2\n"
                        "    br label %l_$u_done\n\n",
                        l, v, v, v, v, v, v, v, v, jitc_llvm_u32_arange_str,
                        v, v, v, v, v, v, v, l);
                    fmt("l_$u_done:\n"
                        "    $v$s = phi $M [ $v_f, %l_$u_full ], [ $v_t, %l_$u_tail ]\n",
                        l, v, suffix, v, v, l, v, l);
                }

                if (vt == VarType::Bool)
                    fmt("    $v = trunc $M $v_0 to $T\n", v, v, v, v);
            } else {
                // Load a scalar value and broadcast it
                fmt("    $v_0 = load $m, ptr $v_p2, align $a, !alias.scope !2, !noalias !2, !invariant.load !4\n",
                    v, v, v, v);

                if (vt == VarType::Bool)
                    fmt("    $v_1 = trunc i8 $v_0 to i1\n", v, v);

                uint32_t src = vt == VarType::Bool ? 1 : 0,
                         dst = vt == VarType::Bool ? 2 : 1;

                fmt("    $v_$u = insertelement $T undef, $t $v_$u, i32 0\n"
                    "    $v = shufflevector $T $v_$u, $T undef, <$w x i32> $z\n",
                    v, dst, v, v, v, src,
                    v, v, v, dst, v);
            }
        } else if (v->is_literal()) {
            fmt("    $v_1 = insertelement $T undef, $t $l, i32 0\n"
                "    $v = shufflevector $T $v_1, $T undef, <$w x i32> $z\n",
                v, v, v, v,
                v, v, v, v);
        } else {
            jitc_llvm_render(v);
        }

        if (ptype == ParamType::Output) {
            jitc_assert(jitc_var(index) == v,
                        "Unexpected mutation of the variable data structure.");

            if (!v->is_array()) {
                // Store a regular output variable
                const char *ext = "";
                if (vt == VarType::Bool) {
                    // zero-extend to 8 bits
                    fmt("    $v_e = zext $V to $M\n", v, v, v);
                    ext = "_e";
                }
                fmt("    store $M $v$s, ptr $v_p3, align $A, !alias.scope !2, !noalias !2, !nontemporal !3\n",
                    v, v, ext, v, v);
            } else {
                jitc_llvm_render_array_memcpy_out(v);
            }
        }
    }

    put("    br label %suffix\n"
        "\n"
        "suffix:\n");
    fmt("    %index_next = add i64 %index, $w\n");
    put("    %cond = icmp uge i64 %index_next, %end\n"
        "    br i1 %cond, label %done, label %body, !llvm.loop !5\n\n"
        "done:\n"
        "    ret void\n"
        "}\n");

    // The program requires extra memory or performs calls. Insert setup
    // code at the top of the function to accomplish this
    if (alloca_size >= 0 || call_buffer.base_v) {
        size_t suffix_start = buffer.size(),
               suffix_target = (char *) strchr(buffer.get(), ':') - buffer.get() + 2;

        // Load the call-data base pointer and the callable table
        // ('kernel.llvm.reloc', bound to the reserved parameter slot 3 at
        // every launch) once, shared by every call in this kernel.
        if (call_buffer.base_v)
            fmt("    %rd$u_basep = getelementptr inbounds ptr, ptr %params, i32 $u\n"
                "    %rd$u = load ptr, ptr %rd$u_basep, align 8, !alias.scope !2, !noalias !2, !invariant.load !4\n"
                "    %callables_p = getelementptr inbounds ptr, ptr %params, i32 3\n"
                "    %callables = load ptr, ptr %callables_p, align 8, !alias.scope !2, !noalias !2, !invariant.load !4\n",
                call_buffer.base_reg, call_buffer.base_param_index,
                call_buffer.base_reg, call_buffer.base_reg);

        if (alloca_size >= 0)
            fmt("    %buffer = alloca i8, i32 $u, align $u\n",
                (uint32_t) alloca_size, (uint32_t) alloca_align);

        buffer.move_suffix(suffix_start, suffix_target);
    }

    jitc_llvm_dbg_function_end();
}

/// Render the metadata and attribute groups shared by every unit of a kernel
void jitc_llvm_render_epilogue() {
    put("\n"
        "!0 = !{!0}\n"
        "!1 = !{!1, !0}\n"
        "!2 = !{!1}\n"
        "!3 = !{i32 1}\n"
        "!4 = !{}\n"
        "!5 = !{!\"llvm.loop.unroll.disable\", !\"llvm.loop.vectorize.enable\", i1 0}\n\n");

    fmt("attributes #0 = { norecurse nounwind \"frame-pointer\"=\"none\" "
        "\"no-builtins\" \"no-stack-arg-probe\" \"target-cpu\"=\"$s\"", jitc_llvm_target_cpu);

    const char *target_features = jitc_llvm_target_features;

    bool has_target_features =
        target_features && strlen(target_features) > 0;

#if defined(__aarch64__)
    constexpr bool is_intel = false;

    // LLVM doesn't populate target features on AArch64 devices. Use
    // a representative subset from a recent machine (Apple M1)
    if (!has_target_features) {
        target_features = "+fp-armv8,+fp16fml,+fullfp16,+lse,+neon,+ras,+rcpc,"
                          "+rdm,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8.5a,+v8a";
        has_target_features = true;
    }
#else
    constexpr bool is_intel = true;
#endif

    if (has_target_features || is_intel) {
        put(" \"target-features\"=\"");

        if (is_intel) {
            put("-vzeroupper");
            if (has_target_features)
                put(",");
        }

        if (has_target_features)
            put(target_features, strlen(target_features));
        put("\"");
    }

    // Kernels run with FTZ and DAZ enabled on x86, which flushes single and
    // double precision denormals.
    if (is_intel)
        put(" \"denormal-fp-math\"=\"preserve-sign,preserve-sign\"");

    put(" }\n");
}

/// Return/create the LLVM struct type used for a callable's return value
static std::string jitc_llvm_call_ret_type(const CallData *call) {
    std::string name = "%Ret_";
    bool has_out = false;
    for (uint32_t i = 0; i < call->n_out; ++i) {
        if (call->out_offset[i] == (uint32_t) -1)
            continue;
        name += type_mangle[jitc_var(call->inner_out[i])->type];
        has_out = true;
    }
    if (!has_out)
        return "void";

    // Register the struct definition
    size_t off = buffer.size();
    fmt("$s = type ", name.c_str());
    bool first = true;
    for (uint32_t i = 0; i < call->n_out; ++i) {
        if (call->out_offset[i] == (uint32_t) -1)
            continue;
        fmt("$s$T", first ? "{ " : ", ", jitc_var(call->inner_out[i]));
        first = false;
    }
    fmt(" }");
    jitc_unit_capture_preamble(off);
    return name;
}

/**
 * Render the scheduled body of a callable or intersection function. A
 * callable gathers its captured data per lane through '%offsets'. An
 * intersection function loads each value once from the uniform '%data'
 * block and broadcasts it, and its prologue binds the placeholder inputs.
 */
static void jitc_llvm_render_func_body(const CallData *call, uint32_t inst) {
    bool print_labels = jitc_log_active(LogLevel::Trace) ||
                        (jitc_flags() & (uint32_t) JitFlag::PrintIR);

    // Bind this instance's data slots so jitc_call_slot_rel_offset() resolves them O(1)
    jitc_call_bind_slots(call, inst);

    // Coalesce the recorded size-class buckets into packet loads up front.
    // ``packetized_until[c]`` is the first slot past the packetized prefix of
    // bucket c; the scalar path below validates a slot before consulting it.
    uint32_t packetized_until[4] = { };
    if (!call->isect)
        jitc_llvm_render_call_data(call, inst, packetized_until);

    // Warning: do not rewrite this into a range-based for loop.
    // The memory location of 'schedule' may change.
    for (size_t i = 0; i < schedule.size(); ++i) {
        ScheduledVariable &sv = schedule[i];
        Variable *v = jitc_var(sv.index);
        VarType vt = (VarType) v->type;
        VarKind kind = (VarKind) v->kind;

        if (unlikely(print_labels && v->extra)) {
            const char *label = jitc_var_label(sv.index);
            if (label && *label && vt != VarType::Void &&
                kind != VarKind::CallOutput)
                fmt("    ; $s\n", label);
        }

        LLVMDebugScope dbg_scope(v);

        if (v->is_evaluated() || (vt == VarType::Pointer && kind == VarKind::Literal)) {
            uint32_t offset = jitc_call_slot_rel_offset(call, inst, v, sv.index);

            if (call->isect) {
                // One scalar load from the data block, broadcast to all lanes
                const char *st = vt == VarType::Pointer
                                     ? "ptr" : type_name_llvm[(int) vt];
                fmt("    $v_p = getelementptr inbounds i8, ptr %data, i32 $u\n",
                    v, offset);
                if (vt == VarType::Bool)
                    fmt("    $v_i = load i8, ptr $v_p, align 1\n"
                        "    $v_s = trunc i8 $v_i to i1\n", v, v, v, v);
                else
                    fmt("    $v_s = load $s, ptr $v_p, align $a\n", v, st, v, v);
                fmt("    $v_0 = insertelement <$w x $s> undef, $s $v_s, i32 0\n"
                    "    $v = shufflevector <$w x $s> $v_0, <$w x $s> undef, <$w x i32> $z\n",
                    v, st, st, v, v, st, v, st);
                continue;
            }

            // Skip fields already emitted by the coalesced packet loads above.
            uint32_t slot = v->param_offset;
            const CallData::CaptureSlot &capture = call->slots[slot];
            if (capture.bucket.coalesceable()) {
                const CallData::InstanceLayout::Bucket &bucket =
                    call->instance_layout[inst].bucket[capture.bucket.id()];
                if (slot >= bucket.slot_start &&
                    slot < packetized_until[capture.bucket.id()])
                    continue;
            }

            fmt_intrinsic("declare $M @llvm.masked.gather.v$w$h(<$w x ptr>, i32, <$w x i1>, $M)",
                          v, v, v);

            bool is_pointer_or_bool =
                (vt == VarType::Pointer) || (vt == VarType::Bool);
            // %data is the kernel-uniform base pointer; %offsets is the per-lane
            // absolute byte offset of this instance's data block in the buffer.
            fmt("    $v_p1 = getelementptr inbounds i8, ptr %data, i32 $u\n"
                "    $v_p2 = getelementptr inbounds i8, ptr $v_p1, <$w x i32> %offsets\n"
                "    $v$s = call $M @llvm.masked.gather.v$w$h(<$w x ptr> $v_p2, i32 $a, <$w x i1> %mask, $M $z), !alias.scope !2, !noalias !2\n",
                v, offset,
                v, v,
                v, is_pointer_or_bool ? "_p3" : "", v, v, v, v, v);

            if (vt == VarType::Pointer)
                fmt("    $v = inttoptr <$w x i64> $v_p3 to <$w x ptr>\n",
                    v, v);
            else if (vt == VarType::Bool)
                fmt("    $v = trunc <$w x i8> $v_p3 to <$w x i1>\n",
                    v, v);
            continue;
        }

        switch (kind) {
            case VarKind::CallInput: {
                if (call->isect) // bound by the prologue
                    break;

                // Bind to the argument of the matching slot (inner_in[in_i]).
                uint32_t in_i = 0;
                for (; in_i < call->n_in; ++in_i)
                    if (call->inner_in[in_i] == sv.index)
                        break;
                fmt("    $v = bitcast $T %in_$u to $T\n", v, v, in_i, v);
                break;
            }

            case VarKind::DefaultMask:
                fmt("    $v = bitcast <$w x i1> %mask to <$w x i1>\n", v);
                break;

            case VarKind::Array:
                jitc_llvm_render_array(v, v->dep[0] ? jitc_var(v->dep[0]) : nullptr);
                break;

            default:
                jitc_llvm_render(v);
                break;
        }
    }
}

/// Insert the '%buffer' allocation requested by the body at 'alloca_target'
static void jitc_llvm_render_func_alloca(size_t alloca_target) {
    if (alloca_size < 0)
        return;

    size_t suffix_start = buffer.size();

    fmt("    %buffer = alloca i8, i32 $u, align $u\n",
        (uint32_t) alloca_size, (uint32_t) alloca_align);

    buffer.move_suffix(suffix_start, alloca_target);
}

void jitc_llvm_assemble_func(const CallData *call, uint32_t inst) {
    std::string ret_ty = jitc_llvm_call_ret_type(call);

    // Callables with 1 instance aren't separately compiled and have internal linkage
    fmt("define $sfastcc $s @func_^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^(<$w x i1> %mask",
        call->n_inst == 1 ? "internal " : "", ret_ty.c_str());

    if (call->use_self)
        fmt(", <$w x i32> %self");

    if (call->use_index)
        put(", i64 %index");

    if (call->use_thread_id)
        put(", i32 %thread_id");

    // %data (the kernel's combined call data) and %callables (the dispatch
    // table) are kernel-uniform and therefore passed as scalar pointers. A
    // callable that reads captured data additionally needs the per-lane
    // %offsets, while one that merely contains a nested call only forwards
    // the two pointers.
    if (!call->slots.empty())
        fmt(", ptr noalias %data, ptr noalias %callables, <$w x i32> %offsets");
    else if (call->use_nested)
        fmt(", ptr noalias %data, ptr noalias %callables");

    // Name each input argument by slot index
    for (uint32_t i = 0; i < (uint32_t) call->outer_in.size(); ++i) {
        if (!call->in_active[i])
            continue;
        const Variable *vi = jitc_var(call->inner_in[i]);
        fmt(", $T %in_$u", vi, i);
    }

    put(") #0");
    jitc_llvm_dbg_function_begin(call->name.c_str(), call->n_inst != 1);
    fmt(" {\n"
        "entry:\n"
        "    ; Call: $s\n", call->name.c_str());

    // Offset at which to insert the alloca/callables setup code
    size_t alloca_target = buffer.size();

    alloca_size = alloca_align = -1;

    jitc_llvm_render_func_body(call, inst);

    // Return the active outputs as a struct. The caller is responsible for
    // merging active lanes into its accumulators, so no masking happens here.
    const uint32_t n_out = (uint32_t) call->outer_out.size();
    uint32_t slot = 0;
    for (uint32_t i = 0; i < n_out; ++i) {
        if (call->out_offset[i] == (uint32_t) -1)
            continue;
        const Variable *v = jitc_var(call->inner_out[inst * n_out + i]);
        if (slot == 0)
            fmt("    %ret_$u = insertvalue $s undef, $V, $u\n",
                slot + 1, ret_ty.c_str(), v, slot);
        else
            fmt("    %ret_$u = insertvalue $s %ret_$u, $V, $u\n",
                slot + 1, ret_ty.c_str(), slot, v, slot);
        slot++;
    }

    if (slot == 0)
        put("    ret void\n");
    else
        fmt("    ret $s %ret_$u\n", ret_ty.c_str(), slot);

    // The function requires extra memory. Insert setup code at the top of
    // the function to accomplish this. (Nested dispatch needs no setup: the
    // callable table arrives as the '%callables' argument.)
    jitc_llvm_render_func_alloca(alloca_target);

    put("}");

    jitc_llvm_dbg_function_end();
}

/**
 * Generate an Embree user geometry callback from a recorded intersection
 * function.
 *
 * The function receives the address of an 'RTCIntersectFunctionNArguments'
 * and a 0/1 mode parameter denoting intersection vs occlusion queries.
 * The user pointer of the geometry is a 'JitIsectBinding' record.
 */
void jitc_llvm_assemble_isect(const CallData *call) {
    const uint32_t width = jitc_llvm_vector_width;
    VarType float_type = (VarType) jitc_var(call->inner_in[0])->type;
    bool is_double = float_type == VarType::Float64;

    put("define void @isect_^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^(ptr noalias %args, i32 %mode) #0");
    jitc_llvm_dbg_function_begin(call->name.c_str(), true);
    fmt(" {\n"
        "entry:\n"
        "    ; Intersection function: $s\n", call->name.c_str());

    size_t alloca_target = buffer.size();
    alloca_size = alloca_align = -1;

    // Unpack the callback arguments and the binding record
    fmt("    %valid_p = load ptr, ptr %args\n"
        "    %record_p = getelementptr inbounds i8, ptr %args, i32 8\n"
        "    %record = load ptr, ptr %record_p\n"
        "    %prim_p = getelementptr inbounds i8, ptr %args, i32 16\n"
        "    %prim_s = load i32, ptr %prim_p\n"
        "    %ctx_p = getelementptr inbounds i8, ptr %args, i32 24\n"
        "    %ctx = load ptr, ptr %ctx_p\n"
        "    %ray_p = getelementptr inbounds i8, ptr %args, i32 32\n"
        "    %ray = load ptr, ptr %ray_p\n"
        "    %geom_p = getelementptr inbounds i8, ptr %args, i32 44\n"
        "    %geom_s = load i32, ptr %geom_p\n"
        "    %inst_p = getelementptr inbounds i8, ptr %ctx, i32 16\n"
        "    %inst_s = load i32, ptr %inst_p\n"
        "    %data_p = getelementptr inbounds i8, ptr %record, i32 $u\n"
        "    %data = load ptr, ptr %data_p\n"
        "    %valid = load <$w x i32>, ptr %valid_p, align 4\n"
        "    %mask = icmp ne <$w x i32> %valid, $z\n",
        (uint32_t) offsetof(JitIsectBinding, data));

    // Broadcast the primitive index. It takes the name of its placeholder
    // when the body uses it.
    const Variable *v_prim = jitc_var(call->inner_in[8]);
    char prim[16] = "%prim";
    if (v_prim->reg_index)
        snprintf(prim, sizeof(prim), "%s%u", type_prefix[v_prim->type],
                 v_prim->reg_index);
    fmt("    %prim_0 = insertelement <$w x i32> undef, i32 %prim_s, i32 0\n"
        "    $s = shufflevector <$w x i32> %prim_0, <$w x i32> undef, <$w x i32> $z\n",
        prim);

    // Bind the ray inputs that the body uses to these fields of the
    // structure-of-arrays ray record ('width' floats per field)
    const uint32_t soa[8] = { 0, 1, 2, 4, 5, 6, 8, 7 };
    for (uint32_t i = 0; i < 8; ++i) {
        const Variable *v = jitc_var(call->inner_in[i]);
        if (!v->reg_index)
            continue;
        if (is_double)
            fmt("    $v_p = getelementptr inbounds i8, ptr %ray, i32 $u\n"
                "    $v_f = load <$w x float>, ptr $v_p, align 4\n"
                "    $v = fpext <$w x float> $v_f to <$w x double>\n",
                v, soa[i] * 4 * width, v, v, v, v);
        else
            fmt("    $v_p = getelementptr inbounds i8, ptr %ray, i32 $u\n"
                "    $v = load <$w x float>, ptr $v_p, align 4\n",
                v, soa[i] * 4 * width, v, v);
    }

    jitc_llvm_render_func_body(call, 0);

    const Variable *out_hit = jitc_var(call->inner_out[0]),
                   *out_t   = jitc_var(call->inner_out[1]),
                   *out_a0  = jitc_var(call->inner_out[2]),
                   *out_a1  = jitc_var(call->inner_out[3]);

    fmt("    %hit = and <$w x i1> %mask, $v\n", out_hit);
    if (is_double)
        fmt("    %t_out = fptrunc <$w x double> $v to <$w x float>\n", out_t);
    else
        fmt("    %t_out = bitcast <$w x float> $v to <$w x float>\n", out_t);

    // Store a vector ('value' or the variable 'v') to field 'field' of the
    // ray record for the hit lanes. The whole field is addressable, so a
    // blend with the previous contents replaces a masked store, which some
    // targets lack or implement slowly.
    auto store = [&](const char *name, uint32_t field, bool is_float,
                     const char *value, const Variable *v = nullptr) {
        const char *ty = is_float ? "float" : "i32";
        fmt("    %$s_p = getelementptr inbounds i8, ptr %ray, i32 $u\n"
            "    %$s_old = load <$w x $s>, ptr %$s_p, align 4\n"
            "    %$s_new = select <$w x i1> %hit, <$w x $s> ",
            name, field * 4 * width, name, ty, name, name, ty);
        if (v)
            fmt("$v", v);
        else
            fmt("$s", value);
        fmt(", <$w x $s> %$s_old\n"
            "    store <$w x $s> %$s_new, ptr %$s_p, align 4\n",
            ty, name, ty, name, name);
    };

    fmt("    %occl = icmp ne i32 %mode, 0\n"
        "    br i1 %occl, label %l_occluded, label %l_intersect\n"
        "\n"
        "l_intersect:\n"
        "    %geomid_0 = insertelement <$w x i32> undef, i32 %geom_s, i32 0\n"
        "    %geomid = shufflevector <$w x i32> %geomid_0, <$w x i32> undef, <$w x i32> $z\n"
        "    %instid_0 = insertelement <$w x i32> undef, i32 %inst_s, i32 0\n"
        "    %instid = shufflevector <$w x i32> %instid_0, <$w x i32> undef, <$w x i32> $z\n");
    store("tfar", 8, true, "%t_out");
    store("attr0", 15, false, nullptr, out_a0);
    store("attr1", 16, false, nullptr, out_a1);
    store("primid", 17, false, prim);
    store("geomid", 18, false, "%geomid");
    store("instid", 19, false, "%instid");

    // Occlusion: Embree signals a blocked ray by a far distance of -inf
    fmt("    ret void\n"
        "\n"
        "l_occluded:\n"
        "    %ninf_0 = insertelement <$w x float> undef, float 0xFFF0000000000000, i32 0\n"
        "    %ninf = shufflevector <$w x float> %ninf_0, <$w x float> undef, <$w x i32> $z\n");
    store("occl", 8, true, "%ninf");
    put("    ret void\n");

    jitc_llvm_render_func_alloca(alloca_target);

    put("}");

    jitc_llvm_dbg_function_end();
}

// Emit a fused rounding + float-to-int conversion (e.g. `floor2int`). LLVM
// folds the `rint`-based variant into a single instruction on x86.
static void jitc_llvm_render_round2int(const Variable *v, const Variable *a0,
                                       const char *op) {
    fmt_intrinsic("declare $T @llvm.$s.v$w$h($T)", a0, op, a0, a0);
    fmt("    %r2i_$u = call $T @llvm.$s.v$w$h($V)\n"
        "    $v = $s $T %r2i_$u to $T\n",
        v->reg_index, a0, op, a0, a0,
        v, jitc_is_uint(v) ? "fptoui" : "fptosi", a0, v->reg_index, v);
}

static void jitc_llvm_render(Variable *v) {
    const char *stmt = nullptr;
    Variable *a0 = v->dep[0] ? jitc_var(v->dep[0]) : nullptr,
             *a1 = v->dep[1] ? jitc_var(v->dep[1]) : nullptr,
             *a2 = v->dep[2] ? jitc_var(v->dep[2]) : nullptr,
             *a3 = v->dep[3] ? jitc_var(v->dep[3]) : nullptr;

    if (v->coop_vec)
        return jitc_llvm_render_coop_vec(v, a0, a1, a2, a3);

    switch ((VarKind) v->kind) {
        case VarKind::Undefined:
        case VarKind::Literal:
            fmt("    $v_1 = insertelement $T undef, $t $l, i32 0\n"
                "    $v = shufflevector $T $v_1, $T undef, <$w x i32> $z\n",
                v, v, v, v,
                v, v, v, v);
            break;

        case VarKind::Nop:
            break;

        case VarKind::Neg:
            if (jitc_is_float(v))
                fmt("    $v = fneg $V\n", v, a0);
            else
                fmt("    $v = sub $T $z, $v\n", v, v, a0);
            break;

        case VarKind::Not:
            if (jitc_is_float(v)) {
                VarType itype;
                switch ((VarType) v->type) {
                    case VarType::Float16: itype = VarType::UInt16; break;
                    case VarType::Float32: itype = VarType::UInt32; break;
                    case VarType::Float64: itype = VarType::UInt64; break;
                    default: jitc_fail("jit_var_eval(): internal error while compiling VarKind::Not");
                }
                fmt("    $v_0 = bitcast $V to $B\n"
                    "    $v_1 = xor $B $v_0, $s\n"
                    "    $v = bitcast $B $v_1 to $T\n",
                    v, a0, v, v, v, v, jitc_llvm_ones_bit_str[(int) itype],
                    v, v, v, v);
            } else {
                fmt("    $v = xor $V, $s\n", v, a0, jitc_llvm_ones_bit_str[v->type]);
            }
            break;

        case VarKind::Sqrt:
            fmt_intrinsic("declare $T @llvm.sqrt.v$w$h($T)", v, v, a0);
            fmt("    $v = call $T @llvm.sqrt.v$w$h($V)\n", v, v, v, a0);
            break;

        case VarKind::RSqrtApprox:
            if (jitc_llvm_has_neon && jitc_llvm_vector_width == 4) {
                fmt_intrinsic("declare <$w x float> @llvm.aarch64.neon.frsqrte.v4f32(<$w x float>)");
                fmt_intrinsic("declare <$w x float> @llvm.aarch64.neon.frsqrts.v4f32(<$w x float>, <$w x float>)");
                fmt("    $v_0 = call <$w x float> @llvm.aarch64.neon.frsqrte.v4f32($V)\n"
                    "    $v_1 = fmul <$w x float> $v_0, $v_0\n"
                    "    $v_2 = call <$w x float> @llvm.aarch64.neon.frsqrts.v4f32($V_1, $V)\n"
                    "    $v_3 = fmul <$w x float> $v_0, $v_2\n"
                    "    $v_4 = fmul <$w x float> $v_3, $v_3\n"
                    "    $v_5 = call <$w x float> @llvm.aarch64.neon.frsqrts.v4f32($V_4, $V)\n"
                    "    $v = fmul <$w x float> $v_3, $v_5\n",
                    v, a0,
                    v, v, v,
                    v, v, a0,
                    v, v, v,
                    v, v, v,
                    v, v, a0,
                    v, v, v);
            } else if (jitc_llvm_has_avx512 && jitc_llvm_vector_width >= 4) {
                // AVX-512VL also provides the 128- and 256-bit forms
                const char *mask_type = jitc_llvm_vector_width == 16 ? "i16" : "i8";
                fmt_intrinsic("declare <$w x float> @llvm.x86.avx512.rsqrt14.ps.$u(<$w x float>, <$w x float>, $s)", jitc_llvm_vector_width * 32, mask_type);
                fmt_intrinsic("declare <$w x i1> @llvm.x86.avx512.fpclass.ps.$u(<$w x float>, i32)", jitc_llvm_vector_width * 32);
                fmt_intrinsic("declare <$w x float> @llvm.fma.v$wf32(<$w x float>, <$w x float>, <$w x float>)");
                fmt("    $v_0 = call <$w x float> @llvm.x86.avx512.rsqrt14.ps.$u($V, <$w x float> $z, $s -1)\n"
                    "    $v_1 = call <$w x i1> @llvm.x86.avx512.fpclass.ps.$u($V, i32 30)\n"
                    "    $v_2 = insertelement <$w x float> undef, float 0.5, i32 0\n"
                    "    $v_3 = insertelement <$w x float> undef, float 3.0, i32 0\n"
                    "    $v_4 = shufflevector <$w x float> $v_2, <$w x float> undef, <$w x i32> $z\n"
                    "    $v_5 = shufflevector <$w x float> $v_3, <$w x float> undef, <$w x i32> $z\n"
                    "    $v_6 = fmul <$w x float> $v, $v_0\n"
                    "    $v_7 = fmul <$w x float> $v_4, $v_0\n"
                    "    $v_8 = fneg <$w x float> $v_6\n"
                    "    $v_9 = call <$w x float> @llvm.fma.v$wf32(<$w x float> $v_8, <$w x float> $v_0, <$w x float> $v_5)\n"
                    "    $v_10 = fmul <$w x float> $v_7, $v_9\n"
                    "    $v = select <$w x i1> $v_1, <$w x float> $v_0, <$w x float> $v_10\n",
                    v, jitc_llvm_vector_width * 32, a0, mask_type,
                    v, jitc_llvm_vector_width * 32, a0,
                    v,
                    v,
                    v, v,
                    v, v,
                    v, a0, v,
                    v, v, v,
                    v, v,
                    v, v, v, v,
                    v, v, v,
                    v, v, v, v);
            } else if (jitc_llvm_has_avx && jitc_llvm_vector_width == 8) {
                fmt_intrinsic("declare <$w x float> @llvm.x86.avx.rsqrt.ps.$u(<$w x float>)", jitc_llvm_vector_width * 32);
                fmt_intrinsic("declare <$w x float> @llvm.x86.avx.blendv.ps.$u(<$w x float>, <$w x float>, <$w x float>)", jitc_llvm_vector_width * 32);
                fmt_intrinsic("declare <$w x float> @llvm.fma.v$wf32(<$w x float>, <$w x float>, <$w x float>)");
                fmt("    $v_0 = call <$w x float> @llvm.x86.avx.rsqrt.ps.$u($V)\n"
                    "    $v_1 = insertelement <$w x float> undef, float 0.5, i32 0\n"
                    "    $v_2 = insertelement <$w x float> undef, float 3.0, i32 0\n"
                    "    $v_3 = shufflevector <$w x float> $v_1, <$w x float> undef, <$w x i32> $z\n"
                    "    $v_4 = shufflevector <$w x float> $v_2, <$w x float> undef, <$w x i32> $z\n"
                    "    $v_5 = fmul <$w x float> $v, $v_0\n"
                    "    $v_6 = fmul <$w x float> $v_3, $v_0\n"
                    "    $v_7 = fneg <$w x float> $v_5\n"
                    "    $v_8 = call <$w x float> @llvm.fma.v$wf32(<$w x float> $v_7, <$w x float> $v_0, <$w x float> $v_4)\n"
                    "    $v_9 = fmul <$w x float> $v_6, $v_8\n"
                    "    $v = call <$w x float> @llvm.x86.avx.blendv.ps.$u(<$w x float> $v_9, <$w x float> $v_0, <$w x float> $v_5)\n",
                    v, jitc_llvm_vector_width * 32, a0,
                    v,
                    v,
                    v, v,
                    v, v,
                    v, a0, v,
                    v, v, v,
                    v, v,
                    v, v, v, v,
                    v, v, v,
                    v, jitc_llvm_vector_width * 32, v, v, v);
            } else {
                fmt_intrinsic("declare $T @llvm.sqrt.v$w$h($T)", v, v, a0);
                fmt("    $v_0 = insertelement <$w x float> undef, float 1.0, i32 0\n"
                    "    $v_1 = shufflevector <$w x float> $v_0, <$w x float> undef, <$w x i32> $z\n"
                    "    $v_2 = fdiv $V_1, $v\n"
                    "    $v = call $T @llvm.sqrt.v$w$h($V_2)\n",
                    v,
                    v, v,
                    v, v, a0,
                    v, v, v, v
                );
            }
            break;

        case VarKind::Abs:
            if (jitc_is_float(v)) {
                fmt_intrinsic("declare $T @llvm.fabs.v$w$h($T)", v, v, a0);
                fmt("    $v = call $T @llvm.fabs.v$w$h($V)\n", v, v, v, a0);
            } else {
                fmt_intrinsic("declare $T @llvm.abs.v$w$h($T, i1)", v, v, a0);
                fmt("    $v = call $T @llvm.abs.v$w$h($V, i1 0)\n", v, v, v, a0);
            }
            break;

        case VarKind::Add:
            fmt(jitc_is_float(v) ? "    $v = fadd $V, $v\n"
                                 : "    $v = add $V, $v\n",
                v, a0, a1);
            break;

        case VarKind::Sub:
            fmt(jitc_is_float(v) ? "    $v = fsub $V, $v\n"
                                 : "    $v = sub $V, $v\n",
                v, a0, a1);
            break;

        case VarKind::Mul:
            fmt(jitc_is_float(v) ? "    $v = fmul $V, $v\n"
                                 : "    $v = mul $V, $v\n",
                v, a0, a1);
            break;

        case VarKind::Div:
            if (jitc_is_float(v))
                stmt = "    $v = fdiv $V, $v\n";
            else if (jitc_is_uint(v))
                stmt = "    $v = udiv $V, $v\n";
            else
                stmt = "    $v = sdiv $V, $v\n";
            fmt(stmt, v, a0, a1);
            break;

        case VarKind::Mod:
            fmt(jitc_is_uint(v) ? "    $v = urem $V, $v\n"
                                : "    $v = srem $V, $v\n",
                v, a0, a1);
            break;

        case VarKind::MulHi:
            fmt("    $v_0 = $sext $V to $D\n"
                "    $v_1 = $sext $V to $D\n"
                "    $v_3 = insertelement $D undef, $d $u, i32 0\n"
                "    $v_4 = shufflevector $D $v_3, $D undef, <$w x i32> $z\n"
                "    $v_5 = mul $D $v_0, $v_1\n"
                "    $v_6 = lshr $D $v_5, $v_4\n"
                "    $v = trunc $D $v_6 to $T\n",
                v, jitc_is_uint(v) ? "z" : "s", a0, a0,
                v, jitc_is_uint(v) ? "z" : "s", a1, a1,
                v, v, v, type_size[v->type] * 8,
                v, v, v, v,
                v, v, v, v,
                v, v, v, v,
                v, v, v, v);
            break;

        case VarKind::MulWide:
            fmt("    $v_0 = $sext $V to $D\n"
                "    $v_1 = $sext $V to $D\n"
                "    $v = mul $D $v_0, $v_1\n",
                v, jitc_is_uint(v) ? "z" : "s", a0, a0,
                v, jitc_is_uint(v) ? "z" : "s", a1, a1,
                v, a0, v, v);
            break;

        case VarKind::Fma:
            if (jitc_is_float(v)) {
                bool via_f32 = false;
#if !defined(__aarch64__)
                // Without AVX512-FP16, LLVM 22 promotes half precision FMAs
                // to double and truncates the result through a per-lane
                // '__truncdfhf2' libcall. Going through single precision
                // instead reproduces the inline lowering of earlier versions.
                via_f32 = jitc_is_half(v) &&
                          !(jitc_llvm_target_features &&
                            strstr(jitc_llvm_target_features, "+avx512fp16"));
#endif
                if (via_f32) {
                    fmt_intrinsic("declare <$w x float> @llvm.fma.v$wf32(<$w x float>, <$w x float>, <$w x float>)");
                    fmt("    $v_0 = fpext $V to <$w x float>\n"
                        "    $v_1 = fpext $V to <$w x float>\n"
                        "    $v_2 = fpext $V to <$w x float>\n"
                        "    $v_3 = call <$w x float> @llvm.fma.v$wf32(<$w x float> $v_0, <$w x float> $v_1, <$w x float> $v_2)\n"
                        "    $v = fptrunc <$w x float> $v_3 to $T\n",
                        v, a0, v, a1, v, a2, v, v, v, v, v, v, v);
                } else {
                    fmt_intrinsic("declare $T @llvm.fma.v$w$h($T, $T, $T)",
                        v, v, a0, a1, a2);
                    fmt("    $v = call $T @llvm.fma.v$w$h($V, $V, $V)\n",
                        v, v, v, a0, a1, a2);
                }
            } else {
                fmt("    $v_0 = mul $V, $v\n"
                    "    $v = add $V_0, $v\n",
                    v, a0, a1, v, v, a2);
            }
            break;

        case VarKind::Min:
            if (jitc_is_float(v))
                stmt = "minimum";
            else if (jitc_is_uint(v))
                stmt = "umin";
            else
                stmt = "smin";
            fmt_intrinsic("declare $T @llvm.$s.v$w$h($T, $T)", v, stmt, v, a0, a1);
            fmt("    $v = call $T @llvm.$s.v$w$h($V, $V)\n", v, v, stmt, v, a0, a1);
            break;

        case VarKind::Max:
            if (jitc_is_float(v))
                stmt = "maximum";
            else if (jitc_is_uint(v))
                stmt = "umax";
            else
                stmt = "smax";
            fmt_intrinsic("declare $T @llvm.$s.v$w$h($T, $T)", v, stmt, v, a0, a1);
            fmt("    $v = call $T @llvm.$s.v$w$h($V, $V)\n", v, v, stmt, v, a0, a1);
            break;

        case VarKind::FMin:
        case VarKind::FMax: {
                bool is_min = (VarKind) v->kind == VarKind::FMin,
                     expand = false;

#if !defined(__aarch64__)
                // LLVM turns the 'minnum'/'maxnum' intrinsics into
                // 'fminf'/'fmaxf' libcalls even when upcasting to float32.
                // Provide an alternative equivalent instruction sequence that avoids this.
                expand = jitc_is_half(v);
#endif

                if (expand) {
                    fmt("    $v_0 = fcmp $s $V, $v\n"
                        "    $v_1 = fcmp uno $V, $v\n"
                        "    $v_2 = or <$w x i1> $v_0, $v_1\n"
                        "    $v = select <$w x i1> $v_2, $V, $V\n",
                        v, is_min ? "olt" : "ogt", a0, a1,
                        v, a1, a1,
                        v, v, v,
                        v, v, a0, a1);
                } else {
                    stmt = is_min ? "minnum" : "maxnum";
                    fmt_intrinsic("declare $T @llvm.$s.v$w$h($T, $T)", v, stmt, v, a0, a1);
                    fmt("    $v = call $T @llvm.$s.v$w$h($V, $V)\n", v, v, stmt, v, a0, a1);
                }
            }
            break;

        case VarKind::Copysign:
            fmt_intrinsic("declare $T @llvm.copysign.v$w$h($T, $T)", v, v, a0, a1);
            fmt("    $v = call $T @llvm.copysign.v$w$h($V, $V)\n", v, v, v, a0, a1);
            break;

        // An integer output type means a fused `ceil2int` and friends. The
        // `trunc2int` case needs no rounding, since `fptosi`/`fptoui` truncate.
        case VarKind::Ceil:
            if (jitc_is_float(v)) {
                fmt_intrinsic("declare $T @llvm.ceil.v$w$h($T)", v, v, a0);
                fmt("    $v = call $T @llvm.ceil.v$w$h($V)\n", v, v, v, a0);
            } else {
                jitc_llvm_render_round2int(v, a0, "ceil");
            }
            break;

        case VarKind::Floor:
            if (jitc_is_float(v)) {
                fmt_intrinsic("declare $T @llvm.floor.v$w$h($T)", v, v, a0);
                fmt("    $v = call $T @llvm.floor.v$w$h($V)\n", v, v, v, a0);
            } else {
                jitc_llvm_render_round2int(v, a0, "floor");
            }
            break;

        case VarKind::Round:
            if (jitc_is_float(v)) {
                fmt_intrinsic("declare $T @llvm.nearbyint.v$w$h($T)", v, v, a0);
                fmt("    $v = call $T @llvm.nearbyint.v$w$h($V)\n", v, v, v, a0);
            } else {
                jitc_llvm_render_round2int(v, a0, "rint");
            }
            break;

        case VarKind::Trunc:
            if (jitc_is_float(v)) {
                fmt_intrinsic("declare $T @llvm.trunc.v$w$h($T)", v, v, a0);
                fmt("    $v = call $T @llvm.trunc.v$w$h($V)\n", v, v, v, a0);
            } else {
                fmt(jitc_is_uint(v) ? "    $v = fptoui $V to $T\n"
                                    : "    $v = fptosi $V to $T\n",
                    v, a0, v);
            }
            break;

        case VarKind::Eq:
            fmt(jitc_is_float(a0) ? "    $v = fcmp oeq $V, $v\n"
                                  : "    $v = icmp eq $V, $v\n", v, a0, a1);
            break;

        case VarKind::Neq:
            fmt(jitc_is_float(a0) ? "    $v = fcmp one $V, $v\n"
                                  : "    $v = icmp ne $V, $v\n", v, a0, a1);
            break;

        case VarKind::Lt:
            if (jitc_is_float(a0))
                stmt = "    $v = fcmp olt $V, $v\n";
            else if (jitc_is_uint(a0) || jitc_is_bool(a0))
                stmt = "    $v = icmp ult $V, $v\n";
            else
                stmt = "    $v = icmp slt $V, $v\n";
            fmt(stmt, v, a0, a1);
            break;

        case VarKind::Le:
            if (jitc_is_float(a0))
                stmt = "    $v = fcmp ole $V, $v\n";
            else if (jitc_is_uint(a0) || jitc_is_bool(a0))
                stmt = "    $v = icmp ule $V, $v\n";
            else
                stmt = "    $v = icmp sle $V, $v\n";
            fmt(stmt, v, a0, a1);
            break;

        case VarKind::Gt:
            if (jitc_is_float(a0))
                stmt = "    $v = fcmp ogt $V, $v\n";
            else if (jitc_is_uint(a0) || jitc_is_bool(a0))
                stmt = "    $v = icmp ugt $V, $v\n";
            else
                stmt = "    $v = icmp sgt $V, $v\n";
            fmt(stmt, v, a0, a1);
            break;

        case VarKind::Ge:
            if (jitc_is_float(a0))
                stmt = "    $v = fcmp oge $V, $v\n";
            else if (jitc_is_uint(a0) || jitc_is_bool(a0))
                stmt = "    $v = icmp uge $V, $v\n";
            else
                stmt = "    $v = icmp sge $V, $v\n";
            fmt(stmt, v, a0, a1);
            break;

        case VarKind::Select:
            fmt("    $v = select $V, $V, $V\n", v, a0, a1, a2);
            break;

        case VarKind::Popc:
            fmt_intrinsic("declare $T @llvm.ctpop.v$w$h($T)", v, a0, a0);
            fmt("    $v = call $T @llvm.ctpop.v$w$h($V)\n", v, v, a0, a0);
            break;

        case VarKind::Clz:
            fmt_intrinsic("declare $T @llvm.ctlz.v$w$h($T, i1)", v, a0, a0);
            fmt("    $v = call $T @llvm.ctlz.v$w$h($V, i1 0)\n", v, v, a0, a0);
            break;

        case VarKind::Ctz:
            fmt_intrinsic("declare $T @llvm.cttz.v$w$h($T, i1)", v, a0, a0);
            fmt("    $v = call $T @llvm.cttz.v$w$h($V, i1 0)\n", v, v, a0, a0);
            break;

        case VarKind::Brev:
            fmt_intrinsic("declare $T @llvm.bitreverse.v$w$h($T)", v, a0, a0);
            fmt("    $v = call $T @llvm.bitreverse.v$w$h($V)\n", v, v, a0, a0);
            break;

        case VarKind::And:
            if (a0->type != a1->type)
                fmt("    $v = select $V, $V, $T $z\n",
                    v, a1, a0, a0);
            else if (jitc_is_float(v))
                fmt("    $v_0 = bitcast $V to $B\n"
                    "    $v_1 = bitcast $V to $B\n"
                    "    $v_2 = and $B $v_0, $v_1\n"
                    "    $v = bitcast $B $v_2 to $T\n",
                    v, a0, v, v, a1, v, v, v, v, v, v, v, v, v);
            else
                fmt("    $v = and $V, $v\n", v, a0, a1);
            break;

        case VarKind::Or:
            if (a0->type != a1->type)
                fmt("    $v_0 = bitcast $V to $B\n"
                    "    $v_1 = sext $V to $B\n"
                    "    $v_2 = or $B $v_0, $v_1\n"
                    "    $v = bitcast $B $v_2 to $T\n",
                    v, a0, v, v, a1, v, v, v, v, v, v, v, v, v);
            else if (jitc_is_float(v))
                fmt("    $v_0 = bitcast $V to $B\n"
                    "    $v_1 = bitcast $V to $B\n"
                    "    $v_2 = or $B $v_0, $v_1\n"
                    "    $v = bitcast $B $v_2 to $T\n",
                    v, a0, v, v, a1, v, v, v, v, v, v, v, v, v);
            else
                fmt("    $v = or $V, $v\n", v, a0, a1);
            break;

        case VarKind::Xor:
            if (jitc_is_float(v))
                fmt("    $v_0 = bitcast $V to $B\n"
                    "    $v_1 = bitcast $V to $B\n"
                    "    $v_2 = xor $B $v_0, $v_1\n"
                    "    $v = bitcast $B $v_2 to $T\n",
                    v, a0, v, v, a1, v, v, v, v, v, v, v, v, v);
            else
                fmt("    $v = xor $V, $v\n", v, a0, a1);
            break;

        case VarKind::Shl:
            fmt("    $v = shl $V, $v\n", v, a0, a1);
            break;

        case VarKind::Shr:
            fmt(jitc_is_uint(v) ? "    $v = lshr $V, $v\n"
                                : "    $v = ashr $V, $v\n",
                v, a0, a1);
            break;

        case VarKind::Cast:
            if (jitc_is_bool(v)) {
                fmt(jitc_is_float(a0) ? "    $v = fcmp one $V, $z\n"
                                      : "    $v = icmp ne $V, $z\n",
                    v, a0);
            } else if (jitc_is_bool(a0)) {
                fmt("    $v_1 = insertelement $T undef, $t $s, i32 0\n"
                    "    $v_2 = shufflevector $T $v_1, $T undef, <$w x i32> $z\n"
                    "    $v = select $V, $T $v_2, $T $z\n",
                    v, v, v, jitc_is_float(v) ? "1.0" : "1",
                    v, v, v, v,
                    v, a0, v, v, v);
            } else if (jitc_is_float(v) && !jitc_is_float(a0)) {
                fmt(jitc_is_uint(a0) ? "    $v = uitofp $V to $T\n"
                                     : "    $v = sitofp $V to $T\n",
                    v, a0, v);
            } else if (!jitc_is_float(v) && jitc_is_float(a0)) {
                fmt(jitc_is_uint(v) ? "    $v = fptoui $V to $T\n"
                                    : "    $v = fptosi $V to $T\n",
                    v, a0, v);
            } else if (jitc_is_float(v) && jitc_is_float(a0)) {
                // On x86, direct double-half casting relies on external builtin function call
                // unless AVX512_FP16 instructions are supported so split casting into two-steps
                // i.e. double<->float<->half
                if ((jitc_is_double(v) && jitc_is_half(a0)) || (jitc_is_half(v) && jitc_is_double(a0))) {
                    fmt(type_size[v->type] > type_size[a0->type]
                            ? "    %cast_$u = fpext $V to <$w x float>\n"
                              "    $v = fpext <$w x float> %cast_$u to $T\n"
                            : "    %cast_$u = fptrunc $V to <$w x float>\n"
                              "    $v  = fptrunc <$w x float> %cast_$u to $T\n",
                        v->reg_index, a0, v, v->reg_index, v);
                } else {
                    fmt(type_size[v->type] > type_size[a0->type]
                            ? "    $v = fpext $V to $T\n"
                            : "    $v = fptrunc $V to $T\n",
                        v, a0, v);
                }
            } else if (type_size[v->type] < type_size[a0->type]) {
                fmt("    $v = trunc $V to $T\n", v, a0, v);
            } else {
                fmt(jitc_is_uint(a0) ? "    $v = zext $V to $T\n"
                                     : "    $v = sext $V to $T\n",
                    v, a0, v);
            }
            break;

        case VarKind::Bitcast:
            fmt("    $v = bitcast $V to $T\n", v, a0, v);
            break;

        case VarKind::Gather: {
                bool is_bool = v->type == (uint32_t) VarType::Bool;
                if (is_bool) // Temporary change
                    v->type = (uint32_t) VarType::UInt8;

                fmt_intrinsic(
                    "declare $T @llvm.masked.gather.v$w$h(<$w x ptr>, i32, $T, $T)",
                    v, v, a2, v);

                fmt("    $v_1 = getelementptr inbounds $t, $<ptr$> $v, $V\n"
                     "    $v$s = call $T @llvm.masked.gather.v$w$h(<$w x ptr> $v_1, i32 $a, $V, $T $z), !alias.scope !2, !noalias !2\n",
                     v, v, a0, a1,
                     v, is_bool ? "_2" : "", v, v, v, v, a2, v);

                if (is_bool) { // Restore
                    v->type = (uint32_t) VarType::Bool;
                    fmt("    $v = trunc <$w x i8> %b$u_2 to <$w x i1>\n", v, v->reg_index);
                }
            }
            break;

        case VarKind::Scatter:
            if (v->literal)
                jitc_llvm_render_scatter_reduce(v, a0, a1, a2, a3);
            else
                jitc_llvm_render_scatter(v, a0, a1, a2, a3);
            break;

        case VarKind::ScatterInc:
            jitc_llvm_render_scatter_inc(v, a0, a1, a2);
            break;

        case VarKind::ScatterExch:
            jitc_llvm_render_scatter_exch(v, a0, a1, a2, a3);
            break;

        case VarKind::ScatterCAS:
            jitc_llvm_render_scatter_cas(v, a0, a1, a2, a3);
            break;

        case VarKind::PacketGather:
            jitc_llvm_render_gather_packet(v, a0, a1, a2);
            break;

        case VarKind::PacketScatter:
            jitc_llvm_render_scatter_packet(v, a0, a1, a2);
            break;

        case VarKind::SimdReduce:
            jitc_llvm_render_simd_reduce(v, a0, a1, a2);
            break;

        case VarKind::BoundsCheck:
            fmt_intrinsic("declare i1 @llvm.vector.reduce.or.v$wi1(<$w x i1>)");
            fmt_intrinsic("declare void @llvm.masked.scatter.v$wi32(<$w x i32>, <$w x ptr>, i32, <$w x i1>)");

            fmt("    $v_0 = insertelement <$w x i32> undef, i32 $u, i32 0\n"
                "    $v_1 = shufflevector <$w x i32> $v_0, <$w x i32> undef, <$w x i32> $z\n"
                "    $v_2 = icmp uge $V, $v_1\n"
                "    $v_3 = and $V, $v_2\n"
                "    $v_4 = call i1 @llvm.vector.reduce.or.v$wi1(<$w x i1> $v_3)\n"
                "    br i1 $v_4, label %l_$u_err, label %l_$u_cont\n\n"
                "l_$u_err:\n",
                v, (uint32_t) v->literal,
                v, v,
                v, a0, v,
                v, a1, v,
                v, v,
                v, v->reg_index, v->reg_index,
                v->reg_index);

            if (callable_depth == 0)
                fmt("    $v_5 = getelementptr inbounds i32, ptr $v, <$w x i32> $z\n"
                     "    call void @llvm.masked.scatter.v$wi32($V, <$w x ptr> $v_5, i32 4, <$w x i1> $v_3)\n",
                     v, a2,
                     a0, v, v);
            else
                fmt("    call void @llvm.masked.scatter.v$wi32($V, <$w x ptr> $v, i32 4, <$w x i1> $v_3)\n",
                    a0, a2, v);

            fmt("    br label %l_$u_cont\n\n"
                "l_$u_cont:\n"
                "    $v = xor $V, $v_3\n",
                v->reg_index,
                v->reg_index,
                v, a1, v);

            break;

        case VarKind::Counter:
            fmt("    $v_0 = trunc i64 %index to $t\n"
                "    $v_1 = insertelement $T undef, $t $v_0, i32 0\n"
                "    $v_2 = shufflevector $V_1, $T undef, <$w x i32> $z\n"
                "    $v = add $V_2, $s\n",
                v, v, v, v, v, v, v, v, v, v, v, jitc_llvm_u32_arange_str);
            break;

        case VarKind::DefaultMask:
            fmt("    $v_0 = trunc i64 %end to i32\n"
                "    $v_1 = insertelement <$w x i32> undef, i32 $v_0, i32 0\n"
                "    $v_2 = shufflevector <$w x i32> $v_1, <$w x i32> undef, <$w x i32> $z\n"
                "    $v = icmp ult <$w x i32> $v, $v_2\n",
                v, v, v, v, v, v, a0, v);
            break;

        case VarKind::Call:
            jitc_var_call_assemble((CallData *) v->data, v->reg_index,
                                   a0->reg_index, a1->reg_index);
            break;

        case VarKind::CallGetter:
            jitc_var_call_getter_assemble(v, a0, a1);
            break;

        case VarKind::CallMask:
            fmt("    $v = bitcast <$w x i1> %mask to <$w x i1>\n", v);
            break;

        case VarKind::CallSelf:
            fmt("    $v = bitcast <$w x i32> %self to <$w x i32>\n", v);
            break;

        case VarKind::CallOutput:
            // No code generated for this node
            break;

        case VarKind::TraceRay:
            jitc_llvm_render_trace(v, a0, a1);
            break;

        case VarKind::Extract:
            fmt("    $v = bitcast $T $v_out_$u to $T\n", v, v, a0,
                (uint32_t) v->literal, v);
            break;

        case VarKind::CoopVecUnpack:
            jitc_llvm_render_coop_vec_unpack(v, a0);
            break;

        case VarKind::CoopVecAccum:
            jitc_llvm_render_coop_vec_accum(v, a0, a1, a2);
            break;

        case VarKind::CoopVecOuterProductAccum:
            jitc_llvm_render_coop_vec_outer_product_accum(v, a0, a1, a2, a3);
            break;

        case VarKind::ThreadIndex:
            fmt("    $v_1 = insertelement <$w x i32> undef, i32 %thread_id, i32 0\n"
                "    $v = shufflevector <$w x i32> $v_1, <$w x i32> undef, <$w x i32> $z\n", v, v, v);
            break;

        case VarKind::LoopStart: {
                const LoopData *ld = (LoopData *) v->data;
                fmt("    br label %l_$u_before\n\n"
                    "l_$u_before:\n"
                    "    br label %l_$u_cond\n\n"
                    "l_$u_cond:\n",
                    v->reg_index, v->reg_index, v->reg_index, v->reg_index);
                if (ld->name != "unnamed")
                    fmt("    ; Symbolic loop: $s\n", ld->name.c_str());
            }
            break;

        case VarKind::LoopCond:
            fmt_intrinsic("declare i1 @llvm.vector.reduce.or.v$wi1($T)", a1);
            fmt("    $v_red = call i1 @llvm.vector.reduce.or.v$wi1($V)\n"
                "    br i1 $v_red, label %l_$u_body, label %l_$u_done\n\n"
                "l_$u_body:\n",
                a1, a1,
                a1, a0->reg_index, a0->reg_index, a0->reg_index);
            break;

        case VarKind::LoopEnd:
            fmt("    br label %l_$u_end\n\n"
                "l_$u_end:\n"
                "    br label %l_$u_cond\n\n"
                "l_$u_done:\n",
                a0->reg_index, a0->reg_index,
                a0->reg_index, a0->reg_index);
            break;

        case VarKind::LoopPhi: {
                if (v->is_array()) {
                    v->reg_index = a3->reg_index;
                } else {
                    const LoopData *ld = (LoopData *) a0->data;
                    size_t l = (size_t) v->literal;
                    Variable *inner_in  = jitc_var(ld->inner_in[l]),
                             *outer_in  = jitc_var(ld->outer_in[l]),
                             *inner_out = jitc_var(ld->inner_out[l]),
                             *outer_out = jitc_var(ld->outer_out[l]);
                    fmt("    $v = phi $T [ $v, %l_$u_before ], [ $v, %l_$u_end ]\n",
                        v, v, outer_in, a0->reg_index, inner_out, a0->reg_index);
                    if (outer_out && (VarKind) outer_out->kind == VarKind::LoopOutput)
                        outer_out->reg_index = inner_in->reg_index;
                }
            }
            break;

        case VarKind::LoopOutput:
            // No code generated for this node
            break;

        case VarKind::ArrayPhi:
            v->reg_index = a0->reg_index;
            break;

        case VarKind::CondStart: {
                const CondData *cd = (CondData *) v->data;
                fmt_intrinsic("declare i1 @llvm.vector.reduce.or.v$wi1($T)", a0);
                fmt("    br label %l_$u_start\n\n"
                    "l_$u_start:\n",
                    v->reg_index,
                    v->reg_index);
                if (cd->name != "unnamed")
                    fmt("    ; Symbolic conditional: $s\n", cd->name.c_str());
                fmt("    $v_t = call i1 @llvm.vector.reduce.or.v$wi1($V)\n"
                    "    br i1 $v_t, label %l_$u_t, label %l_$u_next\n\n"
                    "l_$u_t:\n",
                    v, a0,
                    v, v->reg_index, v->reg_index,
                    v->reg_index);
            }
            break;

        case VarKind::CondMid: {
                const CondData *cd = (CondData *) a0->data;
                uint32_t loop_reg = a0->reg_index;
                fmt("    br label %l_$u_t_trailer\n\n"
                    "l_$u_t_trailer:\n",
                    loop_reg, loop_reg);

                fmt("    br label %l_$u_next\n\n"
                    "l_$u_next:\n",
                    loop_reg, loop_reg);

                for (size_t i = 0; i < cd->indices_t.size(); ++i) {
                    const Variable *vt = jitc_var(cd->indices_t[i]),
                                   *vo = jitc_var(cd->indices_out[i]);
                    if (!jitc_cond_output_active(vo))
                        continue;
                    fmt("    $v_$u_t = phi $T [ $v, %l_$u_t_trailer ], [ undef, %l_$u_start ]\n",
                        a0, (uint32_t) i, vt, vt, loop_reg, loop_reg);
                }

                fmt("    $v_f = call i1 @llvm.vector.reduce.or.v$wi1($V)\n"
                    "    br i1 $v_f, label %l_$u_f, label %l_$u_end\n\n"
                    "l_$u_f:\n",
                    a0, jitc_var(a0->dep[1]),
                    a0, loop_reg, loop_reg,
                    loop_reg);
            }
            break;

        case VarKind::CondEnd: {
                const CondData *cd = (CondData *) a0->data;
                uint32_t loop_reg = a0->reg_index;

                fmt("    br label %l_$u_f_trailer\n\n"
                    "l_$u_f_trailer:\n",
                    loop_reg, loop_reg);

                fmt("    br label %l_$u_end\n\n"
                    "l_$u_end:\n",
                    loop_reg, loop_reg);

                for (size_t i = 0; i < cd->indices_t.size(); ++i) {
                    const Variable *vf = jitc_var(cd->indices_f[i]),
                                   *vo = jitc_var(cd->indices_out[i]);
                    if (!jitc_cond_output_active(vo))
                        continue;
                    fmt("    $v_$u_f = phi $T [ $v, %l_$u_f_trailer ], [ undef, %l_$u_next ]\n",
                        a0, (uint32_t) i, vf, vf, loop_reg, loop_reg);
                }

                for (size_t i = 0; i < cd->indices_t.size(); ++i) {
                    const Variable *vo = jitc_var(cd->indices_out[i]);
                    if (!jitc_cond_output_active(vo))
                        continue;
                    fmt("    $v = select $V, $T $v_$u_t, $T $v_$u_f\n",
                        vo, jitc_var(a0->dep[0]), vo, a0, (uint32_t) i, vo, a0, (uint32_t) i);
                }
            }
            break;

        case VarKind::CondOutput: // No output
            break;

        case VarKind::Array:
            break;

        case VarKind::ArrayInit:
            jitc_llvm_render_array_init(v, a0, a1);
            break;

        case VarKind::ArrayWrite:
            jitc_llvm_render_array_write(v, a0, a1, a2, a3);
            break;

        case VarKind::ArrayRead:
            jitc_llvm_render_array_read(v, a0, a1, a2);
            break;

        case VarKind::ArraySelect:
            jitc_llvm_render_array_select(v, a0, a1, a2);
            break;

        default:
            jitc_fail("jitc_llvm_render(): unhandled node kind \"%s\"!",
                      var_kind_name[(uint32_t) v->kind]);
    }
}

void jitc_llvm_ray_trace(uint32_t func, uint32_t scene, int shadow_ray,
                         const uint32_t *in, uint32_t *out) {
    const uint32_t n_args = 14;
    VarType float_type = (VarType) jitc_var(in[2])->type;

    VarType types[]{ VarType::Bool,   VarType::Bool,  float_type,
                     float_type,      float_type,     float_type,
                     float_type,      float_type,     float_type,
                     float_type,      float_type,     VarType::UInt32,
                     VarType::UInt32, VarType::UInt32 };

    bool symbolic = false, dirty = false;
    uint32_t size = 0;
    for (uint32_t i = 0; i < n_args; ++i) {
        const Variable *v = jitc_var(in[i]);
        if ((VarType) v->type != types[i])
            jitc_raise("jitc_llvm_ray_trace(): type mismatch for arg. %u (got %s, "
                       "expected %s)",
                       i, type_name[v->type], type_name[(int) types[i]]);
        size = std::max(size, v->size);
        symbolic |= (bool) v->symbolic;
        dirty |= v->is_dirty();
    }

    if (jitc_var_type(func) != VarType::Pointer ||
        jitc_var_type(scene) != VarType::Pointer)
        jitc_raise("jitc_llvm_ray_trace(): 'func', and 'scene' must be pointer variables!");

    for (uint32_t i = 0; i < n_args; ++i) {
        const Variable *v = jitc_var(in[i]);
        if (v->size != 1 && v->size != size)
            jitc_raise("jitc_llvm_ray_trace(): arithmetic involving arrays of "
                       "incompatible size!");
    }

    if (dirty) {
        jitc_eval(thread_state(JitBackend::LLVM));
        dirty = false;

        for (uint32_t i = 0; i < n_args; ++i) {
            if (jitc_var(in[i])->is_dirty())
                jitc_raise_dirty_error(in[i]);
        }
    }

    // ----------------------------------------------------------
    Ref valid = steal(jitc_var_mask_apply(in[1], size));
    {
        int32_t minus_one_c = -1, zero_c = 0;
        Ref minus_one = steal(jitc_var_literal(
                JitBackend::LLVM, VarType::Int32, &minus_one_c, 1, 0)),
            zero = steal(jitc_var_literal(
                JitBackend::LLVM, VarType::Int32, &zero_c, 1, 0));

        valid = steal(jitc_var_select(valid, minus_one, zero));
    }

    jitc_log(InfoSym, "jitc_llvm_ray_trace(): tracing %u %sray%s%s", size,
             shadow_ray ? "shadow " : "", size != 1 ? "s" : "",
             symbolic ? " [symbolic]" : "");

    TraceData *td = new TraceData();
    td->shadow = shadow_ray != 0;
    td->indices.reserve(n_args);
    for (uint32_t i = 0; i < n_args; ++i) {
        uint32_t id = i != 1 ? in[i] : valid;
        td->indices.push_back(id);
        jitc_var_inc_ref(id);
    }

    Ref index = steal(jitc_var_new_node_2(
        JitBackend::LLVM, VarKind::TraceRay, VarType::Void, size,
        symbolic, func, jitc_var(func), scene,
        jitc_var(scene), (uint64_t) shadow_ray));

    jitc_var(index)->data = td;

    if (shadow_ray) {
        out[0] = jitc_var_new_node_1(
            JitBackend::LLVM, VarKind::Extract, VarType::Bool, size, symbolic,
            index, jitc_var(index), 0);
        out[1] = jitc_var_new_node_1(
            JitBackend::LLVM, VarKind::Extract, VarType::UInt32, size, symbolic,
            index, jitc_var(index), 1);
    } else {
        for (int i = 0; i < 8; ++i) {
            VarType vt = (i == 0 || i == 7) ? VarType::Bool
                       : i < 4              ? float_type
                                            : VarType::UInt32;
            out[i] = jitc_var_new_node_1(
                JitBackend::LLVM, VarKind::Extract, vt, size, symbolic,
                index, jitc_var(index), (uint64_t) i);
        }
    }
    // Free resources when this variable is destroyed
    auto callback = [](uint32_t /*index*/, int free, void *ptr) {
        if (free)
            delete (TraceData *) ptr;
    };

    jitc_var_set_callback(index, callback, td, true);
}

static void jitc_llvm_render_trace(const Variable *v,
                                   const Variable *func,
                                   const Variable *scene) {
    // Assemble the intersection functions bound to the traced scene into the
    // kernel. A scene that is not a literal (per-lane pointers inside a
    // callable) may be any scene, so every binding is assembled.
    jitc_isect_assemble_scene(
        JitBackend::LLVM, scene->is_literal() ? (uintptr_t) scene->literal : 0);

    /* Intersection data structure layout:
        0  uint32_t valid
        1  float org_x
        2  float org_y
        3  float org_z
        4  float tnear
        5  float dir_x
        6  float dir_y
        7  float dir_z
        8  float time
        9  float tfar
        10 uint32_t mask
        11 uint32_t id
        12 uint32_t flags
        13 float Ng_x
        14 float Ng_y
        15 float Ng_z
        16 float u
        17 float v
        18 uint32_t primID
        19 uint32_t geomID
        20 uint32_t instID[] */

    TraceData *td = (TraceData *) v->data;
    const std::vector<uint32_t> &indices = td->indices;
    bool shadow_ray = td->shadow;
    VarType float_type = jitc_var_type(indices[2]);

    uint32_t width          = jitc_llvm_vector_width,
             ctx_size       = 6 * 4,
             float_size     = type_size[(int) float_type],
             alloca_size_rt = (shadow_ray ? (9 * float_size + 4 * 4)
                                          : (14 * float_size + 7 * 4)) * width;

    alloca_size  = std::max(alloca_size, (int32_t) (alloca_size_rt + ctx_size));
    alloca_align = std::max(alloca_align, (int32_t) (float_size * width));

    fmt("\n    ; -------- Ray $s -------\n", shadow_ray ? "test" : "trace");

    // Copy input parameters to staging area
    uint32_t offset = 0;
    for (uint32_t i = 0; i < 13; ++i) {
        if (jitc_llvm_vector_width == 1 && i == 0)
            continue; // valid flag not needed for 1-lane versions

        const Variable *v2 = jitc_var(indices[i + 1]);
        fmt("    $v_in_$u_1 = getelementptr inbounds i8, ptr %buffer, i32 $u\n"
            "    store $V, ptr $v_in_$u_1, align $A\n",
            v, i, offset,
            v2, v, i, v2);

        offset += type_size[v2->type] * width;
    }

    // Initialize the geomID and instID hit fields to RTC_INVALID_GEOMETRY_ID
    // so that missed, inactive, and (for instID) non-instanced lanes read
    // back as -1 (see the contract in jit.h).
    if (!shadow_ray) {
        fmt("    $v_in_geomid_1 = getelementptr inbounds i8, ptr %buffer, i32 $u\n"
            "    store <$w x i32> $s, ptr $v_in_geomid_1, align $u\n"
            "    $v_in_instid_1 = getelementptr inbounds i8, ptr %buffer, i32 $u\n"
            "    store <$w x i32> $s, ptr $v_in_instid_1, align $u\n",
            v, (14 * float_size + 5 * 4) * width,
            jitc_llvm_ones_bit_str[(int) VarType::Int32], v, 4 * width,
            v, (14 * float_size + 6 * 4) * width,
            jitc_llvm_ones_bit_str[(int) VarType::Int32], v, 4 * width);
    }

    // Determine whether to mark the rays as coherent or incoherent
    const Variable *coherent = jitc_var(indices[0]);

    fmt("    $v_in_ctx_1 = getelementptr inbounds i8, ptr %buffer, i32 $u\n",
        v, alloca_size_rt);

    if (coherent->is_literal()) {
        fmt("    store <6 x i32> <i32 $u, i32 0, i32 0, i32 0, i32 -1, i32 0>, ptr $v_in_ctx_1, align 4\n",
            (uint32_t) coherent->literal, v);
    } else {
        fmt_intrinsic("declare i1 @llvm.vector.reduce.and.v$wi1(<$w x i1>)");

        fmt("    $v_coherent_0 = call i1 @llvm.vector.reduce.and.v$wi1($V)\n"
            "    $v_coherent_1 = zext i1 $v_coherent_0 to i32\n"
            "    $v_ctx = insertelement <6 x i32> <i32 0, i32 0, i32 0, i32 0, i32 -1, i32 0>, i32 $v_coherent_1, i32 0\n"
            "    store <6 x i32> $v_ctx, ptr $v_in_ctx_1, align 4\n",
            v, coherent, v, v, v, v, v, v);
    }

    /* When the ray tracing operation occurs inside a recorded function, it's
       possible that multiple different scenes are being traced simultaneously.
       In that case, it's necessary to perform one ray tracing call per scene,
       which is implemented by the following loop. */
    if (callable_depth == 0) {
        if (jitc_llvm_vector_width > 1) {
            fmt("    call void $v(ptr $v_in_0_1, ptr $v, ptr $v_in_ctx_1, ptr $v_in_1_1)\n", func, v, scene, v, v
            );
        } else {
            fmt("     call void $v(ptr $v, ptr $v_in_ctx_1, ptr $v_in_1_1)\n", func, scene, v, v
            );
        }
    } else {
        fmt_intrinsic("declare i64 @llvm.vector.reduce.umax.v$wi64(<$w x i64>)");

        // =====================================================
        // 1. Prepare the loop for the ray tracing calls
        // =====================================================

        uint32_t offset_tfar = (8 * float_size + 4) * width;
        const char *tname_tfar = type_name_llvm[(int) float_type];

        fmt("    br label %l$u_start\n"
            "\nl$u_start:\n"
            "    ; Ray tracing\n"
            "    $v_func_ptr_i64 = ptrtoint <$w x ptr> %rd$u to <$w x i64>\n"
            "    $v_func_i64 = call i64 @llvm.vector.reduce.umax.v$wi64(<$w x i64> $v_func_ptr_i64)\n"
            "    $v_func = inttoptr i64 $v_func_i64 to ptr\n"
            "    $v_tfar_1 = getelementptr inbounds i8, ptr %buffer, i32 $u\n",
            v->reg_index,
            v->reg_index,
            v, func->reg_index,
            v, v,
            v, v,
            v, offset_tfar);

        // Get original mask, to be overwritten at every iteration
        fmt("    $v_mask_value = load <$w x i32>, ptr $v_in_0_1, align 64\n"
            "    br label %l$u_check\n",
            v, v, v->reg_index);

        // =====================================================
        // 2. Move on to the next instance & check if finished
        // =====================================================

        fmt("\nl$u_check:\n"
            "    $v_scene = phi <$w x ptr> [ %rd$u, %l$u_start ], [ $v_scene_next, %l$u_call ]\n"
            "    $v_scene_i64 = ptrtoint <$w x ptr> $v_scene to <$w x i64>\n"
            "    $v_next_i64 = call i64 @llvm.vector.reduce.umax.v$wi64(<$w x i64> $v_scene_i64)\n"
            "    $v_next = inttoptr i64 $v_next_i64 to ptr\n"
            "    $v_valid = icmp ne ptr $v_next, null\n"
            "    br i1 $v_valid, label %l$u_call, label %l$u_end\n",
            v->reg_index,
            v, scene->reg_index, v->reg_index, v, v->reg_index,
            v, v,
            v, v,
            v, v,
            v, v,
            v, v->reg_index, v->reg_index);

        // =====================================================
        // 3. Perform ray tracing call to each unique instance
        // =====================================================

        fmt("\nl$u_call:\n"
            "    $v_tfar_prev = load <$w x $s>, ptr $v_tfar_1, align $u\n"
            "    $v_bcast_0 = insertelement <$w x i64> undef, i64 $v_next_i64, i32 0\n"
            "    $v_bcast_1 = shufflevector <$w x i64> $v_bcast_0, <$w x i64> undef, <$w x i32> $z\n"
            "    $v_bcast_2 = inttoptr <$w x i64> $v_bcast_1 to <$w x ptr>\n"
            "    $v_active = icmp eq <$w x ptr> $v_scene, $v_bcast_2\n"
            "    $v_active_2 = select <$w x i1> $v_active, <$w x i32> $v_mask_value, <$w x i32> $z\n"
            "    store <$w x i32> $v_active_2, ptr $v_in_0_1, align 64\n",
            v->reg_index,
            v, tname_tfar, v, float_size * width,
            v, v,
            v, v,
            v, v,
            v, v, v,
            v, v, v,
            v, v);

        if (jitc_llvm_vector_width > 1)
            fmt("    call void $v_func(ptr $v_in_0_1, ptr $v_next, ptr $v_in_ctx_1, ptr $v_in_1_1)\n",
                v, v, v, v, v);
        else
            fmt("    call void $v_func(ptr $v_next, ptr $v_in_ctx_1, ptr $v_in_1_1)\n",
                v, v, v, v);

        fmt("    $v_tfar_new = load <$w x $s>, ptr $v_tfar_1, align $u\n"
            "    $v_tfar_masked = select <$w x i1> $v_active, <$w x $s> $v_tfar_new, <$w x $s> $v_tfar_prev\n"
            "    store <$w x $s> $v_tfar_masked, ptr $v_tfar_1, align $u\n"
            "    $v_scene_next = select <$w x i1> $v_active, <$w x ptr> $z, <$w x ptr> $v_scene\n"
            "    br label %l$u_check\n"
            "\nl$u_end:\n",
            v, tname_tfar, v, float_size * width,
            v, v, tname_tfar, v, tname_tfar, v,
            tname_tfar, v, v, float_size * width,
            v, v, v,
            v->reg_index, v->reg_index);
    }

    offset = (8 * float_size + 4) * width;

    const char *tname = type_name_llvm[(int) float_type];

    if (shadow_ray) {
        fmt("    $v_out_tfar_1 = getelementptr inbounds i8, ptr %buffer, i32 $u\n"
            "    $v_out_tfar = load <$w x $s>, ptr $v_out_tfar_1, align $u\n"
            "    $v_out_0 = fcmp olt <$w x $s> $v_out_tfar, $z\n"
            "    $v_out_1_1 = getelementptr inbounds i8, ptr %buffer, i32 $u\n"
            "    $v_out_1 = load <$w x i32>, ptr $v_out_1_1, align $u\n",
            v, offset,
            v, tname, v, float_size * width,
            v, tname, v,
            v, (9 * float_size + 12) * width,
            v, v, 4 * width);
    } else {
        fmt("    $v_out_tfar_1 = getelementptr inbounds i8, ptr %buffer, i32 $u\n"
            "    $v_out_tfar = load <$w x $s>, ptr $v_out_tfar_1, align $u\n",
            v, offset,
            v, tname, v, float_size * width);

        offset += (4 * float_size + 3 * 4) * width;

        for (int i = 2; i < 7; ++i) {
            VarType vt = (i < 4) ? float_type : VarType::UInt32;
            const char *oname = type_name_llvm[(int) vt];
            uint32_t osize = type_size[(int) vt];

            fmt("    $v_out_$u_1 = getelementptr inbounds i8, ptr %buffer, i32 $u\n"
                "    $v_out_$u = load <$w x $s>, ptr $v_out_$u_1, align $u\n",
                v, i, offset,
                v, i, oname, v, i, float_size * width);

            offset += osize * width;
        }

        fmt("    $v_out_0 = icmp ne <$w x i32> $v_out_5, $s\n"
            "    $v_out_7 = icmp ne <$w x i32> $v_out_6, $s\n"
            "    $v_inf_0 = insertelement <$w x $s> undef, $s 0x7ff0000000000000, i32 0\n"
            "    $v_inf = shufflevector <$w x $s> $v_inf_0, <$w x $s> undef, <$w x i32> $z\n"
            "    $v_out_1 = select <$w x i1> $v_out_0, <$w x $s> $v_out_tfar, <$w x $s> $v_inf\n",
            v, v, jitc_llvm_ones_bit_str[(int) VarType::Int32],
            v, v, jitc_llvm_ones_bit_str[(int) VarType::Int32],
            v, tname, tname,
            v, tname, v, tname,
            v, v, tname, v, tname, v);
    }

    put("    ; -------------------\n\n");
}

/// Getter masked load (LLVM). Like the call offset-table gather, sourcing from
/// the uniform 'base + header_offset' pointer.
void jitc_var_call_getter_assemble_llvm(Variable *v, const Variable *index,
                                        const Variable *mask) {
    GetterData *gd = (GetterData *) v->data;
    uint32_t header_offset = gd->header_offset;

    // Name of the base pointer holding the kernel's combined call data. It is
    // a uniform scalar 'ptr' at every nesting level (see the call signature).
    char base[32];
    if (callable_depth == 0)
        snprintf(base, sizeof(base), "%%rd%u", call_buffer.base_reg);
    else
        snprintf(base, sizeof(base), "%%data");

    bool is_bool = v->type == (uint32_t) VarType::Bool;
    if (is_bool) // Temporary change so the gather renders as i8
        v->type = (uint32_t) VarType::UInt8;

    fmt_intrinsic(
        "declare $T @llvm.masked.gather.v$w$h(<$w x ptr>, i32, $T, $T)",
        v, v, mask, v);

    // Byte-offset the uniform base, then index by the per-lane instance id to
    // get a vector of pointers. The '_gp' suffix avoids the '_p1'/'_p2'/'_p3'
    // namespace of the param preamble (a getter result is often a kernel output).
    fmt("    $v_gp0 = getelementptr inbounds i8, ptr $s, i64 $u\n"
        "    $v_gp1 = getelementptr inbounds $t, ptr $v_gp0, $V\n"
        "    $v$s = call $T @llvm.masked.gather.v$w$h(<$w x ptr> $v_gp1, i32 $a, $V, $T $z), !alias.scope !2, !noalias !2\n",
        v, base, header_offset,
        v, v, v, index,
        v, is_bool ? "_2" : "", v, v, v, v, mask, v);

    if (is_bool) { // Restore
        v->type = (uint32_t) VarType::Bool;
        fmt("    $v = trunc <$w x i8> %b$u_2 to <$w x i1>\n", v, v->reg_index);
    }
}

/// Virtual function call code generation -- LLVM IR-specific bits
void jitc_var_call_assemble_llvm(CallData *call, uint32_t call_reg,
                                 uint32_t self_reg, uint32_t mask_reg,
                                 uint32_t buf_size, uint32_t buf_align) {
    const uint32_t width = jitc_llvm_vector_width;
    (void) buf_size; (void) buf_align;

    // Name of the base pointer holding the kernel's combined call data
    char base[32];
    if (callable_depth == 0)
        snprintf(base, sizeof(base), "%%rd%u", call_buffer.base_reg);
    else
        snprintf(base, sizeof(base), "%%data");

    // Does the kernel caller read its call data?
    bool has_data  = !call->slots.empty();

    // The dispatch reads the offset table whenever it must resolve a callable
    // index (multi-target) or a per-lane data offset (own slots).
    bool need_entry = call->n_inst != 1 || has_data;

    // =====================================================
    // 1. Declare a few intrinsics that we will use
    // =====================================================

    if (call->n_inst != 1)
        fmt_intrinsic("declare i32 @llvm.vector.reduce.umax.v$wi32(<$w x i32>)");

    fmt("\n    ; Call: $s\n", call->name.c_str());

    if (call->n_inst != 1) {
        fmt("    br label %l$u_start\n"
            "\nl$u_start:\n",
            call_reg, call_reg);
    }

    if (need_entry) {
        fmt_intrinsic("declare <$w x i64> @llvm.masked.gather.v$wi64(<$w x "
                      "ptr>, i32, <$w x i1>, <$w x i64>)");

        // This call's offset table starts at byte 'offset_base' in the buffer
        // (= element 'offset_base/8'); index it by 'self'.
        fmt("    %u$u_obase = getelementptr i64, ptr $s, i64 $u\n"
            "    %u$u_self_ptr = getelementptr i64, ptr %u$u_obase, <$w x i32> %r$u\n"
             "    %u$u_self_combined = call <$w x i64> @llvm.masked.gather.v$wi64(<$w x ptr> %u$u_self_ptr, i32 8, <$w x i1> %p$u, <$w x i64> $z), !alias.scope !2, !noalias !2\n",
            call_reg, base, call->offset_base / (uint32_t) sizeof(uint64_t),
            call_reg, call_reg, self_reg,
            call_reg, call_reg, mask_reg);
    }

    if (call->n_inst != 1) {
        fmt("    %u$u_self_initial = trunc <$w x i64> %u$u_self_combined to <$w x i32>\n",
            call_reg, call_reg);
    }

    if (has_data) {
        // entry.hi is the absolute byte offset of the instance data block
        fmt("    %u$u_offset_1 = lshr <$w x i64> %u$u_self_combined, <",
                 call_reg, call_reg);
        for (uint32_t i = 0; i < width; ++i)
            fmt("i64 32$s", i + 1 < width ? ", " : "");
        fmt(">\n"
            "    %u$u_offset = trunc <$w x i64> %u$u_offset_1 to <$w x i32>\n",
            call_reg, call_reg);
    }

    // Number of active outputs (the slots of the struct return value)
    uint32_t n_active_out = 0;
    for (uint32_t i = 0; i < call->n_out; ++i)
        n_active_out += (call->out_offset[i] != (uint32_t) -1);
    bool has_ret = n_active_out > 0;

    std::string ret_ty = jitc_llvm_call_ret_type(call);

    // Emit the trailing call arguments (everything after the leading mask):
    // self / index / thread_id / data, followed by the active inputs.
    auto emit_args = [&]() {
        if (call->use_self)
            fmt(", <$w x i32> %r$u", self_reg);
        if (call->use_index)
            fmt(", i64 %index");
        if (call->use_thread_id)
            fmt(", i32 %thread_id");
        if (has_data)
            fmt(", ptr $s, ptr %callables, <$w x i32> %u$u_offset", base,
                call_reg);
        else if (call->use_nested)
            fmt(", ptr $s, ptr %callables", base);
        for (uint32_t i = 0; i < call->n_in; ++i) {
            if (!call->in_active[i])
                continue;
            fmt(", $V", jitc_var(call->outer_in[i]));
        }
    };

    // Invoke 'fn(slot, var)' for each active output referenced at the call site,
    // where 'slot' is its index within the struct return value.
    auto for_each_output = [&](auto &&fn) {
        uint32_t slot = 0;
        for (uint32_t i = 0; i < call->n_out; ++i) {
            if (call->out_offset[i] == (uint32_t) -1)
                continue;
            const Variable *v = jitc_var(call->outer_out[i]);
            if (v && v->reg_index && v->param_type != ParamType::Input)
                fn(slot, v);
            slot++;
        }
    };

    // =====================================================
    // 2. Perform one call to each unique instance
    // =====================================================

    if (call->n_inst == 1) {
        // Direct call to the single callable function
        XXH128_hash_t hash = call->inst_hash[0];
        if (has_ret)
            fmt("    %u$u_ret = call fastcc $s @func_$Q$Q(<$w x i1> %p$u",
                call_reg, ret_ty.c_str(), hash.high64, hash.low64, mask_reg);
        else
            fmt("    call fastcc void @func_$Q$Q(<$w x i1> %p$u",
                hash.high64, hash.low64, mask_reg);
        emit_args();
        fmt(")\n");

        // Bind outputs: keep active lanes, set inactive lanes to zero
        for_each_output([&](uint32_t slot, const Variable *v) {
            fmt("    %u$u_ev_$u = extractvalue $s %u$u_ret, $u\n"
                "    $v = select <$w x i1> %p$u, $T %u$u_ev_$u, $T $z\n",
                call_reg, slot, ret_ty.c_str(), call_reg, slot,
                v, mask_reg, v, call_reg, slot, v);
        });
    } else {
        // Multi-instance dispatch loop. Each active output has an accumulator
        // phi (named directly after the output register) into which the
        // per-instance calls merge their active lanes.
        fmt("    br label %l$u_check\n"
            "\nl$u_check:\n"
            "    %u$u_self = phi <$w x i32> [ %u$u_self_initial, %l$u_start ], [ %u$u_self_next, %l$u_call ]\n",
            call_reg,
            call_reg,
            call_reg, call_reg, call_reg, call_reg, call_reg);

        for_each_output([&](uint32_t slot, const Variable *v) {
            fmt("    $v = phi $T [ $z, %l$u_start ], [ %u$u_accn_$u, %l$u_call ]\n",
                v, v, call_reg, call_reg, slot, call_reg);
        });

        fmt("    %u$u_next = call i32 @llvm.vector.reduce.umax.v$wi32(<$w x i32> %u$u_self)\n"
            "    %u$u_valid = icmp ne i32 %u$u_next, 0\n"
            "    br i1 %u$u_valid, label %l$u_call, label %l$u_end\n",
            call_reg, call_reg,
            call_reg, call_reg,
            call_reg, call_reg, call_reg);

        fmt("\nl$u_call:\n"
            "    %u$u_bcast_0 = insertelement <$w x i32> undef, i32 %u$u_next, i32 0\n"
            "    %u$u_bcast = shufflevector <$w x i32> %u$u_bcast_0, <$w x i32> undef, <$w x i32> $z\n"
            "    %u$u_active = icmp eq <$w x i32> %u$u_self, %u$u_bcast\n"
            "    %u$u_func_0 = getelementptr inbounds ptr, ptr %callables, i32 %u$u_next\n"
            "    %u$u_func = load ptr, ptr %u$u_func_0\n",
            call_reg,
            call_reg, call_reg, // bcast_0
            call_reg, call_reg, // bcast
            call_reg, call_reg, call_reg, // active
            call_reg, call_reg, // func_0
            call_reg, call_reg // func_1
        );

        // Perform the actual function call
        if (has_ret)
            fmt("    %u$u_ret = call fastcc $s %u$u_func(<$w x i1> %u$u_active",
                call_reg, ret_ty.c_str(), call_reg, call_reg);
        else
            fmt("    call fastcc void %u$u_func(<$w x i1> %u$u_active",
                call_reg, call_reg);
        emit_args();
        fmt(")\n");

        // Merge this instance's active lanes into the accumulators
        for_each_output([&](uint32_t slot, const Variable *v) {
            fmt("    %u$u_ev_$u = extractvalue $s %u$u_ret, $u\n"
                "    %u$u_accn_$u = select <$w x i1> %u$u_active, $T %u$u_ev_$u, $T $v\n",
                call_reg, slot, ret_ty.c_str(), call_reg, slot,
                call_reg, slot, call_reg, v, call_reg, slot, v, v);
        });

        fmt("    %u$u_self_next = select <$w x i1> %u$u_active, <$w x i32> $z, <$w x i32> %u$u_self\n"
            "    br label %l$u_check\n"
            "\nl$u_end:\n",
            call_reg, call_reg, call_reg,
            call_reg, call_reg);
    }

    if (call->n_inst != 1) {
        fmt("    br label %l$u_done\n"
            "\nl$u_done:\n", call_reg, call_reg);
    }
}

/// Can a full packet load of the kernel input 'v' read past the end of its
/// memory? Mapped user memory (``jit_var_mem_map(.., free=0)``, e.g. a zero-copy
/// NumPy array) is not padded like Dr.Jit's own allocations, so this applies if
/// its size is not a multiple of the packet size. Kernels compiled while
/// recording a frozen function may later be replayed with any such input, so
/// they mask the final packet of every non-scalar input. This is detected
/// during code generation, where the packet size is known.
static bool jitc_llvm_is_unpadded(const Variable *v) {
    if ((ParamType) v->param_type != ParamType::Input || !v->is_evaluated() ||
        v->is_array() || v->size == 1 || (VarType) v->type == VarType::Pointer)
        return false;
    if (jitc_flags() & (uint32_t) JitFlag::FreezingScope)
        return true;
    return v->retain_data && v->size % jitc_llvm_vector_width != 0;
}

// ============================================================================
//  Debug information
// ============================================================================
//  Each instruction rendered for a variable receives a '!dbg' attachment. The
//  module gains DICompileUnit/DISubprogram/DILocation metadata that ties the
//  locations together. Node IDs 0-5 belong to the shared unit epilogue, and
//  the fixed IDs below follow them.
// ============================================================================

// This section writes to several buffers using printf-style formatting
#undef put
#undef fmt

static constexpr uint32_t LLVM_DBG_CU_ID    = 6,
                          LLVM_DBG_FLAGS_ID = 7,
                          LLVM_DBG_FTYPE_ID = 8,
                          LLVM_DBG_FIRST_ID = 9;

/// A function being rendered
struct LLVMDebugFunction {
    /// Node ID of the DISubprogram (referenced by the 'define')
    uint32_t node;

    /// Function name shown by the debugger
    const char *name;

    /// Source location of the first variable seen, which the DISubprogram
    /// reports as the function's position. Debuggers use it to tell whether
    /// a line breakpoint falls into the function.
    const char *file = nullptr;
    uint32_t line = 0;

    /// DIFile node -> DILexicalBlockFile node
    tsl::robin_map<uint32_t, uint32_t> scopes;
};

/// Per-module state
struct LLVMDebugInfo {
    uint32_t next_id = LLVM_DBG_FIRST_ID;

    /// Functions being rendered, innermost last
    std::vector<LLVMDebugFunction> funcs;

    /// Interned source file name -> DIFile node
    tsl::robin_map<const char *, uint32_t> files;

    /// (scope node, line) -> DILocation node
    tsl::robin_map<uint64_t, uint32_t> locations;

    /// Metadata definitions
    StringBuffer defs;
};

/// Modules being rendered, innermost last. The kernel and each indirect
/// callable form separate modules, while direct callables share the module
/// of their caller.
static std::vector<LLVMDebugInfo> llvm_dbg_stack;

/// Append 's' to the definitions as an LLVM IR string literal body
static void jitc_llvm_dbg_escape(const char *s) {
    StringBuffer &out = llvm_dbg->defs;
    for (; *s; ++s) {
        unsigned char c = (unsigned char) *s;
        if (c == '"' || c == '\\' || c < 0x20 || c >= 0x7f) {
            out.put('\\');
            out.put("0123456789ABCDEF"[c >> 4]);
            out.put("0123456789ABCDEF"[c & 15]);
        } else {
            out.put((char) c);
        }
    }
}

/// Return the DIFile node of a source file (null = placeholder file)
static uint32_t jitc_llvm_dbg_file(const char *fname) {
    LLVMDebugInfo &d = *llvm_dbg;
    auto [it, inserted] = d.files.try_emplace(fname, d.next_id);
    if (inserted) {
        d.defs.fmt("!%u = !DIFile(filename: \"", d.next_id++);
        jitc_llvm_dbg_escape(fname ? fname : "<unknown>");
        d.defs.put("\", directory: \"\")\n");
    }
    return it->second;
}

/// Begin a function. Emits the '!dbg' attachment of its 'define' line.
static void jitc_llvm_dbg_function_begin(const char *name, bool new_module) {
    if (callable_depth == 0) {
        // The kernel is the outermost function. Discard state that an
        // assembly which raised an exception may have left behind. Debug
        // info is only useful when a debugger can consume it.
        llvm_dbg_stack.clear();
        llvm_dbg = nullptr;
        if (!(jitc_flags() & (uint32_t) JitFlag::Debug) ||
            !jitc_llvm_debug_init())
            return;
    } else if (!llvm_dbg) {
        return;
    }

    if (new_module)
        llvm_dbg = &llvm_dbg_stack.emplace_back();

    LLVMDebugInfo &d = *llvm_dbg;
    d.funcs.push_back({ d.next_id++, name, nullptr, 0, {} });
    buffer.fmt(" !dbg !%u", d.funcs.back().node);
}

/// Finish a function by emitting its DISubprogram
static void jitc_llvm_dbg_function_end() {
    if (!llvm_dbg)
        return;

    LLVMDebugInfo &d = *llvm_dbg;
    LLVMDebugFunction &f = d.funcs.back();

    uint32_t file = jitc_llvm_dbg_file(f.file);
    d.defs.fmt("!%u = distinct !DISubprogram(name: \"", f.node);
    jitc_llvm_dbg_escape(f.name);
    d.defs.fmt("\", scope: !%u, file: !%u, line: %u, type: !%u, "
               "scopeLine: %u, spFlags: DISPFlagDefinition | "
               "DISPFlagOptimized, unit: !%u)\n",
               file, file, f.line, LLVM_DBG_FTYPE_ID, f.line, LLVM_DBG_CU_ID);
    d.funcs.pop_back();

    if (!d.funcs.empty())
        return;

    buffer.fmt("\n!llvm.dbg.cu = !{!%u}\n"
               "!llvm.module.flags = !{!%u}\n"
               "!%u = distinct !DICompileUnit(language: DW_LANG_C, file: !%u, "
               "producer: \"Dr.Jit\", isOptimized: true, runtimeVersion: 0, "
               "emissionKind: LineTablesOnly)\n"
               "!%u = !{i32 2, !\"Debug Info Version\", i32 3}\n"
               "!%u = !DISubroutineType(types: !4)\n",
               LLVM_DBG_CU_ID, LLVM_DBG_FLAGS_ID, LLVM_DBG_CU_ID, file,
               LLVM_DBG_FLAGS_ID, LLVM_DBG_FTYPE_ID);
    buffer.put(d.defs.get(), d.defs.size());

    llvm_dbg_stack.pop_back();
    llvm_dbg = llvm_dbg_stack.empty() ? nullptr : &llvm_dbg_stack.back();
}

/// Return the DILocation node describing the origin of variable 'v'
static uint32_t jitc_llvm_dbg_location(const Variable *v) {
    LLVMDebugInfo &d = *llvm_dbg;
    LLVMDebugFunction &f = d.funcs.back();
    uint32_t scope = f.node, line = 0;
    const char *fname = nullptr;

    if (v->extra) {
        const VariableExtra &extra = state.extra[v->extra];
        fname = extra.src_file;
        line = extra.src_line;
    }

    if (fname) {
        if (!f.file) {
            f.file = fname;
            f.line = line;
        }

        // A scope that binds the location to its file
        uint32_t file = jitc_llvm_dbg_file(fname);
        auto [it, inserted] = f.scopes.try_emplace(file, d.next_id);
        if (inserted)
            d.defs.fmt("!%u = !DILexicalBlockFile(scope: !%u, file: !%u, "
                       "discriminator: 0)\n", d.next_id++, f.node, file);
        scope = it->second;
    }

    uint64_t key = ((uint64_t) scope << 32) | line;
    auto [it, inserted] = d.locations.try_emplace(key, d.next_id);
    if (inserted)
        d.defs.fmt("!%u = !DILocation(line: %u, scope: !%u)\n",
                   d.next_id++, line, scope);
    return it->second;
}
