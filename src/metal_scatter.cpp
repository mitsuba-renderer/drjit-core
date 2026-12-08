/*
    src/metal_scatter.cpp -- Metal scatter[-reduce] code generation

    Copyright (c) 2026 Wenzel Jakob <wenzel.jakob@epfl.ch>

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#include "metal_scatter.h"
#include "eval.h"
#include "internal.h"
#include "var.h"
#include "op.h"
#include "log.h"

#include "metal_eval.h"

static const char *metal_reduce_op_name[(int) ReduceOp::Count] = {
    "", "add", "mul", "min", "max", "and", "or"
};

static const char *metal_simd_reduce_fn[(int) ReduceOp::Count] = {
    "", "simd_sum", "simd_product", "simd_min", "simd_max", "simd_and", "simd_or"
};

/// Butterfly combine ``wval_i <op>= shuf_i``
static void jitc_metal_emit_combine(ReduceOp op, uint32_t i) {
    switch (op) {
        case ReduceOp::Add: fmt("wval$u = wval$u + shuf$u;\n", i, i, i); break;
        case ReduceOp::Mul: fmt("wval$u = wval$u * shuf$u;\n", i, i, i); break;
        case ReduceOp::Min: fmt("wval$u = min(wval$u, shuf$u);\n", i, i, i); break;
        case ReduceOp::Max: fmt("wval$u = max(wval$u, shuf$u);\n", i, i, i); break;
        case ReduceOp::And: fmt("wval$u = wval$u & shuf$u;\n", i, i, i); break;
        case ReduceOp::Or:  fmt("wval$u = wval$u | shuf$u;\n", i, i, i); break;
        default: jitc_fail("jitc_metal_emit_combine(): unsupported reduction.");
    }
}

/// Local aggregation is only available for 32-bit types and some reduction operations
static bool jitc_metal_can_reduce_local(VarType vt, ReduceOp op) {
    bool t32 = vt == VarType::UInt32 ||
               vt == VarType::Int32 ||
               vt == VarType::Float32;
    if (!t32)
        return false;
    switch (op) {
        case ReduceOp::Add:
        case ReduceOp::Min:
        case ReduceOp::Max:
            return true;
        case ReduceOp::And:
        case ReduceOp::Or:
            return vt != VarType::Float32;
        default:
            return false;
    }
}

/// Emit a MSL helper to detect the set of active SIMD lanes sharing a
/// 32-bit key. It uses an adaptive bitwise match, whose cost scales with
/// log2(distinct lanes). It returns once every group is a singleton, which
/// helps reduce cost for atomics targeting incoherent addresses.
static void jitc_metal_emit_peer_mask_helper() {
    fmt_intrinsic(
        "inline uint drjit_peer_mask(uint key, uint peers) {\n"
        "    uint varying = simd_or(key ^ simd_broadcast_first(key));\n"
        "    while (varying) {\n"
        "        if (simd_all(popcount(peers) <= 1u)) break;\n"
        "        uint b = ctz(varying);\n"
        "        varying &= varying - 1u;\n"
        "        uint b_mask = (uint) ((simd_vote::vote_t) simd_ballot((key >> b) & 1u));\n"
        "        peers &= ((key >> b) & 1u) ? b_mask : ~b_mask;\n"
        "    }\n"
        "    return peers;\n"
        "}");
}

/// Emit the shared SIMD peer-detection prologue, declaring ``lane``, the active
/// lane mask ``active``, and the per-lane peer group ``peers``.
static void jitc_metal_emit_warp_match(const char *t, const Variable *ptr,
                                       const Variable *index, uint32_t shiftamt) {
    const char *tid = callable_depth > 0 ? "index" : "r0";
    uint32_t simd_width = thread_state_metal->metal_simd_width;
    jitc_metal_emit_peer_mask_helper();
    fmt("uint lane = ($s) & $uu;\n"
        "uint active = (uint) ((simd_vote::vote_t) simd_active_threads_mask());\n"
        "uint key = (uint) (((ulong) ((device $s*) $v + $v)) >> $u);\n"
        "uint peers = drjit_peer_mask(key, active);\n",
        tid, simd_width - 1, t, ptr, index, shiftamt);
}

/// Emit a scatter-reduction of ``n`` variables of type ``vt``. Elides literal
/// identity channels, uses hardware SIMD reductions on uniform addresses, keeps
/// peer pre-reduction for narrow packets (2..4 live channels), and uses direct
/// hardware-coalesced atomics for scalar and wide packets (>4 live channels)
/// to avoid register spilling on Apple Silicon GPUs.
void jitc_metal_emit_reduce_block(uint32_t n, const uint32_t *values,
                                  const Variable *ptr, const Variable *index,
                                  ReduceOp op, bool aggregate, bool fast_math) {
    const Variable *v0  = jitc_var(values[0]);
    VarType vt          = (VarType) v0->type;
    const char *op_name = metal_reduce_op_name[(int) op];
    const char *t       = type_name_metal[(int) vt];

    aggregate = aggregate && jitc_metal_can_reduce_local(vt, op);

    bool native = vt == VarType::Int32 || vt == VarType::UInt32 ||
                  (vt == VarType::Float32 && op == ReduceOp::Add);

    if (!native && (vt != VarType::Float32 ||
                    (op != ReduceOp::Min && op != ReduceOp::Max)))
        jitc_fail("jitc_metal_emit_reduce_block(): unsupported type/operation "
                  "combination (%s/%s).", type_name[(int) vt], op_name);

    const char *atomic_t = vt == VarType::Float32 ? "atomic_float"
                         : vt == VarType::Int32   ? "atomic_int"
                                                  : "atomic_uint";

    bool allow_zero_skip =
        op == ReduceOp::Add && (!jitc_is_float(vt) || fast_math);

    uint32_t ch_stack[64];
    std::vector<uint32_t> ch_heap;
    uint32_t *ch_idx = ch_stack;
    if (unlikely(n > 64)) {
        ch_heap.resize(n);
        ch_idx = ch_heap.data();
    }
    uint32_t m = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const Variable *vi = jitc_var(values[i]);
        bool is_ident = false;
        if (vi->is_literal()) {
            if (allow_zero_skip && vi->literal == 0)
                is_ident = true;
            else if (op == ReduceOp::Or && vi->literal == 0)
                is_ident = true;
            else if (op == ReduceOp::And && (uint32_t) vi->literal == 0xFFFFFFFFu)
                is_ident = true;
        }
        if (!is_ident)
            ch_idx[m++] = i;
    }
    if (m == 0)
        return;

    auto emit_atomic = [&](uint32_t ch_off, const char *val_name) {
        if (allow_zero_skip)
            fmt("if ($s != ($t) 0) ", val_name, v0);
        if (native) {
            fmt("atomic_fetch_$s_explicit((device $s*)((device $t*) $v + ($v + $u)), "
                "$s, memory_order_relaxed);\n",
                op_name, atomic_t, v0, ptr, index, ch_off, val_name);
        } else {
            fmt("{\n"
                "    device $t *_addr = (device $t*) $v + ($v + $u);\n"
                "    int _val = as_type<int>($s);\n"
                "    if (_val >= 0)\n"
                "        atomic_fetch_$s_explicit((device atomic_int*) _addr, _val, memory_order_relaxed);\n"
                "    else\n"
                "        atomic_fetch_$s_explicit((device atomic_uint*) _addr, (uint) _val, memory_order_relaxed);\n"
                "}\n",
                v0, v0, ptr, index, ch_off, val_name,
                op == ReduceOp::Min ? "min" : "max",
                op == ReduceOp::Min ? "max" : "min");
        }
    };

    auto emit_direct = [&](bool indented) {
        for (uint32_t k = 0; k < m; ++k) {
            char vname[24];
            snprintf(vname, sizeof(vname), "r%u", jitc_var(values[ch_idx[k]])->reg_index);
            if (indented)
                put("    ");
            emit_atomic(ch_idx[k], vname);
        }
    };

    if (!aggregate) {
        emit_direct(false);
        return;
    }

    // Exact 64-bit uniform-address check across active lanes in the simdgroup
    fmt("ulong _ka = (ulong) ((device $s*) $v + $v);\n"
        "uint _klo = (uint) _ka;\n"
        "uint _khi = (uint) (_ka >> 32);\n"
        "if (simd_all(_klo == simd_broadcast_first(_klo) && _khi == simd_broadcast_first(_khi))) {\n",
        t, ptr, index);

    if (m <= 4) {
        for (uint32_t k = 0; k < m; ++k)
            fmt("    $s _sv$u = $s($v);\n",
                t, k, metal_simd_reduce_fn[(int) op], jitc_var(values[ch_idx[k]]));
        put("    if (simd_is_first()) {\n");
        for (uint32_t k = 0; k < m; ++k) {
            char vname[16];
            snprintf(vname, sizeof(vname), "_sv%u", k);
            put("        ");
            emit_atomic(ch_idx[k], vname);
        }
        put("    }\n");
    } else {
        for (uint32_t k = 0; k < m; ++k) {
            fmt("    { $s _sv = $s($v); if (simd_is_first()) ",
                t, metal_simd_reduce_fn[(int) op], jitc_var(values[ch_idx[k]]));
            emit_atomic(ch_idx[k], "_sv");
            put("    }\n");
        }
    }

    put("} else {\n");
    if (m >= 2 && m <= 4) {
        // Retain peer pre-reduction for narrow packets where register count is low
        jitc_metal_emit_warp_match(t, ptr, index, log2i_ceil(type_size[(int) vt]));
        for (uint32_t k = 0; k < m; ++k)
            fmt("    $s wval$u = $v;\n", t, k, jitc_var(values[ch_idx[k]]));
        put("    uint rank = popcount(peers & ((1u << lane) - 1u));\n"
            "    uint remaining = peers;\n"
            "    while (simd_any(popcount(remaining) > 1u)) {\n"
            "        bool in_group  = ((remaining >> lane) & 1u) != 0u;\n"
            "        uint upper     = remaining & ((~0u << lane) << 1);\n"
            "        uint next_lane = upper ? ctz(upper) : lane;\n"
            "        bool recv      = in_group && (rank & 1u) == 0u && upper != 0u;\n");
        for (uint32_t k = 0; k < m; ++k)
            fmt("        $s shuf$u = simd_shuffle(wval$u, (ushort) next_lane);\n", t, k, k);
        put("        if (recv) {\n");
        for (uint32_t k = 0; k < m; ++k)
            jitc_metal_emit_combine(op, k);
        put("        }\n"
            "        uint drop = (uint) ((simd_vote::vote_t) simd_ballot(in_group && (rank & 1u) != 0u));\n"
            "        remaining &= ~drop;\n"
            "        if (in_group) rank >>= 1;\n"
            "    }\n"
            "    if (lane == ctz(peers)) {\n");
        for (uint32_t k = 0; k < m; ++k) {
            char vname[16];
            snprintf(vname, sizeof(vname), "wval%u", k);
            put("        ");
            emit_atomic(ch_idx[k], vname);
        }
        put("    }\n");
    } else {
        emit_direct(true);
    }
    put("}\n");
}

void jitc_metal_render_scatter(Variable *v) {
    Variable *ptr   = jitc_var(v->dep[0]);
    Variable *value = jitc_var(v->dep[1]);
    Variable *index = jitc_var(v->dep[2]);
    Variable *mask  = jitc_var(v->dep[3]);

    ReduceOp   op   = (ReduceOp) (uint32_t) v->literal;
    ReduceMode mode = (ReduceMode) ((v->literal >> 32) & 0xFFFFu);
    bool fast_math  = ((v->literal >> 48) & 1u) != 0;
    bool is_unmasked = mask->is_literal() && mask->literal == 1;

    if (op == ReduceOp::Identity) {
        if (is_unmasked)
            fmt("((device $t*) $v)[$v] = $v;\n",
                      value, ptr, index, value);
        else
            fmt("if ($v) ((device $t*) $v)[$v] = $v;\n",
                      mask, value, ptr, index, value);
        return;
    }

    if (!is_unmasked)
        fmt("if ($v) {\n", mask);
    else
        put("{\n");

    // Restrict SIMD warp aggregation to newer metal driver versions
    // (Metal 3.2 in principle support it, but appears to be buggy)
    bool supports_metal4 =
        state.metal_devices[thread_state_metal->device].supports_metal4;
    bool aggregate = mode == ReduceMode::Local && supports_metal4;

    // Treat as a single-channel packet reduce
    uint32_t vi = v->dep[1];
    jitc_metal_emit_reduce_block(1, &vi, ptr, index, op, aggregate, fast_math);

    put("}\n");
}

void jitc_metal_render_scatter_cas(Variable *v) {
    Variable *ptr     = jitc_var(v->dep[0]);
    Variable *compare = jitc_var(v->dep[1]);
    Variable *value   = jitc_var(v->dep[2]);
    Variable *index   = jitc_var(v->dep[3]);

    ScatterCASDData *cas_data = (ScatterCASDData *) v->data;
    Variable *mask = jitc_var(cas_data->mask);
    bool is_unmasked = mask->is_literal() && mask->literal == 1;

    // Initialize outputs to zero
    fmt("$t $v_out_0 = ($t) 0;\n"
              "bool $v_out_1 = false;\n",
              value, v, value,
              v);

    if (!is_unmasked)
        fmt("if ($v) {\n", mask);

    fmt("{\n"
              "    device atomic_uint *_addr = (device atomic_uint*) ((device $t*) $v + $v);\n"
              "    uint _expected = as_type<uint>($v);\n"
              "    bool _swapped = atomic_compare_exchange_weak_explicit(_addr, &_expected, as_type<uint>($v), memory_order_relaxed, memory_order_relaxed);\n"
              "    $v_out_0 = as_type<$t>(_expected);\n"
              "    $v_out_1 = _swapped;\n"
              "}\n",
              value, ptr, index,
              compare,
              value,
              v, value,
              v);

    if (!is_unmasked)
        put("}\n");

    v->consumed = 1;
}

void jitc_metal_render_scatter_exch(Variable *v) {
    Variable *ptr   = jitc_var(v->dep[0]);
    Variable *value = jitc_var(v->dep[1]);
    Variable *index = jitc_var(v->dep[2]);
    Variable *mask  = jitc_var(v->dep[3]);
    bool is_unmasked = mask->is_literal() && mask->literal == 1;

    fmt("$t $v = ($t) 0;\n", value, v, value);
    if (!is_unmasked)
        fmt("if ($v)\n", mask);
    fmt("$v = as_type<$t>(atomic_exchange_explicit((device atomic_uint*)((device $t*) $v + $v), as_type<uint>($v), memory_order_relaxed));\n",
              v, value, value, ptr, index, value);

    v->consumed = 1;
}

void jitc_metal_render_scatter_inc(Variable *v) {
    Variable *ptr   = jitc_var(v->dep[0]);
    Variable *index = jitc_var(v->dep[1]);
    Variable *mask  = jitc_var(v->dep[2]);

    bool is_unmasked = mask->is_literal() && mask->literal == 1;

    fmt("uint $v = 0;\n", v);

    if (!is_unmasked)
        fmt("if ($v) {\n", mask);

    // Restrict SIMD warp aggregation to newer metal driver versions
    // (Metal 3.2 in principle support it, but appears to be buggy)
    bool supports_metal4 =
        state.metal_devices[thread_state_metal->device].supports_metal4;

    if (supports_metal4) {
        // Perform a warp-aggregated atomic increment
        put("{\n");
        jitc_metal_emit_warp_match("uint", ptr, index, 2);
        fmt("    uint rank = popcount(peers & ((1u << lane) - 1u));\n"
            "    uint base = 0;\n"
            "    if (rank == 0u)\n"
            "        base = atomic_fetch_add_explicit((device atomic_uint*)((device uint*) $v + $v), popcount(peers), memory_order_relaxed);\n"
            "    base = simd_shuffle(base, (ushort) ctz(peers));\n"
            "    $v = base + rank;\n"
            "}\n",
            ptr, index,
            v);
    } else {
        fmt("$v = atomic_fetch_add_explicit((device atomic_uint*)((device uint*) $v + $v), 1u, memory_order_relaxed);\n",
            v, ptr, index);
    }

    if (!is_unmasked)
        put("}\n");

    v->consumed = 1;
}

void jitc_metal_render_simd_reduce(Variable *v) {
    const Variable *ptr   = jitc_var(v->dep[0]),
                   *value = jitc_var(v->dep[1]);
    ReduceOp op  = (ReduceOp) (uint32_t) v->literal;
    uint32_t eff = (uint32_t) (v->literal >> 32),
             simd_width = thread_state_metal->metal_simd_width;

    // SIMD-group functions don't accept 'bool', reduce masks as integers
    const char *t = (VarType) value->type == VarType::Bool
                        ? "uint" : type_name_metal[value->type];

    fmt("{\n"
        "    $s wval0 = $v;\n", t, value);

    if (eff == simd_width) {
        fmt("    wval0 = $s(wval0);\n", metal_simd_reduce_fn[(int) op]);
    } else {
        // Butterfly within blocks of 'eff' lanes, ignoring inactive partners
        fmt("    simd_vote::vote_t active = (simd_vote::vote_t) simd_active_threads_mask();\n"
            "    uint lane = r0 & $uu;\n", simd_width - 1);
        for (uint32_t delta = 1; delta < eff; delta *= 2) {
            fmt("    { $s shuf0 = simd_shuffle_xor(wval0, (ushort) $u);\n"
                "      if ((active >> (lane ^ $uu)) & 1) ", t, delta, delta);
            jitc_metal_emit_combine(op, 0);
            put("    }\n");
        }
    }

    fmt("    if ((r0 & $uu) == 0u)\n"
        "        ((device $t*) $v)[r0 >> $u] = ($t) wval0;\n"
        "}\n", eff - 1, value, ptr, log2i_ceil(eff), value);
}
