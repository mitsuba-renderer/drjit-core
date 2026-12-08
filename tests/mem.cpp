#include "test.h"
#include <cstring>
#include <algorithm>

TEST_ALL_FLOAT_AGNOSTIC(01_gather) {
    Int32 r = arange<Int32>(100) + 100;
    r.eval();
    UInt32 index = UInt32(34, 62, 75, 2);
    Int32 ref = Int32(134, 162, 175, 102);
    Int32 value = gather<Int32>(r, index);
    jit_assert(all(eq(ref, value)));
}

TEST_ALL_FLOAT_AGNOSTIC(02_gather_mask) {
    Mask r = eq(arange<Int32>(100) & Int32(1), 1);
    r.eval();
    UInt32 index = UInt32(33, 62, 75, 2);
    Mask ref = UInt32(1, 0, 1, 0);
    Mask value = gather<Mask>(r, index);
    jit_assert(all(eq(ref, value)));
}

TEST_ALL_FLOAT_AGNOSTIC(03_gather_masked) {
    Int32 r = arange<Int32>(100) + 100;
    r.eval();
    UInt32 index = UInt32(34, 62, 75, 2);
    Mask mask = index > 50;
    UInt32 ref = UInt32(0, 162, 175, 0);
    UInt32 value = gather<UInt32>(r, index, mask);
    jit_assert(all(eq(ref, value)));
}

TEST_ALL_FLOAT_AGNOSTIC(04_gather_mask_masked) {
    Mask r = eq(arange<Int32>(100) & Int32(1), 1);
    r.eval();
    UInt32 index = UInt32(33, 62, 75, 2);
    Mask ref = UInt32(0, 0, 1, 0);
    Mask mask = index > 50;
    Mask value = gather<Mask>(r, index, mask);
    jit_assert(all(eq(ref, value)));
}

TEST_ALL_FLOAT_AGNOSTIC(05_gather_scalar) {
    /* unmasked, doesn't launch any kernels */ {
        Int32 r = 124;
        Array<uint64_t> index = Array<uint64_t>(34, 62, 75, 2);
        UInt32 ref = 124;
        UInt32 value = gather<UInt32>(r, index);
        jit_assert(all(eq(ref, value)));
    }
    /* masked */ {
        Int32 r = 124;
        Array<uint64_t> index = Array<uint64_t>(34, 62, 75, 2);
        Mask mask = index > 50;
        UInt32 ref = UInt32(0, 124, 124, 0);
        UInt32 value = gather<UInt32>(r, index, mask);
        jit_assert(all(eq(ref, value)));
    }
}

TEST_ALL_FLOAT_AGNOSTIC(06_gather_scalar_mask) {
    /* unmasked, doesn't launch any kernels */ {
        Mask r = true;
        Array<uint64_t> index = Array<uint64_t>(34, 62, 75, 2);
        Mask ref = true;
        Mask value = gather<Mask>(r, index);
        jit_assert(all(eq(ref, value)));
    }
    /* masked */ {
        Mask r = true;
        Array<uint64_t> index = Array<uint64_t>(34, 62, 75, 2);
        Mask mask = index > 50;
        Mask ref = Mask(false, true, true, false);
        Mask value = gather<Mask>(r, index, mask);
        jit_assert(all(eq(ref, value)));
    }
}

TEST_ALL_FLOAT_AGNOSTIC(07_scatter) {
    UInt32 r = arange<UInt32>(10);
    UInt32 index = UInt32(1, 7, 5);
    UInt32 value = UInt32(8, 2, 3);
    UInt32 ref = UInt32(0, 8, 2, 3, 4, 3, 6, 2, 8, 9);
    scatter(r, value, index);
    jit_assert(all(eq(ref, r)));
}

TEST_ALL_FLOAT_AGNOSTIC(08_scatter_mask) {
    UInt32 r = arange<UInt32>(10);
    UInt32 index = UInt32(1, 7, 5);
    UInt32 value = UInt32(8, 2, 3);
    Mask mask = Mask(true, false, true);
    UInt32 ref = UInt32(0, 8, 2, 3, 4, 3, 6, 7, 8, 9);
    scatter(r, value, index, mask);
    jit_assert(all(eq(ref, r)));
}

TEST_ALL(09_safety) {
    /* Collapse adjacent scatters */ {
        Float a = arange<Float>(5);
        a.eval();
        uint32_t index = a.index();
        scatter(a, Float(0), UInt32(0));
        jit_assert(index == a.index());
        scatter(a, Float(1), UInt32(0));
        jit_assert(index == a.index());
        scatter(a, Float(2), UInt32(0));
        jit_assert(index == a.index());
    }

    /* Make safety copies with multiple ext. refs */ {
        Float a = arange<Float>(5), b = a;
        jit_assert(a.index() == b.index());
        a.eval();
        uint32_t index = a.index();
        jit_assert(index == b.index());
        scatter(a, Float(0), UInt32(0));
        jit_assert(index != a.index() && a.index() != b.index());
        index = a.index();
        scatter(a, Float(1), UInt32(0));
        jit_assert(index == a.index() && a.index() != b.index());
    }

    /* Make safety copies in the presence of gathers */ {
        Float a = arange<Float>(5);
        a.eval();
        uint32_t index = a.index();

        Float b = gather(a, UInt32(0, 1));
        jit_assert(index == a.index());

        scatter(a, Float(0), UInt32(0));
        jit_assert(index != a.index());
    }
}

TEST_ALL(10_scatter_atomic_rmw) {
    /* scatter 16 values */ {
        Float target = zeros<Float>(16);
        UInt32 index(0, 1, 2, 0, 4, 5, 6, 7, 8, 9, 10, 2, 3, 0, 0);

        TEST_REDUCE_UNSUPPORTED_SKIP(\
            scatter_reduce(ReduceOp::Add, target, Float(1), index))

        jit_assert(
            strcmp(target.str(),
                   "[4, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]") == 0);
    }

    /* scatter 17 values, tests LLVM masking */ {
        Float target = zeros<Float>(16);
        UInt32 index(0, 1, 2, 0, 4, 5, 6, 7, 8, 9, 10, 10, 2, 3, 0, 0);

        TEST_REDUCE_UNSUPPORTED_SKIP(\
            scatter_reduce(ReduceOp::Add, target, Float(1), index))

        jit_assert(
            strcmp(target.str(),
                   "[4, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0]") == 0);
    }

    /* masked scatter */ {
        Float target = zeros<Float>(16);
        UInt32 index(0, 1, 2, 0, 4, 5, 6, 7, 8, 9, 10, 10, 2, 3, 0, 0);
        Mask mask = neq(index, 7);

        TEST_REDUCE_UNSUPPORTED_SKIP(\
            scatter_reduce(ReduceOp::Add, target, Float(1), index, mask))

        jit_assert(
            strcmp(target.str(),
                   "[4, 1, 2, 1, 1, 1, 1, 0, 1, 1, 2, 0, 0, 0, 0, 0]") == 0);
    }
}

TEST_CUDA(11_reindex) {
    // Test that a gather expression can rewrite the original expression
    // On LLVM the default mask gets applied, so the JIT indices do not match.
    UInt32 i1 = arange<UInt32>(100) + 5,
           i2 = arange<UInt32>(10) * 3,
           i3 = gather<UInt32>(i1, i2),
           i4 = arange<UInt32>(10) * 3 + 5;

    jit_assert(jit_var_state(i1.index()) != VarState::Evaluated &&
               jit_var_state(i2.index()) != VarState::Evaluated &&
               jit_var_state(i3.index()) != VarState::Evaluated &&
               jit_var_state(i4.index()) != VarState::Evaluated);

    jit_assert(i3.index() == i4.index());
}

TEST_ALL(13_gather_scalar_opaque) {
    Float buf_1 = opaque<Float>(1),
          buf_2 = gather<Float>(buf_1, arange<UInt32>(10));
    jit_assert(strcmp(buf_2.str(), "[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]") == 0);
}

TEST_LLVM(14_gather_symbolic_llvm_mask) {
    Float buf_1 = Float(1, 2, 3, 4, 5, 6, 7, 8);
    Float buf_2 = gather<Float>(buf_1, arange<UInt32>(0, 8, 1));
    Float buf_3 = gather<Float>(buf_2, arange<UInt32>(4, 8, 1));
    jit_assert(strcmp(buf_3.str(), "[5, 6, 7, 8]") == 0);
}

TEST_ALL(15_gather_symbolic_multiple_mask) {
    /* A gather expression that is reindexed/rewritten should properly apply its
     * mask to any previous gather operations it depends on */
    Float buf_0 = Float(1, 2, 3, 4, 5, 6, 7, 8);

    Mask mask_1 = neq(arange<UInt32>(0, 5, 1) % 4, 0); // false, true, true, true, false
    UInt32 index_1 = arange<UInt32>(0, 5, 1);
    Float buf_1 = gather<Float>(buf_0, index_1, mask_1); // 0, 2, 3, 4, 0

    Mask mask_2 = Mask(true, true, false, false);
    UInt32 index_2 = UInt32(0, 2, -1, -1);

    // This gather will reindex, and should apply `mask_2` to the previous
    // gather, or else it will lookup invalid memory
    Float buf_2 = gather<Float>(buf_1, index_2, mask_2);
    jit_assert(strcmp(buf_2.str(), "[0, 3, 0, 0]") == 0);
}

TEST_ALL(16_scatter_inc) {
    constexpr size_t n = 10000;
    uint32_t out_cpu[n];
    UInt32 counter(0);
    UInt32 index = arange<UInt32>(n);
    UInt32 out = zeros<UInt32>(n);
    UInt32 offset = scatter_inc(counter, UInt32(0), full<Mask>(true, n));
    scatter(out, index, offset);
    jit_assert(all(eq(counter, n)));
    jit_memcpy(Backend, out_cpu, out.data(), n * sizeof(uint32_t));

    try {
        scatter(out, index, offset);
        jit_fail("16_scatter_inc(): Exception not raised!");
    } catch (...) { }

    try {
        offset.eval();
        jit_fail("16_scatter_inc(): Exception not raised!");
    } catch (...) { }

    std::sort(out_cpu, out_cpu + n);
    for (size_t i = 0; i < n; ++i) {
        if (i != out_cpu[i]) {
            printf("%zu - %u\n", i, out_cpu[i]);
            abort();
        }
    }
}

TEST_ALL(17_scatter_inc_2) {
    constexpr size_t n = 10000;
    uint32_t out_cpu[n];
    UInt32 counter(0);
    UInt32 index = arange<UInt32>(n);
    UInt32 out = zeros<UInt32>(n);
    UInt32 offset = scatter_inc(counter, UInt32(0), full<Mask>(true, n));
    scatter(out, index, offset);
    jit_var_schedule(out.index());
    jit_var_schedule(offset.index());
    jit_eval();

    UInt32 out2 = zeros<UInt32>(n);
    scatter(out2, index, offset);
    out2.eval();
    jit_memcpy(Backend, out_cpu, out2.data(), n * sizeof(uint32_t));
    std::sort(out_cpu, out_cpu + n);
    for (size_t i = 0; i < n; ++i) {
        if (i != out_cpu[i]) {
            printf("%zu - %u\n", i, out_cpu[i]);
            abort();
        }
    }
}

TEST_ALL(18_scatter_inc_mask) {
    constexpr size_t n = 100000;
    uint32_t out_cpu[n];
    UInt32 counter(0);
    UInt32 index = arange<UInt32>(n);
    UInt32 out = zeros<UInt32>(n);
    Mask active = eq(index & UInt32(1), 0);
    UInt32 offset = scatter_inc(counter, UInt32(0), active);
    scatter(out, index, offset, active);
    out.eval();
    jit_assert(all(eq(counter, n/2)));
    jit_memcpy(Backend, out_cpu, out.data(), n * sizeof(uint32_t));
    std::sort(out_cpu, out_cpu + n/2);
    for (size_t i = 0; i < n/2; ++i) {
        if (out_cpu[i] != i*2) {
            printf("%zu - %u\n", i, out_cpu[i]);
            abort();
        }
    }
    for (size_t i = n/2; i < n; ++i) {
        if (out_cpu[i] != 0) {
            printf("%zu - %u\n", i, out_cpu[i]);
            abort();
        }
    }

    // With an all-false literal mask, an array of
    // the correct width should still be returned.
    UInt32 idx = zeros<UInt32>(7);
    Mask all_false = Mask(false);
    UInt32 arbitrary = scatter_inc(counter, idx, all_false);
    jit_assert(jit_var_size(arbitrary.index()) == 7);
}

TEST_ALL(19_eval_exception_rollback) {
    /* An exception raised during jit_eval() (here: a kernel that depends on
       an already-consumed scatter_inc() result) must not leak variable
       references or output buffers, and must not leave side effect targets
       in a permanently dirty state. */
    constexpr uint32_t n = 1024;

    // Produce a consumed variable: 'offset' is computed and consumed by the
    // kernel that evaluates 'y' and cannot be recomputed afterwards
    UInt32 counter(0);
    UInt32 offset = scatter_inc(counter, UInt32(0), full<Mask>(true, n));
    UInt32 y = offset + 1;
    UInt32 z = offset + 2; // not scheduled below; 'offset' expires under it
    y.eval();
    jit_assert(all(eq(counter, n)));

    // Queue a side effect; it is later discarded by the failed evaluation
    UInt32 idx = arange<UInt32>(n);
    UInt32 target = zeros<UInt32>(n);
    scatter(target, idx, idx);
    jit_assert(jit_var_state(target.index()) == VarState::Dirty);

    for (int i = 0; i < 2; ++i) {
        try {
            z.eval();
            jit_fail("19_eval_exception_rollback(): Exception not raised!");
        } catch (const std::exception &e) {
            jit_assert(strstr(e.what(), "consumed") != nullptr);
        }

        // References taken during the failed evaluation were released again
        jit_assert(jit_var_ref(z.index()) == 1);
        jit_assert(jit_var_ref(offset.index()) == 2); // user ref + 'z'

        // The discarded side effect no longer marks 'target' as dirty
        jit_assert(jit_var_state(target.index()) == VarState::Evaluated);
    }

    // 'target' remains usable, with its pre-scatter contents
    jit_assert(all(eq(target, zeros<UInt32>(n))));

    // Unrelated computation evaluates fine afterwards
    UInt32 w = idx * 3;
    w.eval();
    jit_assert(all(eq(w, arange<UInt32>(n) * 3)));
}

TEST_ALL(20_eval_exception_rollback_partial) {
    /* Variant of the above where the exception strikes while a kernel is
       being assembled: a kernel of the same jit_eval() call that was already
       launched must be rolled back as well (in particular, its not-yet-
       attached output buffer). The error is triggered via an inconsistent
       scope nesting, which jitc_assemble() detects. */
    constexpr uint32_t n = 1024;

    // This (larger) variable forms a separate kernel that is launched first
    UInt32 big = arange<UInt32>(2 * n);
    UInt32 a = big + 5;

    // Construct a variable whose dependency has a *higher* scope ID
    UInt32 x = arange<UInt32>(n) + 1;
    uint32_t lo = jit_scope(Backend);
    jit_new_scope(Backend);
    UInt32 xh = x + 3;
    jit_set_scope(Backend, lo);
    UInt32 y = xh + 7; // y's scope precedes that of its dependency 'xh'
    jit_new_scope(Backend);

    jit_var_schedule(a.index());
    jit_var_schedule(y.index());

    try {
        jit_eval();
        jit_fail("20_eval_exception_rollback_partial(): Exception not raised!");
    } catch (const std::exception &e) {
        jit_assert(strstr(e.what(), "scope") != nullptr);
    }

    // References taken during the failed evaluation were released again
    jit_assert(jit_var_ref(a.index()) == 1);
    jit_assert(jit_var_ref(y.index()) == 1);

    // 'a' was rolled back rather than committed, and can be evaluated again
    jit_assert(jit_var_state(a.index()) == VarState::Unevaluated);
    a.eval();
    jit_assert(all(eq(a, arange<UInt32>(2 * n) + 5)));
}
TEST_LLVM(21_parallel_memset_memcpy) {
    // Exercise both paths below and above the 2 MiB parallel chunking threshold,
    // including odd/unaligned tails and LaunchBlocking mode.
    const uint32_t sizes[] = { 65536u, 2097151u, 2097152u, 4194321u };
    const bool blocking_modes[] = { false, true };
    uint32_t prev_flags = jit_flags();

    for (size_t bm = 0; bm < 2; ++bm) {
        jit_set_flag(JitFlag::LaunchBlocking, blocking_modes[bm]);
        for (size_t si = 0; si < 4; ++si) {
            uint32_t n_bytes = sizes[si];

            // 1-byte memset + memcpy round-trip
            void *p1 = jit_malloc(JitBackend::LLVM, n_bytes);
            void *p2 = jit_malloc(JitBackend::LLVM, n_bytes);
            uint8_t pat1 = 0x5Au;
            jit_memset_async(JitBackend::LLVM, p1, n_bytes, 1, &pat1);
            jit_memcpy_async(JitBackend::LLVM, p2, p1, n_bytes);
            jit_sync_thread();

            const uint8_t *b1 = (const uint8_t *) p1;
            const uint8_t *b2 = (const uint8_t *) p2;
            jit_assert(b1[0] == pat1 && b1[n_bytes / 2] == pat1 && b1[n_bytes - 1] == pat1);
            jit_assert(b2[0] == pat1 && b2[n_bytes / 2] == pat1 && b2[n_bytes - 1] == pat1);

            // Zero fill
            uint8_t zero = 0u;
            jit_memset_async(JitBackend::LLVM, p2, n_bytes, 1, &zero);
            jit_sync_thread();
            jit_assert(b2[0] == 0u && b2[n_bytes / 2] == 0u && b2[n_bytes - 1] == 0u);

            // 4-byte non-zero pattern (multiple of 4)
            uint32_t n4 = n_bytes / 4;
            uint32_t pat4 = 0x3F800000u; // 1.0f
            jit_memset_async(JitBackend::LLVM, p1, n4, 4, &pat4);
            jit_sync_thread();
            const uint32_t *w1 = (const uint32_t *) p1;
            jit_assert(w1[0] == pat4 && w1[n4 / 2] == pat4 && w1[n4 - 1] == pat4);

            // 8-byte non-zero pattern (multiple of 8)
            uint32_t n8 = n_bytes / 8;
            uint64_t pat8 = 0x0123456789ABCDEFull;
            jit_memset_async(JitBackend::LLVM, p1, n8, 8, &pat8);
            jit_memcpy_async(JitBackend::LLVM, p2, p1, (size_t) n8 * 8);
            jit_sync_thread();
            const uint64_t *q2 = (const uint64_t *) p2;
            jit_assert(q2[0] == pat8 && q2[n8 / 2] == pat8 && q2[n8 - 1] == pat8);

            jit_free(p1);
            jit_free(p2);
        }
    }
    jit_set_flags(prev_flags);
}
