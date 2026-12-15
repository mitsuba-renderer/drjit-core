#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <drjit-core/optix.h>
#include <tsl/robin_map.h>
#include "optix.h"
#include "optix_api.h"
#include "internal.h"
#include "log.h"
#include "eval.h"
#include "var.h"
#include "op.h"
#include "util.h"
#include "trace.h"
#include "unit.h"
#include "isect.h"

static bool jitc_optix_cache_hit = false;
static bool jitc_optix_cache_global_disable = false;
uint32_t jitc_optix_max_coopvec_size = 0;

void jitc_optix_log(unsigned int level, const char *tag, const char *message, void *) {
    // Note: cannot use jitc_var_log here. Parallel OptiX compilation may enter this
    // region from another thread, causing deadlocks (with the Dr.Jit-Core lock + Python GIL)
    if (level <= (uint32_t) state.log_level_combined)
        fprintf(stderr, "jit_optix_log(): [%s] %s", tag, message);

    if (strcmp(tag, "DISKCACHE") == 0 &&
        strncmp(message, "Cache miss for key", 18) == 0)
        jitc_optix_cache_hit = false;

    if (strcmp(tag, "DISK CACHE") == 0 &&
        strncmp(message, "OPTIX_CACHE_MAXSIZE is set to 0", 31) == 0)
        jitc_optix_cache_global_disable = true;
}

static OptixPipelineCompileOptions jitc_optix_default_compile_options() {
    OptixPipelineCompileOptions pco { };
    pco.numAttributeValues = 2;
    pco.pipelineLaunchParamsVariableName = "params";

    // The kernels generated via the default options actually don't do any ray
    // tracing, so the following declarations may seem unnecessary. However,
    // this combination produces the leanest kernels.
    pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pco.usesPrimitiveTypeFlags = (unsigned int) OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    if (jit_flag(JitFlag::Debug))
        pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_TRACE_DEPTH |
                             OPTIX_EXCEPTION_FLAG_STACK_OVERFLOW;
    else
        pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;

    return pco;
}

OptixDeviceContext jitc_optix_context() {
    ThreadState *ts = thread_state(JitBackend::CUDA);
    OptixDeviceContext &ctx = state.devices[ts->device].optix_context;

    if (!ctx) {
        if (!jitc_optix_api_init())
            jitc_raise("Could not initialize OptiX!");

        OptixDeviceContextOptions ctx_opts {
            jitc_optix_log, nullptr, 4,
            jit_flag(JitFlag::Debug) ? OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL
                                     : OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF
        };

        jitc_optix_check(optixDeviceContextCreate(ts->context, &ctx_opts, &ctx));

        /* OptiX keeps its own cache database alongside ours. When Dr.Jit has no
           usable directory, leave it off rather than letting OptiX pick one. */
        const char *cache_dir = jitc_cache_dir();
        if (cache_dir)
            jitc_optix_check(optixDeviceContextSetCacheLocation(ctx, cache_dir));
        jitc_optix_check(optixDeviceContextSetCacheEnabled(ctx, cache_dir != nullptr));
    }

    // =====================================================
    // Create default OptiX pipeline for testcases, etc.
    // =====================================================

    if (!state.optix_default_sbt_index) {
        OptixPipelineCompileOptions pco = jitc_optix_default_compile_options();
        OptixModuleCompileOptions mco { };
        if (jit_flag(JitFlag::Debug)) {
            mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_FULL;
            mco.optLevel   = OPTIX_COMPILE_OPTIMIZATION_LEVEL_0;
        } else {
            mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
            mco.optLevel   = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
        }

        const char *minimal = ".version 6.0 .target sm_50 .address_size 64 "
                              ".entry __miss__dr() { ret; }";

        char log[128];
        size_t log_size = sizeof(log);

        OptixModule mod;
        jitc_optix_check(optixModuleCreate(
            ctx, &mco, &pco, minimal, strlen(minimal), log, &log_size, &mod));

        OptixProgramGroupDesc pgd;
        memset(&pgd, 0, sizeof(pgd));
        pgd.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        pgd.miss.module = mod;
        pgd.miss.entryFunctionName = "__miss__dr";

        OptixProgramGroupOptions pgo;
        memset(&pgo, 0, sizeof(pgo));

        OptixProgramGroup pg;
        log_size = sizeof(log);
        jitc_optix_check(optixProgramGroupCreate(ctx, &pgd, 1, &pgo, log, &log_size, &pg));

        OptixShaderBindingTable sbt {};
        sbt.missRecordBase = jitc_malloc(JitBackend::CUDA,
                                         OPTIX_SBT_RECORD_HEADER_SIZE,
                                         /*shared=*/true);
        jitc_optix_check(optixSbtRecordPackHeader(pg, sbt.missRecordBase));
        sbt.missRecordBase = jitc_malloc_migrate(sbt.missRecordBase,
                                                 JitBackend::CUDA);
        sbt.missRecordStrideInBytes = OPTIX_SBT_RECORD_HEADER_SIZE;
        sbt.missRecordCount = 1;

        uint32_t pipeline_index = jitc_optix_configure_pipeline(&pco, mod, &pg, 1),
                 sbt_index = jitc_optix_configure_sbt(&sbt, pipeline_index);

        state.optix_default_pipeline =
            (OptixPipelineData *) jitc_var_extra(jitc_var(pipeline_index))
                ->callback_data;
        state.optix_default_sbt_index = sbt_index;
        state.optix_default_sbt =
            (OptixShaderBindingTable *) jitc_var_extra(jitc_var(sbt_index))
                ->callback_data;

        if (!state.optix_default_pipeline || !state.optix_default_sbt)
            jitc_fail("jitc_optix_context(): could not find default pipeline/SBT entries!");

        jitc_var_dec_ref(pipeline_index);
    }

    return ctx;
}

void jitc_optix_context_destroy(CUDADevice &d) {
    if (d.optix_context) {
        jitc_optix_check(optixDeviceContextDestroy(d.optix_context));
        d.optix_context = nullptr;
    }
}

uint32_t jitc_optix_configure_pipeline(const OptixPipelineCompileOptions *pco,
                                       OptixModule module,
                                       const OptixProgramGroup *pg,
                                       uint32_t pg_count) {
    jitc_log(InfoSym, "jitc_optix_configure_pipeline(pg_count=%u)", pg_count);

    if (!pco || !pg || pg_count == 0)
        jitc_raise("jitc_optix_configure_pipeline(): invalid input arguments!");

    OptixPipelineData *p = new OptixPipelineData();
    p->module = module;
    p->program_groups = std::vector<OptixProgramGroup>();
    memcpy(&p->compile_options, pco, sizeof(OptixPipelineCompileOptions));
    for (uint32_t i = 0; i < pg_count; ++i)
        p->program_groups.push_back(pg[i]);

    uint32_t index =
        jitc_var_new_node_0(JitBackend::CUDA, VarKind::Nop,
                            VarType::Void, 1, 0, (uintptr_t) p);

    // Free pipeline resources when this variable is destroyed
    auto callback = [](uint32_t /*index*/, int free, void *ptr) {
        if (!free)
            return;
        jitc_log(InfoSym, "jit_optix_configure_pipeline(): free optix pipeline");
        OptixPipelineData *p = (OptixPipelineData*) ptr;
        for (size_t i = 0; i < p->program_groups.size(); i++)
            jitc_optix_check(optixProgramGroupDestroy(p->program_groups[i]));
        if (p->module)
            jitc_optix_check(optixModuleDestroy(p->module));
        delete p;
    };

    jitc_var_set_callback(index, callback, p, true);

    return index;
}

uint32_t jitc_optix_configure_sbt(const OptixShaderBindingTable *sbt,
                                  uint32_t pipeline) {
    jitc_log(InfoSym, "jitc_optix_configure_sbt()");

    if (!sbt || !pipeline)
        jitc_raise("jitc_optix_configure_sbt(): invalid input arguments!");

    if (jitc_var_type(pipeline) != VarType::Void)
        jitc_raise("jitc_optix_configure_sbt(): type mismatch for pipeline argument!");

    OptixShaderBindingTable *p = new OptixShaderBindingTable();
    memcpy(p, sbt, sizeof(OptixShaderBindingTable));

    uint32_t index = jitc_var_new_node_1(
        JitBackend::CUDA, VarKind::Nop, VarType::Void, 1, 0, pipeline,
        jitc_var(pipeline), (uintptr_t) p);

    // Free SBT resources when this variable is destroyed
    auto callback = [](uint32_t /*index*/, int free, void *ptr) {
        if (!free)
            return;
        jitc_log(InfoSym, "jit_optix_configure_sbt(): free optix shader binding table");
        OptixShaderBindingTable *sbt = (OptixShaderBindingTable*) ptr;
        jitc_free(sbt->hitgroupRecordBase);
        jitc_free(sbt->missRecordBase);
        delete sbt;
    };

    jitc_var_set_callback(index, callback, p, true);

    return index;
}

void jitc_optix_update_sbt(uint32_t index, const OptixShaderBindingTable *sbt) {
    memcpy(jitc_var_extra(jitc_var(index))->callback_data, sbt,
           sizeof(OptixShaderBindingTable));
}

uint32_t jitc_optix_sbt_owner_handle(uint32_t sbt_index) {
    void *sbt_ptr = (void *) jitc_var(sbt_index)->literal;
    return jitc_var_mem_map(JitBackend::CUDA, VarType::UInt64, sbt_ptr, 1,
                            /* free = */ 0);
}

// ============================================================================
//  Per-unit kernel compilation
// ============================================================================

/// Compiled per-unit OptiX modules are held by the unit cache as
/// { ptr[0] = module, ptr[1] = hit group program group (intersection
/// functions only) }, filed under JitBackend::CUDA so that
/// jitc_cuda_shutdown() releases them ahead of the OptiX context.
static void jitc_optix_unit_release(UnitArtifact &a) {
    if (a.ptr[1])
        jitc_optix_check(optixProgramGroupDestroy((OptixProgramGroup) a.ptr[1]));
    jitc_optix_check(optixModuleDestroy((OptixModule) a.ptr[0]));
}

/// Every module of a pipeline must be compiled with matching pipeline/module
/// compile options, so they enter the unit cache key alongside the device.
static uint64_t jitc_optix_config_salt(int device,
                                       const OptixPipelineCompileOptions &pco,
                                       const OptixModuleCompileOptions &mco) {
    uint32_t data[] = { (uint32_t) device,
                        (uint32_t) pco.numAttributeValues,
                        (uint32_t) pco.numPayloadValues,
                        (uint32_t) pco.usesMotionBlur,
                        (uint32_t) pco.traversableGraphFlags,
                        (uint32_t) pco.usesPrimitiveTypeFlags,
                        (uint32_t) pco.exceptionFlags,
                        (uint32_t) mco.debugLevel,
                        (uint32_t) mco.optLevel,
                        (uint32_t) mco.maxRegisterCount };
    return XXH3_64bits(data, sizeof(data));
}

struct OptixCompileJob : UnitCompileJob {
    OptixModule mod = nullptr;
    /// Hit group program group of an intersection function unit
    OptixProgramGroup pg = nullptr;
    OptixTask task = nullptr;
    char error_log[2048];
    size_t log_size = sizeof(error_log);
};


// Inline single-instance `func_unique_*` helpers into an OptiX unit's entry
// point on cache miss. OptiX does not inline internal PTX `.func` calls with
// `.param .b8` byte arrays, causing ABI call-site register/param spills.
static bool jitc_optix_inline_unique_callables(const char *src, size_t size,
                                        std::string &out) {
    if (!src || size == 0)
        return false;

    std::string ptx(src, size);
    if (ptx.find("func_unique_") == std::string::npos)
        return false;

    auto is_ident = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_';
    };
    auto strip_comment = [](const std::string &line) -> std::string {
        size_t p = line.find("//");
        return (p == std::string::npos) ? line : line.substr(0, p);
    };
    auto trim = [](const std::string &s) -> std::string {
        size_t a = s.find_first_not_of(" \t\r");
        if (a == std::string::npos)
            return {};
        size_t b = s.find_last_not_of(" \t\r");
        return s.substr(a, b - a + 1);
    };
    auto is_special_reg = [](const std::string &r) -> bool {
        static const char *const special[] = {
            "tid", "ntid", "laneid", "warpid", "nwarpid", "ctaid", "nctaid",
            "smid", "nsmid", "gridid", "lanemask_eq", "lanemask_le",
            "lanemask_lt", "lanemask_ge", "lanemask_gt", "clock", "clock64",
            "globaltimer", "clock_hi", "dynamic_smem_size", "total_smem_size",
            "aggr_smem_size"
        };
        for (const char *sp : special)
            if (r == sp)
                return true;
        return r.rfind("envreg", 0) == 0 || r.rfind("pm", 0) == 0;
    };
    // Map PTX param/reg type to a mov-compatible register type.
    // `u8` is used by Dr.Jit exclusively for Bool passed in 16-bit `%w` regs;
    // true 8-bit `%b` regs (`b8`/`s8`) fail closed because PTX lacks `mov.b8`.
    auto reg_type_for = [](const std::string &t, std::string &rt,
                           bool &is_u8) -> bool {
        is_u8 = false;
        if (t == "u8") { rt = "b16"; is_u8 = true; return true; }
        if (t == "b16" || t == "u16" || t == "s16" || t == "f16") { rt = "b16"; return true; }
        if (t == "b32" || t == "u32" || t == "s32" || t == "f32") { rt = "b32"; return true; }
        if (t == "b64" || t == "u64" || t == "s64" || t == "f64") { rt = "b64"; return true; }
        return false;
    };

    std::vector<std::string> lines;
    size_t pos = 0;
    while (pos <= ptx.size()) {
        size_t nl = ptx.find('\n', pos);
        if (nl == std::string::npos) {
            lines.push_back(ptx.substr(pos));
            break;
        }
        lines.push_back(ptx.substr(pos, nl - pos));
        pos = nl + 1;
    }

    auto find_matching_brace = [&](size_t start_line) -> size_t {
        int depth = 0;
        bool seen = false;
        for (size_t i = start_line; i < lines.size(); ++i) {
            std::string code = strip_comment(lines[i]);
            for (char c : code) {
                if (c == '{') { ++depth; seen = true; }
                else if (c == '}') { --depth; }
            }
            if (seen && depth == 0)
                return i;
        }
        return lines.size();
    };

    struct FuncDef {
        std::vector<std::pair<std::string, std::string>> reg_params;
        std::vector<std::string> body;
        size_t start = 0, end = 0;
    };
    std::unordered_map<std::string, FuncDef> funcs;

    // 1. Collect eligible `.func func_unique_*` definitions in this unit's preamble
    for (size_t i = 0; i < lines.size(); ++i) {
        std::string code = trim(strip_comment(lines[i]));
        if (code.rfind(".func ", 0) != 0 ||
            code.find("func_unique_") == std::string::npos)
            continue;
        if (code.empty() || code.back() != '{')
            continue;
        size_t fn_s = code.find("func_unique_");
        size_t lp = code.find('(', fn_s);
        size_t rp = code.rfind(')');
        if (lp == std::string::npos || rp == std::string::npos || rp < lp)
            continue;
        std::string name = code.substr(fn_s, lp - fn_s);
        std::string plist = code.substr(lp + 1, rp - lp - 1);

        size_t j = find_matching_brace(i);
        if (j >= lines.size())
            continue;

        FuncDef fd;
        fd.start = i;
        fd.end = j;
        bool supported = true;

        size_t pp = 0;
        while ((pp = plist.find(".reg .", pp)) != std::string::npos) {
            pp += 6;
            size_t sp = plist.find(' ', pp);
            if (sp == std::string::npos) { supported = false; break; }
            std::string ty = plist.substr(pp, sp - pp);
            std::string dummy;
            bool is_u8 = false;
            if (!reg_type_for(ty, dummy, is_u8) || is_u8) {
                supported = false;
                break;
            }
            size_t ns = sp + 1, ne = ns;
            while (ne < plist.size() && is_ident(plist[ne]))
                ++ne;
            fd.reg_params.push_back({ ty, plist.substr(ns, ne - ns) });
            pp = ne;
        }

        uint32_t ret_count = 0;
        for (size_t k = i + 1; k < j && supported; ++k) {
            std::string cl = trim(strip_comment(lines[k]));
            if (cl.find("func_unique_") != std::string::npos)
                supported = false;
            if (cl.find(".local ") != std::string::npos ||
                cl.find(".param ") != std::string::npos)
                supported = false;
            if (cl.find("ld.param.") != std::string::npos ||
                cl.find("st.param.") != std::string::npos) {
                if (!cl.empty() && cl[0] == '@')
                    supported = false;
                if (cl.find(".v2.") != std::string::npos ||
                    cl.find(".v4.") != std::string::npos)
                    supported = false;
                size_t dp = cl.find(".param.");
                if (dp != std::string::npos) {
                    size_t ts = dp + 7, te = cl.find(' ', ts);
                    std::string ty = (te != std::string::npos) ? cl.substr(ts, te - ts) : "";
                    std::string dummy;
                    bool is_u8 = false;
                    if (!reg_type_for(ty, dummy, is_u8))
                        supported = false;
                    // For u8, require 16-bit %w register operand (Bool), not %b
                    if (is_u8 && cl.find("%b") != std::string::npos)
                        supported = false;
                }
            }
            if (cl.find("ret;") != std::string::npos) {
                if (cl != "ret;")
                    supported = false;
                ++ret_count;
            }
            fd.body.push_back(lines[k]);
        }

        if (supported && ret_count == 1 && fd.body.size() <= 2500)
            funcs[name] = std::move(fd);
        i = j;
    }
    if (funcs.empty())
        return false;

    // 2. Locate the unit's main OptiX entry point (__raygen__, __direct_callable__,
    //    __continuation_callable__, or __intersection__)
    size_t entry = lines.size(), eend = lines.size();
    for (size_t i = 0; i < lines.size(); ++i) {
        std::string cl = trim(strip_comment(lines[i]));
        if (cl.rfind(".entry __raygen__", 0) == 0 ||
            cl.rfind(".entry __intersection__", 0) == 0 ||
            cl.rfind(".visible .func ", 0) == 0) {
            if (cl.find("__raygen__") != std::string::npos ||
                cl.find("__intersection__") != std::string::npos ||
                cl.find("__direct_callable__") != std::string::npos ||
                cl.find("__continuation_callable__") != std::string::npos) {
                entry = i;
                eend = find_matching_brace(i);
                break;
            }
        }
    }
    if (entry >= lines.size() || eend >= lines.size())
        return false;

    auto replace_word = [&](const std::string &text, const std::string &word,
                            const std::string &repl) -> std::string {
        std::string res;
        res.reserve(text.size() + 16);
        size_t p = 0;
        while (p < text.size()) {
            size_t f = text.find(word, p);
            if (f == std::string::npos) {
                res.append(text, p, std::string::npos);
                break;
            }
            bool ok_l = (f == 0) ||
                        (!is_ident(text[f - 1]) && text[f - 1] != '%' && text[f - 1] != '.');
            bool ok_r = (f + word.size() >= text.size()) || !is_ident(text[f + word.size()]);
            if (ok_l && ok_r) {
                res.append(text, p, f - p);
                res.append(repl);
                p = f + word.size();
            } else {
                res.append(text, p, f - p + 1);
                p = f + 1;
            }
        }
        return res;
    };

    // 3. Splice eligible `call.uni func_unique_*` sites into the entry point
    std::vector<std::string> new_entry;
    new_entry.reserve((eend - entry) * 2);
    uint32_t cid = 0;
    size_t total_inlined_lines = 0;
    constexpr size_t MAX_TOTAL_INLINED_LINES = 6000;
    std::unordered_set<std::string> inlined_names;

    for (size_t k = entry; k <= eend; ++k) {
        std::string code = trim(strip_comment(lines[k]));
        size_t cu = (code.rfind("call.uni ", 0) == 0) ? 0 : std::string::npos;
        size_t fu = (cu != std::string::npos) ? code.find("func_unique_", cu) : std::string::npos;
        if (fu != std::string::npos && k > entry) {
            size_t fn_e = fu;
            while (fn_e < code.size() && is_ident(code[fn_e]))
                ++fn_e;
            std::string fn = code.substr(fu, fn_e - fu);
            auto fit = funcs.find(fn);
            size_t ap_s = code.find('(', fn_e);
            size_t ap_e = code.rfind(')');
            if (fit != funcs.end() && ap_s != std::string::npos && ap_e != std::string::npos &&
                total_inlined_lines + fit->second.body.size() <= MAX_TOTAL_INLINED_LINES) {
                const FuncDef &fd = fit->second;
                std::vector<std::string> call_args;
                std::string argstr = code.substr(ap_s + 1, ap_e - ap_s - 1);
                size_t p = 0;
                while (p < argstr.size()) {
                    size_t cm = argstr.find(',', p);
                    std::string a = trim(argstr.substr(
                        p, cm == std::string::npos ? std::string::npos : cm - p));
                    if (!a.empty() && a != "in")
                        call_args.push_back(a);
                    if (cm == std::string::npos)
                        break;
                    p = cm + 1;
                }
                if (call_args.size() != fd.reg_params.size()) {
                    new_entry.push_back(lines[k]);
                    continue;
                }

                std::map<uint32_t, std::string> in_regs, out_regs;
                bool site_ok = true;
                int j = (int) new_entry.size() - 1;
                std::vector<std::pair<int, std::string>> pending_rewrites;
                while (j >= 0) {
                    std::string sc = trim(strip_comment(new_entry[j]));
                    if (!sc.empty() && sc[0] == '{')
                        break;
                    if (sc.rfind("st.param.", 0) == 0 && sc.find("[in") != std::string::npos) {
                        size_t ts = 9, te = sc.find(' ', ts);
                        std::string ty = (te != std::string::npos) ? sc.substr(ts, te - ts) : "", rt;
                        bool is_u8 = false;
                        if (!reg_type_for(ty, rt, is_u8)) { site_ok = false; break; }
                        size_t inb = sc.find("[in");
                        uint32_t off = (sc[inb + 3] == '+')
                                           ? (uint32_t) strtoul(sc.c_str() + inb + 4, nullptr, 10)
                                           : 0;
                        if (in_regs.count(off) && in_regs[off] != rt) { site_ok = false; break; }
                        size_t cm = sc.find(',', inb), semi = sc.rfind(';');
                        if (cm == std::string::npos || semi == std::string::npos) { site_ok = false; break; }
                        std::string val = trim(sc.substr(cm + 1, semi - cm - 1));
                        if (is_u8 && val.rfind("%w", 0) != 0) { site_ok = false; break; }
                        in_regs[off] = rt;
                        std::string lhs = "%inl" + std::to_string(cid) + "_in" + std::to_string(off);
                        std::string stmt = is_u8
                            ? ("            and.b16 " + lhs + ", " + val + ", 255;")
                            : ("            mov." + rt + " " + lhs + ", " + val + ";");
                        pending_rewrites.push_back({ j, std::move(stmt) });
                    } else if (sc.rfind(".param ", 0) == 0 &&
                               (sc.find(" in[") != std::string::npos ||
                                sc.find(" out[") != std::string::npos)) {
                        pending_rewrites.push_back({ j, "" });
                    }
                    --j;
                }
                int blk_idx = j;
                if (!site_ok || blk_idx < 0) {
                    new_entry.push_back(lines[k]);
                    continue;
                }

                std::vector<std::string> tail;
                size_t k_after = k;
                while (k_after + 1 <= eend) {
                    std::string nc = trim(strip_comment(lines[k_after + 1]));
                    if (nc.rfind("ld.param.", 0) != 0 || nc.find("[out") == std::string::npos)
                        break;
                    size_t ts = 9, te = nc.find(' ', ts);
                    std::string ty = (te != std::string::npos) ? nc.substr(ts, te - ts) : "", rt;
                    bool is_u8 = false;
                    if (!reg_type_for(ty, rt, is_u8)) { site_ok = false; break; }
                    size_t cm = nc.find(',', te), ob = nc.find("[out");
                    if (cm == std::string::npos) { site_ok = false; break; }
                    std::string dst_r = trim(nc.substr(te + 1, cm - te - 1));
                    if (is_u8 && dst_r.rfind("%w", 0) != 0) { site_ok = false; break; }
                    uint32_t off = (nc[ob + 4] == '+')
                                       ? (uint32_t) strtoul(nc.c_str() + ob + 5, nullptr, 10)
                                       : 0;
                    if (out_regs.count(off) && out_regs[off] != rt) { site_ok = false; break; }
                    out_regs[off] = rt;
                    std::string rhs = "%inl" + std::to_string(cid) + "_out" + std::to_string(off);
                    tail.push_back(is_u8
                        ? ("            and.b16 " + dst_r + ", " + rhs + ", 255;")
                        : ("            mov." + rt + " " + dst_r + ", " + rhs + ";"));
                    ++k_after;
                }
                if (!site_ok) {
                    new_entry.push_back(lines[k]);
                    continue;
                }

                // Pre-validate callee param offsets/types before mutating new_entry
                std::string pre = "i" + std::to_string(cid) + "_";
                std::unordered_set<std::string> labels;
                for (const std::string &bl : fd.body) {
                    std::string bc = trim(strip_comment(bl));
                    if (!bc.empty() && bc.back() == ':') {
                        std::string cand = bc.substr(0, bc.size() - 1);
                        bool ok = !cand.empty();
                        for (char c : cand)
                            ok &= is_ident(c);
                        if (ok)
                            labels.insert(cand);
                    }
                }

                std::vector<std::string> param_decls, body_out;
                for (size_t pi = 0; pi < fd.reg_params.size(); ++pi) {
                    param_decls.push_back("            .reg ." + fd.reg_params[pi].first +
                                          " %" + pre + "p_" + fd.reg_params[pi].second + ";");
                    body_out.push_back("            mov." + fd.reg_params[pi].first +
                                       " %" + pre + "p_" + fd.reg_params[pi].second + ", " +
                                       call_args[pi] + ";");
                }

                for (const std::string &orig_bl : fd.body) {
                    std::string bc = trim(strip_comment(orig_bl));
                    if (bc.empty())
                        continue;
                    std::string bl = bc, r1;
                    r1.reserve(bl.size() + 32);
                    for (size_t c = 0; c < bl.size(); ) {
                        if (bl[c] == '%' && c + 1 < bl.size() && is_ident(bl[c + 1])) {
                            size_t e = c + 1;
                            while (e < bl.size() && is_ident(bl[e]))
                                ++e;
                            std::string rn = bl.substr(c + 1, e - c - 1);
                            if (is_special_reg(rn)) {
                                r1.append(bl, c, e - c);
                            } else {
                                r1.push_back('%');
                                r1.append(pre);
                                r1.append(rn);
                            }
                            c = e;
                        } else {
                            r1.push_back(bl[c++]);
                        }
                    }
                    bl = std::move(r1);
                    for (const auto &pr : fd.reg_params)
                        bl = replace_word(bl, pr.second, "%" + pre + "p_" + pr.second);
                    for (const std::string &lb : labels)
                        bl = replace_word(bl, lb, pre + lb);

                    if (bl.rfind("ld.param.", 0) == 0 && bl.find("[params") != std::string::npos) {
                        size_t ts = 9, te = bl.find(' ', ts), cm = bl.find(',', te), pbr = bl.find("[params");
                        std::string ty = bl.substr(ts, te - ts), rt;
                        bool is_u8 = false;
                        if (!reg_type_for(ty, rt, is_u8)) { site_ok = false; break; }
                        std::string dst_r = trim(bl.substr(te + 1, cm - te - 1));
                        uint32_t off = (bl[pbr + 7] == '+')
                                           ? (uint32_t) strtoul(bl.c_str() + pbr + 8, nullptr, 10)
                                           : 0;
                        if (in_regs.count(off) && in_regs[off] != rt) { site_ok = false; break; }
                        in_regs[off] = rt;
                        std::string rhs = "%inl" + std::to_string(cid) + "_in" + std::to_string(off);
                        bl = is_u8
                            ? ("            and.b16 " + dst_r + ", " + rhs + ", 255;")
                            : ("            mov." + rt + " " + dst_r + ", " + rhs + ";");
                    } else if (bl.rfind("st.param.", 0) == 0 && bl.find("[result") != std::string::npos) {
                        size_t ts = 9, te = bl.find(' ', ts), rbr = bl.find("[result");
                        std::string ty = bl.substr(ts, te - ts), rt;
                        bool is_u8 = false;
                        if (!reg_type_for(ty, rt, is_u8)) { site_ok = false; break; }
                        uint32_t off = (bl[rbr + 7] == '+')
                                           ? (uint32_t) strtoul(bl.c_str() + rbr + 8, nullptr, 10)
                                           : 0;
                        if (out_regs.count(off) && out_regs[off] != rt) { site_ok = false; break; }
                        size_t cm = bl.find(',', rbr), semi = bl.rfind(';');
                        std::string val = trim(bl.substr(cm + 1, semi - cm - 1));
                        out_regs[off] = rt;
                        std::string lhs = "%inl" + std::to_string(cid) + "_out" + std::to_string(off);
                        bl = is_u8
                            ? ("            and.b16 " + lhs + ", " + val + ", 255;")
                            : ("            mov." + rt + " " + lhs + ", " + val + ";");
                    } else if (bl == "ret;") {
                        bl = "            bra.uni inl" + std::to_string(cid) + "_end;";
                    } else {
                        bl = "            " + bl;
                    }
                    body_out.push_back(std::move(bl));
                }
                if (!site_ok) {
                    new_entry.push_back(lines[k]);
                    continue;
                }
                body_out.push_back("        inl" + std::to_string(cid) + "_end:");

                for (auto &rw : pending_rewrites)
                    new_entry[rw.first] = std::move(rw.second);

                std::vector<std::string> decls;
                for (const auto &kv : in_regs)
                    decls.push_back("            .reg ." + kv.second + " %inl" +
                                    std::to_string(cid) + "_in" + std::to_string(kv.first) + ";");
                for (const auto &kv : out_regs)
                    decls.push_back("            .reg ." + kv.second + " %inl" +
                                    std::to_string(cid) + "_out" + std::to_string(kv.first) + ";");
                decls.insert(decls.end(), param_decls.begin(), param_decls.end());

                new_entry.insert(new_entry.begin() + blk_idx + 1, decls.begin(), decls.end());
                new_entry.insert(new_entry.end(), body_out.begin(), body_out.end());
                new_entry.insert(new_entry.end(), tail.begin(), tail.end());

                total_inlined_lines += fd.body.size();
                inlined_names.insert(fn);
                k = k_after;
                ++cid;
                continue;
            }
        }
        new_entry.push_back(lines[k]);
    }

    if (cid == 0)
        return false;

    // 4. Prune `func_unique_*` definitions that are no longer referenced in this unit
    std::string live_code;
    for (const std::string &nl : new_entry)
        live_code += strip_comment(nl) + "\n";
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i >= entry && i <= eend)
            continue;
        bool in_def = false;
        for (const std::string &fn : inlined_names) {
            const auto &fd = funcs[fn];
            if (i >= fd.start && i <= fd.end) { in_def = true; break; }
        }
        std::string c = trim(strip_comment(lines[i]));
        if (!in_def && c.rfind(".func ", 0) != 0)
            live_code += c + "\n";
    }
    std::unordered_set<std::string> dead_funcs;
    for (const std::string &fn : inlined_names)
        if (live_code.find(fn) == std::string::npos)
            dead_funcs.insert(fn);

    out.clear();
    out.reserve(ptx.size() + 4096);
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i == entry) {
            for (const std::string &nl : new_entry) {
                out.append(nl);
                out.push_back('\n');
            }
            i = eend;
            continue;
        }
        bool skip = false;
        std::string c = trim(strip_comment(lines[i]));
        for (const std::string &fn : dead_funcs) {
            const auto &fd = funcs[fn];
            if (i >= fd.start && i <= fd.end) { i = fd.end; skip = true; break; }
            if (c.rfind(".func ", 0) == 0 && c.find(fn + "(") != std::string::npos &&
                !c.empty() && c.back() == ';') {
                skip = true;
                break;
            }
        }
        if (skip)
            continue;
        out.append(lines[i]);
        if (i + 1 < lines.size())
            out.push_back('\n');
    }
    return true;
}

bool jitc_optix_compile(ThreadState *ts, Kernel &kernel) {
    if (!optixModuleCreateWithTasks)
        jitc_fail("jit_optix_compile(): OptiX not initialized, make sure "
                  "evaluation happens before Optix shutdown!");

    // =====================================================
    // 1. Compile the kernel's units into OptiX modules
    // =====================================================

    OptixModuleCompileOptions mco { };
    if (jit_flag(JitFlag::Debug)) {
        mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_FULL;
        mco.optLevel   = OPTIX_COMPILE_OPTIMIZATION_LEVEL_0;
    } else {
        mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        mco.optLevel   = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    }

    if (jitc_optix_max_coopvec_size > 64) {
        // In large neural networks, spilling-related costs dominate.
        // In this case, prefer a larger register count over occupancy.
        mco.maxRegisterCount = 255;
    }

    jitc_optix_cache_hit = !jitc_optix_cache_global_disable;
    OptixDeviceContext &optix_context = state.devices[ts->device].optix_context;
    OptixPipelineData &pipeline = *ts->optix_pipeline;
    uint64_t salt =
        jitc_optix_config_salt(ts->device, pipeline.compile_options, mco);

    size_t n_units = 1 + callable_units.size();
    std::vector<OptixCompileJob> jobs(n_units);
    std::vector<std::string> inlined_sources(n_units);
    std::vector<uint32_t> misses;

    for (size_t i = 0; i < n_units; ++i) {
        OptixCompileJob &job = jobs[i];
        jitc_unit_job_init(i, job);
        job.error_log[0] = '\0';

        UnitArtifact artifact;
        if (jitc_unit_cache_lookup(JitBackend::CUDA, job.unit_hash, salt,
                                   artifact)) {
            job.mod = (OptixModule) artifact.ptr[0];
            job.pg = (OptixProgramGroup) artifact.ptr[1];
            continue;
        }

        if (!jit_flag(JitFlag::Debug) &&
            jitc_optix_inline_unique_callables(job.source, job.source_size,
                                               inlined_sources[i])) {
            job.source = inlined_sources[i].data();
            job.source_size = inlined_sources[i].size();
            if (unlikely(jit_flag(JitFlag::KernelHistory))) {
                UnitBuilder *unit = jitc_unit_at(i);
                unit->src.clear();
                unit->src.put(job.source, job.source_size);
            }
        }

        misses.push_back((uint32_t) i);
    }

    // Release the lock while compiling. The job sources stay valid
    // throughout (see UnitCompileJob in unit.h)
    if (!misses.empty()) {
        unlock_guard guard(state.lock);

        // Issue one deferred module build per miss (cheap), then execute the
        // resulting task graphs of all units together through nanothread,
        // which balances the heavy work across the pool.
        for (uint32_t i : misses) {
            OptixCompileJob &job = jobs[i];
            int rv = optixModuleCreateWithTasks(
                optix_context, &mco, &pipeline.compile_options,
                job.source, job.source_size, job.error_log,
                &job.log_size, &job.mod, &job.task);
            if (rv) {
                jitc_log(Error,
                         "jit_optix_compile(): optixModuleCreateWithTasks() "
                         "failed for unit \"%s\". Please see the PTX assembly "
                         "listing and error message below:\n\n%s\n\n%s",
                         job.symbol, job.source, job.error_log);
                jitc_optix_check(rv);
            }
        }

        std::function<void(OptixTask)> execute_task = [&](OptixTask task) {
            unsigned int max_new_tasks = std::max(pool_size(), 1u);

            std::unique_ptr<OptixTask[]> new_tasks =
                std::make_unique<OptixTask[]>(max_new_tasks);
            unsigned int new_task_count = 0;
            optixTaskExecute(task, new_tasks.get(), max_new_tasks,
                             &new_task_count);

            parallel_for(
                drjit::blocked_range<size_t>(0, new_task_count, 1),
                [&](const drjit::blocked_range<size_t> &range) {
                    for (auto i = range.begin(); i != range.end(); ++i) {
                        OptixTask new_task = new_tasks[i];
                        execute_task(new_task);
                    }
                }
            );
        };

        parallel_for(
            drjit::blocked_range<size_t>(0, misses.size(), 1),
            [&](const drjit::blocked_range<size_t> &range) {
                for (auto i = range.begin(); i != range.end(); ++i)
                    execute_task(jobs[misses[i]].task);
            }
        );

        for (uint32_t i : misses) {
            OptixCompileJob &job = jobs[i];
            int compilation_state = 0;
            jitc_optix_check(
                optixModuleGetCompilationState(job.mod, &compilation_state));
            if (compilation_state != OPTIX_MODULE_COMPILE_STATE_COMPLETED)
                jitc_fail("jit_optix_compile(): compilation of unit \"%s\" "
                          "did not complete succesfully (state: %#06x).\n"
                          "Please see the PTX assembly listing and error "
                          "message below:\n\n%s\n\n%s",
                          job.symbol, compilation_state, job.source,
                          job.error_log);
            else if (job.error_log[0])
                jitc_log(Trace, "Detailed compile output of unit \"%s\":\n%s",
                         job.symbol, job.error_log);
        }

        // An intersection function is entered through a hit group program
        // group that lives with its module in the unit cache, so that the
        // hit record headers of the bindings stay valid across kernels
        for (uint32_t i : misses) {
            OptixCompileJob &job = jobs[i];
            if (i == 0 || !callable_units[i - 1].isect)
                continue;

            OptixProgramGroupOptions pgo;
            OptixProgramGroupDesc pgd;
            memset(&pgo, 0, sizeof(pgo));
            memset(&pgd, 0, sizeof(pgd));

            pgd.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
            pgd.hitgroup.moduleIS = job.mod;
            pgd.hitgroup.entryFunctionNameIS = job.symbol;

            char error_log[2048];
            size_t log_size = sizeof(error_log);
            error_log[0] = '\0';
            int rv = optixProgramGroupCreate(optix_context, &pgd, 1, &pgo,
                                             error_log, &log_size, &job.pg);
            if (rv) {
                jitc_log(Error, "jit_optix_compile(): optixProgramGroupCreate() "
                         "failed for intersection function \"%s\". Please see "
                         "the error message below:\n\n%s", job.symbol, error_log);
                jitc_optix_check(rv);
            }
        }

        // Publish the new modules; the cache pins them
        for (uint32_t i : misses) {
            OptixCompileJob &job = jobs[i];
            UnitArtifact artifact { };
            artifact.ptr[0] = job.mod;
            artifact.ptr[1] = job.pg;
            jitc_unit_cache_insert(JitBackend::CUDA, job.unit_hash, salt,
                                   artifact, jitc_optix_unit_release);
            job.mod = (OptixModule) artifact.ptr[0];
            job.pg = (OptixProgramGroup) artifact.ptr[1];
        }
    }

    // =====================================================
    // 2. Create an OptiX program group
    // =====================================================

    // Raygen program plus the dispatchable callables. Intersection function
    // units follow the callables and bring their own program groups.
    size_t n_programs = 1 + unit_dispatch_count;

    OptixProgramGroupOptions pgo;
    memset(&pgo, 0, sizeof(pgo));

    std::unique_ptr<OptixProgramGroupDesc[]> pgd(
        new OptixProgramGroupDesc[n_programs]);
    memset(pgd.get(), 0, n_programs * sizeof(OptixProgramGroupDesc));

    pgd[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    pgd[0].raygen.module = jobs[0].mod;
    pgd[0].raygen.entryFunctionName = strdup(kernel_name);

    bool continuation_callables = jitc_optix_use_continuation_callables();

    for (uint32_t i = 0; i < unit_dispatch_count; ++i) {
        XXH128_hash_t ch = callable_units[i].hash;

        char *name = (char *) malloc_check(58);
        snprintf(name, 58, "__%s_callable__%016llx%016llx",
                 continuation_callables ? "continuation" : "direct",
                 (unsigned long long) ch.high64,
                 (unsigned long long) ch.low64);

        uint32_t index = 1 + i;
        pgd[index].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;

        if (continuation_callables) {
            pgd[index].callables.moduleCC = jobs[index].mod;
            pgd[index].callables.entryFunctionNameCC = name;
        } else {
            pgd[index].callables.moduleDC = jobs[index].mod;
            pgd[index].callables.entryFunctionNameDC = name;
        }
    }

    char error_log[16384];
    size_t log_size;

    kernel.optix.pg = new OptixProgramGroup[n_programs];
    kernel.optix.pg_count = (uint32_t) n_programs;

    log_size = sizeof(error_log);
    error_log[0] = '\0';
    int rv = optixProgramGroupCreate(optix_context, pgd.get(),
                                     (unsigned int) n_programs, &pgo, error_log,
                                     &log_size, kernel.optix.pg);
    if (rv) {
        jitc_log(Error, "jit_optix_compile(): optixProgramGroupCreate() "
                 "failed. Please see the error message below:\n\n%s",
                 error_log);
        jitc_optix_check(rv);
    } else if (error_log[0]) {
        jitc_log(Trace, "Detailed program group creation output:\n%s", error_log);
    }

    const size_t stride = OPTIX_SBT_RECORD_HEADER_SIZE;
    uint8_t *sbt_record = (uint8_t *)
        jitc_malloc(JitBackend::CUDA, n_programs * stride, /*shared=*/true);

    for (size_t i = 0; i < n_programs; ++i)
        jitc_optix_check(optixSbtRecordPackHeader(
            kernel.optix.pg[i], sbt_record + stride * i));

    kernel.optix.sbt_record = (uint8_t *)
        jitc_malloc_migrate(sbt_record, JitBackend::CUDA);

    // =====================================================
    // 3. Create an OptiX pipeline
    // =====================================================

    OptixPipelineLinkOptions link_options {};
    link_options.maxTraceDepth = 1;

    size_t size_before = pipeline.program_groups.size();

    for (uint32_t i = 0; i < n_programs; ++i) {
        if (i == 0)
            free((char *) pgd[0].raygen.entryFunctionName);
        else if (continuation_callables)
            free((char *) pgd[i].callables.entryFunctionNameCC);
        else
            free((char *) pgd[i].callables.entryFunctionNameDC);
        pipeline.program_groups.push_back(kernel.optix.pg[i]);
    }

    // Link the intersection programs of the traced scenes and remember them
    // for the launch, which writes their hit record headers
    jitc_isect_kernel_units(kernel, [&](uint32_t unit) {
        OptixProgramGroup pg = jobs[unit + 1].pg;
        pipeline.program_groups.push_back(pg);
        return (void *) pg;
    });

    log_size = sizeof(error_log);
    error_log[0] = '\0';
    rv = optixPipelineCreate(optix_context, &pipeline.compile_options,
                             &link_options, pipeline.program_groups.data(),
                             (unsigned int) pipeline.program_groups.size(),
                             error_log, &log_size, &kernel.optix.pipeline);
    if (rv) {
        jitc_log(Error, "jit_optix_compile(): optixPipelineCreate() failed. "
                 "Please see the error message below:\n\n%s", error_log);
        jitc_optix_check(rv);
    } else if (error_log[0]) {
        jitc_log(Trace, "Detailed pipeline link output:\n%s", error_log);
    }

    // Setup the direct stack and continuation stack size.
    // See OptiX documentation for more detail:
    // https://raytracing-docs.nvidia.com/optix7/guide/index.html#program_pipeline_creation#7235

    OptixStackSizes ssp = {};
    for (size_t i = 0; i < pipeline.program_groups.size(); ++i) {
        OptixStackSizes ss;
        rv = optixProgramGroupGetStackSize(pipeline.program_groups[i], &ss,
                                           kernel.optix.pipeline);
        if (rv) {
            jitc_log(Error, "jit_optix_compile(): optixProgramGroupGetStackSize() "
                            "failed:\n\n%s", error_log);
            jitc_optix_check(rv);
        }
        ssp.cssRG = std::max(ssp.cssRG, ss.cssRG);
        ssp.cssMS = std::max(ssp.cssMS, ss.cssMS);
        ssp.cssCH = std::max(ssp.cssCH, ss.cssCH);
        ssp.cssAH = std::max(ssp.cssAH, ss.cssAH);
        ssp.cssIS = std::max(ssp.cssIS, ss.cssIS);
        ssp.cssCC = std::max(ssp.cssCC, ss.cssCC);
        ssp.dssDC = std::max(ssp.dssDC, ss.dssDC);
    }

    unsigned int max_dc_depth = 2; // Support nested calls
    unsigned int dc_stack_size_from_traversal = 0; // DC is not invoked from IS or AH.
    unsigned int dc_stack_size_from_state = max_dc_depth * ssp.dssDC; // DC is invoked from RG, MS, or CH.
    unsigned int continuation_stack_size = ssp.cssRG + std::max(std::max(ssp.cssCH, ssp.cssMS), ssp.cssAH + ssp.cssIS);

    unsigned int flags = pipeline.compile_options.traversableGraphFlags;
    unsigned int max_traversable_graph_depth = 2; // Support instancing
    if (flags == OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS)
        max_traversable_graph_depth = 1; // No instancing
    else if (flags == OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY)
        max_traversable_graph_depth = 3; // Support motion transforms

    rv = optixPipelineSetStackSize(kernel.optix.pipeline,
                                   dc_stack_size_from_traversal,
                                   dc_stack_size_from_state,
                                   continuation_stack_size,
                                   max_traversable_graph_depth);
    if (rv) {
        jitc_log(Error, "jit_optix_compile(): optixPipelineSetStackSize() "
                        "failed:\n\n%s", error_log);
        jitc_optix_check(rv);
    }

    kernel.size = 0;
    pipeline.program_groups.resize(size_before);
    return jitc_optix_cache_hit;
}

void jitc_optix_free(const Kernel &kernel) {
    jitc_optix_check(optixPipelineDestroy(kernel.optix.pipeline));
    for (uint32_t i = 0; i < kernel.optix.pg_count; ++i)
        jitc_optix_check(optixProgramGroupDestroy(kernel.optix.pg[i]));
    delete[] kernel.optix.pg;
    // The modules referenced by the program groups are owned by the unit
    // cache and released in jitc_unit_cache_flush()
    jitc_free(kernel.optix.sbt_record);
}

void jitc_optix_launch(ThreadState *ts, const Kernel &kernel,
                       uint32_t launch_size, const void *args,
                       uint32_t n_args) {
    OptixShaderBindingTable &sbt = *ts->optix_sbt;
    sbt.raygenRecord = kernel.optix.sbt_record;

    if (kernel.optix.pg_count > 1) {
        sbt.callablesRecordBase = kernel.optix.sbt_record + OPTIX_SBT_RECORD_HEADER_SIZE;
        sbt.callablesRecordStrideInBytes = OPTIX_SBT_RECORD_HEADER_SIZE;
        sbt.callablesRecordCount = kernel.optix.pg_count - 1;
    }

    uint32_t offset = 0;

    /* We accept kernel launches up to the maximum value of 2^30 threads by
       default. When using an older non-preemptable WDDM driver setup on
       Windows, a long-running kernel may freeze the OS graphics and eventually
       cause a device reset. That's not good, so we submit smaller batches that
       correspond roughly to 1 sample/pixel for a full HD resolution frame. */
    uint32_t limit = state.devices[ts->device].preemptable ? (1 << 30) : (1 << 21);

    while (launch_size > 0) {
        uint32_t sub_launch_size = launch_size < limit ? launch_size : limit;

        // Bytes 4..8 used to store optional offset parameter
        if (offset != 0)
            cuMemsetD32Async(
                (CUdeviceptr) ((uint8_t *) args + sizeof(uint32_t)),
                offset, 1, ts->stream);

        jitc_optix_check(
            optixLaunch(kernel.optix.pipeline, ts->stream, (CUdeviceptr) args,
                        n_args * sizeof(void *), &sbt,
                        sub_launch_size, 1, 1));

        launch_size -= sub_launch_size;
        offset += sub_launch_size;
    }
}

void jitc_optix_ray_trace(uint32_t n_args, uint32_t *args,
                          uint32_t n_hit_object_field,
                          const OptixHitObjectField *hit_object_fields,
                          uint32_t *hit_object_out, int reorder,
                          uint32_t reorder_hint, uint32_t reorder_hint_num_bits,
                          int invoke, uint32_t mask, uint32_t pipeline,
                          uint32_t sbt) {
    VarType types[]{ VarType::UInt64,  VarType::Float32, VarType::Float32,
                     VarType::Float32, VarType::Float32, VarType::Float32,
                     VarType::Float32, VarType::Float32, VarType::Float32,
                     VarType::Float32, VarType::UInt32,  VarType::UInt32,
                     VarType::UInt32,  VarType::UInt32,  VarType::UInt32 };
    if (n_args < 15)
        jitc_raise("jit_optix_ray_trace(): too few arguments (got %u < 15)", n_args);

    uint32_t np = n_args - 15, size = 0;
    if (np > 32)
        jitc_raise("jit_optix_ray_trace(): too many payloads (got %u > 32)", np);

    if (jitc_var_type(pipeline) != VarType::Void ||
        jitc_var_type(sbt) != VarType::Void)
        jitc_raise("jit_optix_ray_trace(): type mismatch for pipeline argument!");

    // Validate input types, determine size of the operation
    bool symbolic = false, dirty = false;
    for (uint32_t i = 0; i <= n_args; ++i) {
        uint32_t index = i < n_args ? args[i] : mask;
        VarType ref = VarType::Void;
        if (i < 15)
            ref = types[i];
        else if (i - 15 < np)
            ref = VarType::UInt32; // payloads are all UInt32
        else
            ref = VarType::Bool;
        const Variable *v = jitc_var(index);
        if ((VarType) v->type != ref)
            jitc_raise("jit_optix_ray_trace(): type mismatch for arg. %u (got %s, "
                       "expected %s)",
                       i, type_name[v->type], type_name[(int) ref]);
        size = std::max(size, v->size);
        symbolic |= (bool) v->symbolic;
        dirty |= v->is_dirty();
    }

    for (uint32_t i = 0; i <= n_args; ++i) {
        uint32_t index = (i < n_args) ? args[i] : mask;
        const Variable *v = jitc_var(index);
        if (v->size != 1 && v->size != size)
            jitc_raise("jit_optix_ray_trace(): arithmetic involving arrays of "
                       "incompatible size!");
    }

    if (dirty) {
        jitc_eval(thread_state(JitBackend::CUDA));

        for (uint32_t i = 0; i <= n_args; ++i) {
            uint32_t index = (i < n_args) ? args[i] : mask;
            if (jitc_var(index)->is_dirty())
                jitc_raise_dirty_error(index);
        }
    }

    for (uint32_t i = 0; i < n_hit_object_field; ++i)
        if (hit_object_fields[i] >= OptixHitObjectField::Count)
            jitc_raise("jit_optix_ray_trace(): unknown hit object field!");


    if (reorder) {
        if (reorder_hint_num_bits > 16)
            jitc_fail("jit_optix_ray_trace(): a maximum of 16 bits can be used for "
                      "the reordering key!");
        if ((VarType) jitc_var(reorder_hint)->type != VarType::UInt32)
            jitc_raise("jit_optix_ray_trace(): 'reorder_hint' must be an "
                       "unsigned 32-bit array.");
    }

    // Potentially apply any masks on the mask stack
    Ref valid = steal(jitc_var_mask_apply(mask, size));

    jitc_log(InfoSym,
             "jit_optix_ray_trace(): "
             "tracing %u ray%s, %u payload value%s, %u hitobject field%s%s.",
             size, size != 1 ? "s" : "", np, np == 1 ? "" : "s",
             n_hit_object_field, n_hit_object_field == 1 ? "" : "s",
             symbolic ? " ([symbolic])" : "");

    // Fill payload information for node
    TraceData *td = new TraceData();
    td->invoke = invoke;
    td->reorder = reorder;
    td->reorder_hint = reorder_hint;
    td->reorder_hint_num_bits = reorder_hint_num_bits;
    td->indices.reserve(n_args);
    for (uint32_t i = 0; i < n_args; ++i) {
        uint32_t id = args[i];
        td->indices.push_back(id);
        jitc_var_inc_ref(id);
    }
    td->hit_object_fields.reserve(n_hit_object_field);
    for (uint32_t i = 0; i < n_hit_object_field; ++i)
        td->hit_object_fields.push_back((uint32_t) hit_object_fields[i]);

    Ref index = steal(jitc_var_new_node_3(
        JitBackend::CUDA, VarKind::TraceRay, VarType::Void, size,
        symbolic, valid, jitc_var(valid), pipeline, jitc_var(pipeline), sbt,
        jitc_var(sbt), (uintptr_t) td));

    Variable *v = jitc_var(index);
    v->optix = 1;

    if (reorder && reorder_hint_num_bits > 0) {
        v->dep[3] = reorder_hint;
        jitc_var_inc_ref(reorder_hint);
    }

    // Extract payload values
    if (invoke)
        for (uint32_t i = 0; i < np; ++i)
            args[15 + i] = jitc_var_new_node_1(
                JitBackend::CUDA, VarKind::Extract, VarType::UInt32,
                size, symbolic, index, jitc_var(index), (uint64_t) i);

    // Extract hit object queries
    for (uint32_t i = 0; i < n_hit_object_field; ++i) {
        VarType field_type = VarType::Void;
        switch (hit_object_fields[i]) {
            case OptixHitObjectField::IsHit:
            case OptixHitObjectField::InstanceId:
            case OptixHitObjectField::InstanceIndex:
            case OptixHitObjectField::PrimitiveIndex:
                field_type = VarType::UInt32;
                break;
            case OptixHitObjectField::SBTDataPointer:
                field_type = VarType::Pointer;
                break;
            case OptixHitObjectField::RayTMax:
                field_type = VarType::Float32;
                break;
            case OptixHitObjectField::Attribute0:
            case OptixHitObjectField::Attribute1:
            case OptixHitObjectField::Attribute2:
            case OptixHitObjectField::Attribute3:
            case OptixHitObjectField::Attribute4:
            case OptixHitObjectField::Attribute5:
            case OptixHitObjectField::Attribute6:
            case OptixHitObjectField::Attribute7:
                field_type = VarType::UInt32;
                break;
            default:
                jitc_fail("jit_optix_ray_trace(): unhandled hit object "
                          "field type (value %u)!", (uint32_t) hit_object_fields[i]);
        }
        hit_object_out[i] = jitc_var_new_node_1(
            JitBackend::CUDA, VarKind::Extract, field_type, size, symbolic,
            index, jitc_var(index), (uint64_t) 32 + i);
    }

    // Free resources when this variable is destroyed
    auto callback = [](uint32_t /*index*/, int free, void *ptr) {
        if (free)
            delete (TraceData *) ptr;
    };

    jitc_var_set_callback(index, callback, td, true);
}

uint32_t jitc_optix_sbt_data_load(uint32_t sbt_data_ptr, VarType type,
                                  uint32_t offset, uint32_t mask_) {

    Variable *v_sbt_data_ptr = jitc_var(sbt_data_ptr);
    uint32_t size = v_sbt_data_ptr->size;
    bool symbolic = v_sbt_data_ptr->symbolic;

    Ref mask = steal(jitc_var_mask_apply(mask_, size));

    Variable *v_mask = jitc_var(mask);
    if (v_mask->is_literal() && v_mask->literal == 0) {
        uint64_t value = 0;
        return jitc_var_literal(JitBackend::CUDA, type, &value, v_mask->size, 0);
    }

    return jitc_var_new_node_2(JitBackend::CUDA, VarKind::VectorLoad, type,
                               size, symbolic, sbt_data_ptr, jitc_var(sbt_data_ptr),
                               mask, jitc_var(mask), offset);
}

void jitc_optix_check_impl(OptixResult errval, const char *file,
                           const int line) {
    if (unlikely(errval != 0)) {
        const char *name = optixGetErrorName(errval),
                   *msg  = optixGetErrorString(errval);
        jitc_fail("jit_optix_check(): API error %04i (%s): \"%s\" in "
                  "%s:%i.", (int) errval, name, msg, file, line);
    }
}

void jit_optix_check_impl(int errval, const char *file, const int line) {
    if (errval) {
        lock_guard guard(state.lock);
        jitc_optix_check_impl(errval, file, line);
    }
}
