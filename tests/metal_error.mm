// metal_error.mm — deterministic tests for Metal command-buffer error
// detection, multi-CB tracking, fail-fast eval, cache-flush deferral,
// LaunchBlocking, Debug encoder diagnostics, event waits, frozen replay,
// exception-safe cleanup, and teardown warnings.
//
// Wraps real MTLCommandBuffer instances with a test-only NSProxy so every test
// runs real Dr.Jit Metal kernels without provoking a macOS GPU watchdog hang.

#include <drjit-core/array.h>
#include <drjit-core/jit.h>
#include <drjit-core/metal.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

namespace dr = drjit;
using Float = dr::MetalArray<float>;
using UIntM = dr::MetalArray<uint32_t>;
using Mask  = dr::MetalArray<bool>;

// ============================================================================
//  Assertions & log capture
// ============================================================================

static int g_tests_run = 0;
static std::mutex g_log_mutex;
static std::vector<std::string> g_warn_logs;

static void test_log_callback(LogLevel level, const char *msg) {
    if (level <= LogLevel::Warn && msg) {
        std::lock_guard<std::mutex> guard(g_log_mutex);
        g_warn_logs.emplace_back(msg);
    }
}

static std::vector<std::string> take_warn_logs() {
    std::lock_guard<std::mutex> guard(g_log_mutex);
    std::vector<std::string> out;
    out.swap(g_warn_logs);
    return out;
}

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);  \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

#define CHECK_CONTAINS(str, sub)                                               \
    do {                                                                       \
        if ((str).find(sub) == std::string::npos) {                            \
            fprintf(stderr,                                                    \
                    "FAIL [%s:%d]: expected substring \"%s\" in:\n  \"%s\"\n", \
                    __FILE__, __LINE__, (sub), (str).c_str());                 \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ============================================================================
//  Fault-injection proxy around real MTLCommandBuffer objects
// ============================================================================

struct FaultSpec {
    bool should_fail = false;
    NSInteger error_code = MTLCommandBufferErrorTimeout;
    std::string description;
    double fake_gpu_ms = -1.0; // < 0: use real hardware timestamps
    bool attach_encoder_info = false;
    bool skip_signal = false;  // simulate an aborted CB that never signals event
};

static std::deque<FaultSpec> g_fault_plan;
static bool g_capture_debug = false;
static bool g_used_descriptor = false;
static MTLCommandBufferErrorOption g_last_error_options =
    MTLCommandBufferErrorOptionNone;
static std::vector<std::string> g_captured_encoder_labels;
static uint32_t g_committed_cbs = 0;
static id<MTLCommandBuffer> g_last_real_cb = nil;

@interface MockEncoderInfo : NSObject <MTLCommandBufferEncoderInfo>
@property (nonatomic, strong) NSString *label;
@property (nonatomic, strong) NSArray<NSString *> *debugSignposts;
@property (nonatomic) MTLCommandEncoderErrorState errorState;
@end

@implementation MockEncoderInfo
@end

@interface LabelCapturingEncoder : NSProxy
@property (nonatomic, strong) id<MTLComputeCommandEncoder> inner;
- (instancetype)initWithEncoder:(id<MTLComputeCommandEncoder>)enc;
@end

@implementation LabelCapturingEncoder
- (instancetype)initWithEncoder:(id<MTLComputeCommandEncoder>)enc {
    _inner = enc;
    return self;
}
- (void)setLabel:(NSString *)label {
    _inner.label = label;
    if (g_capture_debug && label)
        g_captured_encoder_labels.emplace_back(label.UTF8String);
}
- (NSString *)label { return _inner.label; }
- (NSMethodSignature *)methodSignatureForSelector:(SEL)sel {
    return [(NSObject *) _inner methodSignatureForSelector:sel];
}
- (void)forwardInvocation:(NSInvocation *)inv { [inv invokeWithTarget:_inner]; }
- (BOOL)respondsToSelector:(SEL)sel { return [_inner respondsToSelector:sel]; }
- (BOOL)conformsToProtocol:(Protocol *)proto {
    return [_inner conformsToProtocol:proto];
}
@end

@interface FaultInjectingCB : NSProxy {
    id<MTLCommandBuffer> _inner;
    FaultSpec _spec;
}
- (instancetype)initWithBuffer:(id<MTLCommandBuffer>)cb spec:(FaultSpec)spec;
@end

@implementation FaultInjectingCB
- (instancetype)initWithBuffer:(id<MTLCommandBuffer>)cb spec:(FaultSpec)spec {
    _inner = cb;
    _spec = std::move(spec);
    return self;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    id<MTLComputeCommandEncoder> enc = [_inner computeCommandEncoder];
    if (g_capture_debug || _spec.attach_encoder_info)
        return (id<MTLComputeCommandEncoder>)
            [[LabelCapturingEncoder alloc] initWithEncoder:enc];
    return enc;
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (_spec.skip_signal)
        return; // Simulate an aborted CB that never signals the shared event
    [_inner encodeSignalEvent:event value:value];
}
- (void)commit {
    g_committed_cbs++;
    g_last_real_cb = _inner;
    [_inner commit];
}
- (MTLCommandBufferStatus)status {
    MTLCommandBufferStatus st = _inner.status;
    if (_spec.should_fail && st >= MTLCommandBufferStatusCompleted)
        return MTLCommandBufferStatusError;
    return st;
}
- (NSError *)error {
    if (_spec.should_fail && _inner.status >= MTLCommandBufferStatusCompleted) {
        NSMutableDictionary *ui = [NSMutableDictionary dictionary];
        ui[NSLocalizedDescriptionKey] = @(_spec.description.c_str());
        if (_spec.attach_encoder_info) {
            NSMutableArray<id<MTLCommandBufferEncoderInfo>> *infos =
                [NSMutableArray array];
            for (const std::string &lbl : g_captured_encoder_labels) {
                MockEncoderInfo *info = [MockEncoderInfo new];
                info.label = @(lbl.c_str());
                info.debugSignposts = @[];
                info.errorState = MTLCommandEncoderErrorStateFaulted;
                [infos addObject:info];
            }
            ui[MTLCommandBufferEncoderInfoErrorKey] = infos;
        }
        return [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                   code:_spec.error_code
                               userInfo:ui];
    }
    return _inner.error;
}
- (CFTimeInterval)GPUStartTime {
    return (_spec.should_fail && _spec.fake_gpu_ms >= 0.0) ? 100.0
                                                           : _inner.GPUStartTime;
}
- (CFTimeInterval)GPUEndTime {
    return (_spec.should_fail && _spec.fake_gpu_ms >= 0.0)
               ? (100.0 + _spec.fake_gpu_ms / 1000.0)
               : _inner.GPUEndTime;
}
- (NSMethodSignature *)methodSignatureForSelector:(SEL)sel {
    return [(NSObject *) _inner methodSignatureForSelector:sel];
}
- (void)forwardInvocation:(NSInvocation *)inv { [inv invokeWithTarget:_inner]; }
- (BOOL)respondsToSelector:(SEL)sel { return [_inner respondsToSelector:sel]; }
- (BOOL)conformsToProtocol:(Protocol *)proto {
    return [_inner conformsToProtocol:proto];
}
@end

static IMP g_orig_cb = nullptr;
static IMP g_orig_cb_desc = nullptr;
static Method g_meth_cb = nullptr;
static Method g_meth_cb_desc = nullptr;

static id<MTLCommandBuffer> wrap_cb(id<MTLCommandBuffer> cb) {
    if (g_fault_plan.empty() && !g_capture_debug)
        return cb;
    FaultSpec spec;
    if (!g_fault_plan.empty()) {
        spec = std::move(g_fault_plan.front());
        g_fault_plan.pop_front();
    }
    return (id<MTLCommandBuffer>) [[FaultInjectingCB alloc] initWithBuffer:cb
                                                                      spec:std::move(spec)];
}

static id<MTLCommandBuffer> hooked_cb(id self, SEL _cmd) {
    g_used_descriptor = false;
    g_last_error_options = MTLCommandBufferErrorOptionNone;
    using Fn = id<MTLCommandBuffer> (*)(id, SEL);
    return wrap_cb(((Fn) g_orig_cb)(self, _cmd));
}

static id<MTLCommandBuffer> hooked_cb_desc(id self, SEL _cmd,
                                           MTLCommandBufferDescriptor *desc) {
    g_used_descriptor = true;
    g_last_error_options =
        desc ? desc.errorOptions : MTLCommandBufferErrorOptionNone;
    using Fn = id<MTLCommandBuffer> (*)(id, SEL, MTLCommandBufferDescriptor *);
    return wrap_cb(((Fn) g_orig_cb_desc)(self, _cmd, desc));
}

struct ScopedQueueHooks {
    explicit ScopedQueueHooks(id<MTLCommandQueue> queue) {
        Class cls = object_getClass(queue);
        g_meth_cb = class_getInstanceMethod(cls, @selector(commandBuffer));
        g_meth_cb_desc = class_getInstanceMethod(
            cls, @selector(commandBufferWithDescriptor:));
        CHECK(g_meth_cb != nullptr && g_meth_cb_desc != nullptr);
        g_orig_cb = method_setImplementation(g_meth_cb, (IMP) hooked_cb);
        g_orig_cb_desc =
            method_setImplementation(g_meth_cb_desc, (IMP) hooked_cb_desc);
    }
    ~ScopedQueueHooks() {
        g_last_real_cb = nil;
        if (g_meth_cb && g_orig_cb)
            method_setImplementation(g_meth_cb, g_orig_cb);
        if (g_meth_cb_desc && g_orig_cb_desc)
            method_setImplementation(g_meth_cb_desc, g_orig_cb_desc);
    }
};

static void reset_hooks() {
    g_fault_plan.clear();
    g_capture_debug = false;
    g_used_descriptor = false;
    g_last_error_options = MTLCommandBufferErrorOptionNone;
    g_captured_encoder_labels.clear();
    g_committed_cbs = 0;
    g_last_real_cb = nil;
}

static void wait_last_real_cb() {
    CHECK(g_last_real_cb != nil);
    [g_last_real_cb waitUntilCompleted];
}

static void assert_healthy_compute(float bias) {
    Float x = dr::arange<Float>(64) + Float(bias);
    x.eval();
    float out[64] = {};
    jit_memcpy(JitBackend::Metal, out, x.data(), sizeof(out));
    for (int i = 0; i < 64; ++i)
        CHECK(out[i] == float(i) + bias);
}

// ============================================================================
//  Tests
// ============================================================================

// 1. Single failing CB detected on jit_sync_thread() + clean recovery
static void test_single_cb_sync_and_recovery() {
    printf("  [1] single-CB sync error + recovery\n");
    reset_hooks();

    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout,
        "Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)",
        535.2, false, false
    });

    Float a = dr::arange<Float>(1024) * Float(2.0f) + Float(1.0f);
    a.eval();

    bool threw = false;
    std::string msg;
    try {
        jit_sync_thread();
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    CHECK(threw);
    CHECK_CONTAINS(msg, "jit_sync_thread():");
    CHECK_CONTAINS(msg, "MTLCommandBufferErrorTimeout");
    CHECK_CONTAINS(msg, "code=2");
    CHECK_CONTAINS(msg, "535.2 ms");
    CHECK_CONTAINS(msg, "Impacting Interactivity");

    assert_healthy_compute(3.0f);
    g_tests_run++;
}

// 2. Multi-CB readback: CB #1 (compute) fails, CB #2 (host blit) succeeds
static void test_multi_cb_readback() {
    printf("  [2] multi-CB readback catches earlier compute abort\n");
    reset_hooks();

    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "Impacting Interactivity", 510.0,
        false, false
    });
    g_fault_plan.push_back(FaultSpec{});

    Float a = dr::arange<Float>(256) * Float(3.0f) + Float(5.0f);
    a.eval();

    float host[256] = {};
    bool threw = false;
    std::string msg;
    try {
        jit_memcpy(JitBackend::Metal, host, a.data(), sizeof(host));
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    CHECK(threw);
    CHECK_CONTAINS(msg, "MTLCommandBufferErrorTimeout");
    CHECK(g_committed_cbs == 2);

    assert_healthy_compute(7.0f);
    g_tests_run++;
}

// 3. Fail-fast on next jit_eval() preserves queued work for clean retry
static void test_fail_fast_eval_preserves_queue() {
    printf("  [3] fail-fast on subsequent eval preserves queued work\n");
    reset_hooks();

    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorInternal, "Command Buffer Failed", 0.0,
        false, false
    });
    g_fault_plan.push_back(FaultSpec{});

    Float a = dr::arange<Float>(128) + Float(1.0f);
    a.eval();
    wait_last_real_cb(); // deterministic wait (no sleep)
    CHECK(g_committed_cbs == 1);

    Float b = dr::arange<Float>(64) * Float(4.0f) + Float(2.0f);
    b.schedule();
    bool threw = false;
    std::string msg;
    try {
        jit_eval();
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    CHECK(threw);
    CHECK_CONTAINS(msg, "jit_eval():");
    CHECK_CONTAINS(msg, "MTLCommandBufferErrorInternal");
    CHECK_CONTAINS(msg, "code=1");
    CHECK(g_committed_cbs == 1); // CB #2 was never launched!

    // Retrying jit_eval() must still evaluate the preserved scheduled work b
    jit_eval();
    CHECK(g_committed_cbs == 2);
    float host[64] = {};
    jit_memcpy(JitBackend::Metal, host, b.data(), sizeof(host));
    for (int i = 0; i < 64; ++i)
        CHECK(host[i] == float(i) * 4.0f + 2.0f);

    g_tests_run++;
}

// 4. Multiple failing CBs: first error wins + count of additional failures
static void test_multiple_failing_cbs() {
    printf("  [4] multiple failing CBs: first error wins + count\n");
    reset_hooks();

    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "First timeout abort", 600.0,
        false, false
    });
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorAccessRevoked, "SubmissionsIgnored", 0.0,
        false, false
    });

    void *buf = jit_malloc(JitBackend::Metal, 1024);
    uint32_t zero = 0;
    jit_memset_async(JitBackend::Metal, buf, 256, 4, &zero);
    jit_flush_thread();
    jit_memset_async(JitBackend::Metal, buf, 256, 4, &zero);
    jit_flush_thread();
    jit_free(buf);
    CHECK(g_committed_cbs == 2);

    bool threw = false;
    std::string msg;
    try {
        jit_sync_thread();
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    CHECK(threw);
    CHECK_CONTAINS(msg, "MTLCommandBufferErrorTimeout");
    CHECK_CONTAINS(msg, "First timeout abort");
    CHECK_CONTAINS(msg, "+1 additional command buffer failure");

    assert_healthy_compute(13.0f);
    g_tests_run++;
}

// 5. JitFlag::LaunchBlocking: single launch, multi-group rollback, utility ops
static void test_launch_blocking() {
    printf("  [5] LaunchBlocking: single, multi-group rollback, utility ops\n");
    reset_hooks();

    jit_set_flag(JitFlag::LaunchBlocking, 1);

    // (a) Single kernel launch
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorPageFault, "GPU page fault", 12.5,
        false, false
    });
    bool threw = false;
    std::string msg;
    try {
        Float a = dr::arange<Float>(512) * Float(7.0f) - Float(2.0f);
        a.eval();
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    CHECK(threw);
    CHECK_CONTAINS(msg, "MTLCommandBufferErrorPageFault");
    CHECK_CONTAINS(msg, "code=3");
    CHECK_CONTAINS(msg, "12.5 ms");

    // (b) Multi-group eval (two sizes): group 1 succeeds, group 2 fails ->
    //     jitc_eval_rollback must free group 1's output without leaking.
    reset_hooks();
    g_fault_plan.push_back(FaultSpec{});
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "group-2 abort", 20.0, false, false
    });
    threw = false;
    msg.clear();
    try {
        Float g1 = dr::arange<Float>(256) + Float(1.0f);
        Float g2 = dr::arange<Float>(64) + Float(2.0f);
        g1.schedule();
        g2.schedule();
        jit_eval();
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    CHECK(threw);
    CHECK_CONTAINS(msg, "group-2 abort");
    CHECK(g_committed_cbs == 2);

    // (c) Utility kernel (multi-chunk block_reduce -> allocates temp dst)
    reset_hooks();
    Float big = dr::arange<Float>(8192);
    big.eval();
    Float reduced = dr::empty<Float>(1);
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "util-reduce abort", 5.0,
        false, false
    });
    threw = false;
    msg.clear();
    try {
        jit_block_reduce(JitBackend::Metal, VarType::Float32, ReduceOp::Add,
                         8192, 8192, big.data(), reduced.data());
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    jit_set_flag(JitFlag::LaunchBlocking, 0);
    CHECK(threw);
    CHECK_CONTAINS(msg, "util-reduce abort");

    assert_healthy_compute(17.0f);
    g_tests_run++;
}

// 6. JitFlag::Debug sets encoder execution status & labels (zero cost when off)
static void test_debug_encoder_status() {
    printf("  [6] JitFlag::Debug encoder execution status & labels\n");
    reset_hooks();

    g_capture_debug = true;
    Float warm = dr::arange<Float>(32) + Float(1.0f);
    warm.eval();
    jit_sync_thread();
    CHECK(!g_used_descriptor);
    CHECK(g_last_error_options == MTLCommandBufferErrorOptionNone);
    CHECK(g_captured_encoder_labels.empty());

    reset_hooks();
    g_capture_debug = true;
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "Impacting Interactivity", 750.0,
        true, false
    });

    jit_set_flag(JitFlag::Debug, 1);
    bool threw = false;
    std::string msg;
    try {
        Float a = dr::arange<Float>(777) * Float(1.5f) + Float(2.5f);
        a.eval();
        jit_sync_thread();
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    jit_set_flag(JitFlag::Debug, 0);

    CHECK(threw);
    CHECK(g_used_descriptor);
    CHECK((g_last_error_options &
           MTLCommandBufferErrorOptionEncoderExecutionStatus) != 0);
    CHECK(!g_captured_encoder_labels.empty());
    CHECK_CONTAINS(msg, "[encoders:");
    CHECK_CONTAINS(msg, "drjit_");
    CHECK_CONTAINS(msg, "(size=777)=Faulted");

    reset_hooks();
    assert_healthy_compute(19.0f);
    g_tests_run++;
}

// 7. Exception safety in jit_var_all / jit_var_any / jit_compress
static void test_reduction_and_compress_safety() {
    printf("  [7] jit_var_all / jit_var_any / jit_compress throw without leaks\n");
    reset_hooks();

    Mask m = dr::arange<Float>(256) < Float(128.0f);
    m.eval();
    jit_sync_thread();

    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "all abort", 10.0, false, false
    });
    bool threw = false;
    try { (void) jit_var_all(m.index()); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);

    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "any abort", 10.0, false, false
    });
    threw = false;
    try { (void) jit_var_any(m.index()); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);

    UIntM out = dr::empty<UIntM>(256);
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "compress abort", 10.0, false, false
    });
    threw = false;
    try {
        (void) jit_compress(JitBackend::Metal, (const uint8_t *) m.data(), 256,
                            (uint32_t *) out.data());
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);

    CHECK(jit_var_all(m.index()) == 0);
    CHECK(jit_var_any(m.index()) == 1);
    CHECK(jit_compress(JitBackend::Metal, (const uint8_t *) m.data(), 256,
                       (uint32_t *) out.data()) == 128);
    g_tests_run++;
}

// 8. Events (same-thread, cross-thread, non-signaling abort), sync_device,
//    and kernel_history after catch
static void test_events_sync_device_and_history() {
    printf("  [8] events (non-signaling + cross-thread), sync_device, history\n");
    reset_hooks();

    // (a) Same-thread wait on a CB that aborts WITHOUT signaling its event:
    //     must return immediately via waitUntilCompleted (no 1000 ms delay).
    JitEvent ev = jit_event_create(JitBackend::Metal, false);
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "non-signaling event abort", 25.0,
        false, /* skip_signal */ true
    });
    void *buf = jit_malloc(JitBackend::Metal, 256);
    uint32_t z = 0;
    jit_memset_async(JitBackend::Metal, buf, 64, 4, &z);
    jit_event_record(ev);
    jit_free(buf);

    auto t0 = std::chrono::steady_clock::now();
    bool threw = false;
    std::string msg;
    try {
        jit_event_wait(ev);
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
    CHECK(threw);
    CHECK_CONTAINS(msg, "jit_event_wait():");
    CHECK_CONTAINS(msg, "non-signaling event abort");
    CHECK(ms < 500); // Returned directly without hitting a 1 s timeout

    // Repeating jit_event_wait on the same failed event still reports its error
    threw = false;
    try { jit_event_wait(ev); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);
    jit_event_destroy(ev);

    // (b) Cross-thread wait on a non-signaling aborted CB
    reset_hooks();
    JitEvent ev2 = jit_event_create(JitBackend::Metal, false);
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "cross-thread event abort", 26.0,
        false, /* skip_signal */ true
    });
    buf = jit_malloc(JitBackend::Metal, 256);
    jit_memset_async(JitBackend::Metal, buf, 64, 4, &z);
    jit_event_record(ev2);
    jit_free(buf);

    bool cross_threw = false;
    std::string cross_msg;
    t0 = std::chrono::steady_clock::now();
    std::thread waiter([&]() {
        try {
            jit_event_wait(ev2);
        } catch (const std::runtime_error &e) {
            cross_threw = true;
            cross_msg = e.what();
        }
        jit_sync_thread();
    });
    waiter.join();
    ms = std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - t0)
             .count();
    jit_event_destroy(ev2);
    CHECK(cross_threw);
    CHECK_CONTAINS(cross_msg, "cross-thread event abort");
    CHECK(ms < 500);
    // Owner thread's own sync also sees the error
    threw = false;
    try { jit_sync_thread(); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);

    // (c) jit_sync_device catches a failed CB
    reset_hooks();
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "sync_device abort", 30.0,
        false, false
    });
    Float b = dr::arange<Float>(128) + Float(3.0f);
    b.eval();
    threw = false;
    msg.clear();
    try {
        jit_sync_device();
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    CHECK(threw);
    CHECK_CONTAINS(msg, "sync_device abort");

    // (d) kernel_history remains usable after catching an abort
    reset_hooks();
    jit_set_flag(JitFlag::KernelHistory, 1);
    uint64_t start = jit_kernel_history_begin();
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "history abort", 0.0, false, false
    });
    Float c = dr::arange<Float>(128) * Float(5.0f) + Float(1.0f);
    c.eval();
    threw = false;
    try { jit_sync_thread(); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);
    KernelHistory *h = jit_kernel_history_end(start);
    jit_set_flag(JitFlag::KernelHistory, 0);
    CHECK(jit_kernel_history_size(h) >= 1);
    (void) jit_kernel_history_query(h, 0, KernelHistoryField::ExecutionTime);
    jit_kernel_history_free(h);

    assert_healthy_compute(23.0f);
    g_tests_run++;
}

// 9. Frozen replay: entry fail-fast + mid-replay LaunchBlocking cleanup
static void test_freeze_replay() {
    printf("  [9] jit_freeze_replay fail-fast + mid-replay cleanup\n");
    reset_hooks();

    Float x0 = dr::arange<Float>(128);
    x0.eval();
    jit_sync_thread();

    uint32_t in_idx = x0.index();
    jit_freeze_start(JitBackend::Metal, &in_idx, 1);
    Float mid = x0 * Float(2.0f) + Float(1.0f);
    mid.eval();
    Float y0 = mid * Float(3.0f) - Float(4.0f);
    y0.eval();
    uint32_t out_idx = y0.index();
    Recording *rec = jit_freeze_stop(JitBackend::Metal, &out_idx, 1);
    CHECK(rec != nullptr);
    jit_sync_thread();

    Float x1 = dr::arange<Float>(128) + Float(10.0f);
    x1.eval();
    jit_sync_thread();
    uint32_t in1 = x1.index();
    uint32_t out1 = 0;

    // (a) Fail fast at entry of jit_freeze_replay
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "prior abort before replay", 15.0,
        false, false
    });
    {
        Float pre = dr::arange<Float>(64) + Float(1.0f);
        pre.eval();
    }
    wait_last_real_cb();
    CHECK(g_committed_cbs == 1);

    bool threw = false;
    std::string msg;
    try {
        jit_freeze_replay(rec, &in1, &out1);
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    CHECK(threw);
    CHECK_CONTAINS(msg, "jit_freeze_replay():");
    CHECK_CONTAINS(msg, "prior abort before replay");
    CHECK(g_committed_cbs == 1);

    // (b) Mid-replay throw on kernel #2 under LaunchBlocking
    reset_hooks();
    g_fault_plan.push_back(FaultSpec{});
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "mid-replay abort", 22.0,
        false, false
    });
    jit_set_flag(JitFlag::LaunchBlocking, 1);
    threw = false;
    msg.clear();
    try {
        jit_freeze_replay(rec, &in1, &out1);
    } catch (const std::runtime_error &e) {
        threw = true;
        msg = e.what();
    }
    jit_set_flag(JitFlag::LaunchBlocking, 0);
    CHECK(threw);
    CHECK_CONTAINS(msg, "mid-replay abort");
    CHECK(g_committed_cbs == 2);

    // (c) Recovery replay returns exact values
    reset_hooks();
    out1 = 0;
    jit_freeze_replay(rec, &in1, &out1);
    Float y1 = Float::steal(out1);
    float host[128] = {};
    jit_memcpy(JitBackend::Metal, host, y1.data(), sizeof(host));
    for (int i = 0; i < 128; ++i)
        CHECK(host[i] == ((float(i) + 10.0f) * 2.0f + 1.0f) * 3.0f - 4.0f);

    jit_freeze_destroy(rec);
    g_tests_run++;
}

// 10. Thread-exit destructor + full shutdown warn cleanly with zero leaks
static void test_teardown_warns_and_no_leaks() {
    printf("  [10] thread-exit + shutdown warnings and zero leak warnings\n");
    reset_hooks();
    (void) take_warn_logs();

    // (a) Worker thread exits with an unconsumed failed CB; jit_shutdown(1)
    //     destroys its MetalThreadState, warning cleanly with zero leaks.
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "thread-exit abort", 11.0,
        false, false
    });
    std::thread worker([]() {
        Float w = dr::arange<Float>(64) + Float(5.0f);
        w.eval();
    });
    worker.join();

    // (b) Light shutdown verifies worker warning + zero leaks from tests 1-11
    jit_shutdown(/* light */ 1);
    bool saw_thread_warn = false;
    for (const std::string &w : take_warn_logs()) {
        if (w.find("thread-exit abort") != std::string::npos)
            saw_thread_warn = true;
        if (w.find("leaked") != std::string::npos) {
            fprintf(stderr, "FAIL: unexpected leak warning: %s\n", w.c_str());
            std::abort();
        }
    }
    CHECK(saw_thread_warn);

    // (c) Full shutdown with unconsumed error warns cleanly with zero leaks
    jit_init(1u << (uint32_t) JitBackend::Metal);
    reset_hooks();
    g_fault_plan.push_back(FaultSpec{
        true, MTLCommandBufferErrorTimeout, "teardown abort", 40.0,
        false, false
    });
    {
        Float d = dr::arange<Float>(64) + Float(9.0f);
        d.eval();
    }
    jit_shutdown(/* light */ 0);

    bool saw_teardown_warn = false;
    for (const std::string &w : take_warn_logs()) {
        if (w.find("teardown abort") != std::string::npos)
            saw_teardown_warn = true;
        if (w.find("leaked") != std::string::npos) {
            fprintf(stderr, "FAIL: unexpected leak warning on teardown: %s\n",
                    w.c_str());
            std::abort();
        }
    }
    CHECK(saw_teardown_warn);
    g_tests_run++;
}

int main() {
    @autoreleasepool {
        jit_set_log_level_stderr(LogLevel::Error);
        jit_set_log_level_callback(LogLevel::Warn, test_log_callback);
        jit_init(1u << (uint32_t) JitBackend::Metal);

        id<MTLCommandQueue> queue =
            (__bridge id<MTLCommandQueue>) jit_metal_command_queue();
        CHECK(queue != nil);
        ScopedQueueHooks hooks(queue);

        printf("Running Metal error-detection tests:\n");
        test_single_cb_sync_and_recovery();
        test_multi_cb_readback();
        test_fail_fast_eval_preserves_queue();
        test_multiple_failing_cbs();
        test_launch_blocking();
        test_debug_encoder_status();
        test_reduction_and_compress_safety();
        test_events_sync_device_and_history();
        test_freeze_replay();
        test_teardown_warns_and_no_leaks();

        printf("All %d Metal error-detection tests passed!\n", g_tests_run);
    }
    return 0;
}
