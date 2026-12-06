#include "gpu/stream.h"

#include "gpu/cuda_check.h"

#include <atomic>
#include <utility>
#include <vector>

namespace am::gpu {

Result<Stream> Stream::create(int device) {
    AM_CHECK(detail::init());
    detail::DeviceGuard guard(device);
    cudaStream_t s = nullptr;
    // Non-blocking: no implicit ordering with the legacy default stream.
    AM_CUDA_TRY(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    return Stream(s, device);
}

Stream::Stream(Stream&& other) noexcept
    : stream_(std::exchange(other.stream_, nullptr)), device_(std::exchange(other.device_, -1)) {}

Stream& Stream::operator=(Stream&& other) noexcept {
    std::swap(stream_, other.stream_);
    std::swap(device_, other.device_);
    return *this;
}

Stream::~Stream() {
    if (stream_ != nullptr) {
        detail::DeviceGuard guard(device_);
        AM_CUDA(cudaStreamDestroy(stream_));
        stream_ = nullptr;
    }
}

void Stream::sync() const {
    AM_CUDA(cudaStreamSynchronize(stream_));
}

void sync_stream(cudaStream_t stream) {
    AM_CUDA(cudaStreamSynchronize(stream));
}

Result<Event> Event::create(int device, bool timing) {
    AM_CHECK(detail::init());
    detail::DeviceGuard guard(device);
    cudaEvent_t e = nullptr;
    AM_CUDA_TRY(cudaEventCreateWithFlags(&e, timing ? cudaEventDefault : cudaEventDisableTiming));
    return Event(e, device);
}

Event::Event(Event&& other) noexcept
    : event_(std::exchange(other.event_, nullptr)), device_(std::exchange(other.device_, -1)) {}

Event& Event::operator=(Event&& other) noexcept {
    std::swap(event_, other.event_);
    std::swap(device_, other.device_);
    return *this;
}

Event::~Event() {
    if (event_ != nullptr) {
        detail::DeviceGuard guard(device_);
        AM_CUDA(cudaEventDestroy(event_));
        event_ = nullptr;
    }
}

void Event::record(const Stream& stream) {
    record(stream.get());
}

void Event::record(cudaStream_t stream) {
    AM_CUDA(cudaEventRecord(event_, stream));
}

void Event::make_wait(const Stream& stream) const {
    make_wait(stream.get());
}

void Event::make_wait(cudaStream_t stream) const {
    AM_CUDA(cudaStreamWaitEvent(stream, event_, 0));
}

bool Event::done() const {
    cudaError_t err = cudaEventQuery(event_);
    if (err == cudaErrorNotReady)
        return false;
    AM_CUDA(err);
    return true;
}

void Event::sync() const {
    AM_CUDA(cudaEventSynchronize(event_));
}

float Event::elapsed_ms_since(const Event& start) const {
    float ms = 0;
    AM_CUDA(cudaEventElapsedTime(&ms, start.event_, event_));
    return ms;
}

namespace {

// A captured doorbell op: its node and a copy of its parameters, patched at every launch.
struct MemopNode {
    CUgraphNode node = nullptr;
    CUcontext ctx = nullptr;
    unsigned flags = 0;
    std::vector<CUstreamBatchMemOpParams> ops;
};

std::atomic<uint64_t> g_captures{0};

} // namespace

struct Graph::Impl {
    cudaGraph_t graph = nullptr; // kept alive: the memop node handles belong to it
    cudaGraphExec_t exec = nullptr;
    std::vector<MemopNode> memops;

    ~Impl() {
        if (exec != nullptr)
            AM_CUDA(cudaGraphExecDestroy(exec));
        if (graph != nullptr)
            AM_CUDA(cudaGraphDestroy(graph));
    }
};

Graph::Graph(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Graph::Graph(Graph&&) noexcept = default;
Graph& Graph::operator=(Graph&&) noexcept = default;
Graph::~Graph() = default;

void Graph::begin_capture(const Stream& stream) {
    AM_CUDA(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
    g_captures.fetch_add(1, std::memory_order_relaxed);
}

uint64_t Graph::capture_count() {
    return g_captures.load(std::memory_order_relaxed);
}

Result<Graph> Graph::end_capture(const Stream& stream) {
    auto impl = std::make_unique<Impl>();
    AM_CUDA_TRY(cudaStreamEndCapture(stream.get(), &impl->graph));

    size_t count = 0;
    AM_CUDA_TRY(cudaGraphGetNodes(impl->graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    AM_CUDA_TRY(cudaGraphGetNodes(impl->graph, nodes.data(), &count));
    for (CUgraphNode node : nodes) {
        CUgraphNodeType type{};
        AM_CUDA_TRY(cuGraphNodeGetType(node, &type));
        // Doorbell ops inside a child or conditional graph would not be patched at launch.
        if (type == CU_GRAPH_NODE_TYPE_GRAPH || type == CU_GRAPH_NODE_TYPE_CONDITIONAL)
            return make_error("Graph::end_capture: child-graph and conditional nodes are not supported");
        if (type != CU_GRAPH_NODE_TYPE_BATCH_MEM_OP)
            continue;
        CUDA_BATCH_MEM_OP_NODE_PARAMS params{};
        AM_CUDA_TRY(cuGraphBatchMemOpNodeGetParams(node, &params));
        impl->memops.push_back({node, params.ctx, params.flags, {params.paramArray, params.paramArray + params.count}});
    }

    AM_CUDA_TRY(cudaGraphInstantiate(&impl->exec, impl->graph, 0));
    AM_CUDA_TRY(cudaGraphUpload(impl->exec, stream.get()));
    return Graph(std::move(impl));
}

void Graph::launch(const Stream& stream, uint64_t step_seq) {
    // Values baked in at capture break on the second replay (measured), so every doorbell op gets this step's value.
    for (MemopNode& m : impl_->memops) {
        for (CUstreamBatchMemOpParams& op : m.ops) {
            if (op.operation == CU_STREAM_MEM_OP_WAIT_VALUE_64)
                op.waitValue.value64 = step_seq;
            else if (op.operation == CU_STREAM_MEM_OP_WRITE_VALUE_64)
                op.writeValue.value64 = step_seq;
        }
        CUDA_BATCH_MEM_OP_NODE_PARAMS params{m.ctx, unsigned(m.ops.size()), m.ops.data(), m.flags};
        AM_CUDA(cuGraphExecBatchMemOpNodeSetParams(impl_->exec, m.node, &params));
    }
    AM_CUDA(cudaGraphLaunch(impl_->exec, stream.get()));
}

} // namespace am::gpu
