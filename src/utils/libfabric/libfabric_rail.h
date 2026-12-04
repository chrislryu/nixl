/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_RAIL_H
#define NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_RAIL_H

#include <vector>
#include <deque>
#include <limits>
#include <map>
#include <string>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <atomic>
#include <thread>
#include <ostream>
#include <cstddef>

#include "nixl.h"
#include "backend/backend_aux.h"
#include "libfabric/libfabric_common.h"
#include "libfabric/libfabric_cuda_dmabuf.h"

// Forward declarations
class nixlLibfabricConnection;

/**
 * @brief Owner of the data requests (WRITE, READ) of one transfer, told when they complete.
 *
 * Each data request points to the sink of its transfer. The rail counts the successful
 * completions of one CQ read per run of requests with the same sink and reports each run with
 * one complete_requests() call. A request that fails is reported on its own, with its error.
 * A request is released before its completion is reported, and the rail does not touch the
 * sink after the call: once the call completes the transfer, the owner may destroy the sink.
 */
class nixlLibfabricCompletionSink {
public:
    /** Count count requests of this sink as completed with status. */
    virtual void
    complete_requests(size_t count, nixl_status_t status) = 0;

protected:
    ~nixlLibfabricCompletionSink() = default;
};

/**
 * @brief Request structure for libfabric operations
 *
 * Every operation passes &ctx as its libfabric context, and a completion maps op_context back to
 * the request with a plain cast (nixlLibfabricRail::findRequestFromContext()). ctx must therefore
 * stay the first member; the static_assert after the struct enforces it.
 *
 * A control request (SEND, RECV) reports its completion through completion_callback, a data
 * request (WRITE, READ) through completion_sink.
 */
struct nixlLibfabricReq {
    fi_context ctx; ///< Libfabric context for operation tracking; must stay the first member
    size_t rail_id; ///< Rail ID that owns this request
    size_t pool_index; ///< Index in the pool for deque compatibility
    uint32_t xfer_id; ///< Pre-assigned globally unique transfer ID
    void *buffer; ///< Pre-assigned buffer for CONTROL operations, nullptr for DATA
    struct fid_mr *mr; ///< Pre-assigned memory registration for CONTROL, nullptr for DATA
    size_t buffer_size; ///< Pre-assigned buffer size for CONTROL (2KB), 0 for DATA

    enum OpType { WRITE, READ, SEND, RECV } operation_type; ///< Operation type (pre-assigned)

    bool in_use; ///< Pool management flag
    size_t chunk_offset; ///< Chunk offset for DATA requests
    size_t chunk_size; ///< Chunk size for DATA requests
    std::function<void(nixl_status_t)> completion_callback; ///< Completion callback (control)
    nixlLibfabricCompletionSink *completion_sink; ///< Completion sink (data), or nullptr
    void *local_addr; ///< Local memory address for transfers
    uint64_t remote_addr; ///< Remote memory address for transfers
    struct fid_mr *local_mr; ///< Local memory registration for transfers
    uint64_t remote_key; ///< Remote access key for transfers

    /** Default constructor initializing all fields */
    nixlLibfabricReq()
        : rail_id(0),
          pool_index(0),
          xfer_id(0),
          buffer(nullptr),
          mr(nullptr),
          buffer_size(0),
          operation_type(SEND),
          in_use(false),
          chunk_offset(0),
          chunk_size(0),
          completion_sink(nullptr),
          local_addr(nullptr),
          remote_addr(0),
          local_mr(nullptr),
          remote_key(0) {
        memset(&ctx, 0, sizeof(fi_context));
    }
};

// The std::function member makes nixlLibfabricReq non-standard-layout, where offsetof is only
// conditionally supported. GCC and Clang support it for classes without virtual bases but warn,
// so the warning is suppressed for this check alone.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
static_assert(offsetof(nixlLibfabricReq, ctx) == 0,
              "ctx must be the first member of nixlLibfabricReq: completions cast op_context "
              "back to the request");
#pragma GCC diagnostic pop

/**
 * @brief Thread-safe request pool with O(1) allocation/release
 *
 * With the progress thread on, the posting thread allocates every data request and the progress
 * thread releases it, so the pool has two sides that each take their own lock:
 *  - Allocate side: free_indices_, guarded by pool_mutex_. allocateReq() pops from it.
 *  - Release side: released_indices_, guarded by release_mutex_. release() pushes to it.
 * When free_indices_ runs dry, allocateReq() swaps the two lists under release_mutex_, an O(1)
 * exchange of the vectors' buffers that takes every index released since the last swap. It
 * expands the pool only when both lists are empty, that is when every request is in use. Both
 * lists are reserved for every request of the pool, so a push or pop never allocates under a
 * lock. Only an expansion allocates, and it reserves both lists again.
 *
 * Lock order: pool_mutex_, then release_mutex_. allocateReq() (for the swap and an expansion) and
 * the getters take both, in that order. release() takes release_mutex_ alone and never calls
 * back into the allocate side.
 *
 * A request's in_use flag and fields are written by allocateReq() under pool_mutex_ and by
 * release() under release_mutex_, so neither lock alone orders the two writers. The request's
 * path does: it reaches the thread that releases it only after its allocation (through the post
 * ring's release and acquire, the endpoint lock, or on the allocating thread itself), and its
 * index returns to allocateReq() only through the swap, after the release that pushed it has
 * dropped release_mutex_. Each allocation therefore happens before the release of the request,
 * and each release before its next allocation. Two releases of one request are ordered by
 * release_mutex_, and the second finds in_use false and is ignored.
 */
class RequestPool {
public:
    /** Initialize request pool with specified size */
    RequestPool(size_t pool_size, size_t rail_id);

    /** Virtual destructor for proper cleanup */
    virtual ~RequestPool() = default;

    /** Release request back to the pool */
    virtual void
    release(nixlLibfabricReq *req) const;

    /** Get count of currently active requests */
    size_t
    getActiveRequestCount() const;

    /** Get pool utilization as percentage (0-100) */
    size_t
    getPoolUtilization() const;

    /** Waits on the pool's locks so far (see nixlLibfabricSpinLock::waitStats()) */
    nixlLibfabricSpinLock::WaitStats
    lockWaitStats() const;

    /** Expand pool by doubling its size - virtual method for subclass implementation. Called by
     *  allocateReq() with pool_mutex_ held. */
    virtual nixl_status_t
    expandPool() = 0;

protected:
    /** Common allocation logic shared by both pool types */
    nixlLibfabricReq *
    allocateReq(uint32_t req_id);

public:
    // Non-copyable and non-movable since we use unique_ptr for management
    RequestPool(const RequestPool &) = delete;
    RequestPool &
    operator=(const RequestPool &) = delete;
    RequestPool(RequestPool &&) = delete;
    RequestPool &
    operator=(RequestPool &&) = delete;

protected:
    /** Add pool_size requests to the pool. Called by the constructor, and by expandPool() with
     *  pool_mutex_ held; takes release_mutex_. */
    void
    initializeBasePool(size_t pool_size);

    // Grows only in expandPool(), under pool_mutex_, and is indexed only under pool_mutex_ or
    // before the pool is shared. std::deque keeps references to its elements valid when it
    // grows, so release() and the completion path use their request pointers without
    // pool_mutex_ and never touch the deque itself.
    mutable std::deque<nixlLibfabricReq> requests_; ///< Expandable request pool
    size_t rail_id_; ///< Rail ID for this pool
    size_t initial_pool_size_; ///< Original pool size for expansion calculations

    // requests_.size(), for release()'s bounds check: release() does not hold pool_mutex_, under
    // which an expansion changes requests_.size(). Written only by initializeBasePool().
    std::atomic<size_t> capacity_{0};

    // Allocate side, on its own cache line so that the release side does not share it. Both locks
    // are spin locks: a holder only moves an index or swaps two vectors and resets a few fields,
    // so their waiters spin before they sleep, where a mutex's waiters sleep in the kernel at
    // once. expandPool() also runs under pool_mutex_ (see allocateReq()). Nothing under either
    // lock calls back into a pool.
    alignas(64) mutable nixlLibfabricSpinLock pool_mutex_;
    std::vector<size_t> free_indices_; ///< Available request indices (pool_mutex_)

    // Release side
    alignas(64) mutable nixlLibfabricSpinLock release_mutex_;
    mutable std::vector<size_t> released_indices_; ///< Indices released since the last swap
};

/** Buffer chunk structure for control request pool */
struct BufferChunk {
    void *buffer; ///< Buffer memory
    size_t size; ///< Buffer size
    struct fid_mr *mr; ///< Memory registration for this chunk
};

/** Control request pool with pre-allocated buffers for SEND/RECV operations */
class ControlRequestPool : public RequestPool {
public:
    /** Initialize control request pool */
    ControlRequestPool(size_t pool_size, size_t rail_id);

    /** Destructor with explicit cleanup */
    ~ControlRequestPool();

    // Non-copyable and non-movable since we use unique_ptr for management
    ControlRequestPool(const ControlRequestPool &) = delete;
    ControlRequestPool &
    operator=(const ControlRequestPool &) = delete;
    ControlRequestPool(ControlRequestPool &&) = delete;
    ControlRequestPool &
    operator=(ControlRequestPool &&) = delete;

    /** Initialize pool with buffers */
    nixl_status_t
    initialize(struct fid_domain *domain);

    /** Allocate control request with size validation */
    nixlLibfabricReq *
    allocate(size_t needed_size, uint32_t req_id);

    /** Expand pool by adding new buffer chunk - implements pure virtual */
    nixl_status_t
    expandPool() override;

    /** Explicit cleanup method for proper resource ordering */
    void
    cleanup();

private:
    /** Create new buffer chunk and register with libfabric */
    nixl_status_t
    createBufferChunk(size_t chunk_size, BufferChunk &chunk);

    std::vector<BufferChunk> buffer_chunks_; ///< Multiple buffer chunks for expansion
    struct fid_domain *domain_; ///< Domain for MR registration (stored during init)
    size_t chunk_size_; ///< Size of each buffer chunk
};

/** Lightweight data request pool for WRITE/READ operations */
class DataRequestPool : public RequestPool {
public:
    /** Initialize data request pool */
    DataRequestPool(size_t pool_size, size_t rail_id);

    /** Default destructor (no special cleanup needed) */
    ~DataRequestPool() = default;

    // Non-copyable and non-movable since we use unique_ptr for management
    DataRequestPool(const DataRequestPool &) = delete;
    DataRequestPool &
    operator=(const DataRequestPool &) = delete;
    DataRequestPool(DataRequestPool &&) = delete;
    DataRequestPool &
    operator=(DataRequestPool &&) = delete;

    /** Initialize pool */
    nixl_status_t
    initialize();

    /** Allocate data request for specified operation type */
    nixlLibfabricReq *
    allocate(nixlLibfabricReq::OpType op_type, uint32_t req_id);

    /** Expand pool by doubling request count - implements pure virtual */
    nixl_status_t
    expandPool() override;
};


/** Connection state tracking for multi-rail connections */
enum class ConnectionState {
    DISCONNECTED, ///< No connection attempt made, initial state
    CONNECTED ///< Ready for data transfers.
};

// Stream operator for ConnectionState to enable logging
inline std::ostream &
operator<<(std::ostream &os, const ConnectionState &state) {
    switch (state) {
    case ConnectionState::DISCONNECTED:
        return os << "DISCONNECTED";
    case ConnectionState::CONNECTED:
        return os << "CONNECTED";
    default:
        return os << "UNKNOWN";
    }
}

/**
 * @brief Lock-free, and mostly wait-free, Multi-Producer Single-Consumer ring buffer.
 * Multiple producer threads (postXfer) push concurrently.
 * Single consumer (progress thread) pops and posts.
 * Uses fetch-add on head for multi-producer safety and freedom to execute in parallel.
 * pushBatch() reserves the slots of several items with one fetch-add.
 * Every push writes head's cache line, so the consumer keeps its own copy of head and loads head
 * again only once it has consumed every slot up to that copy, not on every pop.
 */
template<typename T> class MpscRing {
public:
    MpscRing()
        : head_(0),
          tail_(0),
          cached_head_(0),
          capacity_(0),
          ring_(nullptr),
          committed_(nullptr) {}

    MpscRing(const MpscRing &) = delete;
    MpscRing(MpscRing &&) = delete;

    MpscRing &
    operator=(const MpscRing &) = delete;

    ~MpscRing() {
        destroy();
    }

    bool
    initialize(size_t capacity) {
        if (capacity == 0) {
            NIXL_ERROR << "Invalid ring buffer zero size";
            return false;
        }
        if (ring_ != nullptr) {
            NIXL_WARN << "Ring buffer already initialized, request to initialize ignored";
            return true;
        }
        if (committed_ != nullptr) {
            // this should never happen
            NIXL_ERROR << "Ring buffer in invalid state";
            return false;
        }
        ring_ = new (std::nothrow) T[capacity];
        if (ring_ == nullptr) {
            NIXL_ERROR << "Failed to allocate ring buffer of size " << capacity;
            return false;
        }
        committed_ = new (std::nothrow) std::atomic<bool>[capacity];
        if (committed_ == nullptr) {
            NIXL_ERROR << "Failed to allocated ring buffer committed array of size " << capacity;
            delete[] ring_;
            ring_ = nullptr;
            return false;
        }
        for (size_t i = 0; i < capacity; ++i) {
            committed_[i].store(false, std::memory_order_relaxed);
        }
        capacity_ = capacity;
        // Start empty, with the consumer's copy of head equal to head
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
        cached_head_ = 0;
        return true;
    }

    void
    destroy() {
        if (ring_ != nullptr) {
            delete[] ring_;
            ring_ = nullptr;
        }
        if (committed_ != nullptr) {
            delete[] committed_;
            committed_ = nullptr;
        }
        capacity_ = 0;
        head_ = 0;
        tail_ = 0;
        cached_head_ = 0;
    }

    void
    push(const T &item) {
        // NOTE: although this is a blocking call, as long as there is enough room in the ring
        // buffer, this is WAIT-FREE (as opposed to any other CAS-based solution)

        // grab a unique slot among all concurrent writers
        size_t absHead = head_.fetch_add(1, std::memory_order_relaxed);
        size_t absTail = tail_.load(std::memory_order_acquire);

        // wait until reader catches up
        // NOTE: capacity should be matched with expected insert load and reader's capability to
        // handle requests (should be large enough to handle the largest expected burst)
        while (absHead - absTail >= capacity_) {
            std::this_thread::yield();
            absTail = tail_.load(std::memory_order_acquire);
            // NOTE: we may add here some counters for reporting a full ring buffer
        }

        // head slot is now reserved for us
        size_t head = absHead % capacity_;
        ring_[head] = item;
        // Signal that this slot is written (use a separate committed array)
        committed_[head].store(true, std::memory_order_release);
    }

    /**
     * @brief Push n items, in order, into n consecutive slots reserved with one fetch-add.
     *
     * Costs one fetch-add on head and, when the ring has room for all n, one load of tail,
     * where n calls to push() cost n of each. No other producer's item lands between the n.
     * Each slot is written as soon as the consumer has freed it, as push() does for its one
     * slot. Slot i of the batch needs only the consumer to be past slot i - capacity, and every
     * slot before it is an earlier producer's or already written, so n may exceed the free
     * space and even the capacity: the consumer pops the first slots while the last ones wait.
     */
    void
    pushBatch(const T *items, size_t n) {
        if (n == 0) {
            return;
        }
        size_t absHead = head_.fetch_add(n, std::memory_order_relaxed);
        size_t absTail = tail_.load(std::memory_order_acquire);
        for (size_t i = 0; i < n; ++i) {
            const size_t absSlot = absHead + i;
            while (absSlot - absTail >= capacity_) {
                std::this_thread::yield();
                absTail = tail_.load(std::memory_order_acquire);
            }
            const size_t slot = absSlot % capacity_;
            ring_[slot] = items[i];
            committed_[slot].store(true, std::memory_order_release);
        }
    }

    bool
    pop(T &item) {
        size_t absTail = tail_.load(std::memory_order_relaxed);
        if (absTail == cached_head_) {
            // Every slot up to the copy of head is consumed, so load head again. Store the copy
            // only when head has moved: polling an empty ring then writes nothing to the line
            // that producers read tail from.
            size_t absHead = head_.load(std::memory_order_acquire);
            if (absTail == absHead) {
                return false;
            }
            cached_head_ = absHead;
        }
        // The copy of head only lags head, so this slot is reserved. Its committed flag still
        // tells whether the producer has written it.
        size_t tail = absTail % capacity_;
        // Wait for the slot to be committed (producer might still be writing)
        // NOTE: we can actually peek entries ahead if head > tail + 1, but that would require
        // skipping them later, so we need a third state for committed array, for now this
        // optimization is not implemented, unless we see reader having difficulties
        if (!committed_[tail].load(std::memory_order_acquire)) {
            // item is not ready, so back-off
            return false;
        }
        item = ring_[tail];
        committed_[tail].store(false, std::memory_order_relaxed);
        tail_.store((absTail + 1), std::memory_order_release);
        return true;
    }

    bool
    empty() const {
        // NOTE: we don't care about order here, as long as both head and tail are loaded by the
        // time we compare them. This reads head itself, not the consumer's copy, so any thread
        // may call it.
        size_t absTail = tail_.load(std::memory_order_relaxed);
        size_t absHead = head_.load(std::memory_order_relaxed);

        // NOTE: if reader is busy reading last committed entry and has not advanced yet the tail
        // pointer, we still consider this as not-empty
        return (absTail == absHead);
    }

private:
    alignas(64) std::atomic<size_t> head_;
    alignas(64) std::atomic<size_t> tail_;
    // The consumer's copy of head_, on the line of tail_, which only the consumer writes. It is
    // always a value head_ has had, so it never runs ahead of head_.
    size_t cached_head_;
    size_t capacity_;
    T *ring_;
    std::atomic<bool> *committed_;
};

/**
 * @brief Queued post request for PT-owns-endpoint model
 * Main thread enqueues; progress thread dequeues and posts.
 */
struct nixlLibfabricPostRequest {
    enum post_type { WRITE, READ, SEND } type;

    void *local_addr;
    size_t length;
    void *local_desc;
    uint64_t immediate_data; // WRITE only
    fi_addr_t dest_addr;
    uint64_t remote_addr;
    uint64_t remote_key;
    nixlLibfabricReq *req;
    uint64_t fi_flags;
    int device_id; // CUDA device ordinal for cudaSetDevice in PT
    bool is_cuda_vram;
};

/** Individual libfabric rail managing fabric, domain, endpoint, CQ, and AV */
class nixlLibfabricRail {
public:
    uint16_t rail_id; ///< Unique rail identifier
    std::string device_name; ///< EFA device name for this rail
    std::string provider_name; ///< Provider name (e.g., "efa", "efa-direct")
    char ep_name[LF_EP_NAME_MAX_LEN]; ///< Endpoint name for connection setup
    struct fid_ep *endpoint; ///< Libfabric endpoint handle

    /** Initialize libfabric rail with all resources */
    nixlLibfabricRail(const std::string &device,
                      const std::string &provider,
                      uint16_t id,
                      enum fi_hmem_iface runtime);

    /** Destroy rail and cleanup all libfabric resources */
    ~nixlLibfabricRail();

    // Non-copyable and non-movable since we use unique_ptr for management
    nixlLibfabricRail(const nixlLibfabricRail &) = delete;
    nixlLibfabricRail &
    operator=(const nixlLibfabricRail &) = delete;
    nixlLibfabricRail(nixlLibfabricRail &&) = delete;
    nixlLibfabricRail &
    operator=(nixlLibfabricRail &&) = delete;

    /** Explicit cleanup method for proper resource ordering */
    void
    cleanup();

    /** Validate that rail is properly initialized */
    bool
    isProperlyInitialized() const;

    // Memory registration methods
    /** Register memory buffer with libfabric.
     *  The rail registers the region with FI_MR_DMABUF when dmabuf carries an fd and
     *  canRegisterWithDmabuf() holds for this registration, and by virtual address
     *  otherwise. A FI_MR_DMABUF registration that fails retries by virtual address. */
    nixl_status_t
    registerMemory(void *buffer,
                   size_t length,
                   nixl_mem_t mem_type,
                   int device_id,
                   enum fi_hmem_iface iface,
                   struct fid_mr **mr_out,
                   uint64_t *key_out,
                   const LibfabricUtils::CudaDmabufExport *dmabuf = nullptr) const;

    /** Check if this rail can register CUDA device memory with a caller-exported dmabuf fd.
     *  The rail qualifies when its provider is EFA with FI_HMEM support and its fabric
     *  carries libfabric API 1.20 or newer, the version at which the provider accepts
     *  FI_MR_DMABUF. A caller exports an fd only for a rail that reports true. */
    bool
    canRegisterWithDmabuf(nixl_mem_t mem_type, enum fi_hmem_iface iface) const;

    /** Deregister memory from libfabric */
    nixl_status_t
    deregisterMemory(struct fid_mr *mr) const;

    /** Sentinel for "no agent is mapped to this fi_addr". */
    static constexpr uint32_t kUnknownAgentIdx = std::numeric_limits<uint32_t>::max();

    // Address vector management methods
    /** Insert remote endpoint address into address vector, and map it to agent_idx */
    nixl_status_t
    insertAddress(const void *addr, uint32_t agent_idx, fi_addr_t *fi_addr_out) const;

    /** Remove address from address vector, and drop its source-address mapping */
    nixl_status_t
    removeAddress(fi_addr_t fi_addr) const;

    /** Resolve a fi_cq_readfrom() source address to a local agent index. Returns
     *  kUnknownAgentIdx if it is FI_ADDR_NOTAVAIL or unmapped; callers must then drop it. */
    [[nodiscard]] uint32_t
    resolveSourceAddress(fi_addr_t src_addr) const;

    // Memory descriptor helper methods
    /** Get libfabric memory descriptor for MR */
    void *
    getMemoryDescriptor(struct fid_mr *mr) const;

    /** Get remote access key for MR */
    uint64_t
    getMemoryKey(struct fid_mr *mr) const;

    // Libfabric operation wrappers
    /** Post receive operation */
    nixl_status_t
    postRecv(nixlLibfabricReq *req) const;

    /** Post send operation with immediate data */
    nixl_status_t
    postSend(uint64_t immediate_data, fi_addr_t dest_addr, nixlLibfabricReq *req);

    /** Post RDMA write operation with immediate data */
    nixl_status_t
    postWrite(const void *local_buffer,
              size_t length,
              void *local_desc,
              uint64_t immediate_data,
              fi_addr_t dest_addr,
              uint64_t remote_addr,
              uint64_t remote_key,
              nixlLibfabricReq *req,
              uint64_t fi_flags = 0);

    /** Post RDMA read operation */
    nixl_status_t
    postRead(void *local_buffer,
             size_t length,
             void *local_desc,
             fi_addr_t dest_addr,
             uint64_t remote_addr,
             uint64_t remote_key,
             nixlLibfabricReq *req);

    /** Process completion queue with batching support */
    nixl_status_t
    progressCompletionQueue();

    /** Enqueue a post request for the progress thread to execute */
    void
    enqueuePost(const nixlLibfabricPostRequest &req);

    /** Enqueue count post requests, in order, with one reservation in the post ring */
    void
    enqueuePosts(const nixlLibfabricPostRequest *reqs, size_t count);

    /** Drain pending posts (called by progress thread) */
    nixl_status_t
    drainPostQueue();

    // Callback registration methods
    /** Set callback for notification message processing.
     *  Signature: (serialized_notif, sender_agent_idx_in_our_table).
     *  sender_agent_idx is the sender's local index in our agent_names_ table,
     *  resolved from the completion's source address via resolveSourceAddress(). */
    void
    setNotificationCallback(std::function<void(const std::string &, uint32_t)> callback);

    /** Set callback for handshake-message processing.
     *  Called with the serialized handshake payload on receipt of a
     *  NIXL_LIBFABRIC_MSG_HANDSHAKE control message. */
    void
    setHandshakeCallback(std::function<void(const std::string &)> callback);

    /**
     * @brief Enable or disable a progress thread that handles CQ draining.
     *
     * @param enabled  true to enable progress-thread CQ draining,
     *                 false to disable it.
     */
    void
    setProgressThreadEnabled(bool enabled);

    /** Claim this rail for one progress thread; false if another thread has it */
    bool
    tryBeginProgress() {
        return !progress_busy_.exchange(true, std::memory_order_acquire);
    }

    void
    endProgress() {
        progress_busy_.store(false, std::memory_order_release);
    }

    /** Check if progress thread is enabled for this rail */
    bool
    isProgressThreadEnabled() const {
        return progress_thread_enabled_;
    }

    /**
     * @brief Choose how drainPostQueue() takes the endpoint lock.
     *
     * Set before the progress thread starts. With enabled, it keeps the lock from a post with
     * FI_MORE to the next post, so an FI_MORE group of posts takes it once (see ep_mutex_).
     * With enabled false it takes the lock for every post.
     */
    void
    setGroupEpLock(bool enabled);

    /** No VRAM is registered on this rail */
    static constexpr int VRAM_DEVICE_NONE = -1;

    /**
     * @brief Count a live VRAM registration on CUDA device device_id on this rail.
     *
     * Remote peers target this rail's endpoint for RMA into the buffers registered on it. With
     * the shm peer provider, CUDA IPC copies for that RMA run in this process, inside CQ progress,
     * on the CUDA device that is current on the calling thread. The rail tracks which devices
     * its VRAM lives on so that progress can make the right one current (see getVramDevice()).
     */
    void
    addVramDevice(int device_id);

    /** @brief Undo addVramDevice() when that registration is removed. */
    void
    removeVramDevice(int device_id);

    /**
     * @brief CUDA device to make current for this rail's CQ progress, or VRAM_DEVICE_NONE.
     *
     * The device with the most live VRAM registrations on this rail, the lower device id on a
     * tie. When VRAM from several devices shares a rail, the device an incoming RMA needs is not
     * known at CQ-read time; this choice is right for that device's buffers and no worse than
     * any other for the rest (a copy on another device is only slower, not incorrect).
     */
    int
    getVramDevice() const {
        return vram_device_id_.load(std::memory_order_relaxed);
    }

    /**
     * @brief Make getVramDevice() current on the calling thread; no-op if the rail has no VRAM.
     */
    void
    applyVramDeviceForProgress() const;

    /**
     * @brief Initializes the post transfer queue (lokc-free ring buffer) for deferring requests
     * when the progress thread is enabled.
     *
     * @param post_queue_size The size of the post transfer queue (lock-free ring buffer) size.
     *
     * @return True if initialization succeeded, otherwise false.
     */
    bool
    initPostQueue(size_t post_queue_size);

    /** Set callback for XFER_ID tracking.
     *  Signature: (xfer_id, sender_agent_idx_in_our_table, writes). sender_agent_idx is
     *  resolved from the source address of the fi_writemsg (with remote completion)
     *  completion; its imm_data supplies only the message type and XFER_ID. The remote writes
     *  of one CQ read are reported once per run of the same XFER_ID and sender, with the
     *  number of writes in the run, after the read's entries are processed. */
    void
    setXferIdCallback(std::function<void(uint16_t, uint32_t, uint32_t)> callback);

    /** Set callback for transfer-error messages from an initiator.
     *  Signature: (xfer_id, sender_agent_idx_in_our_table, final_completions).
     *  Called on receipt of a NIXL_LIBFABRIC_MSG_XFER_ERROR control message, which tells us that
     *  the transfer failed on the initiator and that only final_completions of its writes will
     *  ever arrive. */
    void
    setXferErrorCallback(std::function<void(uint16_t, uint32_t, uint32_t)> callback);

    // Optimized resource management methods
    /** Allocate control request with size validation */
    [[nodiscard]] nixlLibfabricReq *
    allocateControlRequest(size_t needed_size, uint32_t req_id) const;

    /** Allocate data request for specified operation */
    [[nodiscard]] nixlLibfabricReq *
    allocateDataRequest(nixlLibfabricReq::OpType op_type, uint32_t req_id) const;

    /** Release request back to appropriate pool */
    void
    releaseRequest(nixlLibfabricReq *req) const;

    /** Number of data requests allocated and not yet released */
    size_t
    getActiveDataRequestCount() const {
        return data_request_pool_.getActiveRequestCount();
    }

    /** Find request from libfabric context pointer */
    nixlLibfabricReq *
    findRequestFromContext(void *context) const;

    fi_info *
    getRailInfo() const;

private:
    // Core libfabric resources. Posting threads read them for every descriptor; only setup and
    // teardown write them, so they share no cache line with what progress writes (ep_mutex_,
    // progress_busy_).
    struct fi_info *info; // from rail_infos[rail_id]
    struct fid_fabric *fabric; // from rail_fabrics[rail_id]
    struct fid_domain *domain; // from rail_domains[rail_id]
    struct fid_cq *cq; // from rail_cqs[rail_id]
    struct fid_av *av; // from rail_avs[rail_id]

    // Serializes every libfabric call on this rail's endpoint, CQ and AV. The rail opens its
    // domain with FI_THREAD_COMPLETION, under which the provider takes no locks for these
    // objects and the application must serialize them. With the progress thread enabled the
    // PT posts data transfers and reads the CQ while the caller's thread still posts control
    // messages (postSend), so both paths must hold this lock.
    //
    // It is a spin lock (see nixlLibfabricSpinLock): the PT takes it for every CQ read and for
    // every post, or once for an FI_MORE group of posts, and a section is one or a few
    // non-blocking fi_* calls, far shorter than a sleep and wake-up in the kernel. A few
    // sections can run longer: a CQ read can run the shm provider's CUDA IPC copies for a peer
    // on the same host, and the control path's AV insert and remove, and the MR bind, enable
    // and close of an FI_MR_ENDPOINT provider, can enter the kernel. None of them waits for
    // another thread. A waiter spins and yields only briefly, then sleeps, so a long section
    // costs it little CPU, and it takes the lock at most 1 ms after the section ends.
    //  - Hold it only around the fi_* calls themselves, never around an FI_EAGAIN retry loop:
    //    the thread that reaps completions (and so clears EAGAIN) needs the lock too. Log and
    //    handle errors after releasing it.
    //  - The one exception is an FI_MORE group in drainPostQueue() (setGroupEpLock()): after a
    //    post with FI_MORE that went out, the PT keeps the lock for the next post, and in
    //    between only pops the post ring, which never waits, and builds the message. It
    //    releases the lock after a post without FI_MORE and after a post that returns FI_EAGAIN
    //    or fails, when the drain ends, and before anything else: a CQ read, a CUDA call,
    //    failing a request, logging. A hold so spans non-blocking posts only, and at most
    //    POST_POLL_INTERLEAVE_RATIO of them: the post/poll interleave releases it to read the CQ.
    //  - Never call a blocking fi_* function (such as fi_cq_sread) or wait for another thread
    //    under it: that thread may need the lock.
    //  - Keep it innermost: never run completion handling or callbacks while holding it,
    //    they take other locks and may re-enter (e.g. postRecv from a recv completion). The
    //    lock is not recursive, so a re-entry would spin forever.
    // On a cache line of its own: the progress thread writes it on every CQ read and post.
    alignas(64) mutable nixlLibfabricSpinLock ep_mutex_;

    // Lock-free MPSC ring: main thread pushes, PT pops and posts
    using post_ring_t = MpscRing<nixlLibfabricPostRequest>;
    post_ring_t post_ring_;

    // the post/poll interleave ratio constants
    static constexpr size_t POST_MAX_BATCH_SIZE = 256;
    static constexpr size_t POST_POLL_INTERLEAVE_RATIO = 32;

    // Whether a progress thread is handling CQ draining. Posting threads read it for every
    // descriptor.
    bool progress_thread_enabled_ = false;

    // Whether drainPostQueue() holds ep_mutex_ across an FI_MORE group (see setGroupEpLock())
    bool group_ep_lock_ = NIXL_LIBFABRIC_DEFAULT_PT_GROUP_EP_LOCK != 0;

    // A progress thread's claim on the rail (tryBeginProgress()), written twice on every progress
    // of the rail. On a cache line of its own, away from progress_thread_enabled_.
    alignas(64) std::atomic<bool> progress_busy_{false};

    // Live VRAM registrations on this rail per CUDA device (see addVramDevice()). Written on the
    // registration path under vram_devices_mutex_; the progress path only reads vram_device_id_,
    // which is recomputed from the counts on every change.
    alignas(64) std::mutex vram_devices_mutex_;
    std::map<int, size_t> vram_device_refs_;
    bool vram_shared_warned_ = false;
    std::atomic<int> vram_device_id_{VRAM_DEVICE_NONE};

    void
    updateVramDeviceLocked();

    // Callback functions. Receive completions carry the sender's index in OUR table,
    // resolved from the completion's source address (see resolveSourceAddress()).
    std::function<void(const std::string &, uint32_t)> notificationCallback;
    std::function<void(uint16_t, uint32_t, uint32_t)> xferIdCallback;
    std::function<void(const std::string &)> handshakeCallback;
    std::function<void(uint16_t, uint32_t, uint32_t)> xferErrorCallback;

    // fi_addr_t -> local agent index, indexed directly by fi_addr_t (dense, as the AV is
    // FI_AV_TABLE). Written at connection setup, read on the completion path.
    mutable std::vector<uint32_t> src_addr_to_agent_;
    mutable std::shared_mutex src_addr_mutex_;

    // Logs the waits on this rail's spin locks, at info level if a waiter slept, else at debug
    void
    logLockWaits() const;

    // Separate request pools for optimal performance
    ControlRequestPool control_request_pool_;
    DataRequestPool data_request_pool_;

    // Provider capability flags
    bool provider_supports_hmem_;

    // System runtime type (CUDA, NEURON, or SYSTEM) this rail was created for
    enum fi_hmem_iface runtime_;

    void
    pollForCompletions();

    /** Record that fi_addr belongs to agent_idx. Called from insertAddress(). */
    void
    mapSourceAddress(fi_addr_t fi_addr, uint32_t agent_idx) const;

    /** Successful data completions of one CQ read, counted per run of the same sink, and its
     *  remote writes, counted per run of the same XFER_ID and sender. */
    class CompletionBatch;

    /** Release a request that will not complete and report it to its owner with status: a
     *  data request as one completion of its sink, a control request through its callback. */
    void
    failRequest(nixlLibfabricReq *req, nixl_status_t status) const;

    // src_addr is FI_ADDR_NOTAVAIL when the provider has none (always for local completions).
    // Successful data completions are counted in batch, which the caller flushes.
    nixl_status_t
    processCompletionQueueEntry(struct fi_cq_data_entry *comp,
                                fi_addr_t src_addr,
                                CompletionBatch &batch) const;
    nixl_status_t
    processLocalSendCompletion(struct fi_cq_data_entry *comp) const;
    nixl_status_t
    processLocalTransferCompletion(struct fi_cq_data_entry *comp,
                                   const char *operation_type,
                                   CompletionBatch &batch) const;
    nixl_status_t
    processRecvCompletion(struct fi_cq_data_entry *comp, fi_addr_t src_addr) const;
    nixl_status_t
    processRemoteWriteCompletion(struct fi_cq_data_entry *comp,
                                 fi_addr_t src_addr,
                                 CompletionBatch &batch) const;
};


#endif // NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_RAIL_H
