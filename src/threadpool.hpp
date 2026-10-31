// Persistent worker pool. One dispatch = one task run by every thread, then one barrier.
// Workers spin briefly for the next task (cheap at 100+ dispatches per token), then sleep
// on a condition variable so an idle chat does not burn CPU.
// Threads are pinned to the fastest cores (P-cores on hybrid Intel), one per physical core
// first, then their hyperthread siblings: unpinned, Linux mixes in E-cores and every barrier
// waits for the slowest thread (measured: 13.5 vs 26.8 tok/s at 8 threads on an i5-13420H).
// On hybrid CPUs one extra thread per slower (E-)core is appended. Decode dispatches use only
// the first n (P-core) threads; prefill matmuls use all of them with dynamic chunking
// (parallel_for_dyn) so slower cores take fewer chunks instead of stalling the barrier.
// ponytail: fastest-cores heuristic; the auto-tuner (Priority 2) will choose the core set.
#pragma once
#include <algorithm>
#include <atomic>
#include <fstream>
#include <string>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace tl {

constexpr int SPIN_PAUSE = 4000;    // busy-wait iterations before yielding the core
constexpr int SPIN_YIELD = 20000;   // yields before sleeping on the condition variable

// Logical CPUs with the highest max frequency, physical cores first, then siblings.
// slow (optional) receives the primary logical CPU of every slower physical core (E-cores).
inline std::vector<int> fast_cpus(std::vector<int>* slow = nullptr) {
    std::vector<int> out;
#ifdef __linux__
    struct C { int cpu; long freq; bool primary; };
    std::vector<C> cs;
    for (int c = 0; c < 1024; c++) {
        const std::string d = "/sys/devices/system/cpu/cpu" + std::to_string(c);
        std::ifstream f(d + "/cpufreq/cpuinfo_max_freq"), sib(d + "/topology/thread_siblings_list");
        long freq = 0;
        int first = c;
        if (!(f >> freq)) { if (c == 0) continue; break; }
        sib >> first;   // list starts with the lowest sibling, e.g. "0-1" or "0,1"
        cs.push_back({c, freq, first == c});
    }
    if (cs.empty()) return out;
    long top = 0;
    for (auto& c : cs) top = std::max(top, c.freq);
    for (int pass = 0; pass < 2; pass++)
        for (auto& c : cs)
            if (c.freq == top && c.primary == (pass == 0)) out.push_back(c.cpu);
    if (slow)
        for (auto& c : cs)
            if (c.freq < top && c.primary) slow->push_back(c.cpu);
#else
    (void)slow;
#endif
    return out;
}

inline void pin_to(int cpu) {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)cpu;
#endif
}

class ThreadPool {
public:
    explicit ThreadPool(int n) : n_(n < 1 ? 1 : n) {
        std::vector<int> slow;
        std::vector<int> cpus = fast_cpus(&slow);
        const bool pin = (int)cpus.size() >= n_;   // more threads than fast cores: let the OS place them
        if (pin) {   // threads [0, n) on fast cores, [n, total) one per slow core
            cpus.resize(n_);
            cpus.insert(cpus.end(), slow.begin(), slow.end());
            total_ = (int)cpus.size();
            pin_to(cpus[0]);
        }
        for (int t = 1; t < total_; t++)
            workers_.emplace_back([this, t, pin, cpus] { if (pin) pin_to(cpus[t]); loop(t); });
    }
    ~ThreadPool() {
        stop_ = true;
        gen_.fetch_add(1 << 8);
        { std::lock_guard<std::mutex> lk(m_); cv_.notify_all(); }
        for (auto& w : workers_) w.join();
    }
    int size() const { return n_; }
    int total() const { return total_; }

    // Runs f(tid, nth) on threads [0, nth) (the caller is thread 0) and waits for them.
    // nth = size() (default): fast cores only; nth = total(): fast + slow cores.
    template <class F> void run(F&& f, int nth = 0) {
        auto call = [](void* ctx, int tid, int nth) { (*static_cast<std::remove_reference_t<F>*>(ctx))(tid, nth); };
        dispatch(+call, &f, nth > 0 ? nth : n_);
    }

private:
    // gen_ packs (generation << 8 | active thread count) so a worker reads both in one load.
    void dispatch(void (*fn)(void*, int, int), void* ctx, int nth) {
        fn_ = fn; ctx_ = ctx;
        done_.store(0);
        gen_.store(((gen_.load() >> 8) + 1) << 8 | (unsigned)nth);
        if (sleepers_.load() > 0 || (nth > n_ && parked_.load() > 0)) {
            std::lock_guard<std::mutex> lk(m_);
            cv_.notify_all();
        }
        if (fn) fn(ctx, 0, nth);
        for (int spin = 0; done_.load() < nth - 1; spin++) {
            if (spin < SPIN_PAUSE) pause(); else std::this_thread::yield();
        }
    }
    void loop(int tid) {
        unsigned seen = 0;   // initial gen_, not a load: the first task may be dispatched before this thread starts
        while (true) {
            for (int spin = 0; gen_.load() == seen; spin++) {
                if (spin < SPIN_PAUSE) { pause(); continue; }
                if (spin < SPIN_PAUSE + SPIN_YIELD) { std::this_thread::yield(); continue; }
                std::unique_lock<std::mutex> lk(m_);
                sleepers_++;
                cv_.wait(lk, [&] { return gen_.load() != seen; });
                sleepers_--;
            }
            seen = gen_.load();
            if (stop_) return;
            const int nth = (int)(seen & 0xff);
            if (tid >= nth) {   // slow-core thread during decode: sleep until a wide dispatch, so
                std::unique_lock<std::mutex> lk(m_);   // it neither spins nor steals P-core power
                parked_++;
                cv_.wait(lk, [&] { return stop_ || (int)(gen_.load() & 0xff) > tid; });
                parked_--;
                continue;   // seen stays stale, so the loop picks up the waking dispatch at once
            }
            fn_(ctx_, tid, nth);
            done_.fetch_add(1);
        }
    }
    static void pause() {
#ifdef __AVX2__
        _mm_pause();
#endif
    }

    int n_, total_ = n_;
    std::vector<std::thread> workers_;
    // separate cache lines: workers poll gen_ while finishing threads write done_
    void (*fn_)(void*, int, int) = nullptr;
    void* ctx_ = nullptr;
    alignas(64) std::atomic<unsigned> gen_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    std::atomic<int> parked_{0};   // slow-core threads waiting for a prefill dispatch
    std::atomic<bool> stop_{false};
    std::mutex m_;
    std::condition_variable cv_;
};

// Global parallel runtime: the spin pool, or OpenMP (--pool omp) for comparison.
struct Parallel {
    static Parallel& get() { static Parallel p; return p; }
    void init(int threads, bool use_pool) {
        n = threads > 0 ? threads : (int)std::thread::hardware_concurrency();
        pool_on = use_pool;
        pool.reset(use_pool ? new ThreadPool(n) : nullptr);
#ifdef _OPENMP
        omp_set_num_threads(n);
#endif
    }
    int n = 1;
    bool pool_on = false;
    std::unique_ptr<ThreadPool> pool;
};

// Splits [0, count) into one contiguous chunk per thread and calls f(begin, end).
template <class F> void parallel_for(int count, F&& f) {
    Parallel& P = Parallel::get();
    auto chunk = [&](int tid, int nth) {
        const int b = (int)((long long)count * tid / nth), e = (int)((long long)count * (tid + 1) / nth);
        if (b < e) f(b, e);
    };
    if (P.pool) return P.pool->run(chunk);
#ifdef _OPENMP
#pragma omp parallel
    chunk(omp_get_thread_num(), omp_get_num_threads());
#else
    chunk(0, 1);
#endif
}

// Hands out [0, count) in chunks of `grain` from a shared counter to every pool thread,
// including slow cores: faster threads simply take more chunks. For compute-bound prefill.
template <class F> void parallel_for_dyn(int count, int grain, F&& f) {
    Parallel& P = Parallel::get();
    std::atomic<int> next{0};
    auto work = [&](int, int) {
        for (int b; (b = next.fetch_add(grain)) < count;) f(b, std::min(count, b + grain));
    };
    if (P.pool) return P.pool->run(work, P.pool->total());
#ifdef _OPENMP
#pragma omp parallel
    work(0, 0);
#else
    work(0, 1);
#endif
}

}  // namespace tl
