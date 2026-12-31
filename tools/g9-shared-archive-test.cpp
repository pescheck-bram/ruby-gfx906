// SharedArchive with several processes and no GPU: the HIP calls below stand in for the runtime. A copy is only done when its
// stream or event is waited for, so a put or load that returns too early fails here.
//   g9-shared-archive-test [directory on a tmpfs, default /dev/shm] [seconds of the kill test, default 15]
#include "shared_archive.h"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <map>
#include <mutex>
#include <random>
#include <thread>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

// ---- HIP
static std::mutex hmu;
struct Copy { void * d; const void * s; size_t n; };
static std::vector<Copy> queued;
static std::map<uintptr_t, size_t> host_mem;       // what the "GPU" may reach on the host
static std::atomic<size_t> registered{0}, direct{0}, bounced{0};
static std::map<uintptr_t, bool> is_bounce;
static bool fail_register = false;
static void run_all() { std::lock_guard<std::mutex> lk(hmu); for (auto & c : queued) memcpy(c.d, c.s, c.n); queued.clear(); }
static bool reachable(const void * p, size_t n, bool & b) {
    auto it = host_mem.upper_bound((uintptr_t) p);
    if (it == host_mem.begin()) return false;
    --it;
    b = is_bounce[it->first];
    return (uintptr_t) p + n <= it->first + it->second;
}
extern "C" {
hipError_t hipMemcpyAsync(void * d, const void * s, size_t n, hipMemcpyKind k, hipStream_t) {
    std::lock_guard<std::mutex> lk(hmu);
    bool b = false;
    if (!reachable(k == hipMemcpyDeviceToHost ? d : s, n, b)) { fprintf(stderr, "FAIL: a copy outside registered memory\n"); _exit(3); }
    (b ? bounced : direct) += n;
    queued.push_back({d, s, n});
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) { run_all(); return hipSuccess; }
hipError_t hipEventCreate(hipEvent_t * e) { *e = (hipEvent_t) 1; return hipSuccess; }
hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
hipError_t hipEventSynchronize(hipEvent_t) { run_all(); return hipSuccess; }
hipError_t hipHostMalloc(void ** p, size_t n, unsigned) { *p = malloc(n); std::lock_guard<std::mutex> lk(hmu); host_mem[(uintptr_t) *p] = n; is_bounce[(uintptr_t) *p] = true; return hipSuccess; }
hipError_t hipHostFree(void * p) { { std::lock_guard<std::mutex> lk(hmu); host_mem.erase((uintptr_t) p); is_bounce.erase((uintptr_t) p); } free(p); return hipSuccess; }
hipError_t hipHostRegister(void * p, size_t n, unsigned) {
    if (fail_register) return hipErrorInvalidValue;
    std::lock_guard<std::mutex> lk(hmu);
    host_mem[(uintptr_t) p] = n; registered += n;
    return hipSuccess;
}
hipError_t hipHostUnregister(void * p) { std::lock_guard<std::mutex> lk(hmu); host_mem.erase((uintptr_t) p); return hipSuccess; }
hipError_t hipGetDevice(int * d) { *d = 0; return hipSuccess; }
hipError_t hipSetDevice(int) { return hipSuccess; }
hipError_t hipGetLastError() { return hipSuccess; }
const char * hipGetErrorString(hipError_t) { return "stub"; }
}

using namespace g9;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); _exit(1); } } while (0)

// ---- a slot of a model with 3 append-only regions (4 KB a token) and one that fills up inside groups of 256 tokens (q4_ipo)
constexpr size_t K[3] = {2048, 1536, 512}, STATE = 5 << 20, CTX = 40000, GROUP = 256;
constexpr size_t MB = 1 << 20;
static uint64_t mix(uint64_t x) { x ^= x >> 31; x *= 0x9E3779B97F4A7C15ull; x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; return x ^ x >> 32; }
struct Slot {
    std::vector<int32_t> tok;
    std::vector<uint64_t> r[3], g, st;
    uint64_t bits = 0;                 // the same tokens read in other chunks: other last bits
    Slot() { for (int i = 0; i < 3; ++i) r[i].assign(CTX * K[i] / 8, 0); g.assign((CTX / GROUP + 1) * GROUP * 8, 0); st.assign(STATE / 8, 0); }
    static uint64_t val(uint64_t bits, int reg, size_t row, int32_t t, size_t j) { return mix(bits * 1000003 + reg * 7919 + row * 131071 + (uint64_t) t * 65537 + j); }
    static size_t gpos(size_t row, size_t j) { return row / GROUP * GROUP * 8 + j * GROUP + row % GROUP; }   // 8 words a row, word-major in its group
    void row(size_t n, bool check) {
        for (int i = 0; i < 3; ++i) for (size_t j = 0; j < K[i] / 8; ++j) {
            uint64_t & x = r[i][n * (K[i] / 8) + j]; const uint64_t v = val(bits, i, n, tok[n], j);
            if (check) CHECK(x == v); else x = v;
        }
        for (size_t j = 0; j < 8; ++j) { uint64_t & x = g[gpos(n, j)]; const uint64_t v = val(bits, 3, n, tok[n], j); if (check) CHECK(x == v); else x = v; }
    }
    uint64_t state_seed(size_t n) const { uint64_t h = bits; for (size_t i = 0; i < n; ++i) h = mix(h + tok[i]); return h; }
    void state(size_t n, bool check) { const uint64_t h = state_seed(n); for (size_t j = 0; j < st.size(); ++j) { if (check) CHECK(st[j] == h + j); else st[j] = h + j; } }
    void read_to(const std::vector<int32_t> & T, size_t from) { tok = T; for (size_t i = from; i < T.size(); ++i) row(i, false); state(T.size(), false); }
    void verify(size_t n) { for (size_t i = 0; i < n; ++i) row(i, true); state(n, true); }
    void wipe() { for (auto & v : r) std::fill(v.begin(), v.end(), 0xEE); std::fill(g.begin(), g.end(), 0xEE); std::fill(st.begin(), st.end(), 0xEE); }
    std::vector<StateRegion> rows(size_t n) {
        return {{r[0].data(), n * K[0]}, {g.data(), (n + GROUP - 1) / GROUP * GROUP * 64}, {r[1].data(), n * K[1]}, {r[2].data(), n * K[2]}};
    }
    std::vector<StateRegion> live() { return {{st.data(), 1 * MB}, {(uint8_t *) st.data() + MB, STATE - MB}}; }
};
static const std::function<bool()> go_on = [] { return false; };
static bool put(SharedArchive & a, Slot & s, SharedArchive::Origin & o, const std::function<bool()> & stop = go_on) {
    return a.put(s.tok, s.rows(s.tok.size()), {{s.tok.size(), nullptr, false}}, s.live(), nullptr, o, stop);
}
static std::vector<int32_t> chat(int id, size_t n) { std::vector<int32_t> t(n); for (size_t i = 0; i < n; ++i) t[i] = i < 100 ? (int) i : (int) (mix(id * 1000003ull + i) % 100000); return t; }

static std::string path;
static SharedArchive::Config cfg(size_t mb = 384, const char * ident = "model A") { return {path, mb * MB, STATE, ident}; }
static std::unique_ptr<SharedArchive> must_open(const SharedArchive::Config & c) {
    std::string why;
    auto a = SharedArchive::open(c, why);
    if (!a) { fprintf(stderr, "FAIL: open: %s\n", why.c_str()); _exit(1); }
    return a;
}
template<class F> static pid_t child(F f) { fflush(stdout); const pid_t p = fork(); if (!p) { prctl(PR_SET_PDEATHSIG, SIGKILL); f(); fflush(stdout); _exit(0); } return p; }
static void join(pid_t p) { int st = 0; waitpid(p, &st, 0); CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0); }
struct Gate { int f[2]; Gate() { CHECK(!pipe(f)); } void open() { CHECK(write(f[1], "x", 1) == 1); } void wait() { char c; CHECK(read(f[0], &c, 1) == 1); } };

static void t_race() {
    std::vector<pid_t> p;
    for (int i = 0; i < 8; ++i) p.push_back(child([] { auto a = must_open(cfg()); usleep(200000); CHECK(a->stats().entries == 0); }));
    for (pid_t x : p) join(x);
    puts("ok  8 processes make the file at once");
}

static void t_across(bool reg) {
    unlink(path.c_str());
    fail_register = !reg;
    const auto T = chat(1, 3000);
    join(child([&] { auto a = must_open(cfg()); if (reg) usleep(500000); Slot s; s.read_to(T, 0); SharedArchive::Origin o; CHECK(put(*a, s, o) && o.n == 3000); s.wipe(); }));
    join(child([&] {
        auto a = must_open(cfg());
        if (reg) usleep(500000);
        auto L = T; L.resize(5000, 7);
        SharedArchive::Ref r;
        CHECK(a->find(T, 2999, r) == 0);                     // the only point is at 3000
        auto X = L; X[2990] ^= 1;
        CHECK(a->find(X, 5000, r) == 0);                     // one token off: not the same chat
        CHECK(a->find(L, 5000, r) == 3000);
        Slot s; s.wipe(); s.tok = T;
        CHECK(a->load(r, s.rows(3000), s.live(), nullptr));
        s.verify(3000);
        a->release(r);
        printf("ok  put in one process, exact load in another (%zu MB direct, %zu MB by buffer)\n", (size_t) direct / MB, (size_t) bounced / MB);
        if (!reg) CHECK(direct == 0);
    }));
    fail_register = false;
}

static void t_extend() {
    unlink(path.c_str());
    join(child([] {
        auto a = must_open(cfg());
        const auto T = chat(2, 6000);
        Slot s;
        SharedArchive::Origin o;
        s.read_to({T.begin(), T.begin() + 5000}, 0);
        CHECK(put(*a, s, o));
        const size_t before = a->stats().bytes;
        s.read_to(T, 5000);                                   // 5000 is inside a group of the fourth region
        const size_t moved = direct + bounced;
        CHECK(put(*a, s, o));
        const size_t copied = direct + bounced - moved, more = a->stats().bytes - before;
        CHECK(copied < 10 * MB && more <= 16 * MB);           // 1000 rows (4 MB), the grouped region, one state; not 6000 rows (23 MB)
        CHECK(a->stats().entries == 1);                       // it took the place of the one it extends
        SharedArchive::Ref r;
        for (size_t n : {(size_t) 6000, (size_t) 5000}) {     // the earlier point came along
            CHECK(a->find(T, n, r) == n);
            Slot l; l.wipe(); l.tok = T;
            CHECK(a->load(r, l.rows(n), l.live(), nullptr));
            l.verify(n);
            a->release(r);
        }
        // the same tokens read in other chunks, no origin: nothing of the first may show up in it
        Slot q; q.bits = 9; q.read_to(T, 0);
        SharedArchive::Origin none;
        CHECK(put(*a, q, none));
        CHECK(a->find(T, 6000, r) == 6000);
        Slot l; l.wipe(); l.tok = T; l.bits = 9;
        CHECK(a->load(r, l.rows(6000), l.live(), nullptr));
        l.verify(6000);
        a->release(r);
        // the slot went another way at 5500: shares the rows below only
        auto U = T; for (size_t i = 5500; i < U.size(); ++i) U[i] ^= 1;
        q.read_to(U, 5500);
        none.n = 5500;
        CHECK(put(*a, q, none) && a->stats().entries == 2);
        CHECK(a->find(U, 6000, r) == 6000);
        l.wipe(); l.tok = U;
        CHECK(a->load(r, l.rows(6000), l.live(), nullptr));
        l.verify(6000);
        a->release(r);
        // both ends on a group, the way back in the middle of one: the grouped region looks append-only and is not
        const auto G = chat(4, 5120);
        Slot h; h.read_to(G, 0);
        SharedArchive::Origin go;
        CHECK(put(*a, h, go));
        auto H = G; for (size_t i = 4700; i < H.size(); ++i) H[i] ^= 1;
        h.read_to(H, 4700);
        go.n = 4700;
        CHECK(put(*a, h, go) && a->find(H, 5120, r) == 5120);
        l.wipe(); l.tok = H; l.bits = 0;
        CHECK(a->load(r, l.rows(5120), l.live(), nullptr));
        l.verify(5120);
        a->release(r);
        // given up half-way: nothing to see, nothing lost
        const auto S = a->stats();
        int asked = 0;
        Slot w; w.read_to(chat(3, 6000), 0);
        SharedArchive::Origin wo;
        CHECK(!put(*a, w, wo, [&] { return ++asked > 3; }));
        CHECK(wo.entry < 0 && a->find(w.tok, 6000, r) == 0 && a->stats().bytes == S.bytes && a->stats().entries == S.entries);
        printf("ok  extension: %zu KB copied, %zu MB more kept, older point kept, other bits not mixed, stop leaves nothing\n", copied / 1024, more / MB);
    }));
}

// another process looks while a put is under way, and the writer dies at each step of it
static void t_half() {
    unlink(path.c_str());
    setenv("G9_CHAT_SHARE_REGISTER", "0", 1);                // no thread in the process that forks
    auto a = must_open(cfg());
    size_t looked = 0;
    for (int at = 1; at <= 12; ++at) {
        const auto T = chat(3, 6000);
        SharedArchive::Ref r;
        const pid_t p = child([&] {
            auto b = must_open(cfg());
            Slot w; w.read_to(T, 0);
            SharedArchive::Origin o;
            int asked = 0;
            (void) put(*b, w, o, [&] {
                SharedArchive::Ref x;
                auto c = must_open(cfg());
                CHECK(c->find(T, 6000, x) == 0);
                if (++asked == at) kill(getpid(), SIGKILL);
                return false;
            });
        });
        int st = 0; waitpid(p, &st, 0);
        if (WIFEXITED(st)) { CHECK(WEXITSTATUS(st) == 0); break; }   // the put has fewer steps
        CHECK(WTERMSIG(st) == SIGKILL);
        ++looked;
        CHECK(a->find(T, 6000, r) == 0 && a->stats().bytes == 0);
    }
    unsetenv("G9_CHAT_SHARE_REGISTER");
    CHECK(looked >= 5);
    printf("ok  a put killed at each of its %zu steps: never visible, its chunks free at once\n", looked);
}

// small chats, so that the processes are in the tables most of the time: two that take the same chunk read each other's bytes
static void t_crowd() {
    unlink(path.c_str());
    std::vector<pid_t> p;
    for (int w = 0; w < 6; ++w) p.push_back(child([w] {
        auto c = cfg(128); c.state_bytes = 4096;
        auto a = must_open(c);
        std::vector<uint64_t> row(100 * 8), st(512);
        size_t kept = 0;
        const auto fill = [&](uint64_t v) { for (auto & x : row) x = v; for (auto & x : st) x = ~v; };
        for (int i = 0; i < 1500; ++i) {
            const uint64_t v = mix(w * 100000 + i);
            const auto T = chat(1000 + w * 100000 + i, 200);
            const std::vector<int32_t> t(T.end() - 100, T.end());
            const std::vector<StateRegion> rows{{row.data(), row.size() * 8}}, live{{st.data(), 4096}};
            fill(v);
            SharedArchive::Origin o;
            if (!a->put(t, rows, {{100, nullptr, false}}, live, nullptr, o, go_on)) continue;
            SharedArchive::Ref r;
            if (!a->find(t, 100, r)) continue;               // pushed out by the others
            fill(0);
            CHECK(a->load(r, rows, live, nullptr));
            for (auto x : row) CHECK(x == v);
            for (auto x : st) CHECK(x == ~v);
            a->release(r);
            ++kept;
        }
        CHECK(kept > 100);
    }));
    for (pid_t x : p) join(x);
    puts("ok  6 processes in the tables at once: every chat reads back its own bytes");
}

static void t_evict() {
    unlink(path.c_str());
    Gate pinned, done;
    const pid_t reader = child([&] {
        auto a = must_open(cfg(256));
        Slot s; s.read_to(chat(10, 4000), 0);
        SharedArchive::Origin o;
        CHECK(put(*a, s, o));
        SharedArchive::Ref r;
        CHECK(a->find(s.tok, 4000, r) == 4000);
        pinned.open(); done.wait();
        s.wipe();
        CHECK(a->load(r, s.rows(4000), s.live(), nullptr));   // 30 chats later it is still whole
        s.verify(4000);
        a->release(r);
    });
    join(child([&] {
        auto a = must_open(cfg(256));
        pinned.wait();
        Slot s;
        SharedArchive::Ref r;
        for (int i = 0; i < 30; ++i) {
            s.read_to(chat(11 + i, 4000), 0);
            SharedArchive::Origin o;
            CHECK(put(*a, s, o));
            CHECK(a->find(chat(11, 4000), 4000, r) == 4000);   // used after every put: never the oldest
            a->release(r);
        }
        CHECK(a->find(chat(12, 4000), 4000, r) == 0 && a->find(chat(40, 4000), 4000, r) == 4000);
        CHECK(a->stats().bytes <= 256 * MB);
        // everything pinned: "not kept", and nothing is thrown out
        std::vector<SharedArchive::Ref> all;
        for (int i = 0; i < 31; ++i) { SharedArchive::Ref x; if (a->find(chat(10 + i, 4000), 4000, x)) all.push_back(x); }
        const size_t e = a->stats().entries;
        s.read_to(chat(99, 9000), 0);
        SharedArchive::Origin o;
        CHECK(!put(*a, s, o) && a->stats().entries == e);
        done.open();
        printf("ok  eviction: least recently used first, %zu entries kept, pinned ones stay\n", e);
    }));
    join(reader);
}

static void worker(unsigned seed) {
    std::mt19937 g(seed);
    auto a = must_open(cfg(320));
    std::thread([&a] { for (;;) (void) a->stats(); }).detach();   // so that many kills fall inside the lock
    Slot s;
    SharedArchive::Origin o;
    for (;;) {
        const int id = 200 + g() % 12;
        const auto T = chat(id, 1000 + g() % 40 * 100 + g() % 100);
        SharedArchive::Ref r;
        size_t n = a->find(T, T.size(), r);
        o = {};
        if (n) {
            s.wipe(); s.tok = T;
            CHECK(a->load(r, s.rows(n), s.live(), nullptr));
            s.verify(n);
            o = {r.entry, r.gen, r.n};
            a->release(r);
        }
        s.read_to(T, n);
        (void) put(*a, s, o, [&] { return g() % 400 == 0; });
    }
}

static void t_kill(int secs) {
    unlink(path.c_str());
    std::mt19937 g(1);
    pid_t p[4];
    unsigned seed = 1;
    for (auto & x : p) x = child([&] { worker(seed); }), ++seed;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(secs);
    int kills = 0;
    while (std::chrono::steady_clock::now() < end) {
        usleep(20000 + g() % 150000);
        pid_t & x = p[g() % 4];
        int st = 0;
        kill(x, SIGKILL); waitpid(x, &st, 0);
        CHECK(WIFSIGNALED(st) && WTERMSIG(st) == SIGKILL);    // not a failed check of its own
        ++kills; ++seed;
        x = child([&] { worker(seed); });
    }
    sleep(1);
    for (auto & x : p) { int st = 0; CHECK(waitpid(x, &st, WNOHANG) == 0); kill(x, SIGKILL); waitpid(x, &st, 0); }
    join(child([&] {
        auto a = must_open(cfg(320));
        const auto S = a->stats();
        Slot s; size_t whole = 0;
        for (int id = 200; id < 212; ++id) {
            const auto T = chat(id, 5000);
            SharedArchive::Ref r;
            if (const size_t n = a->find(T, 5000, r)) { s.wipe(); s.tok = T; CHECK(a->load(r, s.rows(n), s.live(), nullptr)); s.verify(n); a->release(r); ++whole; }
        }
        CHECK(whole > 0);
        // no chunk or pin is lost: one chat may have nearly the whole file
        s.read_to(chat(500, CTX), 0);
        SharedArchive::Origin o;
        size_t big = 0;
        for (int i = 0; i < 2; ++i) { s.bits = i; s.read_to(chat(500 + i, CTX), 0); o = {}; big += put(*a, s, o); }
        CHECK(big == 2 && a->stats().entries == 1);
        printf("ok  %d kills in %d s: %zu chats of %zu entries read back exact, the whole file free again\n", kills, secs, whole, S.entries);
    }));
}

static void t_ident() {
    unlink(path.c_str());
    Gate up, done;
    const pid_t p = child([&] { auto a = must_open(cfg()); Slot s; s.read_to(chat(1, 500), 0); SharedArchive::Origin o; CHECK(put(*a, s, o)); up.open(); done.wait(); });
    up.wait();
    std::string why;
    join(child([&] { CHECK(!SharedArchive::open(cfg(384, "model B"), why) && !why.empty()); printf("ok  other model while in use: \"%s\"\n", why.c_str()); }));
    done.open(); join(p);
    join(child([] { SharedArchive::Ref r; auto a = must_open(cfg()); CHECK(a->find(chat(1, 500), 500, r) == 500); a->release(r); }));   // a restart keeps the chats
    join(child([] { SharedArchive::Ref r; auto a = must_open(cfg(384, "model B")); CHECK(a->find(chat(1, 500), 500, r) == 0); }));
    FILE * f = fopen(path.c_str(), "w"); fputs("not ours", f); fclose(f);
    join(child([] { (void) must_open(cfg()); }));
    puts("ok  same model after a restart: chats kept; other model or a broken file with nobody on it: made anew");
}

int main(int argc, char ** argv) {
    path = std::string(argc > 1 ? argv[1] : "/dev/shm") + "/g9-shared-archive-test." + std::to_string(getpid());
    struct Clean { ~Clean() { unlink(path.c_str()); } } clean;
    t_race();
    t_across(true);
    t_across(false);
    t_extend();
    t_half();
    t_crowd();
    t_evict();
    t_ident();
    t_kill(argc > 2 ? atoi(argv[2]) : 15);
    puts("all passed");
    return 0;
}
