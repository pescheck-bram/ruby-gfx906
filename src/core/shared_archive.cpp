// SharedArchive (shared_archive.h): one tmpfs file = header, entry table, chunk links, data chunks. Offsets only, no pointers.
//
// Death at any moment: every change is written first and then made real by one store (Entry::state, a pin count), and which
// chunks are in use is never stored but worked out from the live entries (mark). So a process killed inside the lock leaves
// nothing to repair, and chunks cannot leak.
//
// The lock is a file lock, not a robust pthread mutex: that one knows its owner by thread id, and two containers have the
// same ids. A waiter killed with the holder's id makes the kernel free the mutex under the holder (handle_futex_death).
#include "shared_archive.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace g9 {
namespace {

constexpr uint64_t MAGIC = 0x3143524148533947ull, VERSION = 1;
constexpr size_t MB = (size_t) 1 << 20, CHUNK = 4 * MB, PIECE = 64 * MB;   // PIECE: registered with the GPU in one call
constexpr int MAX_PROC = 16, MAX_ENTRY = 512, MAX_REG = 512, MAX_SEG = 64, MAX_PT = 8;
constexpr int KEEP_PT = MAX_PT;        // points an extension takes over from the entry it extends, up to this many in all
constexpr size_t HASH_N = 64;
constexpr size_t FLIGHT = 128 * MB;    // copies under way before `stop` is asked again (about 10 ms)
constexpr size_t WHOLE_GROUPS = 4096;  // tokens: at multiples of it every grouped region ends on a group (Qwen4: 256)
constexpr uint32_t NONE = UINT32_MAX;
enum : uint32_t { FREE = 0, WRITING = 1, READY = 2 };

// Bytes of the file that are locked, never read as data through the lock. The kernel drops a process's locks when it dies,
// and they hold across containers, where a pid means nothing.
constexpr off_t LK_INIT = 0, LK_TABLE = 1, LK_PROC = 2;   // LK_PROC + i: process i lives

struct Blob { uint32_t head = NONE, count = 0; };          // a chain of chunks
struct Seg { Blob b; uint64_t n0, n1, use; };              // rows [n0, n1) of every append-only region, then their tokens; [n0, use) are this entry's
struct Entry {
    std::atomic<uint32_t> state;
    int32_t owner;                     // WRITING: the process that fills it
    uint64_t gen, used, n, hash, whole_bytes;
    uint32_t nreg, nseg, npt;
    std::atomic<uint32_t> pins[MAX_PROC];
    Blob whole;                        // the regions that are not append-only, one after the other
    struct { uint64_t n; Blob b; } pt[MAX_PT];
    Seg seg[MAX_SEG];
    uint64_t k[MAX_REG];               // bytes a token of an append-only region; 0: in `whole`, with wb bytes
    uint64_t wb[MAX_REG];
};
struct Header {
    std::atomic<uint64_t> magic;       // written last
    uint64_t version, entry_size, bytes, data_off, chunks, state_bytes, ident_len;
    uint64_t tick, gen;
    char ident[4096];
};
static_assert(std::atomic<uint32_t>::is_always_lock_free && std::atomic<uint64_t>::is_always_lock_free, "shared between processes");

size_t up(size_t v, size_t a) { return (v + a - 1) / a * a; }
size_t chunks_for(size_t b) { return (b + CHUNK - 1) / CHUNK; }
constexpr size_t entries_off() { return (sizeof(Header) + 4095) / 4096 * 4096; }
constexpr size_t links_off() { return entries_off() + (sizeof(Entry) * MAX_ENTRY + 4095) / 4096 * 4096; }

uint64_t fnv(const int32_t * t, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= (uint32_t) t[i]; h *= 1099511628211ull; }
    return h;
}

// open file description locks: a second open() of this process counts as another process, and closing one fd drops only its own
bool try_lock(int fd, off_t at, short type = F_WRLCK) {
    struct flock l = {};
    l.l_type = type; l.l_whence = SEEK_SET; l.l_start = at; l.l_len = 1;
    return fcntl(fd, F_OFD_SETLK, &l) == 0;
}
void unlock(int fd, off_t at) { (void) try_lock(fd, at, F_UNLCK); }
bool held_by_other(int fd, off_t at) {
    struct flock l = {};
    l.l_type = F_WRLCK; l.l_whence = SEEK_SET; l.l_start = at; l.l_len = 1;
    return fcntl(fd, F_OFD_GETLK, &l) != 0 || l.l_type != F_UNLCK;   // unknown: alive
}

long long mem_available() {
    long long kb = -1;
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %lld", &kb) == 1) break;
        fclose(f);
    }
    return kb < 0 ? -1 : kb * 1024;
}

class Impl final : public SharedArchive {
public:
    ~Impl() override {
        quit_ = true;
        if (reg_thread_.joinable()) reg_thread_.join();
        for (size_t p = 0; p < pieces_; ++p) if (reg_[p]) (void) hipHostUnregister(data_ + p * PIECE);
        for (auto & b : bounce_) { if (b.ev) (void) hipEventDestroy(b.ev); if (b.p) (void) hipHostFree(b.p); }
        if (slot_ >= 0) { Guard g(*this); if (g.ok) forget(slot_); }
        if (base_) munmap(base_, bytes_);
        if (fd_ >= 0) close(fd_);     // drops the locks
    }

    bool init(const Config & c, std::string & why) {
        const auto err = [&](const std::string & w) { why = w; return false; };
        const auto sys = [&](const char * w) { why = std::string(w) + " " + c.path + ": " + strerror(errno); return false; };
        if (!c.state_bytes) return err("no state size");
        if (c.ident.size() > sizeof(Header::ident)) return err("ident too long");
        const size_t size = c.budget / PIECE * PIECE;
        const size_t most = size / CHUNK, data_off = up(links_off() + most * 4, CHUNK);
        if (size < data_off + CHUNK) return err("budget too small");
        const size_t n_chunks = (size - data_off) / CHUNK;

        fd_ = ::open(c.path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);   // chats: for this user only
        if (fd_ < 0) return sys("cannot open");
        struct stat st; struct statfs fs;
        if (fstat(fd_, &st) || fstatfs(fd_, &fs)) return sys("cannot stat");
        if (!S_ISREG(st.st_mode)) return err(c.path + " is not a file");
        if (fs.f_type != TMPFS_MAGIC) return err(c.path + " is not on a tmpfs (is the host's directory mounted?)");

        // one process at a time makes or joins the file; making a large one takes seconds
        const auto t0 = std::chrono::steady_clock::now();
        while (!try_lock(fd_, LK_INIT)) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) return err("another process has held " + c.path + " for 60 s");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        struct InitLock { int fd; ~InitLock() { unlock(fd, LK_INIT); } } il{fd_};
        bool live = false;
        for (int i = 0; i < MAX_PROC; ++i) live |= held_by_other(fd_, LK_PROC + i);

        if (fstat(fd_, &st)) return sys("cannot stat");
        std::unique_ptr<Header> h(new Header());
        const bool read = pread(fd_, (void *) h.get(), sizeof(Header), 0) == (ssize_t) sizeof(Header);
        const bool sane = read && h->magic == MAGIC && h->version == VERSION && h->entry_size == sizeof(Entry) && h->bytes == (uint64_t) st.st_size &&
                          h->chunks && h->data_off >= links_off() + h->chunks * 4 && h->data_off + h->chunks * CHUNK <= h->bytes;
        const bool same = sane && h->state_bytes == c.state_bytes && h->ident_len == c.ident.size() && !memcmp(h->ident, c.ident.data(), c.ident.size());
        if (live && !sane) return err(c.path + " is in use by another version");
        if (live && !same) return err(c.path + " is in use for another model or setting");
        if (!same || (!live && h->bytes != size)) {
            if (!make(c, size, data_off, n_chunks, why)) { (void) !ftruncate(fd_, 0); return false; }
            h->bytes = size; h->data_off = data_off; h->chunks = n_chunks;
        }
        bytes_ = h->bytes; chunks_ = h->chunks; per_ = c.state_bytes;
        void * m = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (m == MAP_FAILED) return sys("cannot map");
        base_ = (uint8_t *) m;
        (void) madvise(base_, bytes_, MADV_DONTFORK);   // a child of the server (ffmpeg) must not keep the locks or the pages
        data_ = base_ + h->data_off;
        for (int i = 0; i < MAX_PROC && slot_ < 0; ++i) if (try_lock(fd_, LK_PROC + i)) slot_ = i;
        if (slot_ < 0) return err("more than " + std::to_string(MAX_PROC) + " processes use " + c.path);
        {
            Guard g(*this);
            if (!g.ok) { slot_ = -1; return err("cannot lock " + c.path); }
            forget(slot_);            // what a dead process left under this number
        }
        start_copies();
        return true;
    }

    size_t find(const std::vector<int32_t> & T, size_t max_n, Ref & ref) override try {
        ref = Ref{};
        if (T.empty()) return 0;
        const uint64_t th = T.size() >= HASH_N ? fnv(T.data(), HASH_N) : 0;
        Guard g(*this);
        if (!g.ok) return 0;
        size_t best = 0;
        for (int i = 0; i < MAX_ENTRY; ++i) {
            Entry & e = entry(i);
            if (e.state != READY) continue;
            if (e.n >= HASH_N && (T.size() < HASH_N || e.hash != th)) continue;
            size_t lcp = SIZE_MAX;    // compared only when a point could win
            for (uint32_t k = 0; k < e.npt; ++k) {
                const size_t n = e.pt[k].n;
                if (n <= best || n > max_n || n > T.size()) continue;
                if (lcp == SIZE_MAX) lcp = common(e, T);
                if (n > lcp) continue;
                best = n; ref.entry = i; ref.gen = e.gen; ref.point = (int) k; ref.n = n;
            }
        }
        if (!best) return 0;
        Entry & e = entry(ref.entry);
        e.used = ++head().tick;
        e.pins[slot_]++;
        return best;
    } catch (...) { ref = Ref{}; return 0; }

    void release(Ref & ref) override {
        const Ref r = ref;
        ref = Ref{};
        if (r.entry < 0 || r.entry >= MAX_ENTRY) return;
        Guard g(*this);
        if (g.ok) unpin(r.entry, r.gen);
        else later(r.entry, r.gen, true);
    }

    bool load(const Ref & ref, const std::vector<StateRegion> & rows, const std::vector<StateRegion> & state, hipStream_t s) override try {
        if (ref.entry < 0 || ref.entry >= MAX_ENTRY || ref.point < 0) return false;
        struct Part { std::vector<uint32_t> c; uint64_t n0, n1, use; };
        std::vector<Part> segs;
        std::vector<uint32_t> whole, st;
        std::vector<uint64_t> k, wb;
        {
            Guard g(*this);
            if (!g.ok) return false;
            const Entry & e = entry(ref.entry);
            if (e.state != READY || e.gen != ref.gen || !e.pins[slot_] || ref.point >= (int) e.npt || e.pt[ref.point].n != ref.n || rows.size() != e.nreg) return false;
            k.assign(e.k, e.k + e.nreg); wb.assign(e.wb, e.wb + e.nreg);
            for (uint32_t i = 0; i < e.nseg; ++i) {
                segs.push_back({{}, e.seg[i].n0, e.seg[i].n1, e.seg[i].use});
                if (!chain(e.seg[i].b, segs.back().c)) return false;
            }
            if (!chain(e.whole, whole) || !chain(e.pt[ref.point].b, st)) return false;
            for (size_t i = 0; i < rows.size(); ++i) if (rows[i].bytes > (k[i] ? k[i] * e.n : wb[i])) return false;
        }
        size_t sb = 0;
        for (auto & r : state) sb += r.bytes;
        if (sb != per_) return false;
        // the entry is pinned: from here on without the lock
        Copier cp(*this, false, s, nullptr);
        bool ok = true;
        for (auto & g : segs) {
            size_t off = 0;
            for (size_t i = 0; i < rows.size() && ok; ++i) {
                if (!k[i]) continue;
                const size_t from = k[i] * g.n0, to = std::min<size_t>(k[i] * g.use, rows[i].bytes);
                if (to > from) ok = cp.add(g.c, off, (uint8_t *) rows[i].dev + from, to - from, rows[i].s);
                off += k[i] * (g.n1 - g.n0);
            }
        }
        size_t off = 0;
        for (size_t i = 0; i < rows.size() && ok; ++i) {
            if (k[i]) continue;
            ok = cp.add(whole, off, rows[i].dev, rows[i].bytes, rows[i].s);
            off += wb[i];
        }
        off = 0;
        for (auto & r : state) { ok = ok && cp.add(st, off, r.dev, r.bytes, r.s); off += r.bytes; }
        return cp.finish() && ok;
    } catch (...) { return false; }

    bool put(const std::vector<int32_t> & tokens, const std::vector<StateRegion> & rows, const std::vector<Point> & pts_in,
             const std::vector<StateRegion> & live, hipStream_t s, Origin & origin, const std::function<bool()> & stop) override try {
        std::vector<Point> pts;       // longest first, each length once
        for (auto & p : pts_in) if (p.n) pts.push_back(p);
        std::stable_sort(pts.begin(), pts.end(), [](const Point & a, const Point & b) { return a.n > b.n; });
        pts.erase(std::unique(pts.begin(), pts.end(), [](const Point & a, const Point & b) { return a.n == b.n; }), pts.end());
        if (pts.size() > MAX_PT) pts.resize(MAX_PT);
        if (pts.empty() || rows.empty() || rows.size() > MAX_REG) return false;
        const size_t n = pts[0].n;
        if (n > tokens.size()) return false;
        for (size_t i = 0; i < n; ++i) if (tokens[i] < 0) return false;   // an image: its id says nothing about its content
        size_t lb = 0;
        for (auto & r : live) lb += r.bytes;
        for (auto & p : pts) if (!p.src && lb != per_) return false;

        int id = -1;
        uint64_t gen = 0;
        std::vector<uint32_t> fresh, whole;
        std::vector<std::pair<Point, std::vector<uint32_t>>> states;   // the points to copy
        std::vector<uint64_t> k(rows.size()), wb(rows.size());
        size_t from = 0;              // rows [from, n) are copied
        {
            Guard g(*this);
            if (!g.ok) return false;
            reap();
            const Entry * b = nullptr;
            if (origin.entry >= 0 && origin.entry < MAX_ENTRY && origin.n) {
                const Entry & e = entry(origin.entry);
                if (e.state == READY && e.gen == origin.gen && origin.n <= e.n && origin.n <= n && e.nreg == rows.size() && common(e, tokens) >= origin.n) b = &e;
            }
            // A region is append-only when n tokens are exactly n times the same bytes. Qwen4's pooled keys come in groups of 64
            // blocks that fill up inside (q4_ipo), so their last group changes later; their size is rounded up to whole groups, and
            // with power-of-two sizes it is the same multiple of two different n only when both end on a group: complete ones.
            // That says nothing about an origin.n between them (a way back into the entry): then rows are shared to whole groups only.
            for (size_t i = 0; i < rows.size(); ++i) {
                k[i] = rows[i].bytes % n == 0 ? rows[i].bytes / n : 0;
                if (b && b->k[i] && b->k[i] != k[i]) b = nullptr;
            }
            if (b) for (size_t i = 0; i < rows.size(); ++i) k[i] = b->k[i];
            uint32_t shared = 0;
            if (b) from = origin.n == b->n ? origin.n : origin.n / WHOLE_GROUPS * WHOLE_GROUPS;
            if (b) while (shared < b->nseg && b->seg[shared].n0 < from) ++shared;
            if (shared >= MAX_SEG) { b = nullptr; shared = 0; from = 0; }   // many small pieces: written anew as one
            size_t per_tok = sizeof(int32_t), wbytes = 0;
            for (size_t i = 0; i < rows.size(); ++i) { wb[i] = k[i] ? 0 : rows[i].bytes; per_tok += k[i]; wbytes += wb[i]; }

            // states: the base's where it has the point, the caller's otherwise; and older points of the base
            struct Pt { uint64_t n; Blob b; };
            std::vector<Pt> pl;
            for (auto & p : pts) {
                Blob have;
                if (b && p.n <= origin.n) for (uint32_t j = 0; j < b->npt; ++j) if (b->pt[j].n == p.n) have = b->pt[j].b;
                if (have.head == NONE) states.push_back({p, {}});
                pl.push_back({p.n, have});
            }
            if (b && origin.n == n && states.empty()) {   // all of it is there
                entry(origin.entry).used = ++head().tick;
                return true;
            }
            if (b) for (uint32_t j = 0; j < b->npt && pl.size() < KEEP_PT; ++j)
                if (b->pt[j].n <= origin.n && std::none_of(pl.begin(), pl.end(), [&](const Pt & x) { return x.n == b->pt[j].n; })) pl.push_back({b->pt[j].n, b->pt[j].b});

            const size_t c_rows = chunks_for((n - from) * per_tok), c_whole = chunks_for(wbytes), c_st = chunks_for(per_);
            const size_t need = c_rows + c_whole + states.size() * c_st;
            std::vector<uint8_t> used(chunks_);
            const auto mine = [&] {   // the base's chunks stay, also when its entry goes
                size_t got = 0;
                if (!b) return got;
                for (uint32_t i = 0; i < shared; ++i) got += mark(segs_[i].b, used);
                for (auto & p : pl) if (p.b.head != NONE) got += mark(p.b, used);
                return got;
            };
            if (b) segs_.assign(b->seg, b->seg + shared); else segs_.clear();
            for (auto & x : segs_) x.use = std::min<uint64_t>(x.use, from);
            // never fits beside what is held: then nothing is thrown out for it
            size_t busy = mine();
            for (int i = 0; i < MAX_ENTRY; ++i) if (entry(i).state == WRITING || (entry(i).state == READY && pinned(entry(i)))) busy += mark(entry(i), used);
            if (busy + need > chunks_) return false;
            for (;;) {
                std::fill(used.begin(), used.end(), 0);
                size_t taken = mine();
                id = -1;
                int out = -1; bool out_old = false;
                for (int i = 0; i < MAX_ENTRY; ++i) {
                    Entry & e = entry(i);
                    if (e.state == FREE) { if (id < 0) id = i; continue; }
                    taken += mark(e, used);
                    if (e.state != READY || pinned(e)) continue;
                    const bool old = superseded(e, tokens, n);   // it goes anyway
                    if (out < 0 || (old && !out_old) || (old == out_old && e.used < entry(out).used)) { out = i; out_old = old; }
                }
                if (id >= 0 && taken + need <= chunks_) break;
                if (out < 0) return false;
                entry(out).state = FREE;
            }
            // chunks: the lowest free ones, so that runs are long and lie in what is registered already
            uint32_t at = 0;
            const auto take = [&](size_t cnt, std::vector<uint32_t> & v) {
                Blob r;
                for (; v.size() < cnt; ++at) if (!used[at]) { if (!v.empty()) link(v.back()) = at; v.push_back(at); }
                if (cnt) { r.head = v[0]; r.count = (uint32_t) cnt; link(v.back()) = NONE; }
                return r;
            };
            Entry & e = entry(id);
            e.owner = slot_; e.gen = gen = ++head().gen; e.used = ++head().tick;
            e.n = n; e.hash = fnv(tokens.data(), std::min(n, HASH_N));
            e.nreg = (uint32_t) rows.size(); e.whole_bytes = wbytes;
            for (auto & p : e.pins) p = 0;
            std::copy(k.begin(), k.end(), e.k); std::copy(wb.begin(), wb.end(), e.wb);
            std::copy(segs_.begin(), segs_.end(), e.seg);
            e.nseg = (uint32_t) segs_.size();
            if (n > from) e.seg[e.nseg++] = {take(c_rows, fresh), from, n, n};
            e.whole = take(c_whole, whole);
            size_t si = 0;
            for (auto & p : pl) if (p.b.head == NONE) p.b = take(c_st, states[si++].second);
            e.npt = (uint32_t) pl.size();
            for (size_t i = 0; i < pl.size(); ++i) { e.pt[i].n = pl[i].n; e.pt[i].b = pl[i].b; }
            e.state.store(WRITING, std::memory_order_release);
        }

        struct Drop {                 // given up, or an exception: the entry goes, after the copies have ended
            Impl & a; int id; uint64_t gen; bool on = true;
            ~Drop() { if (!on) return; Guard g(a); if (g.ok) a.entry(id).state = FREE; else a.later(id, gen, false); }
        } drop{*this, id, gen};
        Copier cp(*this, true, s, &stop);
        bool ok = true;
        size_t off = 0;
        if (n > from) {
            for (size_t i = 0; i < rows.size() && ok; ++i)
                if (k[i]) { ok = cp.add(fresh, off, (uint8_t *) rows[i].dev + k[i] * from, k[i] * (n - from), rows[i].s); off += k[i] * (n - from); }
            if (ok) ok = cp.host(fresh, off, tokens.data() + from, (n - from) * sizeof(int32_t));
        }
        off = 0;
        for (size_t i = 0; i < rows.size() && ok; ++i) if (!k[i]) { ok = cp.add(whole, off, rows[i].dev, rows[i].bytes, rows[i].s); off += rows[i].bytes; }
        for (auto & st : states) {
            if (!ok) break;
            const Point & p = st.first;
            if (p.src && p.host) ok = cp.host(st.second, 0, p.src, per_);
            else if (p.src) ok = cp.add(st.second, 0, (void *) p.src, per_, nullptr);
            else { off = 0; for (auto & r : live) { ok = ok && cp.add(st.second, off, r.dev, r.bytes, r.s); off += r.bytes; } }
        }
        if (!cp.finish()) { drop.on = false; return false; }   // a card that may still write: the chunks stay taken until this process ends
        if (!ok) return false;
        Guard g(*this);
        if (!g.ok) return false;
        drop.on = false;
        Entry & e = entry(id);
        e.state.store(READY, std::memory_order_release);
        for (int i = 0; i < MAX_ENTRY; ++i) if (i != id && entry(i).state == READY && !pinned(entry(i)) && superseded(entry(i), tokens, n)) entry(i).state = FREE;
        origin.entry = id; origin.gen = gen; origin.n = n;
        return true;
    } catch (...) { return false; }

    Stats stats() override {
        Stats r;
        r.budget = bytes_;
        Guard g(*this);
        if (!g.ok) return r;
        reap();
        std::vector<uint8_t> used(chunks_);
        size_t c = 0;
        for (int i = 0; i < MAX_ENTRY; ++i) {
            if (entry(i).state == READY) ++r.entries;
            if (entry(i).state != FREE) c += mark(entry(i), used);
        }
        r.bytes = c * CHUNK;
        return r;
    }

private:
    // ---- the lock: only for table work. No answer within 2 s (a stopped process): the caller goes on without the store.
    struct Guard {
        Impl & a; bool ok = false;
        explicit Guard(Impl & x) : a(x) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            if (!a.mu_.try_lock_until(end)) return;
            for (int i = 0; !try_lock(a.fd_, LK_TABLE); ++i) {
                if ((errno != EAGAIN && errno != EACCES && errno != EINTR) || std::chrono::steady_clock::now() > end) { a.mu_.unlock(); return; }
                if (i < 50) std::this_thread::yield(); else std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            ok = true;
            std::atomic_thread_fence(std::memory_order_acquire);
            std::vector<Late> l;
            { std::lock_guard<std::mutex> lk(a.late_mu_); l.swap(a.late_); }
            for (auto & x2 : l) {
                if (x2.pin) a.unpin(x2.entry, x2.gen);
                else if (a.entry(x2.entry).state == WRITING && a.entry(x2.entry).gen == x2.gen) a.entry(x2.entry).state = FREE;
            }
        }
        ~Guard() { if (ok) { std::atomic_thread_fence(std::memory_order_release); unlock(a.fd_, LK_TABLE); a.mu_.unlock(); } }
        Guard(const Guard &) = delete;
    };
    struct Late { int entry; uint64_t gen; bool pin; };   // what a failed lock left undone; the next Guard does it
    void later(int entry, uint64_t gen, bool pin) { std::lock_guard<std::mutex> lk(late_mu_); late_.push_back({entry, gen, pin}); }

    // ---- tables (under the lock)
    Header & head() { return *(Header *) base_; }
    Entry & entry(int i) { return ((Entry *) (base_ + entries_off()))[i]; }
    uint32_t & link(uint32_t c) { return ((uint32_t *) (base_ + links_off()))[c]; }
    static bool pinned(const Entry & e) { for (auto & p : e.pins) if (p) return true; return false; }
    void unpin(int i, uint64_t gen) { Entry & e = entry(i); if (e.state == READY && e.gen == gen && e.pins[slot_]) e.pins[slot_]--; }
    void forget(int proc) {
        for (int i = 0; i < MAX_ENTRY; ++i) {
            Entry & e = entry(i);
            if (e.state == WRITING && e.owner == proc) e.state = FREE;
            else if (e.state == READY && e.pins[proc]) e.pins[proc] = 0;
        }
    }
    void reap() {                     // pins and half-written entries of dead processes
        uint32_t has = 0;
        for (int i = 0; i < MAX_ENTRY; ++i) {
            const Entry & e = entry(i);
            if (e.state == WRITING && e.owner >= 0 && e.owner < MAX_PROC) has |= 1u << e.owner;
            if (e.state == READY) for (int p = 0; p < MAX_PROC; ++p) if (e.pins[p]) has |= 1u << p;
        }
        for (int p = 0; p < MAX_PROC; ++p) if (p != slot_ && (has >> p & 1) && !held_by_other(fd_, LK_PROC + p)) forget(p);
    }
    bool chain(const Blob & b, std::vector<uint32_t> & v) {
        uint32_t c = b.head;
        for (uint32_t i = 0; i < b.count; ++i, c = link(c)) { if (c >= chunks_) return false; v.push_back(c); }
        return true;
    }
    size_t mark(const Blob & b, std::vector<uint8_t> & used) {
        size_t got = 0;
        uint32_t c = b.head;
        for (uint32_t i = 0; i < b.count && c < chunks_; ++i, c = link(c)) if (!used[c]) { used[c] = 1; ++got; }
        return got;
    }
    size_t mark(const Entry & e, std::vector<uint8_t> & used) {
        size_t got = mark(e.whole, used);
        for (uint32_t i = 0; i < e.nseg && i < MAX_SEG; ++i) got += mark(e.seg[i].b, used);
        for (uint32_t i = 0; i < e.npt && i < MAX_PT; ++i) got += mark(e.pt[i].b, used);
        return got;
    }
    // how many of the first tokens are the same
    size_t common(const Entry & e, const std::vector<int32_t> & T) {
        size_t per_tok = 0, n = 0;
        for (uint32_t i = 0; i < e.nreg; ++i) per_tok += e.k[i];
        std::vector<uint32_t> c;
        for (uint32_t i = 0; i < e.nseg; ++i) {
            const Seg & g = e.seg[i];
            c.clear();
            if (!chain(g.b, c)) return n;
            size_t off = per_tok * (g.n1 - g.n0), left = std::min<size_t>(g.use, T.size());
            left = left > g.n0 ? (left - g.n0) * 4 : 0;
            const uint8_t * t = (const uint8_t *) (T.data() + g.n0);
            while (left) {            // a token may lie across two chunks
                const size_t m = std::min(left, CHUNK - off % CHUNK);
                const uint8_t * q = data_ + c[off / CHUNK] * CHUNK + off % CHUNK;
                if (memcmp(q, t, m)) { size_t j = 0; while (q[j] == t[j]) ++j; return (size_t) (t + j - (const uint8_t *) T.data()) / 4; }
                off += m; t += m; left -= m;
            }
            n = std::min<size_t>(g.use, T.size());
            if (n < g.use) break;
        }
        return n;
    }
    bool superseded(const Entry & e, const std::vector<int32_t> & T, size_t n) {
        return e.n <= n && (e.n < HASH_N || e.hash == fnv(T.data(), HASH_N)) && common(e, T) >= e.n;
    }

    bool make(const Config & c, size_t size, size_t data_off, size_t n_chunks, std::string & why) {
        (void) !ftruncate(fd_, 0);    // nobody else has it: the old pages go first
        const long long room = mem_available();
        if (room >= 0 && (long long) size > room) { why = "not enough free RAM for " + std::to_string(size / MB) + " MB"; return false; }
        if (ftruncate(fd_, (off_t) size)) { why = std::string("cannot size the file: ") + strerror(errno); return false; }
        // every page now: a tmpfs that is full later kills the process that touches the page (SIGBUS)
        for (size_t at = 0; at < size; at += PIECE) {
            int e;
            while ((e = posix_fallocate(fd_, (off_t) at, (off_t) std::min(PIECE, size - at))) == EINTR) {}
            if (e) { why = "no room for " + std::to_string(size / MB) + " MB in " + c.path + ": " + strerror(e); return false; }
        }
        void * m = mmap(nullptr, sizeof(Header), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (m == MAP_FAILED) { why = std::string("cannot map: ") + strerror(errno); return false; }
        Header & h = *(Header *) m;   // the rest is zero: every entry FREE
        h.version = VERSION; h.entry_size = sizeof(Entry); h.bytes = size; h.data_off = data_off; h.chunks = n_chunks;
        h.state_bytes = c.state_bytes; h.ident_len = c.ident.size();
        memcpy(h.ident, c.ident.data(), c.ident.size());
        h.magic.store(MAGIC, std::memory_order_release);
        munmap(m, sizeof(Header));
        return true;
    }

    // ---- copies
    // The file's pages are registered piece by piece on a thread of its own, so neither the start nor a request waits; a piece
    // that is not registered (yet) goes through the bounce buffers. ROCm maps a shared tmpfs mapping like any host memory
    // (svm_range or userptr, both by hmm_range_fault), but does not pin it: when Linux swaps or moves such a page, the driver
    // stops all queues of the process. mlock keeps the pages from being swapped, so without it nothing is registered.
    // Moving (memory compaction) stays possible: G9_CHAT_SHARE_REGISTER=0 copies through the bounce buffers only.
    void start_copies() {
        for (auto & b : bounce_) {
            if (hipHostMalloc((void **) &b.p, CHUNK) != hipSuccess) { b.p = nullptr; (void) hipGetLastError(); }
            else if (hipEventCreate(&b.ev) != hipSuccess) { b.ev = nullptr; (void) hipHostFree(b.p); b.p = nullptr; (void) hipGetLastError(); }
            if (!b.p) { bounce_ok_ = false; break; }
        }
        pieces_ = (chunks_ * CHUNK + PIECE - 1) / PIECE;
        reg_.reset(new std::atomic<uint8_t>[pieces_]);
        for (size_t p = 0; p < pieces_; ++p) reg_[p] = 0;
        const char * v = getenv("G9_CHAT_SHARE_REGISTER");
        if (v && !atoi(v)) return;
        int dev = 0;
        (void) hipGetDevice(&dev);
        reg_thread_ = std::thread([this, dev] {
            (void) hipSetDevice(dev);
            for (size_t p = 0; p < pieces_ && !quit_; ++p) {
                uint8_t * a = data_ + p * PIECE;
                const size_t n = std::min(PIECE, chunks_ * CHUNK - p * PIECE);
                const char * what = nullptr;
                if (mlock(a, n)) what = "mlock (start the container with --ulimit memlock=-1)";
                else if (hipHostRegister(a, n, hipHostRegisterMapped) != hipSuccess) { what = "hipHostRegister"; (void) hipGetLastError(); (void) munlock(a, n); }
                if (what) {
                    fprintf(stderr, "g9 chat share: %s failed after %zu of %zu MB: the rest is copied through a buffer\n", what, p * PIECE / MB, chunks_ * CHUNK / MB);
                    return;
                }
                reg_[p] = 1;
            }
        });
    }

    struct Bounce { uint8_t * p = nullptr; hipEvent_t ev = nullptr; bool busy = false; uint8_t * to = nullptr; size_t n = 0; };

    // Copies of one put or load, in stream order. finish() returns once all of them are done.
    class Copier {
    public:
        Copier(Impl & a, bool out, hipStream_t s, const std::function<bool()> * stop) : a_(a), out_(out), s_(s), stop_(stop && *stop ? stop : nullptr) {}
        ~Copier() { finish(); }
        bool add(const std::vector<uint32_t> & c, size_t off, void * dev, size_t bytes, hipStream_t s) {
            uint8_t * d = (uint8_t *) dev;
            if (!s) s = s_;
            if (std::find(streams_.begin(), streams_.end(), s) == streams_.end()) streams_.push_back(s);
            while (bytes) {
                if (!pause()) return false;
                size_t n;
                uint8_t * p = run(c, off, bytes, n);
                if (a_.reg_[(size_t) (p - a_.data_) / PIECE]) {
                    if (hipMemcpyAsync(out_ ? p : d, out_ ? d : p, n, out_ ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice, s) != hipSuccess) return false;
                } else {
                    n = std::min(n, CHUNK);
                    if (!bounce(p, d, n, s)) return false;
                }
                d += n; off += n; bytes -= n; flight_ += n;
            }
            return true;
        }
        bool host(const std::vector<uint32_t> & c, size_t off, const void * src, size_t bytes) {
            const uint8_t * q = (const uint8_t *) src;
            while (bytes) {
                if (stop_ && (*stop_)()) return false;
                size_t n;
                uint8_t * p = run(c, off, bytes, n);
                memcpy(p, q, n);
                q += n; off += n; bytes -= n;
            }
            return true;
        }
        bool finish() {
            const bool ok = settle();
            if (lk_.owns_lock()) lk_.unlock();
            return ok && !bad_;
        }
    private:
        // the longest stretch at off that is contiguous and within one registered piece
        uint8_t * run(const std::vector<uint32_t> & c, size_t off, size_t bytes, size_t & n) {
            size_t i = off / CHUNK;
            uint8_t * p = a_.data_ + c[i] * CHUNK + off % CHUNK;
            n = CHUNK - off % CHUNK;
            for (; n < bytes && i + 1 < c.size() && c[i + 1] == c[i] + 1 && c[i + 1] % (PIECE / CHUNK); ++i) n += CHUNK;
            n = std::min(n, bytes);
            return p;
        }
        bool pause() {
            if (flight_ >= FLIGHT && !settle()) return false;
            return !(stop_ && (*stop_)());
        }
        bool settle() {
            bool ok = true;
            for (auto & s : streams_) if (hipStreamSynchronize(s) != hipSuccess) ok = false;
            if (lk_.owns_lock()) for (auto & b : a_.bounce_) land(b, ok);
            flight_ = 0;
            bad_ |= !ok;
            return ok;
        }
        void land(Bounce & b, bool ok) { if (b.busy && b.to && ok) memcpy(b.to, b.p, b.n); b.busy = false; }
        bool bounce(uint8_t * p, uint8_t * d, size_t n, hipStream_t s) {
            if (!a_.bounce_ok_) return false;
            if (!lk_.owns_lock()) lk_ = std::unique_lock<std::mutex>(a_.bounce_mu_);
            Bounce & b = a_.bounce_[next_++ % N_BOUNCE];
            if (b.busy) {
                if (hipEventSynchronize(b.ev) != hipSuccess) return false;
                land(b, true);
            }
            if (!out_) memcpy(b.p, p, n);
            b.busy = true; b.to = out_ ? p : nullptr; b.n = n;
            if (hipMemcpyAsync(out_ ? b.p : d, out_ ? d : b.p, n, out_ ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice, s) != hipSuccess ||
                hipEventRecord(b.ev, s) != hipSuccess) { b.to = nullptr; return false; }
            return true;
        }
        Impl & a_;
        bool out_, bad_ = false;
        hipStream_t s_;
        const std::function<bool()> * stop_;
        std::vector<hipStream_t> streams_;
        std::unique_lock<std::mutex> lk_;   // the bounce buffers, once this copy needs them
        size_t next_ = 0, flight_ = 0;
    };

    static constexpr int N_BOUNCE = 4;
    int fd_ = -1, slot_ = -1;
    uint8_t * base_ = nullptr, * data_ = nullptr;
    size_t bytes_ = 0, chunks_ = 0, per_ = 0, pieces_ = 0;
    std::timed_mutex mu_;             // the file lock is one for the whole process
    std::mutex late_mu_, bounce_mu_;
    std::vector<Late> late_;
    std::vector<Seg> segs_;           // put's scratch, under the lock
    Bounce bounce_[N_BOUNCE];
    bool bounce_ok_ = true;
    std::unique_ptr<std::atomic<uint8_t>[]> reg_;
    std::atomic<bool> quit_{false};
    std::thread reg_thread_;
};

} // namespace

std::unique_ptr<SharedArchive> SharedArchive::open(const Config & c, std::string & why) {
    try {
        std::unique_ptr<Impl> a(new Impl());
        if (a->init(c, why)) return a;
    } catch (const std::exception & e) { why = e.what(); }
    return nullptr;
}

} // namespace g9
