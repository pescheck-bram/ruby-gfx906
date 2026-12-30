// Shared chat memory (G9_CHAT_SHARE, off by default): conversations kept in one tmpfs file that several g9-server
// processes on one host map, so a chat that moves to another card restores there what the first card has read.
// ConvArchive (ckpt.h) is the same idea inside one process, for conversations a slot lets go.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "ckpt.h"

namespace g9 {

class SharedArchive {
public:
    struct Config {
        std::string path;      // the tmpfs file, the same one in every process; made by the first
        size_t budget = 0;     // bytes of the whole file, every process's together
        size_t state_bytes = 0; // CheckpointStore::bytes_per_checkpoint()
        std::string ident;     // everything the bytes depend on: model and MTP files, KV type, context, layout, build. Another ident: not shared
    };
    // Null when the file cannot be used (why: one line for the log). The server then runs as without it.
    static std::unique_ptr<SharedArchive> open(const Config & c, std::string & why);
    virtual ~SharedArchive() = default;

    // An entry held for reading: it is neither evicted nor changed until release (or until its process dies).
    struct Ref { int entry = -1; uint64_t gen = 0; int point = -1; size_t n = 0; };
    // The longest point n <= max_n whose tokens are a prefix of T, compared token by token (0: none, nothing held).
    virtual size_t find(const std::vector<int32_t> & T, size_t max_n, Ref & ref) = 0;
    // The point's state into `state`, rows [0, n) into `rows` (seq regions for n). False: the slot must be treated as cleared.
    virtual bool load(const Ref & ref, const std::vector<StateRegion> & rows, const std::vector<StateRegion> & state, hipStream_t s) = 0;
    virtual void release(Ref & ref) = 0;

    // The slot's rows [0, n) are bit for bit those of this entry: put then copies only the rows past n.
    struct Origin { int entry = -1; uint64_t gen = 0; size_t n = 0; };
    using Point = ConvArchive::Point;
    // Keep tokens[0, n) (n = the longest point) with rows [0, n) and the points' states (src null: `live`). `stop` is asked
    // between copies: true gives up, and nothing half-written is ever visible. True when kept; `origin` then names the entry.
    virtual bool put(const std::vector<int32_t> & tokens, const std::vector<StateRegion> & rows, const std::vector<Point> & pts,
                     const std::vector<StateRegion> & live, hipStream_t s, Origin & origin, const std::function<bool()> & stop) = 0;

    struct Stats { size_t entries = 0, bytes = 0, budget = 0; };
    virtual Stats stats() = 0;
};

} // namespace g9
