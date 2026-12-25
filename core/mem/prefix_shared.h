/* prefix_shared.h -- one prefix cache for several engines of one model (--prefix-cache-shared).
 *
 * Each engine keeps its own prefix cache (core/mem/prefix.h): the index, the LRU and the snapshot
 * store are that process's. Copies of one model on different cards therefore each prefill a
 * prompt the others have already computed, and a balancer in front of them makes every long
 * prompt a miss on all but one. This is the tier below the host tier that they share: a file in a
 * directory every engine can map (a tmpfs, /dev/shm), holding cache entries and linear-state
 * snapshots by the same content keys the private caches use.
 *
 *     VRAM --(copy on idle)--> host tier --(export, once landed)--> shared file
 *       ^                          ^                                     |
 *       +-----(a hit restores)-----+--------(import at admission)--------+
 *
 * An engine never serves from the mapping. An admission whose chain runs past what the engine
 * holds copies the rest out of the file into its own host tier and snapshot store, and the
 * ordinary restore brings it to VRAM. The file is CPU memory only: no card reads it, so it need
 * not be pinned, and a slot another process is rewriting is never a transfer's source.
 *
 * What makes the bytes safe to serve:
 *
 *   identity   the file's name is a hash of everything that decides whether KV bytes are valid
 *              (the model file, the build, tensor parallelism, the cache dtypes, every group's
 *              layout: Engine::prefix_file_identity), and the header holds the string. Engines of
 *              another model or layout open another file.
 *   tokens     a slot holds its entry's token ids; an index hit is compared against the prompt.
 *   checksum   a slot's payload is summed when written; a reader sums its own private copy and
 *              takes it only if that matches, so a slot recycled or torn under the copy is a miss.
 *   lineage    a snapshot is the state after one exact run of bytes. An entry's lineage is a hash
 *              of its parent's lineage and its own payload sum, so it names the bytes of the
 *              whole chain below it; a snapshot records the lineage it was computed over, and an
 *              importer takes it only for a chain of that lineage (PrefixCache::shared_import).
 *              Two engines that computed the same prompt in different step shapes hold KV that
 *              differs at rounding level; the keys are equal and the lineages are not.
 *
 * Concurrency. Processes may be in different containers, so a pthread mutex in the mapping is not
 * used: its robust-owner bookkeeping names thread ids, which collide across pid namespaces. The
 * index is guarded by an open-file-description lock on the file, which the kernel drops when its
 * holder dies. Payload copies run outside the lock under a per-slot generation: a writer bumps it
 * (under the lock) before it touches a slot and again when the slot is ready, and a reader takes
 * a copy only if the generation it saw before is the one it sees after.
 *
 * A holder that dies inside an index update leaves the header's `dirty` flag set; the next locker
 * rebuilds the index from the slot headers. A writer that dies mid-payload leaves a slot Writing;
 * it is reclaimed once stale. Nothing is ever repaired by trusting a payload: a slot is served
 * only through the checks above.
 *
 * The file outlives its engines on purpose: an engine that restarts finds the cache its
 * neighbours kept, and after all of them stop the next start is warm for as long as the tmpfs
 * lives. Removing the file is the operator's (rm, or a reboot).
 */
#pragma once
#include "mem/prefix.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace rad {

class SharedPrefixStore {
public:
    struct Geometry {
        int64_t entry_bytes  = 0;   /* one host-tier slot (IdleTiers::entry_bytes) */
        int64_t ckpt_bytes   = 0;   /* one snapshot slot; 0 on a model with none */
        int64_t block_tokens = 0;   /* tokens an entry covers */
    };
    struct Options {
        int64_t  cap_bytes = 0;     /* the file's size when this process creates it */
        /* Percent of the file given to snapshots on a model that has them. */
        int      ckpt_pct  = 25;
        /* An entry or snapshot unused this long is a miss and the first to be replaced. 0: never. */
        uint64_t ttl_ns    = 0;
        /* A slot used this recently is not given up for a new one: a chain being stored that is
         * larger than the file would otherwise replace its own start with its end. */
        uint64_t fresh_ns  = 2000000000ull;
        /* Slots looked at for one to give up when the file is full; the least recently used of
         * them goes. More is closer to exact LRU and longer under the file's lock. */
        int      evict_sample = 64;
    };
    /* ttl_ns, fresh_ns and evict_sample are the file's, not the engine's: whoever makes the file
     * writes them to its header and every engine that joins follows them, so all agree on what
     * is expired and what goes first. set_policy changes them for everyone at once. */

    SharedPrefixStore() = default;
    ~SharedPrefixStore();
    SharedPrefixStore(const SharedPrefixStore&)            = delete;
    SharedPrefixStore& operator=(const SharedPrefixStore&) = delete;

    /* Maps DIR/radiance-prefix-<identity hash>.shm, creating and sizing it when it is not there.
     * An existing file keeps the size it was made with. RAD_E_FORMAT when a file of that name
     * does not hold this identity and geometry (left alone, and the store stays off). */
    int  open(const std::string& dir, const std::string& identity, const Geometry& g,
              const Options& o);
    void close();
    bool enabled() const { return base_ != nullptr; }
    const std::string& path() const { return path_; }
    int64_t entry_slots() const { return n_e_; }
    int64_t ckpt_slots()  const { return n_c_; }
    int64_t file_bytes()  const { return map_bytes_; }

    /* ---------------- sums ---------------- */
    /* The payload checksum. Not cryptographic: it tells a recycled, torn or damaged slot from the
     * bytes that were stored, at memory speed. */
    static uint64_t sum(const void* p, size_t n);
    /* The lineage of a chain's first entry's parent. */
    static constexpr uint64_t kRootLineage = 0x52414450524546ull;   /* "RADPREF" */
    /* Never 0, which stands for "not known". */
    static uint64_t lineage(uint64_t parent, uint64_t payload_sum, const BlockHash& key);

    /* ---------------- entries ---------------- */
    struct Meta {
        uint64_t sum = 0, lin = 0;
        int64_t  depth = 0;
        uint8_t  n_children = 0;
        bool     has_ckpt = false;   /* a snapshot stands at this key (find_run only) */
        uint64_t ck_lin = 0;         /* its lineage */
        int64_t  ck_pos = 0;
    };
    /* How many of keys[0..n) the file holds from the first on, each with the tokens the caller
     * has for it (`tokens` holds n x block_tokens ids). One lock for the whole run; the entries
     * and the snapshots found are stamped as used. */
    int64_t find_run(const BlockHash* keys, int64_t n, const int32_t* tokens,
                     std::vector<Meta>* out);
    bool    find(const BlockHash& key, Meta* out);
    /* Copies the entry's payload to `dst` (entry_bytes). False when it is not there, has another
     * sum than `want_sum` (nonzero: the variant find_run reported), or did not survive the copy. */
    bool    read_entry(const BlockHash& key, void* dst, uint64_t want_sum, Meta* out);

    enum class Put : uint8_t {
        Stored,      /* written */
        Exists,      /* already there with these bytes */
        Differs,     /* already there with other bytes (another engine's rounding); kept */
        Refused,     /* no slot could be given up, or the write lost its slot */
    };
    Put put_entry(const BlockHash& key, const int32_t* tokens, const void* bytes, uint64_t sum,
                  uint64_t lin, int64_t depth, uint8_t n_children);

    /* ---------------- snapshots ---------------- */
    bool read_ckpt(const BlockHash& prefix, void* dst, uint64_t want_lin, int64_t* pos_out);
    Put  put_ckpt(const BlockHash& prefix, int64_t pos, uint64_t lin, const void* bytes);

    /* ---------------- counters ----------------
     * Kept in the file, so they are every engine's together since the file was made. */
    struct Stats {
        int64_t entries = 0, ckpts = 0;            /* held now */
        int64_t entry_puts = 0, ckpt_puts = 0;
        int64_t entry_reads = 0, ckpt_reads = 0;
        int64_t evictions = 0, ckpt_evictions = 0;
        int64_t differs = 0;                       /* puts that found other bytes under the key */
        int64_t bad_reads = 0;                     /* copies a checksum or generation refused */
        int64_t rebuilds = 0;                      /* index rebuilt after a holder died */
    };
    Stats stats() const;

    /* What a read from the file costs here, in nanoseconds a byte: a copy and a sum of up to
     * `max_bytes` of entry payload spread over the file, as read_entry does them, whatever the
     * slots hold. 0 when the store is off. Takes no lock and serves nothing. */
    double probe_ns_per_byte(int64_t max_bytes) const;

    /* ---------------- administration (tools/rad_pshare.cpp) ----------------
     * attach() maps an existing file whatever model it was made for; nothing may be put or read
     * through such a handle, only the calls below. */
    int attach(const std::string& file);
    struct Info {
        std::string identity;
        int64_t file_bytes = 0, entry_bytes = 0, ckpt_bytes = 0, block_tokens = 0;
        int64_t entry_slots = 0, ckpt_slots = 0;
        uint64_t ttl_ns = 0, fresh_ns = 0;
        int64_t evict_sample = 0;
        /* Seconds since the least and most recently used entry was used; -1 with none held. */
        double  oldest_s = -1, newest_s = -1;
        Stats   stats;
    };
    Info info();
    /* Each argument: a negative value keeps what the file has. */
    void set_policy(int64_t ttl_ns, int64_t fresh_ns, int64_t evict_sample);
    /* Forgets every entry and snapshot; engines that have the file open go on using it. Returns
     * how many objects went. */
    int64_t clear();

private:
    struct Header;
    struct Slot;
    struct Table;
    class  Lock;

    Table   table(bool ckpt) const;
    int32_t idx_find(const Table& t, const BlockHash& key) const;
    void    idx_insert(const Table& t, const BlockHash& key, int32_t slot);
    void    idx_erase(const Table& t, const BlockHash& key);
    void    rebuild(const Table& t);
    void    recover();                          /* under the lock, when `dirty` was left set */
    int32_t take_slot(const Table& t, uint64_t now);
    bool    expired(const Slot& s, uint64_t now) const;
    Put     put(bool ckpt, const BlockHash& key, const int32_t* tokens, const void* bytes,
                uint64_t sum, uint64_t lin, int64_t depth, uint8_t n_children);
    bool    read(bool ckpt, const BlockHash& key, void* dst, uint64_t want_sum,
                 uint64_t want_lin, Meta* out);

    std::string path_;
    int      fd_ = -1;
    char*    base_ = nullptr;
    int64_t  map_bytes_ = 0;
    Header*  hdr_ = nullptr;
    Geometry geo_;
    int64_t  n_e_ = 0, n_c_ = 0;
    /* An open-file-description lock is the description's: this process's threads would all hold
     * it at once. They take this first. */
    mutable std::mutex mu_;
};

}  /* namespace rad */
