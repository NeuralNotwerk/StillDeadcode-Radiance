/* prefix_shared.cpp -- the file several engines of one model share a prefix cache through; see
 * prefix_shared.h.
 *
 * Layout, native byte order and this build's struct layout (the identity names the build):
 *
 *   header        kHeaderBytes: the fields below, then the identity string
 *   entry index   u32[idx_e]   slot + 1, 0 empty; linear probing, deletion by backward shift
 *   ckpt index    u32[idx_c]
 *   entry slots   Slot[n_e]    key, generation, sums, stamps
 *   ckpt slots    Slot[n_c]
 *   entry tokens  i32[n_e x block_tokens]
 *   entry bytes   n_e x entry_bytes, page aligned
 *   ckpt bytes    n_c x ckpt_bytes, page aligned
 */
#include "mem/prefix_shared.h"

#include "rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <ctime>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace rad {

namespace {

constexpr uint64_t kMagic       = 0x4853584650444152ull;   /* "RADPFXSH" */
constexpr uint32_t kVersion     = 2;
constexpr int64_t  kHeaderBytes = 65536;
constexpr int64_t  kPage        = 4096;
constexpr uint32_t kFree = 0, kWriting = 1, kReady = 2;
/* A slot left Writing this long belongs to a writer that died. A live one finishes a payload in
 * milliseconds. */
constexpr uint64_t kStaleWriteNs = 60ull * 1000000000ull;

uint64_t now_ns() {
    /* CLOCK_MONOTONIC is the host's, the same in every container on it, and the file does not
     * outlive a boot, so stamps compare across the engines that share it. */
    struct timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

int64_t round_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

int64_t pow2_at_least(int64_t v) {
    int64_t p = 16;
    while (p < v) p <<= 1;
    return p;
}

/* 128 bits of the identity, for the file's name and a quick compare. */
void id_hash(const std::string& id, uint64_t* hi, uint64_t* lo) {
    uint64_t a = 0xcbf29ce484222325ull, b = 0x84222325cbf29ce4ull;
    for (unsigned char c : id) {
        a = (a ^ c) * 0x100000001b3ull;
        b = (b ^ c) * 0x9e3779b97f4a7c15ull;
        b ^= b >> 32;
    }
    *hi = mix64(a ^ id.size());
    *lo = mix64(b + id.size());
}

}  // namespace

/* ------------------------------------------------------------------ the mapped structs */

struct SharedPrefixStore::Slot {
    BlockHash key;
    /* Bumped under the lock whenever the slot changes hands or state; read without it by a
     * reader checking that its copy was not written under. */
    std::atomic<uint64_t> gen;
    uint64_t sum;        /* the payload's checksum */
    uint64_t lin;        /* lineage */
    uint64_t used_ns;    /* last put or hit; while Writing, when the write began */
    int64_t  depth;      /* an entry's block index in its chain; a snapshot's token position */
    uint32_t state;
    uint8_t  n_children;
    uint8_t  pad[3];
};

struct SharedPrefixStore::Header {
    uint64_t magic;      /* written last when the file is made */
    uint32_t version;
    uint32_t slot_size;  /* sizeof(Slot): a build with another layout does not read this file */
    uint64_t id_hi, id_lo;
    int64_t  entry_bytes, ckpt_bytes, block_tokens;
    int64_t  file_bytes;
    int64_t  n_e, n_c;
    int64_t  idx_e, idx_c;
    int64_t  off_eidx, off_cidx, off_eslot, off_cslot, off_etok, off_epay, off_cpay;
    /* Set for the length of every locked section. Found set by a locker, the last holder died
     * inside one. */
    std::atomic<uint32_t> dirty;
    uint32_t pad;
    int64_t  hand_e, hand_c;
    int64_t  used_e, used_c;        /* slots not Free */
    int64_t  ready_e, ready_c;      /* slots Ready */
    int64_t  entry_puts, ckpt_puts, entry_reads, ckpt_reads;
    int64_t  evictions, ckpt_evictions, differs, rebuilds;
    std::atomic<int64_t> bad_reads;
    /* The policy every engine follows (Options). */
    uint64_t ttl_ns, fresh_ns;
    int64_t  evict_sample;
    uint32_t id_len;
    char     id[1];                 /* id_len bytes, truncated to what the header holds */
};

static_assert(sizeof(std::atomic<uint64_t>) == 8, "the slot generation is one word in the file");

struct SharedPrefixStore::Table {
    uint32_t* idx = nullptr;
    int64_t   idx_n = 0;
    Slot*     slots = nullptr;
    int64_t   n = 0;
    char*     pay = nullptr;
    int64_t   pay_bytes = 0;
    int32_t*  tok = nullptr;        /* entries only */
    int64_t*  hand = nullptr;
    int64_t*  used = nullptr;
    int64_t*  ready = nullptr;
    int64_t*  evicted = nullptr;
};

/* The process's threads first, then the file. Every section may stamp a slot, so each one is
 * bracketed by `dirty`; a section that finds it set repairs the index before it reads it. */
class SharedPrefixStore::Lock {
public:
    explicit Lock(SharedPrefixStore* s) : s_(s), lk_(s->mu_) {
        struct flock fl{};
        fl.l_type = F_WRLCK;
        fl.l_whence = SEEK_SET;
        while (::fcntl(s_->fd_, F_OFD_SETLKW, &fl) != 0 && errno == EINTR) {}
        if (s_->hdr_->dirty.exchange(1, std::memory_order_acq_rel) != 0) s_->recover();
    }
    ~Lock() {
        s_->hdr_->dirty.store(0, std::memory_order_release);
        struct flock fl{};
        fl.l_type = F_UNLCK;
        fl.l_whence = SEEK_SET;
        (void)::fcntl(s_->fd_, F_OFD_SETLK, &fl);
    }
private:
    SharedPrefixStore* s_;
    std::lock_guard<std::mutex> lk_;
};

/* ------------------------------------------------------------------ sums */

uint64_t SharedPrefixStore::sum(const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    const size_t n0 = n;
    /* Four independent lanes: one multiply chain runs at the multiplier's latency, four at its
     * throughput, and a payload is hundreds of megabytes on a long prompt. */
    uint64_t h[4] = { 0xcbf29ce484222325ull, 0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full,
                      0x165667b19e3779f9ull };
    for (; n >= 32; n -= 32, b += 32) {
        uint64_t w[4];
        std::memcpy(w, b, 32);
        for (int k = 0; k < 4; ++k) {
            h[k] = (h[k] ^ w[k]) * 0x100000001b3ull;
            h[k] ^= h[k] >> 29;
        }
    }
    for (; n >= 8; n -= 8, b += 8) {
        uint64_t w;
        std::memcpy(&w, b, 8);
        h[0] = (h[0] ^ w) * 0x100000001b3ull;
        h[0] ^= h[0] >> 29;
    }
    for (; n; --n, ++b) h[1] = (h[1] ^ *b) * 0x100000001b3ull;
    uint64_t x = mix64(h[0] ^ n0);
    x = mix64(x ^ h[1]);
    x = mix64(x ^ h[2]);
    x = mix64(x ^ h[3]);
    return x;
}

uint64_t SharedPrefixStore::lineage(uint64_t parent, uint64_t payload_sum, const BlockHash& key) {
    uint64_t x = mix64(parent ^ 0x6c696e65616765ull);
    x = mix64(x ^ payload_sum);
    x = mix64(x ^ key.hi);
    x = mix64(x ^ key.lo);
    return x ? x : 1;
}

/* ------------------------------------------------------------------ open and close */

SharedPrefixStore::~SharedPrefixStore() { close(); }

void SharedPrefixStore::close() {
    if (base_) ::munmap(base_, (size_t)map_bytes_);
    if (fd_ >= 0) ::close(fd_);
    base_ = nullptr;
    hdr_ = nullptr;
    fd_ = -1;
    map_bytes_ = 0;
    n_e_ = n_c_ = 0;
}

int SharedPrefixStore::open(const std::string& dir, const std::string& identity,
                            const Geometry& g, const Options& o) {
    close();
    if (dir.empty() || identity.empty() || g.entry_bytes <= 0 || g.block_tokens <= 0 ||
        g.ckpt_bytes < 0)
        return RAD_E_INVAL;
    uint64_t hi = 0, lo = 0;
    id_hash(identity, &hi, &lo);
    path_ = fmt("%s/radiance-prefix-%016llx%016llx.shm", dir.c_str(), (unsigned long long)hi,
                (unsigned long long)lo);

    /* Owner-only: the file holds every stored conversation's token ids, and its bytes are served
     * as KV, so only a file this server's user owns and nobody else can change is mapped. */
    const int fd = ::open(path_.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        RAD_WARN("shared prefix cache: cannot open %s: %s", path_.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    struct Closer {
        int fd; bool keep = false;
        ~Closer() { if (!keep) ::close(fd); }
    } closer{ fd };
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
        (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        RAD_WARN("shared prefix cache: %s is not a regular file owned and writable only by this "
                 "server's user; not used", path_.c_str());
        return RAD_E_FORMAT;
    }
    struct statfs sfs{};
    if (::fstatfs(fd, &sfs) == 0 && sfs.f_type != 0x01021994 /* tmpfs */ &&
        sfs.f_type != 0x958458f6 /* hugetlbfs */)
        RAD_WARN("shared prefix cache: %s is not on a tmpfs; the cache is written through to "
                 "whatever backs it", dir.c_str());

    /* Making and checking the file happen under the lock every later section takes, so two
     * engines starting together make it once. */
    struct flock fl{};
    fl.l_type = F_WRLCK;
    fl.l_whence = SEEK_SET;
    while (::fcntl(fd, F_OFD_SETLKW, &fl) != 0) {
        if (errno == EINTR) continue;
        RAD_WARN("shared prefix cache: cannot lock %s: %s", path_.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    struct Unlock {
        int fd;
        ~Unlock() {
            struct flock u{};
            u.l_type = F_UNLCK;
            u.l_whence = SEEK_SET;
            (void)::fcntl(fd, F_OFD_SETLK, &u);
        }
    } unlock{ fd };
    if (::fstat(fd, &st) != 0) return RAD_E_IO;

    /* A file with bytes and no magic was being made when its maker died: nobody is making it now
     * (the lock is ours), so it is made again. */
    bool make = st.st_size == 0;
    if (!make && st.st_size >= kHeaderBytes) {
        void* m = ::mmap(nullptr, (size_t)kHeaderBytes, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) return RAD_E_IO;
        make = static_cast<const Header*>(m)->magic != kMagic;
        ::munmap(m, (size_t)kHeaderBytes);
    } else if (!make) {
        make = true;
    }

    if (make) {
        if (o.cap_bytes <= kHeaderBytes) {
            RAD_WARN("shared prefix cache: --prefix-cache-shared-mib is too small to make %s",
                     path_.c_str());
            return RAD_E_INVAL;
        }
        /* Per-slot costs: the payload, its header, its index words (the index is at least twice
         * the slots) and, for an entry, its token ids. */
        const int64_t e_each = g.entry_bytes + (int64_t)sizeof(Slot) + 16 +
                               g.block_tokens * (int64_t)sizeof(int32_t);
        const int64_t c_each = g.ckpt_bytes + (int64_t)sizeof(Slot) + 16;
        const int pct = std::min(90, std::max(1, o.ckpt_pct));
        int64_t n_c = g.ckpt_bytes > 0 ? (o.cap_bytes / 100 * pct) / c_each : 0;
        if (g.ckpt_bytes > 0 && n_c < 1) {
            RAD_WARN("shared prefix cache: %s of %s holds no snapshot (%s each); a larger "
                     "--prefix-cache-shared-mib is needed", humanb(o.cap_bytes / 100 * pct).c_str(),
                     humanb(o.cap_bytes).c_str(), humanb(g.ckpt_bytes).c_str());
            return RAD_E_INVAL;
        }
        int64_t n_e = (o.cap_bytes - kHeaderBytes - n_c * c_each - 4 * kPage) / e_each;
        Header h{};
        auto lay = [&](int64_t ne) {
            h.n_e = ne; h.n_c = n_c;
            h.idx_e = pow2_at_least(2 * ne);
            h.idx_c = n_c > 0 ? pow2_at_least(2 * n_c) : 0;
            int64_t off = kHeaderBytes;
            h.off_eidx = off;  off += h.idx_e * 4;
            h.off_cidx = off;  off += h.idx_c * 4;
            off = round_up(off, 64);
            h.off_eslot = off; off += ne * (int64_t)sizeof(Slot);
            h.off_cslot = off; off += n_c * (int64_t)sizeof(Slot);
            h.off_etok = off;  off += ne * g.block_tokens * (int64_t)sizeof(int32_t);
            off = round_up(off, kPage);
            h.off_epay = off;  off += ne * g.entry_bytes;
            off = round_up(off, kPage);
            h.off_cpay = off;  off += n_c * g.ckpt_bytes;
            return round_up(off, kPage);
        };
        int64_t size = 0;
        while (n_e > 0 && (size = lay(n_e)) > o.cap_bytes) --n_e;   /* the index rounds up */
        if (n_e < 16 || n_e > INT32_MAX - 1 || n_c > INT32_MAX - 1) {
            RAD_WARN("shared prefix cache: %s holds %lld entries of %s; a larger "
                     "--prefix-cache-shared-mib is needed", humanb(o.cap_bytes).c_str(),
                     (long long)std::max<int64_t>(n_e, 0), humanb(g.entry_bytes).c_str());
            return RAD_E_INVAL;
        }
        /* Every page now, not at first touch: a tmpfs that runs out under a mapped write kills
         * the process with SIGBUS, and here it is an error at start instead. */
        if (::ftruncate(fd, 0) != 0) return RAD_E_IO;
        const int fa = ::posix_fallocate(fd, 0, size);
        if (fa != 0) {
            RAD_WARN("shared prefix cache: cannot reserve %s in %s: %s", humanb(size).c_str(),
                     dir.c_str(), std::strerror(fa));
            (void)::ftruncate(fd, 0);
            return RAD_E_NOMEM;
        }
        void* m = ::mmap(nullptr, (size_t)size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) { (void)::ftruncate(fd, 0); return RAD_E_NOMEM; }
        Header* H = static_cast<Header*>(m);
        std::memset(m, 0, (size_t)h.off_etok);   /* header, indexes and slot headers */
        const uint64_t magic = kMagic;
        h.version = kVersion;
        h.slot_size = (uint32_t)sizeof(Slot);
        h.id_hi = hi; h.id_lo = lo;
        h.entry_bytes = g.entry_bytes; h.ckpt_bytes = g.ckpt_bytes; h.block_tokens = g.block_tokens;
        h.file_bytes = size;
        /* Field by field: Header holds atomics and is not assignable. */
        H->version = h.version; H->slot_size = h.slot_size;
        H->id_hi = h.id_hi; H->id_lo = h.id_lo;
        H->entry_bytes = h.entry_bytes; H->ckpt_bytes = h.ckpt_bytes;
        H->block_tokens = h.block_tokens; H->file_bytes = h.file_bytes;
        H->n_e = h.n_e; H->n_c = h.n_c; H->idx_e = h.idx_e; H->idx_c = h.idx_c;
        H->off_eidx = h.off_eidx; H->off_cidx = h.off_cidx; H->off_eslot = h.off_eslot;
        H->off_cslot = h.off_cslot; H->off_etok = h.off_etok; H->off_epay = h.off_epay;
        H->off_cpay = h.off_cpay;
        H->ttl_ns = o.ttl_ns;
        H->fresh_ns = o.fresh_ns;
        H->evict_sample = std::clamp(o.evict_sample, 1, 4096);
        const size_t room = (size_t)kHeaderBytes - offsetof(Header, id);
        H->id_len = (uint32_t)std::min(identity.size(), room);
        std::memcpy(H->id, identity.data(), H->id_len);
        H->magic = magic;
        base_ = static_cast<char*>(m);
        map_bytes_ = size;
        RAD_INFO("shared prefix cache: made %s, %s: %lld entries (%lld tokens) and %lld "
                 "snapshot(s)", path_.c_str(), humanb(size).c_str(), (long long)h.n_e,
                 (long long)(h.n_e * g.block_tokens), (long long)h.n_c);
    } else {
        void* m = ::mmap(nullptr, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) return RAD_E_NOMEM;
        const Header* H = static_cast<const Header*>(m);
        const size_t room = (size_t)kHeaderBytes - offsetof(Header, id);
        const size_t want_len = std::min(identity.size(), room);
        const bool same = H->version == kVersion && H->slot_size == sizeof(Slot) &&
                          H->id_hi == hi && H->id_lo == lo && H->id_len == want_len &&
                          std::memcmp(H->id, identity.data(), want_len) == 0 &&
                          H->entry_bytes == g.entry_bytes && H->ckpt_bytes == g.ckpt_bytes &&
                          H->block_tokens == g.block_tokens && H->file_bytes == st.st_size &&
                          H->n_e > 0 && H->off_cpay + H->n_c * H->ckpt_bytes <= st.st_size;
        if (!same) {
            ::munmap(m, (size_t)st.st_size);
            RAD_WARN("shared prefix cache: %s was made for another model, build or KV layout; "
                     "it is left alone and the shared cache is off. Remove it to start over",
                     path_.c_str());
            return RAD_E_FORMAT;
        }
        base_ = static_cast<char*>(m);
        map_bytes_ = st.st_size;
        if (o.cap_bytes > 0 && o.cap_bytes / 2 > map_bytes_)
            RAD_WARN("shared prefix cache: %s is %s, the size it was made with, not the %s asked "
                     "for; remove it while no engine has it open to resize", path_.c_str(),
                     humanb(map_bytes_).c_str(), humanb(o.cap_bytes).c_str());
        RAD_INFO("shared prefix cache: joined %s, %s: %lld of %lld entries and %lld of %lld "
                 "snapshot(s) held", path_.c_str(), humanb(map_bytes_).c_str(),
                 (long long)H->ready_e, (long long)H->n_e, (long long)H->ready_c,
                 (long long)H->n_c);
        if (H->ttl_ns != o.ttl_ns || H->fresh_ns != o.fresh_ns ||
            H->evict_sample != std::clamp(o.evict_sample, 1, 4096))
            RAD_INFO("shared prefix cache: %s keeps the policy it was made with (ttl %llu s, "
                     "just-used guard %llu ms, eviction sample %lld), not this engine's (ttl "
                     "%llu s, guard %llu ms, sample %d); rad-pshare policy changes it for "
                     "every engine", path_.c_str(), (unsigned long long)(H->ttl_ns / 1000000000ull),
                     (unsigned long long)(H->fresh_ns / 1000000ull), (long long)H->evict_sample,
                     (unsigned long long)(o.ttl_ns / 1000000000ull),
                     (unsigned long long)(o.fresh_ns / 1000000ull), o.evict_sample);
    }
    hdr_ = reinterpret_cast<Header*>(base_);
    geo_ = g;
    n_e_ = hdr_->n_e;
    n_c_ = hdr_->n_c;
    fd_ = fd;
    closer.keep = true;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the index */

SharedPrefixStore::Table SharedPrefixStore::table(bool ckpt) const {
    Table t;
    Header* h = hdr_;
    if (ckpt) {
        t.idx = reinterpret_cast<uint32_t*>(base_ + h->off_cidx);
        t.idx_n = h->idx_c;
        t.slots = reinterpret_cast<Slot*>(base_ + h->off_cslot);
        t.n = h->n_c;
        t.pay = base_ + h->off_cpay;
        t.pay_bytes = h->ckpt_bytes;
        t.hand = &h->hand_c; t.used = &h->used_c; t.ready = &h->ready_c;
        t.evicted = &h->ckpt_evictions;
    } else {
        t.idx = reinterpret_cast<uint32_t*>(base_ + h->off_eidx);
        t.idx_n = h->idx_e;
        t.slots = reinterpret_cast<Slot*>(base_ + h->off_eslot);
        t.n = h->n_e;
        t.pay = base_ + h->off_epay;
        t.pay_bytes = h->entry_bytes;
        t.tok = reinterpret_cast<int32_t*>(base_ + h->off_etok);
        t.hand = &h->hand_e; t.used = &h->used_e; t.ready = &h->ready_e;
        t.evicted = &h->evictions;
    }
    return t;
}

static inline int64_t home_of(const BlockHash& k, int64_t idx_n) {
    return (int64_t)((k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull)) & (uint64_t)(idx_n - 1));
}

int32_t SharedPrefixStore::idx_find(const Table& t, const BlockHash& key) const {
    if (t.idx_n <= 0) return -1;
    const int64_t mask = t.idx_n - 1;
    for (int64_t i = home_of(key, t.idx_n), n = 0; n < t.idx_n; i = (i + 1) & mask, ++n) {
        const uint32_t v = t.idx[i];
        if (v == 0) return -1;
        /* A word that names no slot is damage; it is not followed. */
        if ((int64_t)v > t.n) return -1;
        if (t.slots[v - 1].key == key) return (int32_t)(v - 1);
    }
    return -1;
}

void SharedPrefixStore::idx_insert(const Table& t, const BlockHash& key, int32_t slot) {
    const int64_t mask = t.idx_n - 1;
    for (int64_t i = home_of(key, t.idx_n), n = 0; n < t.idx_n; i = (i + 1) & mask, ++n) {
        if (t.idx[i] == 0) { t.idx[i] = (uint32_t)slot + 1; return; }
    }
}

void SharedPrefixStore::idx_erase(const Table& t, const BlockHash& key) {
    const int64_t mask = t.idx_n - 1;
    int64_t i = home_of(key, t.idx_n);
    for (int64_t n = 0;; i = (i + 1) & mask, ++n) {
        const uint32_t v = t.idx[i];
        if (v == 0 || n >= t.idx_n || (int64_t)v > t.n) return;
        if (t.slots[v - 1].key == key) break;
    }
    /* Backward shift: every later word of the run moves into the hole unless its home lies
     * cyclically after the hole, so no lookup ever meets an empty word before its key. */
    for (int64_t j = i;;) {
        j = (j + 1) & mask;
        const uint32_t v = t.idx[j];
        if (v == 0) break;
        if ((int64_t)v > t.n) break;
        const int64_t k = home_of(t.slots[v - 1].key, t.idx_n);
        const bool stays = i <= j ? (i < k && k <= j) : (i < k || k <= j);
        if (stays) continue;
        t.idx[i] = v;
        i = j;
    }
    t.idx[i] = 0;
}

void SharedPrefixStore::rebuild(const Table& t) {
    if (t.idx_n <= 0) return;
    std::memset(t.idx, 0, (size_t)t.idx_n * sizeof(uint32_t));
    int64_t used = 0, ready = 0;
    for (int64_t s = 0; s < t.n; ++s) {
        Slot& S = t.slots[s];
        if (S.state == kReady) {
            /* Two slots under one key: the update that died was storing the second. */
            if (idx_find(t, S.key) >= 0) {
                S.state = kFree;
                S.gen.fetch_add(1, std::memory_order_acq_rel);
                continue;
            }
            idx_insert(t, S.key, (int32_t)s);
            ++used; ++ready;
        } else if (S.state == kWriting) {
            ++used;     /* its writer finishes it or take_slot reclaims it */
        } else {
            S.state = kFree;
        }
    }
    *t.used = used;
    *t.ready = ready;
    if (*t.hand < 0 || *t.hand >= t.n) *t.hand = 0;
}

void SharedPrefixStore::recover() {
    rebuild(table(false));
    if (hdr_->n_c > 0) rebuild(table(true));
    ++hdr_->rebuilds;
    RAD_WARN("shared prefix cache: %s was left mid-update by a process that died; its index was "
             "rebuilt from %lld entries and %lld snapshot(s)", path_.c_str(),
             (long long)hdr_->ready_e, (long long)hdr_->ready_c);
}

bool SharedPrefixStore::expired(const Slot& s, uint64_t now) const {
    const uint64_t ttl = hdr_->ttl_ns;
    return ttl > 0 && now > s.used_ns && now - s.used_ns > ttl;
}

/* A slot for a new object: a free one, else the least valuable of a sample (expired first, then
 * the least recently used, and among slots used at the same moment the deepest, as the host tier
 * orders its own). -1 when everything sampled is fresh or being written. */
int32_t SharedPrefixStore::take_slot(const Table& t, uint64_t now) {
    if (t.n <= 0) return -1;
    if (*t.used < t.n) {
        for (int64_t k = 0; k < t.n; ++k) {
            const int64_t s = (*t.hand + k) % t.n;
            if (t.slots[s].state != kFree) continue;
            *t.hand = (s + 1) % t.n;
            return (int32_t)s;
        }
        *t.used = t.n;    /* the count had drifted; fall through to eviction */
    }
    int64_t best = -1;
    bool best_dead = false;
    const int64_t sample = std::min<int64_t>(std::clamp<int64_t>(hdr_->evict_sample, 1, 4096), t.n);
    const uint64_t fresh = hdr_->fresh_ns;
    for (int64_t k = 0; k < sample; ++k) {
        const int64_t s = (*t.hand + k) % t.n;
        const Slot& S = t.slots[s];
        if (S.state == kWriting) {
            if (now > S.used_ns && now - S.used_ns > kStaleWriteNs) { best = s; best_dead = true; break; }
            continue;
        }
        if (S.state != kReady) { best = s; best_dead = true; break; }
        if (expired(S, now)) { best = s; best_dead = true; break; }
        if (fresh > 0 && (now <= S.used_ns || now - S.used_ns < fresh)) continue;
        if (best < 0) { best = s; continue; }
        const Slot& B = t.slots[best];
        if (S.used_ns < B.used_ns || (S.used_ns == B.used_ns && S.depth > B.depth)) best = s;
    }
    *t.hand = (*t.hand + sample) % t.n;
    if (best < 0) return -1;
    (void)best_dead;
    Slot& V = t.slots[best];
    if (V.state == kReady) {
        idx_erase(t, V.key);
        --*t.ready;
        ++*t.evicted;
    }
    if (V.state != kFree) --*t.used;
    V.state = kFree;
    V.gen.fetch_add(1, std::memory_order_acq_rel);
    return (int32_t)best;
}

/* ------------------------------------------------------------------ put and read */

SharedPrefixStore::Put SharedPrefixStore::put(bool ckpt, const BlockHash& key,
                                              const int32_t* tokens, const void* bytes,
                                              uint64_t sum_v, uint64_t lin, int64_t depth,
                                              uint8_t n_children) {
    if (!enabled() || !bytes) return Put::Refused;
    const Table t = table(ckpt);
    if (t.n <= 0) return Put::Refused;
    /* What is already under the key: the same object, or another engine's bytes for it. A
     * snapshot is the same when it was computed over the same lineage. */
    auto same = [&](const Slot& S) { return ckpt ? S.lin == lin : S.sum == sum_v; };
    int32_t slot = -1;
    uint64_t g = 0;
    {
        Lock lk(this);
        const uint64_t now = now_ns();
        const int32_t have = idx_find(t, key);
        if (have >= 0) {
            Slot& S = t.slots[have];
            if (!expired(S, now)) {
                if (same(S)) { S.used_ns = now; return Put::Exists; }
                ++hdr_->differs;
                return Put::Differs;
            }
            /* Expired: nothing reads it any more (find and read treat it as a miss), so the new
             * bytes replace it. */
            idx_erase(t, key);
            S.state = kFree;
            S.gen.fetch_add(1, std::memory_order_acq_rel);
            --*t.ready; --*t.used;
        }
        slot = take_slot(t, now);
        if (slot < 0) return Put::Refused;
        Slot& S = t.slots[slot];
        S.key = key;
        S.state = kWriting;
        S.used_ns = now;
        g = S.gen.fetch_add(1, std::memory_order_acq_rel) + 1;
        ++*t.used;
    }
    /* The payload, outside the lock: the slot is Writing, which no reader copies and no other
     * writer takes until it is stale. */
    if (t.tok && tokens)
        std::memcpy(t.tok + (int64_t)slot * geo_.block_tokens, tokens,
                    (size_t)geo_.block_tokens * sizeof(int32_t));
    std::memcpy(t.pay + (int64_t)slot * t.pay_bytes, bytes, (size_t)t.pay_bytes);
    {
        Lock lk(this);
        Slot& S = t.slots[slot];
        /* Reclaimed as stale while this thread was descheduled: the slot is another object's. */
        if (S.gen.load(std::memory_order_acquire) != g || S.state != kWriting || S.key != key)
            return Put::Refused;
        const int32_t have = idx_find(t, key);
        if (have >= 0) {
            /* Another engine stored the key meanwhile; theirs stays. */
            const bool eq = same(t.slots[have]);
            S.state = kFree;
            S.gen.fetch_add(1, std::memory_order_acq_rel);
            --*t.used;
            if (!eq) ++hdr_->differs;
            return eq ? Put::Exists : Put::Differs;
        }
        S.sum = sum_v;
        S.lin = lin;
        S.depth = depth;
        S.n_children = n_children;
        S.used_ns = now_ns();
        S.state = kReady;
        S.gen.fetch_add(1, std::memory_order_acq_rel);
        idx_insert(t, key, slot);
        ++*t.ready;
        ++(ckpt ? hdr_->ckpt_puts : hdr_->entry_puts);
    }
    return Put::Stored;
}

SharedPrefixStore::Put SharedPrefixStore::put_entry(const BlockHash& key, const int32_t* tokens,
                                                    const void* bytes, uint64_t sum_v,
                                                    uint64_t lin, int64_t depth,
                                                    uint8_t n_children) {
    if (!tokens) return Put::Refused;
    return put(false, key, tokens, bytes, sum_v, lin, depth, n_children);
}

SharedPrefixStore::Put SharedPrefixStore::put_ckpt(const BlockHash& prefix, int64_t pos,
                                                   uint64_t lin, const void* bytes) {
    if (!enabled() || n_c_ <= 0 || !bytes) return Put::Refused;
    return put(true, prefix, nullptr, bytes, sum(bytes, (size_t)geo_.ckpt_bytes), lin, pos, 0);
}

bool SharedPrefixStore::read(bool ckpt, const BlockHash& key, void* dst, uint64_t want_sum,
                             uint64_t want_lin, Meta* out) {
    if (!enabled() || !dst) return false;
    const Table t = table(ckpt);
    if (t.n <= 0) return false;
    int32_t slot = -1;
    uint64_t g = 0;
    Meta m;
    {
        Lock lk(this);
        const uint64_t now = now_ns();
        slot = idx_find(t, key);
        if (slot < 0) return false;
        Slot& S = t.slots[slot];
        if (S.state != kReady || expired(S, now)) return false;
        if (want_sum != 0 && S.sum != want_sum) return false;
        if (want_lin != 0 && S.lin != want_lin) return false;
        g = S.gen.load(std::memory_order_acquire);
        m.sum = S.sum; m.lin = S.lin; m.depth = S.depth; m.n_children = S.n_children;
        S.used_ns = now;
        ++(ckpt ? hdr_->ckpt_reads : hdr_->entry_reads);
    }
    std::memcpy(dst, t.pay + (int64_t)slot * t.pay_bytes, (size_t)t.pay_bytes);
    /* The copy is taken only if no writer was given the slot while it ran, and only if it is the
     * bytes that were stored. Either check alone would do for an honest file; the sum is what
     * stands between a damaged one and wrong text. */
    const bool held = t.slots[slot].gen.load(std::memory_order_acquire) == g;
    if (!held || sum(dst, (size_t)t.pay_bytes) != m.sum) {
        hdr_->bad_reads.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (out) *out = m;
    return true;
}

bool SharedPrefixStore::read_entry(const BlockHash& key, void* dst, uint64_t want_sum, Meta* out) {
    return read(false, key, dst, want_sum, 0, out);
}

bool SharedPrefixStore::read_ckpt(const BlockHash& prefix, void* dst, uint64_t want_lin,
                                  int64_t* pos_out) {
    Meta m;
    if (!read(true, prefix, dst, 0, want_lin, &m)) return false;
    if (pos_out) *pos_out = m.depth;
    return true;
}

bool SharedPrefixStore::find(const BlockHash& key, Meta* out) {
    if (!enabled()) return false;
    const Table t = table(false);
    Lock lk(this);
    const int32_t s = idx_find(t, key);
    if (s < 0) return false;
    const Slot& S = t.slots[s];
    if (S.state != kReady || expired(S, now_ns())) return false;
    if (out) {
        *out = Meta{};
        out->sum = S.sum; out->lin = S.lin; out->depth = S.depth; out->n_children = S.n_children;
    }
    return true;
}

int64_t SharedPrefixStore::find_run(const BlockHash* keys, int64_t n, const int32_t* tokens,
                                    std::vector<Meta>* out) {
    if (out) out->clear();
    if (!enabled() || !keys || n <= 0) return 0;
    const Table te = table(false);
    const Table tc = table(true);
    Lock lk(this);
    const uint64_t now = now_ns();
    int64_t i = 0;
    for (; i < n; ++i) {
        const int32_t s = idx_find(te, keys[i]);
        if (s < 0) break;
        Slot& S = te.slots[s];
        if (S.state != kReady || expired(S, now)) break;
        /* The key is a 128-bit chained hash; the token compare makes a wrong hit impossible
         * rather than improbable, as the private cache's does. */
        if (tokens && std::memcmp(te.tok + (int64_t)s * geo_.block_tokens,
                                  tokens + i * geo_.block_tokens,
                                  (size_t)geo_.block_tokens * sizeof(int32_t)) != 0)
            break;
        S.used_ns = now;
        Meta m;
        m.sum = S.sum; m.lin = S.lin; m.depth = S.depth; m.n_children = S.n_children;
        if (tc.n > 0) {
            const int32_t c = idx_find(tc, keys[i]);
            if (c >= 0 && tc.slots[c].state == kReady && !expired(tc.slots[c], now)) {
                m.has_ckpt = true;
                m.ck_lin = tc.slots[c].lin;
                m.ck_pos = tc.slots[c].depth;
                tc.slots[c].used_ns = now;
            }
        }
        if (out) out->push_back(m);
    }
    return i;
}

int SharedPrefixStore::attach(const std::string& file) {
    close();
    path_ = file;
    const int fd = ::open(file.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return RAD_E_IO;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < kHeaderBytes) {
        ::close(fd);
        return RAD_E_FORMAT;
    }
    void* m = ::mmap(nullptr, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { ::close(fd); return RAD_E_NOMEM; }
    const Header* H = static_cast<const Header*>(m);
    if (H->magic != kMagic || H->version != kVersion || H->slot_size != sizeof(Slot) ||
        H->file_bytes != st.st_size || H->n_e <= 0 ||
        H->off_cpay + H->n_c * H->ckpt_bytes > st.st_size) {
        ::munmap(m, (size_t)st.st_size);
        ::close(fd);
        return RAD_E_FORMAT;
    }
    base_ = static_cast<char*>(m);
    map_bytes_ = st.st_size;
    hdr_ = reinterpret_cast<Header*>(base_);
    geo_.entry_bytes = hdr_->entry_bytes;
    geo_.ckpt_bytes = hdr_->ckpt_bytes;
    geo_.block_tokens = hdr_->block_tokens;
    n_e_ = hdr_->n_e;
    n_c_ = hdr_->n_c;
    fd_ = fd;
    return RAD_OK;
}

SharedPrefixStore::Info SharedPrefixStore::info() {
    Info o;
    if (!enabled()) return o;
    Lock lk(this);
    const Header* h = hdr_;
    o.identity.assign(h->id, h->id_len);
    o.file_bytes = h->file_bytes; o.entry_bytes = h->entry_bytes; o.ckpt_bytes = h->ckpt_bytes;
    o.block_tokens = h->block_tokens; o.entry_slots = h->n_e; o.ckpt_slots = h->n_c;
    o.ttl_ns = h->ttl_ns; o.fresh_ns = h->fresh_ns; o.evict_sample = h->evict_sample;
    const Table t = table(false);
    const uint64_t now = now_ns();
    uint64_t lo = UINT64_MAX, hi = 0;
    for (int64_t s = 0; s < t.n; ++s) {
        if (t.slots[s].state != kReady) continue;
        lo = std::min(lo, t.slots[s].used_ns);
        hi = std::max(hi, t.slots[s].used_ns);
    }
    if (hi > 0) {
        o.oldest_s = now > lo ? (double)(now - lo) * 1e-9 : 0.0;
        o.newest_s = now > hi ? (double)(now - hi) * 1e-9 : 0.0;
    }
    o.stats = stats();
    return o;
}

void SharedPrefixStore::set_policy(int64_t ttl_ns, int64_t fresh_ns, int64_t evict_sample) {
    if (!enabled()) return;
    Lock lk(this);
    if (ttl_ns >= 0) hdr_->ttl_ns = (uint64_t)ttl_ns;
    if (fresh_ns >= 0) hdr_->fresh_ns = (uint64_t)fresh_ns;
    if (evict_sample >= 0) hdr_->evict_sample = std::clamp<int64_t>(evict_sample, 1, 4096);
}

int64_t SharedPrefixStore::clear() {
    if (!enabled()) return 0;
    Lock lk(this);
    int64_t gone = 0;
    for (const bool ckpt : { false, true }) {
        const Table t = table(ckpt);
        if (t.n <= 0) continue;
        /* A slot being written is left to its writer, as an eviction leaves it. */
        for (int64_t s = 0; s < t.n; ++s) {
            Slot& S = t.slots[s];
            if (S.state != kReady) continue;
            S.state = kFree;
            S.gen.fetch_add(1, std::memory_order_acq_rel);
            ++gone;
        }
        rebuild(t);
    }
    return gone;
}

double SharedPrefixStore::probe_ns_per_byte(int64_t max_bytes) const {
    if (!enabled() || n_e_ <= 0 || geo_.entry_bytes <= 0) return 0.0;
    const Table t = table(false);
    const int64_t n = std::clamp<int64_t>(max_bytes / geo_.entry_bytes, 1, std::min<int64_t>(n_e_, 4096));
    std::vector<char> buf((size_t)geo_.entry_bytes);
    uint64_t sink = 0;
    const uint64_t t0 = rad_mono_ns();
    for (int64_t i = 0; i < n; ++i) {
        const int64_t slot = i * (n_e_ / n);
        std::memcpy(buf.data(), t.pay + slot * geo_.entry_bytes, (size_t)geo_.entry_bytes);
        sink ^= sum(buf.data(), buf.size());
    }
    const uint64_t dt = rad_mono_ns() - t0;
    (void)sink;
    return (double)dt / (double)(n * geo_.entry_bytes);
}

SharedPrefixStore::Stats SharedPrefixStore::stats() const {
    Stats s;
    if (!enabled()) return s;
    /* Plain reads of counters other processes update under the lock: a view, not a ledger. */
    const Header* h = hdr_;
    s.entries = h->ready_e; s.ckpts = h->ready_c;
    s.entry_puts = h->entry_puts; s.ckpt_puts = h->ckpt_puts;
    s.entry_reads = h->entry_reads; s.ckpt_reads = h->ckpt_reads;
    s.evictions = h->evictions; s.ckpt_evictions = h->ckpt_evictions;
    s.differs = h->differs; s.rebuilds = h->rebuilds;
    s.bad_reads = h->bad_reads.load(std::memory_order_relaxed);
    return s;
}

}  /* namespace rad */
