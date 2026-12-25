/* prefix_shared_test.cpp -- the prefix cache several engines share (core/mem/prefix_shared.h).
 *
 * Two layers. The store alone: one mapped file under several handles and several processes,
 * with the properties that keep a wrong byte from being served (token compare, checksum,
 * generation, recovery after a holder dies). Then two real caches (Pools + KVManager +
 * CheckpointStore + PrefixCache + IdleTiers, as kv_prefix_state_test builds them) sharing a
 * store: what one publishes the other imports, byte for byte, and a snapshot crosses only with
 * the bytes it was computed over.
 */
#include "rad_test.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "mem/prefix_shared.h"
#include "rad_internal.h"

#include <algorithm>
#include <climits>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace rad;

namespace {

constexpr int64_t kEntry = 4096, kCkpt = 16384, kBlock = 16;

BlockHash key_of(uint64_t i) {
    BlockHash h;
    h.hi = (i + 1) * 0x9e3779b97f4a7c15ull;
    h.lo = (i + 1) * 0xc2b2ae3d27d4eb4full + 7;
    return h;
}

/* A payload any reader can check without the writer: every word is a function of the key. */
void fill(std::vector<char>* out, int64_t bytes, const BlockHash& k, uint64_t salt = 0) {
    out->resize((size_t)bytes);
    uint64_t x = k.lo ^ (k.hi * 3) ^ salt;
    for (int64_t i = 0; i + 8 <= bytes; i += 8) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        std::memcpy(out->data() + i, &x, 8);
    }
}

std::vector<int32_t> toks_of(uint64_t i) {
    std::vector<int32_t> t((size_t)kBlock);
    for (int64_t j = 0; j < kBlock; ++j) t[(size_t)j] = (int32_t)(i * 100 + (uint64_t)j);
    return t;
}

SharedPrefixStore::Geometry geo(int64_t ckpt = kCkpt) {
    SharedPrefixStore::Geometry g;
    g.entry_bytes = kEntry;
    g.ckpt_bytes = ckpt;
    g.block_tokens = kBlock;
    return g;
}

SharedPrefixStore::Options opt(int64_t cap) {
    SharedPrefixStore::Options o;
    o.cap_bytes = cap;
    o.fresh_ns = 0;      /* tests replace what they just wrote */
    return o;
}

SharedPrefixStore::Put put_i(SharedPrefixStore& s, uint64_t i, uint64_t parent_lin,
                             uint64_t* lin_out = nullptr, uint64_t salt = 0) {
    std::vector<char> b;
    const BlockHash k = key_of(i);
    fill(&b, kEntry, k, salt);
    const uint64_t sum = SharedPrefixStore::sum(b.data(), b.size());
    const uint64_t lin = SharedPrefixStore::lineage(parent_lin, sum, k);
    if (lin_out) *lin_out = lin;
    return s.put_entry(k, toks_of(i).data(), b.data(), sum, lin, (int64_t)i, 0);
}

}  // namespace

/* ------------------------------------------------------------------ the store */

TEST(sum_tells_payloads_apart_and_lineage_names_the_chain) {
    std::vector<char> a(kEntry, 1), b(kEntry, 1);
    CHECK_EQ(SharedPrefixStore::sum(a.data(), a.size()), SharedPrefixStore::sum(b.data(), b.size()));
    for (size_t at : { (size_t)0, (size_t)31, (size_t)32, (size_t)4000, (size_t)4095 }) {
        b = a;
        b[at] ^= 1;
        CHECK(SharedPrefixStore::sum(a.data(), a.size()) != SharedPrefixStore::sum(b.data(), b.size()));
    }
    /* Odd lengths reach the tail loops. */
    CHECK(SharedPrefixStore::sum(a.data(), 37) != SharedPrefixStore::sum(a.data(), 38));
    const uint64_t root = SharedPrefixStore::kRootLineage;
    const uint64_t l0 = SharedPrefixStore::lineage(root, 11, key_of(0));
    CHECK(l0 != 0);
    CHECK(l0 != SharedPrefixStore::lineage(root, 12, key_of(0)));       /* other bytes */
    CHECK(SharedPrefixStore::lineage(l0, 5, key_of(1)) !=
          SharedPrefixStore::lineage(SharedPrefixStore::lineage(root, 12, key_of(0)), 5, key_of(1)));
}

TEST(store_round_trips_entries_and_snapshots_across_handles) {
    radtest::TempDir dir("pshared");
    SharedPrefixStore a, b;
    REQUIRE_OK(a.open(dir.path, "model-x", geo(), opt(4 << 20)));
    REQUIRE_OK(b.open(dir.path, "model-x", geo(), opt(64 << 20)));   /* joins; keeps the size */
    CHECK_EQ(a.file_bytes(), b.file_bytes());
    CHECK_EQ(a.path(), b.path());
    CHECK(a.entry_slots() >= 16);
    CHECK(a.ckpt_slots() >= 1);

    uint64_t lin = SharedPrefixStore::kRootLineage;
    std::vector<uint64_t> lins;
    for (uint64_t i = 0; i < 8; ++i) {
        CHECK(put_i(a, i, lin, &lin) == SharedPrefixStore::Put::Stored);
        lins.push_back(lin);
    }
    CHECK(put_i(a, 3, lins[2]) == SharedPrefixStore::Put::Exists);
    CHECK(put_i(b, 3, lins[2], nullptr, /*salt=*/9) == SharedPrefixStore::Put::Differs);

    std::vector<char> ck;
    fill(&ck, kCkpt, key_of(3), 77);
    CHECK(a.put_ckpt(key_of(3), 4 * kBlock, lins[3], ck.data()) == SharedPrefixStore::Put::Stored);
    CHECK(b.put_ckpt(key_of(3), 4 * kBlock, lins[3], ck.data()) == SharedPrefixStore::Put::Exists);
    CHECK(b.put_ckpt(key_of(3), 4 * kBlock, lins[3] + 1, ck.data()) == SharedPrefixStore::Put::Differs);

    /* The other handle finds the run, with the tokens compared. */
    std::vector<BlockHash> keys;
    std::vector<int32_t> toks;
    for (uint64_t i = 0; i < 10; ++i) {
        keys.push_back(key_of(i));
        const auto t = toks_of(i);
        toks.insert(toks.end(), t.begin(), t.end());
    }
    std::vector<SharedPrefixStore::Meta> metas;
    REQUIRE_EQ(b.find_run(keys.data(), 10, toks.data(), &metas), 8ll);
    for (size_t i = 0; i < 8; ++i) {
        CHECK_EQ(metas[i].lin, lins[i]);
        CHECK_EQ(metas[i].depth, (int64_t)i);
        CHECK_EQ(metas[i].has_ckpt, i == 3);
    }
    CHECK_EQ(metas[3].ck_pos, 4 * kBlock);
    CHECK_EQ(metas[3].ck_lin, lins[3]);
    /* Same key, other tokens: the run ends there. */
    toks[(size_t)(5 * kBlock + 2)] ^= 1;
    CHECK_EQ(b.find_run(keys.data(), 10, toks.data(), &metas), 5ll);

    std::vector<char> got((size_t)kEntry), want;
    for (uint64_t i = 0; i < 8; ++i) {
        SharedPrefixStore::Meta m;
        REQUIRE(b.read_entry(key_of(i), got.data(), 0, &m));
        fill(&want, kEntry, key_of(i));
        CHECK(got == want);
        CHECK_EQ(m.lin, lins[i]);
    }
    /* Asked for another variant than the one stored: a miss, not those bytes. */
    CHECK(!b.read_entry(key_of(2), got.data(), 12345, nullptr));
    CHECK(!b.read_entry(key_of(99), got.data(), 0, nullptr));

    std::vector<char> gck((size_t)kCkpt);
    int64_t pos = 0;
    REQUIRE(b.read_ckpt(key_of(3), gck.data(), lins[3], &pos));
    CHECK(gck == ck);
    CHECK_EQ(pos, 4 * kBlock);
    CHECK(!b.read_ckpt(key_of(3), gck.data(), lins[3] + 1, &pos));

    const SharedPrefixStore::Stats st = b.stats();
    CHECK_EQ(st.entries, 8ll);
    CHECK_EQ(st.ckpts, 1ll);
    CHECK_EQ(st.differs, 2ll);
    CHECK_EQ(st.bad_reads, 0ll);
}

TEST(store_is_per_identity_and_refuses_a_file_made_for_another) {
    radtest::TempDir dir("pshared");
    SharedPrefixStore a, b;
    REQUIRE_OK(a.open(dir.path, "model-x; tp 2", geo(), opt(2 << 20)));
    REQUIRE_OK(b.open(dir.path, "model-x; tp 1", geo(), opt(2 << 20)));
    CHECK(a.path() != b.path());
    CHECK(put_i(a, 1, 1) == SharedPrefixStore::Put::Stored);
    CHECK(!b.find(key_of(1), nullptr));

    /* A file under this identity's name that holds another's: left alone, and off. */
    const std::string pa = a.path(), pb = b.path();
    b.close();
    REQUIRE(std::rename(pa.c_str(), pb.c_str()) == 0);
    a.close();
    SharedPrefixStore c;
    CHECK_EQ(c.open(dir.path, "model-x; tp 1", geo(), opt(2 << 20)), RAD_E_FORMAT);
    CHECK(!c.enabled());
    struct stat st{};
    CHECK(::stat(pb.c_str(), &st) == 0 && st.st_size > 0);

    /* Another geometry under one identity cannot be told by name, so the header is. */
    SharedPrefixStore d, e;
    REQUIRE_OK(d.open(dir.path, "model-y", geo(), opt(2 << 20)));
    SharedPrefixStore::Geometry g2 = geo();
    g2.entry_bytes = kEntry * 2;
    CHECK_EQ(e.open(dir.path, "model-y", g2, opt(2 << 20)), RAD_E_FORMAT);

    /* Too small to hold anything, or no directory: an error at start, not a crash later. */
    SharedPrefixStore f;
    CHECK(f.open(dir.path, "model-z", geo(), opt(64 << 10)) < 0);
    CHECK(f.open(dir.path + "/nowhere", "model-z", geo(), opt(2 << 20)) < 0);
}

TEST(store_gives_up_the_least_recently_used_when_full) {
    radtest::TempDir dir("pshared");
    SharedPrefixStore s;
    REQUIRE_OK(s.open(dir.path, "m", geo(0), opt(1 << 20)));
    CHECK_EQ(s.ckpt_slots(), 0ll);
    const int64_t n = s.entry_slots();
    REQUIRE(n >= 16);
    for (int64_t i = 0; i < n; ++i) REQUIRE(put_i(s, (uint64_t)i, 1) == SharedPrefixStore::Put::Stored);
    CHECK_EQ(s.stats().entries, n);
    /* Half as many again: every one is stored, each at an older one's cost. */
    for (int64_t i = n; i < n + n / 2; ++i)
        REQUIRE(put_i(s, (uint64_t)i, 1) == SharedPrefixStore::Put::Stored);
    const SharedPrefixStore::Stats st = s.stats();
    CHECK_EQ(st.entries, n);
    CHECK_EQ(st.evictions, n / 2);
    /* What is left reads back whole; what went is a miss. */
    std::vector<char> got((size_t)kEntry), want;
    int64_t held = 0;
    for (int64_t i = 0; i < n + n / 2; ++i) {
        if (!s.read_entry(key_of((uint64_t)i), got.data(), 0, nullptr)) continue;
        fill(&want, kEntry, key_of((uint64_t)i));
        CHECK(got == want);
        ++held;
    }
    CHECK_EQ(held, n);
    for (int64_t i = n; i < n + n / 2; ++i) CHECK(s.find(key_of((uint64_t)i), nullptr));

    /* With the default guard a burst larger than the file stops instead of eating its start. */
    radtest::TempDir dir2("pshared");
    SharedPrefixStore g;
    SharedPrefixStore::Options o = opt(1 << 20);
    o.fresh_ns = 60ull * 1000000000ull;
    REQUIRE_OK(g.open(dir2.path, "m", geo(0), o));
    for (int64_t i = 0; i < g.entry_slots(); ++i)
        REQUIRE(put_i(g, (uint64_t)i, 1) == SharedPrefixStore::Put::Stored);
    CHECK(put_i(g, 100000, 1) == SharedPrefixStore::Put::Refused);
    CHECK(g.find(key_of(0), nullptr));
}

TEST(store_expires_what_no_engine_used) {
    radtest::TempDir dir("pshared");
    SharedPrefixStore s;
    SharedPrefixStore::Options o = opt(1 << 20);
    o.ttl_ns = 50ull * 1000000;   /* 50 ms */
    REQUIRE_OK(s.open(dir.path, "m", geo(0), o));
    REQUIRE(put_i(s, 1, 1) == SharedPrefixStore::Put::Stored);
    CHECK(s.find(key_of(1), nullptr));
    ::usleep(120 * 1000);
    std::vector<char> got((size_t)kEntry);
    CHECK(!s.find(key_of(1), nullptr));
    CHECK(!s.read_entry(key_of(1), got.data(), 0, nullptr));
    /* And its key takes new bytes, other ones included. */
    CHECK(put_i(s, 1, 1, nullptr, /*salt=*/5) == SharedPrefixStore::Put::Stored);
    std::vector<char> want;
    fill(&want, kEntry, key_of(1), 5);
    REQUIRE(s.read_entry(key_of(1), got.data(), 0, nullptr));
    CHECK(got == want);
}

TEST(store_never_serves_a_damaged_payload) {
    radtest::TempDir dir("pshared");
    SharedPrefixStore s;
    REQUIRE_OK(s.open(dir.path, "m", geo(), opt(2 << 20)));
    for (uint64_t i = 0; i < 4; ++i) REQUIRE(put_i(s, i, 1) == SharedPrefixStore::Put::Stored);
    std::vector<char> ck;
    fill(&ck, kCkpt, key_of(2), 3);
    REQUIRE(s.put_ckpt(key_of(2), 48, 5, ck.data()) == SharedPrefixStore::Put::Stored);

    /* Flip one bit of every payload byte range behind the store's back. Which slot holds which
     * key is the store's business, so damage all of them. */
    const int fd = ::open(s.path().c_str(), O_RDWR);
    REQUIRE(fd >= 0);
    const int64_t size = s.file_bytes();
    char* m = static_cast<char*>(::mmap(nullptr, (size_t)size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    REQUIRE(m != MAP_FAILED);
    const int64_t pay = s.entry_slots() * kEntry + s.ckpt_slots() * kCkpt;
    /* Payloads are the file's tail (prefix_shared.cpp's layout), page aligned. */
    for (int64_t off = size - pay - 4096; off < size; off += 512)
        if (off >= 65536) m[off] ^= 0x10;
    ::munmap(m, (size_t)size);
    ::close(fd);

    std::vector<char> got((size_t)kEntry), gck((size_t)kCkpt);
    for (uint64_t i = 0; i < 4; ++i) CHECK(!s.read_entry(key_of(i), got.data(), 0, nullptr));
    CHECK(!s.read_ckpt(key_of(2), gck.data(), 5, nullptr));
    CHECK_EQ(s.stats().bad_reads, 5ll);
}

/* Several processes writing and reading one file at once: every payload a reader accepts is the
 * one its key defines. Children exit 0 only when they saw no wrong byte. */
TEST(store_is_safe_under_concurrent_processes) {
    radtest::TempDir dir("pshared");
    {
        SharedPrefixStore s;
        REQUIRE_OK(s.open(dir.path, "m", geo(), opt(1 << 20)));   /* small: constant eviction */
    }
    const int kProcs = 6;
    std::vector<pid_t> kids;
    for (int p = 0; p < kProcs; ++p) {
        const pid_t pid = ::fork();
        REQUIRE(pid >= 0);
        if (pid == 0) {
            SharedPrefixStore s;
            if (s.open(dir.path, "m", geo(), opt(1 << 20)) != RAD_OK) ::_exit(3);
            std::vector<char> got((size_t)kEntry), want, ck, gck((size_t)kCkpt);
            uint64_t x = 88172645463325252ull + (uint64_t)p * 7919;
            int64_t reads = 0;
            for (int it = 0; it < 6000; ++it) {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                const uint64_t i = x % 400;       /* more keys than slots */
                const BlockHash k = key_of(i);
                if ((x >> 20) % 3 == 0) {
                    (void)put_i(s, i, 1);
                    if (i % 16 == 0) {
                        fill(&ck, kCkpt, k, 3);
                        (void)s.put_ckpt(k, (int64_t)i, 9, ck.data());
                    }
                } else if (s.read_entry(k, got.data(), 0, nullptr)) {
                    fill(&want, kEntry, k);
                    if (got != want) ::_exit(1);
                    ++reads;
                }
                if (i % 16 == 0 && s.read_ckpt(k, gck.data(), 9, nullptr)) {
                    fill(&ck, kCkpt, k, 3);
                    if (gck != ck) ::_exit(2);
                }
            }
            ::_exit(reads > 0 ? 0 : 4);
        }
        kids.push_back(pid);
    }
    for (pid_t pid : kids) {
        int status = 0;
        REQUIRE(::waitpid(pid, &status, 0) == pid);
        CHECK(WIFEXITED(status));
        CHECK_EQ(WEXITSTATUS(status), 0);
    }
    SharedPrefixStore s;
    REQUIRE_OK(s.open(dir.path, "m", geo(), opt(1 << 20)));
    const SharedPrefixStore::Stats st = s.stats();
    CHECK(st.entry_puts > 0);
    CHECK(st.evictions > 0);
    CHECK(st.entries <= s.entry_slots());
}

/* A process killed at any point, inside the lock or mid-payload, leaves a file the others keep
 * using: nothing wrong is served and the store still takes and gives entries. */
TEST(store_survives_holders_that_die) {
    radtest::TempDir dir("pshared");
    SharedPrefixStore s;
    REQUIRE_OK(s.open(dir.path, "m", geo(0), opt(1 << 20)));
    std::vector<char> got((size_t)kEntry), want;
    for (int round = 0; round < 24; ++round) {
        const pid_t pid = ::fork();
        REQUIRE(pid >= 0);
        if (pid == 0) {
            SharedPrefixStore c;
            if (c.open(dir.path, "m", geo(0), opt(1 << 20)) != RAD_OK) ::_exit(3);
            for (uint64_t i = 0;; ++i) (void)put_i(c, (i * 31 + (uint64_t)round) % 500, 1);
        }
        ::usleep(2000 + 700 * (unsigned)round);
        ::kill(pid, SIGKILL);
        int status = 0;
        REQUIRE(::waitpid(pid, &status, 0) == pid);
        /* The survivor reads and writes at once: a dead holder's lock is the kernel's to drop. */
        for (uint64_t i = 0; i < 500; ++i) {
            if (!s.read_entry(key_of(i), got.data(), 0, nullptr)) continue;
            fill(&want, kEntry, key_of(i));
            CHECK(got == want);
        }
        REQUIRE(put_i(s, 1000 + (uint64_t)round, 1) != SharedPrefixStore::Put::Refused);
        REQUIRE(s.read_entry(key_of(1000 + (uint64_t)round), got.data(), 0, nullptr));
    }
    CHECK_EQ(s.stats().bad_reads, 0ll);
    CHECK(s.stats().entries <= s.entry_slots());
}

/* The policy is the file's: the engine that makes it sets it, one that joins with other settings
 * follows the file's, and a change through the admin handle reaches every engine at once. */
TEST(policy_lives_in_the_file_and_an_admin_handle_changes_it_for_everyone) {
    radtest::TempDir dir("pshared");
    SharedPrefixStore a, b, adm;
    SharedPrefixStore::Options oa = opt(1 << 20);
    oa.ttl_ns = 3600ull * 1000000000ull;
    oa.evict_sample = 8;
    REQUIRE_OK(a.open(dir.path, "m", geo(0), oa));
    SharedPrefixStore::Options ob = opt(1 << 20);
    ob.ttl_ns = 50ull * 1000000;          /* 50 ms: not what the file says */
    REQUIRE_OK(b.open(dir.path, "m", geo(0), ob));
    REQUIRE(put_i(a, 1, 1) == SharedPrefixStore::Put::Stored);
    ::usleep(120 * 1000);
    CHECK(b.find(key_of(1), nullptr));     /* B follows the file's hour, not its own 50 ms */

    REQUIRE_OK(adm.attach(a.path()));
    SharedPrefixStore::Info i = adm.info();
    CHECK_EQ(i.identity, std::string("m"));
    CHECK_EQ(i.ttl_ns, 3600ull * 1000000000ull);
    CHECK_EQ(i.evict_sample, 8ll);
    CHECK_EQ(i.entry_slots, a.entry_slots());
    CHECK_EQ(i.stats.entries, 1ll);
    CHECK(i.oldest_s >= 0.1 && i.oldest_s < 60);

    adm.set_policy(50ll * 1000000, -1, 32);
    i = adm.info();
    CHECK_EQ(i.ttl_ns, 50ull * 1000000);
    CHECK_EQ(i.fresh_ns, 0ull);            /* kept */
    CHECK_EQ(i.evict_sample, 32ll);
    CHECK(!a.find(key_of(1), nullptr));    /* expired for both, at once */
    CHECK(!b.find(key_of(1), nullptr));

    adm.set_policy(0, -1, -1);
    for (uint64_t k = 10; k < 20; ++k) REQUIRE(put_i(a, k, 1) == SharedPrefixStore::Put::Stored);
    CHECK(b.find(key_of(15), nullptr));
    CHECK_EQ(adm.clear(), 11ll);           /* the ten, and the expired one still in its slot */
    CHECK_EQ(adm.info().stats.entries, 0ll);
    CHECK(!b.find(key_of(15), nullptr));
    /* The engines go on: the file takes and gives entries as before. */
    REQUIRE(put_i(b, 15, 1) == SharedPrefixStore::Put::Stored);
    std::vector<char> got((size_t)kEntry), want;
    REQUIRE(a.read_entry(key_of(15), got.data(), 0, nullptr));
    fill(&want, kEntry, key_of(15));
    CHECK(got == want);

    /* Not a cache file: refused, untouched. */
    const std::string junk = dir.path + "/junk.shm";
    { std::vector<char> z(200000, 7); FILE* f = fopen(junk.c_str(), "wb"); REQUIRE(f); fwrite(z.data(), 1, z.size(), f); fclose(f); }
    SharedPrefixStore x;
    CHECK_EQ(x.attach(junk), RAD_E_FORMAT);
    CHECK(x.attach(dir.path + "/absent.shm") < 0);
}

/* ------------------------------------------------------------------ two caches, one store */

namespace {

enum : int32_t { G_NULL = 0, G_FULL = 1, G_GDN = 2 };

/* kv_prefix_state_test's rig, with or without the recurrent group. */
struct Rig {
    Pools pools;
    CheckpointStore ck;
    KVManager kv;
    PrefixCache pc;
    IdleTiers tiers;
    Config cfg;
    uint64_t next_sid = 1;

    int init(bool linear, int64_t host_blocks = 128, int64_t ckpt_slots = 8) {
        cfg = Config{};
        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = 1;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 0;
        cfg.max_seqs = 16;
        cfg.checkpoint_interval = linear ? 32 : 0;
        cfg.checkpoint_slots = ckpt_slots;
        cfg.prefix_cache = true;
        std::vector<KVGroupInfo> groups;
        groups.push_back(KVGroupInfo{});
        KVGroupInfo full;
        full.name = "full";
        full.decl.kind = RAD_KV_FULL;
        full.decl.dtype = RAD_BF16;
        full.decl.n_head_kv = 2;
        full.decl.head_dim = 8;
        full.block_size = 16;
        full.layers = { 0, 1 };
        groups.push_back(full);
        if (linear) {
            KVGroupInfo gdn;
            gdn.name = "gdn";
            gdn.decl.kind = RAD_KV_LINEAR;
            gdn.decl.dtype = RAD_F32;
            gdn.decl.n_head_kv = 2;
            gdn.decl.state_dim[0] = 8;
            gdn.decl.state_dim[1] = 8;
            gdn.layers = { 2, 3 };
            groups.push_back(gdn);
        }
        int rc = pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator());
        if (rc < 0) return rc;
        rc = kv.configure(groups, cfg, pools.kv());
        if (rc < 0) return rc;
        if (kv.checkpoint_bytes() > 0 && ckpt_slots > 0) {
            rc = ck.open(kv.checkpoint_bytes(), kv.checkpoint_bytes() * ckpt_slots);
            if (rc < 0) return rc;
            kv.set_checkpoint_store(&ck, 0);
        }
        rc = pc.configure(cfg, &kv, cfg.checkpoint_interval);
        if (rc < 0) return rc;
        IdleTiers::Config ic;
        ic.entry_bytes = kv.plan(G_FULL)->bytes_per_block;
        ic.host_cap_bytes = ic.entry_bytes * host_blocks;
        ic.ckpt_bytes = kv.checkpoint_bytes();
        ic.ckpt_slots = ckpt_slots;
        ic.block_tokens = pc.block_size();
        rc = tiers.configure(ic);
        if (rc < 0) return rc;
        pc.set_tiers(&tiers);
        return RAD_OK;
    }

    SharedPrefixStore::Geometry geometry() {
        SharedPrefixStore::Geometry g;
        g.entry_bytes = tiers.arena().slot_bytes();
        g.ckpt_bytes = ck.enabled() ? ck.slot_bytes() : 0;
        g.block_tokens = pc.block_size();
        return g;
    }

    /* One request: fill the pool's blocks for `toks`, snapshot at each of `ckpts`, publish, and
     * land the host copies. `salt` stands for the step shape: the same tokens under another salt
     * are the same keys with other bytes, as two engines round one prompt. */
    int serve(const std::vector<int32_t>& toks, const std::vector<int64_t>& ckpts, uint64_t salt,
              const std::vector<MMContentKey>& mm = {}) {
        const uint64_t sid = next_sid++;
        int rc = kv.add_sequence(sid);
        if (rc < 0) return rc;
        rc = kv.ensure(sid, (int64_t)toks.size());
        if (rc < 0) return rc;
        for (int64_t pos : ckpts) {
            const BlockHash pk = pc.prefix_key(toks, mm, pos);
            int32_t slot = -1;
            rc = pc.reserve_checkpoint(sid, pos, pk, &slot);
            if (rc < 0) return rc;
            std::vector<char> b;
            fill(&b, ck.slot_bytes(), pk, salt ^ 0xc0ffee);
            std::memcpy(ck.at(slot), b.data(), b.size());
            /* A save still in flight when the request is published lands later (land_snapshots). */
            if (pos == hold_pos) { held.push_back(pk); continue; }
            pc.commit_checkpoint(pk);
        }
        const std::vector<std::vector<int32_t>> blks = { kv.block_table(sid, G_FULL) };
        rc = pc.insert(sid, toks, mm, blks, (int64_t)toks.size());
        kv.free_sequence(sid);
        if (rc < 0) return rc;
        /* The engine's write-back, with the device gather replaced by bytes the test knows. */
        for (int k = 0; k < 64; ++k) {
            std::vector<TierJob> jobs;
            tiers.plan_writeback(1 << 20, &jobs);
            if (jobs.empty()) break;
            for (const TierJob& j : jobs) {
                std::vector<char> b;
                fill(&b, tiers.arena().slot_bytes(), j.key, salt);
                std::memcpy(tiers.arena().at(j.host_slot), b.data(), b.size());
                tiers.report(j, true);
            }
        }
        pc.begin_step();
        return RAD_OK;
    }

    /* Host copies that were waiting for room land, as serve() lands a request's own. */
    int land(uint64_t salt) {
        int n = 0;
        for (int k = 0; k < 64; ++k) {
            std::vector<TierJob> jobs;
            tiers.plan_writeback(1 << 20, &jobs);
            if (jobs.empty()) break;
            for (const TierJob& j : jobs) {
                std::vector<char> b;
                fill(&b, tiers.arena().slot_bytes(), j.key, salt);
                std::memcpy(tiers.arena().at(j.host_slot), b.data(), b.size());
                tiers.report(j, true);
                ++n;
            }
        }
        return n;
    }

    int64_t hold_pos = -1;
    std::vector<BlockHash> held;
    void land_snapshots() {
        for (const BlockHash& k : held) pc.commit_checkpoint(k);
        held.clear();
    }

    void export_all() {
        for (int k = 0; k < 64 && pc.shared_export_waiting(); ++k)
            (void)pc.shared_export_step(INT64_MAX, ck.mem_arena());
    }

    /* The restore the engine runs after an import: each host-only entry back into blocks. */
    int restore(const std::vector<int32_t>& q, const std::vector<MMContentKey>& mm = {}) {
        for (const BlockHash& key : pc.restorable_from(q, mm)) {
            TierJob j;
            if (!tiers.plan_promote(key, &j)) return RAD_E_STATE;
            std::vector<int32_t> blks;
            if (kv.reserve_blocks(G_FULL, 1, &blks) != 1) return RAD_E_FULL;
            j.blocks = blks;
            j.started = true;
            tiers.report(j, true, rad_mono_ns());
            const int rc = pc.rebind(key, blks);
            if (rc < 0) return rc;
        }
        return RAD_OK;
    }
};

std::vector<int32_t> prompt(int n, int base) {
    std::vector<int32_t> t((size_t)n);
    for (int i = 0; i < n; ++i) t[(size_t)i] = base + i;
    return t;
}

}  // namespace

TEST(attention_cache_published_by_one_engine_is_imported_by_another) {
    radtest::TempDir dir("pshared");
    Rig a, b;
    REQUIRE_OK(a.init(/*linear=*/false));
    REQUIRE_OK(b.init(/*linear=*/false));
    SharedPrefixStore sa, sb;
    REQUIRE_OK(sa.open(dir.path, "m", a.geometry(), opt(4 << 20)));
    REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(4 << 20)));
    a.pc.set_shared(&sa, true);
    b.pc.set_shared(&sb, true);
    REQUIRE(a.pc.shared_on() && b.pc.shared_on());

    const std::vector<int32_t> p = prompt(128, 1000);
    REQUIRE_OK(a.serve(p, {}, /*salt=*/1));
    CHECK(a.pc.shared_export_waiting());
    a.export_all();
    CHECK(!a.pc.shared_export_waiting());
    CHECK_EQ(a.pc.shared_stats().exported, 8ll);
    CHECK_EQ(sa.stats().entries, 8ll);

    /* The next turn arrives at the other engine: the prompt and more. */
    std::vector<int32_t> q = p;
    for (int i = 0; i < 20; ++i) q.push_back(5000 + i);
    CHECK_EQ(b.pc.probe_hit(q, {}).n_attn_tokens, 0);
    CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 8ll);
    CHECK_EQ(b.pc.shared_stats().imports, 1ll);
    /* In the host tier, with engine A's bytes. */
    const std::vector<BlockHash> back = b.pc.restorable_from(q, {});
    REQUIRE_EQ(back.size(), (size_t)8);
    for (const BlockHash& key : back) {
        TierJob j;
        REQUIRE(b.tiers.plan_promote(key, &j));
        std::vector<char> want;
        fill(&want, b.tiers.arena().slot_bytes(), key, 1);
        CHECK(std::memcmp(b.tiers.arena().at(j.host_slot), want.data(), want.size()) == 0);
        j.started = false;
        b.tiers.report(j, false);          /* not started: back on the host list */
    }
    REQUIRE_OK(b.restore(q));
    CHECK_EQ(b.pc.lookup(q, {}).n_attn_tokens, 128);
    /* Asked again, nothing more comes: the cache holds the chain. */
    CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 0ll);

    /* B serves the turn and publishes; A, asked for the turn after, takes only what B added. */
    REQUIRE_OK(b.serve(q, {}, /*salt=*/2));
    b.export_all();
    CHECK_EQ(b.pc.shared_stats().exported, 1ll);     /* one new whole block (148 / 16 = 9) */
    std::vector<int32_t> r = q;
    for (int i = 0; i < 20; ++i) r.push_back(7000 + i);
    CHECK_EQ(a.pc.shared_import(r, {}, a.ck.mem_arena()), 1ll);
}

TEST(a_chain_keyed_by_an_adapter_or_control_vector_stays_private) {
    radtest::TempDir dir("pshared");
    Rig a, b;
    REQUIRE_OK(a.init(false));
    REQUIRE_OK(b.init(false));
    SharedPrefixStore sa, sb;
    REQUIRE_OK(sa.open(dir.path, "m", a.geometry(), opt(4 << 20)));
    REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(4 << 20)));
    a.pc.set_shared(&sa, true);
    b.pc.set_shared(&sb, true);
    MMContentKey lora;
    lora.tok_begin = 0; lora.tok_end = INT32_MAX; lora.hash = 0x1234;
    const std::vector<MMContentKey> mm = { lora };
    const std::vector<int32_t> p = prompt(96, 300);
    REQUIRE_OK(a.serve(p, {}, 1, mm));
    CHECK(!a.pc.shared_export_waiting());
    CHECK_EQ(sa.stats().entries, 0ll);
    std::vector<int32_t> q = p; q.push_back(1);
    CHECK_EQ(b.pc.shared_import(q, mm, b.ck.mem_arena()), 0ll);
    /* A picture's key covers its tokens only and is content: that chain is shared. */
    MMContentKey img;
    img.tok_begin = 16; img.tok_end = 48; img.hash = 0x77;
    REQUIRE_OK(a.serve(p, {}, 1, { img }));
    a.export_all();
    CHECK_EQ(sa.stats().entries, 6ll);
    CHECK_EQ(b.pc.shared_import(q, { img }, b.ck.mem_arena()), 6ll);
}

TEST(a_snapshot_crosses_with_the_bytes_it_was_computed_over) {
    radtest::TempDir dir("pshared");
    Rig a, b;
    REQUIRE_OK(a.init(/*linear=*/true));
    REQUIRE_OK(b.init(/*linear=*/true));
    REQUIRE(a.ck.enabled());
    SharedPrefixStore sa, sb;
    REQUIRE_OK(sa.open(dir.path, "m", a.geometry(), opt(8 << 20)));
    REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(8 << 20)));
    a.pc.set_shared(&sa, true);
    b.pc.set_shared(&sb, true);

    const std::vector<int32_t> p = prompt(160, 2000);
    REQUIRE_OK(a.serve(p, { 64, 128 }, /*salt=*/1));
    a.export_all();
    CHECK_EQ(a.pc.shared_stats().exported, 10ll);
    CHECK_EQ(a.pc.shared_stats().ckpt_exported, 2ll);

    std::vector<int32_t> q = p;
    for (int i = 0; i < 40; ++i) q.push_back(9000 + i);
    /* Entries only up to the deepest snapshot: past it nothing could be resumed. */
    CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 8ll);
    CHECK_EQ(b.pc.shared_stats().ckpt_imported, 2ll);
    REQUIRE_OK(b.restore(q));
    const CacheHit hit = b.pc.lookup(q, {});
    CHECK_EQ(hit.n_attn_tokens, 128);
    CHECK_EQ(hit.n_linear_tokens, 128);
    REQUIRE(hit.checkpoint_slot >= 0);
    std::vector<char> want;
    fill(&want, b.ck.slot_bytes(), b.pc.prefix_key(q, {}, 128), 1 ^ 0xc0ffee);
    CHECK(std::memcmp(b.ck.at(hit.checkpoint_slot), want.data(), want.size()) == 0);
    b.pc.begin_step();
}

TEST(strict_lineage_refuses_a_snapshot_over_another_engines_rounding) {
    radtest::TempDir dir("pshared");
    const std::vector<int32_t> head = prompt(64, 100);
    std::vector<int32_t> conv = head;
    for (int i = 0; i < 96; ++i) conv.push_back(400 + i);      /* 160 tokens */
    std::vector<int32_t> q = conv;
    for (int i = 0; i < 30; ++i) q.push_back(800 + i);

    for (const bool strict : { true, false }) {
        Rig a, b;
        REQUIRE_OK(a.init(true));
        REQUIRE_OK(b.init(true));
        SharedPrefixStore sa, sb;
        const std::string id = strict ? "m-strict" : "m-relaxed";
        REQUIRE_OK(sa.open(dir.path, id, a.geometry(), opt(8 << 20)));
        REQUIRE_OK(sb.open(dir.path, id, b.geometry(), opt(8 << 20)));
        a.pc.set_shared(&sa, strict);
        b.pc.set_shared(&sb, strict);

        /* Both engines computed the head themselves, in different step shapes: same keys,
         * other bytes. A's reached the file first. */
        REQUIRE_OK(a.serve(head, { 64 }, /*salt=*/1));
        a.export_all();
        REQUIRE_OK(b.serve(head, { 64 }, /*salt=*/2));
        b.export_all();
        CHECK_EQ(b.pc.shared_stats().export_differs, 4ll);
        CHECK_EQ(b.pc.shared_stats().ckpt_exported, 0ll);   /* not over the file's bytes */

        /* A serves the conversation on; its snapshot at 128 is over A's head. */
        REQUIRE_OK(a.serve(conv, { 128 }, 1));
        a.export_all();

        const int64_t got = b.pc.shared_import(q, {}, b.ck.mem_arena());
        if (strict) {
            /* B's head is not the bytes that snapshot was computed over: nothing is taken, and
             * B resumes from its own snapshot at 64. */
            CHECK_EQ(got, 0ll);
            CHECK_EQ(b.pc.shared_stats().lineage_rejects, 1ll);
            const CacheHit hit = b.pc.lookup(q, {});
            CHECK_EQ(hit.n_linear_tokens, 64);
            b.pc.begin_step();
        } else {
            CHECK_EQ(got, 4ll);                              /* blocks 4..7, to the snapshot */
            REQUIRE_OK(b.restore(q));
            const CacheHit hit = b.pc.lookup(q, {});
            CHECK_EQ(hit.n_linear_tokens, 128);
            b.pc.begin_step();
        }
    }

    /* The same story where both engines hold the same bytes for the head (an idle server's cold
     * prefill is deterministic): strict takes the continuation. */
    Rig a, b;
    REQUIRE_OK(a.init(true));
    REQUIRE_OK(b.init(true));
    SharedPrefixStore sa, sb;
    REQUIRE_OK(sa.open(dir.path, "m-same", a.geometry(), opt(8 << 20)));
    REQUIRE_OK(sb.open(dir.path, "m-same", b.geometry(), opt(8 << 20)));
    a.pc.set_shared(&sa, true);
    b.pc.set_shared(&sb, true);
    REQUIRE_OK(a.serve(head, { 64 }, 1));
    a.export_all();
    REQUIRE_OK(b.serve(head, { 64 }, 1));
    b.export_all();
    CHECK_EQ(b.pc.shared_stats().export_differs, 0ll);
    REQUIRE_OK(a.serve(conv, { 128 }, 1));
    a.export_all();
    CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 4ll);
    REQUIRE_OK(b.restore(q));
    CHECK_EQ(b.pc.lookup(q, {}).n_linear_tokens, 128);
    b.pc.begin_step();
}

TEST(an_import_makes_room_in_a_full_host_tier_without_losing_its_own_chain) {
    radtest::TempDir dir("pshared");
    Rig a, b;
    REQUIRE_OK(a.init(false));
    REQUIRE_OK(b.init(false, /*host_blocks=*/12));
    SharedPrefixStore sa, sb;
    REQUIRE_OK(sa.open(dir.path, "m", a.geometry(), opt(4 << 20)));
    REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(4 << 20)));
    a.pc.set_shared(&sa, true);
    b.pc.set_shared(&sb, true);

    /* B's host tier is full of an old conversation of its own, off the card. */
    const std::vector<int32_t> old = prompt(192, 30000);
    REQUIRE_OK(b.serve(old, {}, 2));
    CHECK_EQ(b.tiers.arena().free_slots(), 0ll);
    (void)b.pc.drop_vram();
    b.export_all();

    const std::vector<int32_t> p = prompt(128, 1000);
    REQUIRE_OK(a.serve(p, {}, 1));
    a.export_all();
    std::vector<int32_t> q = p; q.push_back(1);
    CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 8ll);
    CHECK_EQ(b.pc.restorable_from(q, {}).size(), (size_t)8);
    /* The old conversation gave up its end, not its start. */
    std::vector<int32_t> oq = old; oq.push_back(1);
    CHECK_EQ(b.pc.restorable_from(oq, {}).size(), (size_t)4);
    /* And what it gave up is still in the file for B to take back. */
    CHECK(sb.find(a.pc.prefix_key(old, {}, 192), nullptr));
}

/* A server with VRAM to spare never pushes a prompt off the card, so its host tier fills with
 * copies of what the card still holds and has no room for the next prompt's. What the file holds
 * needs no host copy as well: those give their slots back, and every prompt still reaches the
 * file. */
TEST(exported_entries_give_their_host_slots_back_so_later_prompts_still_reach_the_file) {
    radtest::TempDir dir("pshared");
    Rig a, b;
    REQUIRE_OK(a.init(false, /*host_blocks=*/12));
    REQUIRE_OK(b.init(false));
    SharedPrefixStore sa, sb;
    REQUIRE_OK(sa.open(dir.path, "m", a.geometry(), opt(4 << 20)));
    REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(4 << 20)));
    a.pc.set_shared(&sa, true);
    b.pc.set_shared(&sb, true);

    /* Five prompts of eight blocks through a twelve-slot host tier, nothing ever leaving VRAM. */
    std::vector<std::vector<int32_t>> ps;
    for (int i = 0; i < 5; ++i) {
        ps.push_back(prompt(128, 10000 * (i + 1)));
        REQUIRE_OK(a.serve(ps.back(), {}, 1));
        for (int k = 0; k < 16; ++k) {
            a.export_all();
            if (a.land(1) == 0 && !a.pc.shared_export_waiting()) break;
        }
    }
    CHECK_EQ(sa.stats().entries, 40ll);
    CHECK_EQ(a.pc.shared_stats().exported, 40ll);
    CHECK(a.pc.shared_stats().host_released >= 28);
    /* A still serves every one of them from the card. */
    for (const auto& p : ps) {
        std::vector<int32_t> q = p; q.push_back(1);
        CHECK_EQ(a.pc.lookup(q, {}).n_attn_tokens, 128);
        a.pc.begin_step();
    }
    /* And B takes each from the file, with A's bytes. */
    for (const auto& p : ps) {
        std::vector<int32_t> q = p; q.push_back(1);
        CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 8ll);
    }
    /* A's next turn of the first prompt is offered from where the file's copy ends: the blocks
     * whose host copies went are not summed or stored again. */
    std::vector<int32_t> t2 = ps[0];
    for (int i = 0; i < 32; ++i) t2.push_back(90000 + i);
    const int64_t before = sa.stats().entry_puts;
    REQUIRE_OK(a.serve(t2, {}, 1));
    for (int k = 0; k < 16; ++k) {
        a.export_all();
        if (a.land(1) == 0 && !a.pc.shared_export_waiting()) break;
    }
    CHECK_EQ(sa.stats().entry_puts - before, 2ll);
    std::vector<int32_t> q2 = t2; q2.push_back(1);
    CHECK_EQ(b.pc.shared_import(q2, {}, b.ck.mem_arena()), 2ll);
}

/* The other side of the same server: an engine whose host tier is full of copies of what its
 * card holds must still be able to take a long prompt from the file, whole. */
TEST(an_import_is_not_capped_by_host_copies_the_file_already_holds) {
    radtest::TempDir dir("pshared");
    Rig a, b;
    REQUIRE_OK(a.init(false));
    REQUIRE_OK(b.init(false, /*host_blocks=*/12));
    SharedPrefixStore sa, sb;
    REQUIRE_OK(sa.open(dir.path, "m", a.geometry(), opt(4 << 20)));
    REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(4 << 20)));
    a.pc.set_shared(&sa, true);
    b.pc.set_shared(&sb, true);

    /* B's tier holds 12 blocks of its own prompts, all still on the card and all offered. */
    const std::vector<int32_t> own = prompt(160, 50000);
    REQUIRE_OK(b.serve(own, {}, 2));
    for (int k = 0; k < 16; ++k) {
        b.export_all();
        if (b.land(2) == 0 && !b.pc.shared_export_waiting()) break;
    }
    CHECK(b.tiers.arena().free_slots() < 8);

    const std::vector<int32_t> p = prompt(160, 1000);
    REQUIRE_OK(a.serve(p, {}, 1));
    a.export_all();
    std::vector<int32_t> q = p; q.push_back(1);
    CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 10ll);
    CHECK_EQ(b.pc.shared_stats().no_room, 0ll);
    /* Nothing of B's own was lost to make the room: the card still serves it. */
    std::vector<int32_t> oq = own; oq.push_back(1);
    CHECK_EQ(b.pc.lookup(oq, {}).n_attn_tokens, 160);
    b.pc.begin_step();
    /* What B imported and put on the card gives its host copy back in turn. */
    REQUIRE_OK(b.restore(q));
    const std::vector<int32_t> p2 = prompt(160, 70000);
    REQUIRE_OK(a.serve(p2, {}, 1));
    a.export_all();
    std::vector<int32_t> q2 = p2; q2.push_back(1);
    CHECK_EQ(b.pc.shared_import(q2, {}, b.ck.mem_arena()), 10ll);
}

/* A request's last snapshot is saved after its chain was offered. It still reaches the file, and
 * an engine that took the chain up to an earlier snapshot takes the rest. */
TEST(a_snapshot_saved_after_its_chain_was_offered_still_reaches_the_file) {
    radtest::TempDir dir("pshared");
    Rig a, b;
    REQUIRE_OK(a.init(/*linear=*/true));
    REQUIRE_OK(b.init(/*linear=*/true));
    SharedPrefixStore sa, sb;
    REQUIRE_OK(sa.open(dir.path, "m", a.geometry(), opt(8 << 20)));
    REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(8 << 20)));
    a.pc.set_shared(&sa, true);
    b.pc.set_shared(&sb, true);

    const std::vector<int32_t> p = prompt(160, 2000);
    a.hold_pos = 128;
    REQUIRE_OK(a.serve(p, { 64, 128 }, 1));
    a.export_all();
    CHECK(!a.pc.shared_export_waiting());
    CHECK_EQ(a.pc.shared_stats().exported, 10ll);
    CHECK_EQ(a.pc.shared_stats().ckpt_exported, 1ll);
    std::vector<int32_t> q = p;
    for (int i = 0; i < 40; ++i) q.push_back(9000 + i);
    CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 4ll);

    a.land_snapshots();
    CHECK(a.pc.shared_export_waiting());
    (void)a.pc.shared_export_step(INT64_MAX, a.ck.mem_arena());
    CHECK_EQ(a.pc.shared_stats().ckpt_exported, 2ll);

    b.pc.set_shared(&sb, true);   /* forget the miss just noted */
    CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 4ll);
    REQUIRE_OK(b.restore(q));
    const CacheHit hit = b.pc.lookup(q, {});
    CHECK_EQ(hit.n_linear_tokens, 128);
    REQUIRE(hit.checkpoint_slot >= 0);
    std::vector<char> want;
    fill(&want, b.ck.slot_bytes(), b.pc.prefix_key(q, {}, 128), 1 ^ 0xc0ffee);
    CHECK(std::memcmp(b.ck.at(hit.checkpoint_slot), want.data(), want.size()) == 0);
    b.pc.begin_step();
}

/* A fixed floor: fewer tokens than it are neither offered to the file nor taken from it. */
TEST(a_fixed_floor_keeps_short_chains_out_of_the_file_and_out_of_imports) {
    radtest::TempDir dir("pshared");
    Rig a, b, c;
    REQUIRE_OK(a.init(false));
    REQUIRE_OK(b.init(false));
    REQUIRE_OK(c.init(false));
    SharedPrefixStore sa, sb, sc;
    REQUIRE_OK(sa.open(dir.path, "m", a.geometry(), opt(4 << 20)));
    REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(4 << 20)));
    REQUIRE_OK(sc.open(dir.path, "m", c.geometry(), opt(4 << 20)));
    a.pc.set_shared(&sa, true);
    b.pc.set_shared(&sb, true);
    c.pc.set_shared(&sc, true);
    a.pc.set_shared_policy(/*min_tokens=*/100, 100);
    b.pc.set_shared_policy(200, 100);
    c.pc.set_shared_policy(100, 100);
    CHECK_EQ(a.pc.shared_floor_tokens(), 100ll);

    /* 96 tokens: under A's floor, never queued. */
    REQUIRE_OK(a.serve(prompt(96, 100), {}, 1));
    CHECK(!a.pc.shared_export_waiting());
    CHECK_EQ(sa.stats().entries, 0ll);
    /* 128 tokens: offered. */
    const std::vector<int32_t> p = prompt(128, 5000);
    REQUIRE_OK(a.serve(p, {}, 1));
    a.export_all();
    CHECK_EQ(sa.stats().entries, 8ll);
    std::vector<int32_t> q = p; q.push_back(1);
    /* B wants 200 at least: left in the file, and counted. */
    CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 0ll);
    CHECK_EQ(b.pc.shared_stats().cost_skips, 1ll);
    CHECK_EQ(b.pc.shared_stats().imports, 0ll);
    /* C's floor is met. */
    CHECK_EQ(c.pc.shared_import(q, {}, c.ck.mem_arena()), 8ll);
    CHECK_EQ(c.pc.shared_stats().cost_skips, 0ll);
}

/* No floor given: the engine weighs what the file costs to read against what its own prefill
 * costs. A model whose prefill is slow shares everything; one that computes faster than memory
 * can be read shares nothing, unless it is told the idle card is worth the wait. */
TEST(the_floor_follows_measured_prefill_and_read_rates) {
    radtest::TempDir dir("pshared");
    const std::vector<int32_t> p = prompt(128, 1000);
    std::vector<int32_t> q = p; q.push_back(1);
    {
        Rig a;
        REQUIRE_OK(a.init(false));
        SharedPrefixStore sa;
        REQUIRE_OK(sa.open(dir.path, "m", a.geometry(), opt(4 << 20)));
        a.pc.set_shared(&sa, true);
        CHECK(a.pc.shared_stats().import_bytes_per_s > 0);     /* probed when the file was joined */
        CHECK_EQ(a.pc.shared_floor_tokens(), 0ll);             /* no prefill timed: everything */
        REQUIRE_OK(a.serve(p, {}, 1));
        a.export_all();
        REQUIRE_EQ(sa.stats().entries, 8ll);
    }
    struct Case { int64_t prefill_ns_tok; int64_t pct; bool imports; const char* what; };
    const Case cases[] = {
        { 2000000000ll, 100, true,  "a looped model: two seconds a token" },
        { 100000ll,     100, true,  "ten thousand tokens a second" },
        { 0,            100, false, "prefill faster than any read (a nanosecond a 64-token step)" },
        { 0,       10000000, true,  "the same, told an idle card is worth any wait" },
    };
    for (const Case& cs : cases) {
        Rig b;
        REQUIRE_OK(b.init(false));
        SharedPrefixStore sb;
        REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(4 << 20)));
        b.pc.set_shared(&sb, true);
        b.pc.set_shared_policy(0, cs.pct);
        for (int i = 0; i < 8; ++i)
            b.pc.shared_note_prefill(64, cs.prefill_ns_tok > 0 ? 64 * cs.prefill_ns_tok : 1);
        const int64_t floor = b.pc.shared_floor_tokens();
        const int64_t got = b.pc.shared_import(q, {}, b.ck.mem_arena());
        if ((got > 0) != cs.imports)
            fprintf(stderr, "    %s: imported %lld, floor %lld\n", cs.what, (long long)got,
                    (long long)floor);
        CHECK_EQ(got > 0, cs.imports);
        CHECK_EQ(b.pc.shared_stats().cost_skips, cs.imports ? 0ll : 1ll);
        CHECK_EQ(floor, cs.imports ? 0ll : -1ll);
        /* And an engine that would import nothing offers nothing. */
        REQUIRE_OK(b.serve(prompt(128, 70000), {}, 2));
        CHECK_EQ(b.pc.shared_export_waiting(), cs.imports);
    }
    /* A slower read than prefill is accepted for an idle card when the operator says so. */
    {
        Rig b;
        REQUIRE_OK(b.init(false));
        SharedPrefixStore sb;
        REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(4 << 20)));
        b.pc.set_shared(&sb, true);
        const double read_ns_byte = 1e9 / b.pc.shared_stats().import_bytes_per_s;
        /* Prefill a third of what reading one token's KV costs here. */
        const double per_tok = read_ns_byte * (double)b.geometry().entry_bytes / 16.0;
        const int64_t step_ns = std::max<int64_t>(1, (int64_t)(64.0 * per_tok / 3.0));
        b.pc.shared_note_prefill(64, step_ns);
        b.pc.set_shared_policy(0, 100);
        CHECK_EQ(b.pc.shared_floor_tokens(), -1ll);
        b.pc.set_shared_policy(0, 1000);
        CHECK_EQ(b.pc.shared_floor_tokens(), 0ll);
        CHECK_EQ(b.pc.shared_import(q, {}, b.ck.mem_arena()), 8ll);
    }
}

/* With recurrent state a hit needs a snapshot, a fixed cost whatever the prompt's length: the
 * measured floor is where the tokens saved pay for it. */
TEST(the_measured_floor_covers_a_snapshots_fixed_cost) {
    radtest::TempDir dir("pshared");
    Rig b;
    REQUIRE_OK(b.init(true));
    SharedPrefixStore sb;
    REQUIRE_OK(sb.open(dir.path, "m", b.geometry(), opt(8 << 20)));
    b.pc.set_shared(&sb, true);
    b.pc.set_shared_policy(0, 100);
    const double read_ns_byte = 1e9 / b.pc.shared_stats().import_bytes_per_s;
    const double per_tok = read_ns_byte * (double)b.geometry().entry_bytes / 16.0;
    /* Prefill at twice a token's read cost: each token imported saves one read cost, so the
     * snapshot is paid off after ckpt_bytes / (entry_bytes / 16) tokens. */
    b.pc.shared_note_prefill(1 << 20, (int64_t)(2.0 * per_tok * (double)(1 << 20)));
    const int64_t floor = b.pc.shared_floor_tokens();
    const double want = (double)b.geometry().ckpt_bytes / ((double)b.geometry().entry_bytes / 16.0);
    CHECK(floor > 0);
    CHECK_NEAR((double)floor, want, want * 0.05 + 16);
    CHECK_EQ(floor % 16, 0ll);
}

RAD_TEST_MAIN()
