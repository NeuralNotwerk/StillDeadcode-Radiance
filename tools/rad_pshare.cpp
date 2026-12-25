/* rad-pshare -- look at, retune or empty a shared prefix cache file (--prefix-cache-shared,
 * core/mem/prefix_shared.h) while engines have it open.
 *
 *     rad-pshare stat   DIR|FILE...
 *     rad-pshare policy FILE [--ttl SECONDS] [--fresh-ms MS] [--evict-sample N]
 *     rad-pshare clear  FILE
 *
 * The policy is the file's: every engine that has it open follows the change from its next
 * eviction on. Run it as the user the engines run as (the file is theirs alone).
 */
#include "mem/prefix_shared.h"
#include "rad_internal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>

static const char kUsage[] =
    "usage: rad-pshare stat DIR|FILE...\n"
    "       rad-pshare policy FILE [--ttl SECONDS] [--fresh-ms MS] [--evict-sample N]\n"
    "       rad-pshare clear FILE\n";

static std::vector<std::string> files_of(const std::string& p) {
    std::vector<std::string> out;
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0) return out;
    if (!S_ISDIR(st.st_mode)) { out.push_back(p); return out; }
    if (DIR* d = ::opendir(p.c_str())) {
        while (const dirent* e = ::readdir(d)) {
            const std::string n = e->d_name;
            if (n.rfind("radiance-prefix-", 0) == 0 && n.size() > 4 &&
                n.compare(n.size() - 4, 4, ".shm") == 0)
                out.push_back(p + "/" + n);
        }
        ::closedir(d);
    }
    return out;
}

static double gib(int64_t b) { return (double)b / (double)(1ll << 30); }

static int stat_one(const std::string& f) {
    rad::SharedPrefixStore s;
    const int rc = s.attach(f);
    if (rc != RAD_OK) {
        fprintf(stderr, "rad-pshare: %s is not a shared prefix cache this build reads, or is not "
                        "this user's\n", f.c_str());
        return 1;
    }
    const rad::SharedPrefixStore::Info i = s.info();
    const auto& st = i.stats;
    printf("%s\n", f.c_str());
    printf("  model       %s\n", i.identity.c_str());
    printf("  size        %.2f GiB\n", gib(i.file_bytes));
    printf("  entries     %lld of %lld held (%lld of %lld tokens, %.1f KiB each, %lld tokens an entry)\n",
           (long long)st.entries, (long long)i.entry_slots,
           (long long)(st.entries * i.block_tokens), (long long)(i.entry_slots * i.block_tokens),
           (double)i.entry_bytes / 1024.0, (long long)i.block_tokens);
    printf("  snapshots   %lld of %lld held (%.2f MiB each)\n", (long long)st.ckpts,
           (long long)i.ckpt_slots, (double)i.ckpt_bytes / (double)(1 << 20));
    if (i.oldest_s >= 0)
        printf("  last used   newest %.0f s ago, oldest %.0f s ago\n", i.newest_s, i.oldest_s);
    printf("  policy      ttl %llu s%s, just-used guard %llu ms, eviction sample %lld\n",
           (unsigned long long)(i.ttl_ns / 1000000000ull), i.ttl_ns ? "" : " (never expires)",
           (unsigned long long)(i.fresh_ns / 1000000ull), (long long)i.evict_sample);
    printf("  since made  %lld entries and %lld snapshots stored; %lld and %lld read; %lld and "
           "%lld evicted\n", (long long)st.entry_puts, (long long)st.ckpt_puts,
           (long long)st.entry_reads, (long long)st.ckpt_reads, (long long)st.evictions,
           (long long)st.ckpt_evictions);
    printf("              %lld puts found other bytes under their key; %lld reads refused by "
           "checksum; %lld index rebuilds\n", (long long)st.differs, (long long)st.bad_reads,
           (long long)st.rebuilds);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) { fputs(kUsage, stderr); return 2; }
    const std::string cmd = argv[1];
    if (cmd == "stat") {
        int rc = 0, n = 0;
        for (int a = 2; a < argc; ++a)
            for (const std::string& f : files_of(argv[a])) { rc |= stat_one(f); ++n; }
        if (!n) { fprintf(stderr, "rad-pshare: no shared prefix cache file there\n"); return 1; }
        return rc;
    }
    rad::SharedPrefixStore s;
    if (s.attach(argv[2]) != RAD_OK) {
        fprintf(stderr, "rad-pshare: %s is not a shared prefix cache this build reads, or is not "
                        "this user's\n", argv[2]);
        return 1;
    }
    if (cmd == "clear" && argc == 3) {
        printf("%lld entries and snapshots forgotten\n", (long long)s.clear());
        return 0;
    }
    if (cmd == "policy") {
        int64_t ttl = -1, fresh = -1, sample = -1;
        for (int a = 3; a < argc; a += 2) {
            const std::string k = argv[a];
            char* end = nullptr;
            const long long v = a + 1 < argc ? std::strtoll(argv[a + 1], &end, 10) : -1;
            if (a + 1 >= argc || !end || *end || v < 0) { fputs(kUsage, stderr); return 2; }
            if (k == "--ttl") ttl = v * 1000000000ll;
            else if (k == "--fresh-ms") fresh = v * 1000000ll;
            else if (k == "--evict-sample" && v >= 1) sample = v;
            else { fputs(kUsage, stderr); return 2; }
        }
        s.set_policy(ttl, fresh, sample);
        s.close();
        return stat_one(argv[2]);
    }
    fputs(kUsage, stderr);
    return 2;
}
