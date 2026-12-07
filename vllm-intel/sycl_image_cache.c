// SPDX-License-Identifier: Apache-2.0
// agx-ai: memory-mapped SYCL device images instead of decompressed copies in anonymous memory.
//
// PyTorch's XPU library (libtorch_xpu.so, 1 GB) holds its SYCL kernels as zstd-compressed device images (ocloc's
// multi-device archives of AOT binaries). The SYCL runtime decompresses an image when one of its kernels is first
// used and keeps the decompressed copy in anonymous memory for the life of the process: ~2 GiB in vLLM's engine
// process on Meteor Lake (README.md#memory). Loaded with LD_PRELOAD, this library intercepts __sycl_register_lib,
// through which every SYCL library registers its images when it is loaded, decompresses each compressed image once
// into a cache file (SYCL_IMAGE_CACHE_DIR, default ~/.cache/sycl-images) and registers a copy of the image table
// whose images point into read-only memory maps of those files. The runtime then uses them as uncompressed images
// without copying them: the pages it reads are clean page cache, which the kernel can drop and read again, and are
// shared between processes. SYCL_IMAGE_CACHE_DEVICE, a comma-separated list of member names of ocloc's multi-device
// archives (e.g. "12.74.4,generic_ir": the AOT binary of an IP version and the generic IR), keeps only those in the
// cache files (9 GiB for all of PyTorch 2.12's). The driver takes an AOT binary only for its exact IP version and
// otherwise compiles the generic IR: Meteor Lake's Xe-LPG (12.70.4) has no binary in PyTorch's archives, so
// "generic_ir" is all it uses. The cache files are named by the image's compressed size and a hash of its bytes, so a
// new PyTorch writes new files (the old ones can be deleted).
//
// The structs are those of the SYCL offload wrapper (intel/llvm, sycl_device_binary_struct version 3 without the
// manifest fields, as in the runtime of PyTorch 2.11-2.12's XPU wheels). Without a cache directory, or on any error, the original table is registered.
//
// Build: gcc -O2 -shared -fPIC -o libsycl_image_cache.so sycl_image_cache.c -ldl -l:libzstd.so.1
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct offload_entry;
struct property_set;

struct device_binary {
    uint16_t Version;
    uint8_t Kind;
    uint8_t Format;
    const char *DeviceTargetSpec;
    const char *CompileOptions;
    const char *LinkOptions;
    const unsigned char *BinaryStart;
    const unsigned char *BinaryEnd;
    struct offload_entry *EntriesBegin;
    struct offload_entry *EntriesEnd;
    struct property_set *PropertySetsBegin;
    struct property_set *PropertySetsEnd;
};

struct device_binaries {
    uint16_t Version;
    uint16_t NumDeviceBinaries;
    struct device_binary *DeviceBinaries;
    struct offload_entry *HostEntriesBegin;
    struct offload_entry *HostEntriesEnd;
};

enum { FORMAT_NONE = 0, FORMAT_NATIVE = 1, FORMAT_SPIRV = 2, FORMAT_LLVMIR = 3, FORMAT_COMPRESSED = 4 };

// zstd (libzstd.so.1 of the image, without its header)
unsigned long long ZSTD_getFrameContentSize(const void *src, size_t srcSize);
size_t ZSTD_decompress(void *dst, size_t dstCapacity, const void *src, size_t compressedSize);
unsigned ZSTD_isError(size_t code);

typedef void (*register_fn)(struct device_binaries *);

// The SYCL runtime's function: Python loads libtorch_xpu.so and its libsycl with RTLD_LOCAL, where RTLD_NEXT does not
// see them, so look it up in libsycl itself (already loaded as a dependency of the registering library).
static register_fn real_fn(const char *name) {
    void *f = dlsym(RTLD_NEXT, name);
    if (f) return (register_fn)f;
    static const char *libs_names[] = {"libsycl.so.9", "libsycl.so.8", "libsycl.so"};
    for (unsigned i = 0; i < sizeof libs_names / sizeof *libs_names; i++) {
        void *h = dlopen(libs_names[i], RTLD_LAZY | RTLD_NOLOAD);
        if (!h) h = dlopen(libs_names[i], RTLD_LAZY);
        if (h && (f = dlsym(h, name))) return (register_fn)f;
    }
    fprintf(stderr, "sycl_image_cache: %s not found: %s\n", name, dlerror());
    abort();
}

// The registered copies, to unregister them with the original table (each object file of a SYCL library registers
// its own table: ~1300 for libtorch_xpu.so)
struct lib_entry {
    struct device_binaries *orig, *copy;
};
static struct lib_entry *libs;
static size_t n_libs, cap_libs;
static int verbose = -1;

static void log_msg(const char *fmt, const char *a, unsigned long long b) {
    if (verbose < 0) verbose = getenv("SYCL_IMAGE_CACHE_VERBOSE") != NULL;
    if (verbose) {
        fprintf(stderr, "sycl_image_cache: ");
        fprintf(stderr, fmt, a, b);
        fputc('\n', stderr);
    }
}

static uint64_t fnv1a(const unsigned char *p, size_t n) {
    // FNV-1a over 8-byte words (fast enough for ~1 GB of images at startup) and the tail
    uint64_t h = 1469598103934665603ULL;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h = (h ^ w) * 1099511628211ULL;
    }
    for (; i < n; i++) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

static uint8_t detect_format(const unsigned char *p, size_t n) {
    if (n >= 8 && memcmp(p, "!<arch>\n", 8) == 0) return FORMAT_NATIVE;  // ocloc's multi-device archive
    if (n >= 4 && memcmp(p, "\x7f" "ELF", 4) == 0) return FORMAT_NATIVE;
    if (n >= 4 && memcmp(p, "INTC", 4) == 0) return FORMAT_NATIVE;
    if (n >= 4 && *(const uint32_t *)p == 0x07230203u) return FORMAT_SPIRV;
    if (n >= 4 && *(const uint32_t *)p == 0xDEC04342u) return FORMAT_LLVMIR;
    return FORMAT_NONE;
}

// Whether member name is in list: a comma-separated list of member names without the "64." prefix ("generic_ir" for
// the IR).
static int wanted(const char *list, const char *name) {
    const char *n = strncmp(name, "64.", 3) == 0 ? name + 3 : name;
    size_t len = strlen(n);
    for (const char *p = list; *p;) {
        const char *e = strchr(p, ',');
        size_t l = e ? (size_t)(e - p) : strlen(p);
        if (l == len && strncmp(p, n, l) == 0) return 1;
        if (!e) break;
        p = e + 1;
    }
    return 0;
}

// ocloc's multi-device archive (an ar archive of "pad_N" alignment members, each followed by the AOT binary of one
// GPU, named "64.<IP version>" or "64.<product>", and "generic_ir" for the driver to compile for other GPUs) without
// the binaries of other GPUs: the members named in dev, each with the pad member before it.
// Returns the new size (written over buf), or 0 to keep the archive as it is.
static size_t strip_archive(unsigned char *buf, size_t n, const char *dev) {
    if (n < 8 || memcmp(buf, "!<arch>\n", 8) != 0) return 0;
    enum { MAX_MEMBERS = 256 };
    size_t start[MAX_MEMBERS], len[MAX_MEMBERS];  // header offset and total length (header, data, padding)
    char keep[MAX_MEMBERS] = {0}, pad[MAX_MEMBERS] = {0};
    int count = 0, found = 0;
    for (size_t off = 8; off + 60 <= n && count < MAX_MEMBERS; count++) {
        const unsigned char *h = buf + off;
        char name[17], size_s[11];
        memcpy(name, h, 16);
        name[16] = 0;
        for (int i = 15; i >= 0 && (name[i] == ' ' || name[i] == '/'); i--) name[i] = 0;
        memcpy(size_s, h + 48, 10);
        size_s[10] = 0;
        size_t size = strtoull(size_s, NULL, 10);
        size_t total = 60 + size + (size & 1);
        if (off + 60 + size > n) return 0;
        start[count] = off;
        len[count] = total;
        pad[count] = strncmp(name, "pad_", 4) == 0;
        keep[count] = wanted(dev, name);
        if (keep[count]) found = 1;
        off += total;
        if (off > n) off = n;
    }
    if (!found || count >= MAX_MEMBERS) return 0;  // another layout: keep it all
    for (int i = 1; i < count; i++)
        if (keep[i] && pad[i - 1]) keep[i - 1] = 1;
    size_t out = 8;
    for (int i = 0; i < count; i++)
        if (keep[i]) {
            memmove(buf + out, buf + start[i], len[i] <= n - start[i] ? len[i] : n - start[i]);
            out += len[i] <= n - start[i] ? len[i] : n - start[i];
        }
    return out;
}

// Maps the decompressed image of src (writing its cache file first if needed); NULL on failure.
static const unsigned char *map_image(const char *dir, const char *dev, const unsigned char *src, size_t n,
                                      size_t *out_n) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%zx-%016llx%s%s.bin", dir, n, (unsigned long long)fnv1a(src, n), dev ? "-" : "",
             dev ? dev : "");
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        unsigned long long size = ZSTD_getFrameContentSize(src, n);
        if (size == 0 || size >= (1ULL << 40)) {  // unknown, error or empty
            log_msg("%s: no content size (%llx)", path, size);
            return NULL;
        }
        void *buf = malloc(size);
        if (!buf) return NULL;
        size_t got = ZSTD_decompress(buf, size, src, n);
        if (ZSTD_isError(got) || got != size) {
            log_msg("%s: decompression failed (%llu)", path, (unsigned long long)got);
            free(buf);
            return NULL;
        }
        if (dev) {
            size_t stripped = strip_archive(buf, size, dev);
            if (stripped) size = stripped;
        }
        char tmp[4200];
        snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
        int wfd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        int ok = wfd >= 0;
        for (size_t off = 0; ok && off < size;) {
            ssize_t w = write(wfd, (const char *)buf + off, size - off);
            if (w <= 0) ok = 0;
            else off += (size_t)w;
        }
        if (wfd >= 0 && close(wfd) != 0) ok = 0;
        free(buf);
        if (!ok || rename(tmp, path) != 0) {
            log_msg("%s: write failed (errno %llu)", tmp, (unsigned long long)errno);
            unlink(tmp);
            return NULL;
        }
        log_msg("wrote %s (%llu bytes)", path, size);
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size == 0) {
        close(fd);
        return NULL;
    }
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return NULL;
    *out_n = (size_t)st.st_size;
    return (const unsigned char *)m;
}

static const char *cache_dir(void) {
    static char dir[4096];
    const char *d = getenv("SYCL_IMAGE_CACHE_DIR");
    if (d && strcmp(d, "0") == 0) return NULL;
    if (d && *d) snprintf(dir, sizeof dir, "%s", d);
    else {
        const char *home = getenv("HOME");
        if (!home) return NULL;
        snprintf(dir, sizeof dir, "%s/.cache/sycl-images", home);
    }
    // mkdir -p
    for (char *p = dir + 1; *p; p++)
        if (*p == '/') {
            *p = 0;
            mkdir(dir, 0755);
            *p = '/';
        }
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) return NULL;
    return dir;
}

void __sycl_register_lib(struct device_binaries *desc) {
    register_fn real = real_fn("__sycl_register_lib");
    const char *dir = cache_dir();
    const char *dev = getenv("SYCL_IMAGE_CACHE_DEVICE");
    if (dev && (!*dev || strlen(dev) > 200 || strchr(dev, '/'))) dev = NULL;
    int compressed = 0;
    for (int i = 0; desc && i < desc->NumDeviceBinaries; i++) compressed += desc->DeviceBinaries[i].Format == FORMAT_COMPRESSED;
    if (n_libs == cap_libs) {
        size_t cap = cap_libs ? cap_libs * 2 : 256;
        struct lib_entry *l = realloc(libs, cap * sizeof *l);
        if (l) {
            libs = l;
            cap_libs = cap;
        }
    }
    if (!dir || !compressed || n_libs == cap_libs) {
        real(desc);
        return;
    }
    struct device_binaries *copy = malloc(sizeof *copy);
    struct device_binary *bins = malloc(sizeof *bins * desc->NumDeviceBinaries);
    if (!copy || !bins) {
        free(copy);
        free(bins);
        real(desc);
        return;
    }
    *copy = *desc;
    memcpy(bins, desc->DeviceBinaries, sizeof *bins * desc->NumDeviceBinaries);
    copy->DeviceBinaries = bins;
    unsigned long long mapped = 0;
    int n_mapped = 0;
    for (int i = 0; i < desc->NumDeviceBinaries; i++) {
        struct device_binary *b = &bins[i];
        if (b->Format != FORMAT_COMPRESSED) continue;
        size_t n = 0;
        const unsigned char *m = map_image(dir, dev, b->BinaryStart, (size_t)(b->BinaryEnd - b->BinaryStart), &n);
        uint8_t fmt = m ? detect_format(m, n) : FORMAT_NONE;
        if (!m || fmt == FORMAT_NONE) {
            log_msg("image of %s left compressed (format %llu)", b->DeviceTargetSpec, fmt);
            if (m) munmap((void *)m, n);
            continue;  // left compressed: the runtime decompresses it as before
        }
        b->BinaryStart = m;
        b->BinaryEnd = m + n;
        b->Format = fmt;
        mapped += n;
        n_mapped++;
    }
    if (verbose < 0) verbose = getenv("SYCL_IMAGE_CACHE_VERBOSE") != NULL;
    if (verbose)
        fprintf(stderr, "sycl_image_cache: %d of %d images (%d compressed) memory-mapped, %llu MiB\n", n_mapped,
                desc->NumDeviceBinaries, compressed, mapped >> 20);
    libs[n_libs].orig = desc;
    libs[n_libs].copy = copy;
    n_libs++;
    real(copy);
}

void __sycl_unregister_lib(struct device_binaries *desc) {
    register_fn real = real_fn("__sycl_unregister_lib");
    for (size_t i = 0; i < n_libs; i++)
        if (libs[i].orig == desc) {
            real(libs[i].copy);  // the maps and copies stay: the process is exiting
            libs[i].orig = NULL;
            return;
        }
    real(desc);
}
