// Gives a process all compute units of the GPU while a neighbour is idle, and only some of them while it works.
//
// A compute-bound server (e.g. the embedding model) delays a latency-bound neighbour on the same GPU (e.g. the expert
// kernels of Mistral 5 Nano, ../vllm-rtx3090-nemochonk/rvii_experts) with its long kernels. A fixed HSA_CU_MASK solves
// that at the cost of the server's speed also while the neighbour is idle. This library is preloaded (LD_PRELOAD),
// records the queues that the process creates (hsa_queue_create), and sets their compute-unit mask at run time
// (hsa_amd_queue_cu_set_mask): CU_SWITCH_BUSY (e.g. "0-39") while the neighbour's counter in the shared memory
// segment CU_SWITCH_SHM (a uint64_t at offset 0, increased by the neighbour per request) has changed within the last
// CU_SWITCH_HOLD_MS (default 300) milliseconds, all units otherwise. Without CU_SWITCH_SHM, it does nothing.
//
// HSA_CU_MASK must not be set as well: the runtime ANDs it with every mask set here, so the queues could not get the
// units back.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#define MAX_QUEUES 256
#define MASK_WORDS 2  // 64 compute units

typedef hsa_status_t (*create_fn)(hsa_agent_t, uint32_t, hsa_queue_type32_t,
                                  void (*)(hsa_status_t, hsa_queue_t*, void*), void*, uint32_t, uint32_t,
                                  hsa_queue_t**);
typedef hsa_status_t (*destroy_fn)(hsa_queue_t*);
typedef hsa_status_t (*set_mask_fn)(const hsa_queue_t*, uint32_t, const uint32_t*);

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static hsa_queue_t* queues[MAX_QUEUES];
static int n_queues;
static int busy = -1;  // the mask in use: 1 the narrow one, 0 all units, -1 not set yet
static uint32_t busy_mask[MASK_WORDS];
static int enabled;
static unsigned long switches;
static const char* shm_name;
static pid_t watcher_pid;  // the process whose watcher runs (a forked child starts its own)

static void* watch(void* arg);

static void* real(const char* name) {
  void* f = dlsym(RTLD_NEXT, name);
  if (!f) {  // libhsa-runtime64 is not in the global scope (a dependency of a library loaded with RTLD_LOCAL)
    void* lib = dlopen("libhsa-runtime64.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (lib) f = dlsym(lib, name);
  }
  return f;
}

// Set the mask of one queue (the lock is held)
static void apply(hsa_queue_t* q, int narrow) {
  static set_mask_fn set_mask;
  if (!set_mask) set_mask = (set_mask_fn)real("hsa_amd_queue_cu_set_mask");
  if (!set_mask) return;
  const hsa_status_t s = narrow ? set_mask(q, 32 * MASK_WORDS, busy_mask) : set_mask(q, 0, NULL);
  if (s != HSA_STATUS_SUCCESS) fprintf(stderr, "cu_switch: hsa_amd_queue_cu_set_mask failed (%d)\n", (int)s);
}

static double now_ms(void);

static void set_all(int narrow) {
  static int debug = -1;
  if (debug < 0) debug = getenv("CU_SWITCH_DEBUG") != NULL;
  pthread_mutex_lock(&lock);
  if (narrow != busy) {
    const double t = debug ? now_ms() : 0;
    for (int i = 0; i < n_queues; ++i) apply(queues[i], narrow);
    busy = narrow;
    ++switches;
    if (debug)
      fprintf(stderr, "cu_switch: %s for %d queues in %.3f ms\n", narrow ? "narrow" : "all units", n_queues,
              now_ms() - t);
  }
  pthread_mutex_unlock(&lock);
}

hsa_status_t hsa_queue_create(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
                              void (*callback)(hsa_status_t, hsa_queue_t*, void*), void* data,
                              uint32_t private_segment_size, uint32_t group_segment_size, hsa_queue_t** queue) {
  static create_fn create;
  if (!create) create = (create_fn)real("hsa_queue_create");
  const hsa_status_t s = create(agent, size, type, callback, data, private_segment_size, group_segment_size, queue);
  if (s == HSA_STATUS_SUCCESS && enabled) {
    pthread_mutex_lock(&lock);
    if (watcher_pid != getpid()) {  // the first queue of this process: start the watcher
      if (watcher_pid) {  // a forked child: the parent's queues and watcher are not its own
        n_queues = 0;
        busy = -1;
      }
      watcher_pid = getpid();
      pthread_t thread;
      pthread_attr_t attr;
      pthread_attr_init(&attr);
      pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
      if (pthread_create(&thread, &attr, watch, (void*)shm_name) != 0) fprintf(stderr, "cu_switch: no thread\n");
      pthread_attr_destroy(&attr);
    }
    if (n_queues < MAX_QUEUES) {
      queues[n_queues++] = *queue;
      if (busy == 1) apply(*queue, 1);
    } else {
      fprintf(stderr, "cu_switch: more than %d queues, a queue keeps all compute units\n", MAX_QUEUES);
    }
    pthread_mutex_unlock(&lock);
  }
  return s;
}

hsa_status_t hsa_queue_destroy(hsa_queue_t* queue) {
  static destroy_fn destroy;
  if (!destroy) destroy = (destroy_fn)real("hsa_queue_destroy");
  if (enabled) {
    pthread_mutex_lock(&lock);
    for (int i = 0; i < n_queues; ++i)
      if (queues[i] == queue) {
        queues[i] = queues[--n_queues];
        break;
      }
    pthread_mutex_unlock(&lock);
  }
  return destroy(queue);
}

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

// Watch the neighbour's counter every millisecond (only in processes with queues); the segment is looked for once a second until it exists, and again
// if the neighbour creates a new one (e.g. after a restart).
static void* watch(void* arg) {
  const char* name = (const char*)arg;
  const char* hold_env = getenv("CU_SWITCH_HOLD_MS");
  const double hold = hold_env ? atof(hold_env) : 300;
  const volatile uint64_t* counter = NULL;
  uint64_t last = 0;
  double last_change = -1e9, last_open = -1e9, last_report = now_ms();
  unsigned long reported = 0;
  int warned = 0;
  for (;;) {
    const double t = now_ms();
    if (!counter && t - last_open > 1000) {
      last_open = t;
      const int fd = shm_open(name, O_RDONLY, 0);
      if (fd < 0 && !warned) {
        fprintf(stderr, "cu_switch: no %s yet (%s), looking again every second\n", name, strerror(errno));
        warned = 1;
      }
      if (fd >= 0) {
        void* p = mmap(NULL, sizeof(uint64_t), PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (p != MAP_FAILED) {
          counter = (const volatile uint64_t*)p;
          last = *counter;
          fprintf(stderr, "cu_switch: watching %s\n", name);
        }
      }
    }
    if (counter) {
      const uint64_t c = __atomic_load_n(counter, __ATOMIC_RELAXED);
      if (c != last) {
        last = c;
        last_change = t;
      }
    }
    set_all(t - last_change < hold);
    if (t - last_report > 60000) {  // the number of switches, once a minute if it changed
      if (switches != reported) fprintf(stderr, "cu_switch: %lu switches, %d queues\n", switches, n_queues);
      reported = switches;
      last_report = t;
    }
    usleep(1000);
  }
  return NULL;
}

// "0-39" or "0-19,30-49": the compute units to keep while the neighbour works
static int parse(const char* s, uint32_t* mask) {
  memset(mask, 0, sizeof(uint32_t) * MASK_WORDS);
  while (*s) {
    char* end;
    const long a = strtol(s, &end, 10);
    long b = a;
    if (end == s) return 0;
    if (*end == '-') {
      s = end + 1;
      b = strtol(s, &end, 10);
      if (end == s) return 0;
    }
    if (a < 0 || b < a || b >= 32 * MASK_WORDS) return 0;
    for (long i = a; i <= b; ++i) mask[i / 32] |= 1u << (i % 32);
    s = *end == ',' ? end + 1 : end;
    if (*end && *end != ',') return 0;
  }
  return 1;
}

__attribute__((constructor)) static void init(void) {
  const char* name = getenv("CU_SWITCH_SHM");
  const char* units = getenv("CU_SWITCH_BUSY");
  if (!name || !*name) return;
  if (getenv("HSA_CU_MASK")) fprintf(stderr, "cu_switch: HSA_CU_MASK is set and limits every mask of this library\n");
  if (!units || !parse(units, busy_mask)) {
    fprintf(stderr, "cu_switch: CU_SWITCH_BUSY is missing or invalid (e.g. 0-39): off\n");
    return;
  }
  shm_name = strdup(name);  // the process may change its environment later
  enabled = 1;  // the watcher starts with the first queue of the process
}
