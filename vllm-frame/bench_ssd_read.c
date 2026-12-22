// bench_ssd_read.c: a prompt's expert reads as a load (changelog.md#qwen4-35b-a3b-the-prompts-expert-reads-and-the-experts-gemms-on-the-gpu-2026-12-14).
// Build: gcc -O2 -o bench_ssd_read bench_ssd_read.c -lpthread
// Random O_DIRECT reads of expert-sized parts (1.79 MB in 4 parts) from the layer files, on T threads pinned to CPUs
// 0-2, for SECONDS: the load of a prompt's expert reads. usage: bench_ssd_read DIR THREADS SECONDS
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define PART (448 * 1024)
static int fds[40]; static off_t sizes[40]; static double secs; static atomic_long bytes;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void* run(void* arg) {
  cpu_set_t set; CPU_ZERO(&set); for (int c = 0; c < 3; ++c) CPU_SET(c, &set);
  pthread_setaffinity_np(pthread_self(), sizeof set, &set);
  void* buf; posix_memalign(&buf, 4096, PART);
  unsigned seed = (unsigned)(long)arg * 7919u + 1;
  double t0 = now();
  while (now() - t0 < secs) {
    int l = rand_r(&seed) % 40;
    off_t off = (off_t)(rand_r(&seed) % (sizes[l] / PART - 1)) * PART;
    ssize_t r = pread(fds[l], buf, PART, off);
    if (r > 0) atomic_fetch_add(&bytes, r);
  }
  return NULL;
}
int main(int argc, char** argv) {
  int T = atoi(argv[2]); secs = atof(argv[3]);
  for (int l = 0; l < 40; ++l) {
    char p[512]; snprintf(p, sizeof p, "%s/layer_%02d.bin", argv[1], l);
    fds[l] = open(p, O_RDONLY | O_DIRECT); struct stat st; fstat(fds[l], &st); sizes[l] = st.st_size;
    if (fds[l] < 0) { perror(p); return 1; }
  }
  pthread_t th[64]; double t0 = now();
  for (long i = 0; i < T; ++i) pthread_create(&th[i], NULL, run, (void*)i);
  for (int i = 0; i < T; ++i) pthread_join(th[i], NULL);
  printf("bench_ssd_read: %.2f GB/s over %.1f s\n", bytes / (now() - t0) / 1e9, now() - t0);
}
