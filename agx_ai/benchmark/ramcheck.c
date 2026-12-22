// Finds wrong reads of the RAM: fills memory with a pattern of the address, and checks and refills it again and again.
//   gcc -O3 -march=native -o ramcheck agx_ai/benchmark/ramcheck.c && ./ramcheck GIB SECONDS
// Prints each wrong word, and whether a second read after a cache flush is right (the read was wrong) or not (the RAM
// holds the wrong value). Exit code 1 if there were any. Run it next to a model that generates, as the load may matter,
// and long enough: the ThinkPad L14 gave 3 wrong reads in ~17 TiB (42 minutes). x86-64 only.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>

static uint64_t pattern(uint64_t i, uint64_t seed) {
  const uint64_t x = (i + seed) * 0x9E3779B97F4A7C15ull;
  return x ^ (x >> 29);
}

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: ramcheck GIB SECONDS\n");
    return 2;
  }
  const size_t n = (size_t)(atof(argv[1]) * (1 << 27));
  const time_t end = time(NULL) + atol(argv[2]);
  uint64_t* p = mmap(NULL, n * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
  if (p == MAP_FAILED) {
    perror("mmap");
    return 2;
  }
  uint64_t wrong = 0, passes = 0;
  do {
    for (size_t i = 0; i < n; i++) p[i] = pattern(i, passes);
    for (size_t i = 0; i < n; i++) {
      const uint64_t want = pattern(i, passes), got = p[i];
      if (got == want) continue;
      _mm_mfence();
      _mm_clflush(&p[i]);
      _mm_mfence();
      const uint64_t again = *(volatile uint64_t*)&p[i];
      if (wrong++ < 200) {
        const time_t now = time(NULL);
        printf("WRONG %.8s offset %#zx: got %#018lx instead of %#018lx, different bits %#018lx: %s\n", ctime(&now) + 11,
               i * 8, got, want, got ^ want, again == want ? "only the read" : "in the RAM");
        fflush(stdout);
      }
    }
    passes++;
  } while (time(NULL) < end);
  printf("%lu passes over %.1f GiB (%.2f TiB read), %lu wrong words\n", passes, n / 134217728.0,
         passes * (n / 137438953472.0), wrong);
  return wrong != 0;
}
