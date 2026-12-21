// Benchmark of the CPU experts as the decode steps use them: requests through the doorbell of the shared memory
// (bridge.h), answered by the server's spinning threads, as the GPU sends them (bridge.cu). Also the kernel on one
// thread and the RAM's read bandwidth on the same cores, as the decode experts are bound by it.
//
// Do not time the server with nemo_server_run and nemo_server_wait (the prompt chunks' path): the wait sleeps in steps of
// 20 us (~70 us with the kernel's timer slack), which hid a 1.37x faster kernel.
//
// Several servers, as with tensor parallelism (one per GPU, NEMOCHONK_CPUS="1-8;9-16"): their cores separated by ";".
// Both get their requests at the same moment, as the GPUs reach a block together, and a request's time is the slower
// server's (the all-reduce waits for it).
//
// Build and run in the image, in a container without --ipc=host: server.cpp opens /dev/shm/nemochonk-busy and the
// Radeon VII worker's segment, which on the host would narrow the embedding pair's compute units and send experts to it.
//   docker run --rm --entrypoint sh -v $PWD:/e:ro --cpuset-cpus 0-16 -m 8g IMAGE -c \
//     'g++ -std=c++20 -O3 -march=znver2 -pthread -Wno-ignored-attributes /e/bench_server.cpp /e/server.cpp -o /tmp/b \
//      && /tmp/b "1-8;9-16" 6 3 1 600 3000 1 1'
// The last two arguments: UNEVEN=1 draws each cold expert's server at random, as the rankings do in the model (with the
// same number for every server, a benchmark cannot show the servers waiting for each other), and STEAL=1 lets the servers
// claim each other's jobs, as NEMOCHONK_STEAL=1 does (the default with tensor parallelism).
// With one server, STEAL=1 gives it a board of its own, as NEMOCHONK_PREDICT=1 does with one GPU (agx_offload.py).
// The main thread stands in for the GPUs and spins on the answers: it takes the first allowed core outside CPUS (here 0).
// To compare two versions, set POOL_GB=6 PLACE=fast (and -m 10g): each run gets another part of the RAM, whose speed differs, and
// without it the same kernel took 271-302 us, with it the same within ~1 %.
// The arena of 400 random experts (1.3 GB) is larger than the L3 caches, so that the weights come from RAM.
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

#include "bridge.h"
#include "expert_kernel.h"

using namespace nemo;

extern "C" void* nemo_server_start(void*, const uint8_t* const*, const int*, int);
extern "C" void nemo_server_stop(void*);
extern "C" void nemo_slot_speeds(uint8_t*, int, const int*, int, float*);
extern "C" void nemo_server_share(void*, void* const*, int, int);
extern "C" void nemo_expert_forward(const uint8_t*, const float*, const float*, int, float*);

namespace {

using Clock = std::chrono::steady_clock;

double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }

// "1-8" or "1,3,5" or "1-4,9-12"
std::vector<int> parse_cpus(const std::string& spec) {
  std::vector<int> cpus;
  size_t at = 0;
  while (at < spec.size()) {
    size_t end = spec.find(',', at);
    if (end == std::string::npos) end = spec.size();
    const std::string part = spec.substr(at, end - at);
    const size_t dash = part.find('-');
    const int a = std::atoi(part.c_str()), b = dash == std::string::npos ? a : std::atoi(part.c_str() + dash + 1);
    for (int c = a; c <= b; ++c) cpus.push_back(c);
    at = end + 1;
  }
  return cpus;
}

void pin(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

struct Stats {
  double median, p10, p90;
};

Stats stats(std::vector<double> t) {
  std::sort(t.begin(), t.end());
  return {t[t.size() / 2], t[t.size() / 10], t[t.size() * 9 / 10]};
}

// Streaming reads of 64 MiB per thread, all threads at once
double read_bandwidth(const std::vector<int>& cpus) {
  const size_t per = 64 << 20;
  const int n = static_cast<int>(cpus.size());
  std::vector<double> secs(n);
  std::vector<long long> sink(n);
  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> threads;
  for (int i = 0; i < n; ++i)
    threads.emplace_back([&, i] {
      pin(cpus[i]);
      std::vector<__m256i> buf(per / 32, _mm256_set1_epi8(static_cast<char>(i)));
      ready.fetch_add(1);
      while (!go.load()) _mm_pause();
      const auto start = Clock::now();
      __m256i acc = _mm256_setzero_si256();
      for (int rep = 0; rep < 4; ++rep)
        for (size_t k = 0; k < buf.size(); k += 2) acc = _mm256_add_epi8(acc, _mm256_xor_si256(buf[k], buf[k + 1]));
      secs[i] = us_since(start) / 1e6;
      sink[i] = _mm256_extract_epi64(acc, 0);
    });
  while (ready.load() < n) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  go = true;
  for (auto& t : threads) t.join();
  return 4.0 * per * n / *std::max_element(secs.begin(), secs.end()) / 1e9;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s CPUS EXPERTS TOKENS [SHARED=1] [GAP_US=600] [REQUESTS=3000] [UNEVEN=0] [STEAL=0]\n"
                 "  CPUS: the server's cores (e.g. 1-8; several servers: 1-8;9-16), EXPERTS: distinct CPU experts per\n"
                 "  request (block) and server, TOKENS: tokens of a decode step (1 + drafted), SHARED: tokens per expert\n"
                 "  (1 to TOKENS), GAP_US: the GPU's time between requests, UNEVEN=1: each of the servers'\n"
                 "  experts belongs to a random one of them, as in the model, STEAL=1: the servers share their jobs\n",
                 argv[0]);
    return 2;
  }
  std::vector<std::vector<int>> groups;
  std::vector<int> all;
  for (std::string spec = argv[1];;) {
    const size_t semi = spec.find(';');
    groups.push_back(parse_cpus(spec.substr(0, semi)));
    all.insert(all.end(), groups.back().begin(), groups.back().end());
    if (semi == std::string::npos) break;
    spec = spec.substr(semi + 1);
  }
  const int servers = static_cast<int>(groups.size());
  const int n_experts = std::atoi(argv[2]), tokens = std::atoi(argv[3]);
  const int shared_by = argc > 4 ? std::atoi(argv[4]) : 1;
  const double gap_us = argc > 5 ? std::atof(argv[5]) : 600;
  const int requests = argc > 6 ? std::atoi(argv[6]) : 3000, warmup = requests / 10;
  const bool uneven = argc > 7 && std::atoi(argv[7]), steal = argc > 8 && std::atoi(argv[8]);
  if (tokens < 1 || tokens > STEP_TOKENS || shared_by < 1 || shared_by > tokens || n_experts < 1 ||
      n_experts * shared_by > tokens * TOP_K) {
    std::fprintf(stderr, "need 1 <= TOKENS <= %d, 1 <= SHARED <= TOKENS and EXPERTS * SHARED <= TOKENS * %d\n",
                 STEP_TOKENS, TOP_K);
    return 2;
  }

  // Random experts with E8M0 scales near 2^-6, as the checkpoint's
  constexpr int ARENA = 400;
  // POOL_GB=n, PLACE=fast|slow|any: the experts in the fastest (slowest, first) slots of n GB, as measured by
  // nemo_slot_speeds
  const char* place = std::getenv("PLACE");
  const size_t pool = std::getenv("POOL_GB") ? (std::strtoull(std::getenv("POOL_GB"), nullptr, 10) << 30) / EXPERT_BYTES
                                             : ARENA;
  uint8_t* memory = static_cast<uint8_t*>(mmap(nullptr, pool * EXPERT_BYTES, PROT_READ | PROT_WRITE,
                                               MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  std::vector<float> speed(pool);
  nemo_slot_speeds(memory, static_cast<int>(pool), all.data(), static_cast<int>(all.size()), speed.data());
  std::vector<int> slots(pool);
  for (size_t i = 0; i < pool; ++i) slots[i] = static_cast<int>(i);
  if (place && std::string(place) != "any")
    std::stable_sort(slots.begin(), slots.end(), [&](int a, int b) {
      return *place == 's' ? speed[a] < speed[b] : speed[a] > speed[b];
    });
  std::printf("slots' read bandwidth: ");
  for (int i = 0; i <= 4; ++i) std::printf("%.0f ", speed[slots[(ARENA - 1) * i / 4]]);
  std::printf("GB/s (of the first, ..., last expert)\n");
  const auto expert_at = [&](size_t e) { return memory + slots[e] * EXPERT_BYTES; };
  std::mt19937 rng(0);
  for (int e = 0; e < ARENA; ++e) {
    uint8_t* p = expert_at(e);
    for (size_t i = 0; i < EXPERT_BYTES; ++i) p[i] = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < S_BYTES; ++i) {
      p[W_BYTES + i] = static_cast<uint8_t>(118 + rng() % 6);
      p[2 * W_BYTES + S_BYTES + i] = static_cast<uint8_t>(118 + rng() % 6);
    }
  }
  std::normal_distribution<float> normal(0, 0.5);

  // The main thread: a core outside the servers'
  cpu_set_t allowed;
  sched_getaffinity(0, sizeof(allowed), &allowed);
  int own = -1;
  for (int c = 0; c < CPU_SETSIZE && own < 0; ++c)
    if (CPU_ISSET(c, &allowed) && std::find(all.begin(), all.end(), c) == all.end()) own = c;
  if (own < 0) std::fprintf(stderr, "warning: no core outside CPUS for the main thread: the server's times are wrong\n");
  else pin(own);

  // The kernel on one thread (the first server's first core), one expert per call, from RAM
  std::vector<float> x(STEP_TOKENS * LATENT), y(STEP_TOKENS * LATENT), w(STEP_TOKENS, 0.1f);
  for (auto& v : x) v = normal(rng);
  std::thread([&] {
    pin(groups[0][0]);
    for (int t : {1, 3}) {
      std::vector<double> times;
      for (int i = 0; i < 200; ++i) {
        const auto start = Clock::now();
        nemo_expert_forward(expert_at((i * 37) % ARENA), x.data(), w.data(),
                            t, y.data());
        if (i >= 20) times.push_back(us_since(start));
      }
      const Stats s = stats(times);
      std::printf("kernel, 1 thread, %d token(s): median %.0f us (%.1f GB/s of weights), p10 %.0f, p90 %.0f\n", t,
                  s.median, EXPERT_BYTES / s.median / 1e3, s.p10, s.p90);
    }
  }).join();

  // The servers, through their doorbells; each server's experts in its own part of the arena
  std::vector<std::vector<const uint8_t*>> experts(servers);
  std::vector<Shared*> shared(servers);
  std::vector<void*> handles(servers), boards(servers);
  for (int g = 0; g < servers; ++g) {
    experts[g].resize(static_cast<size_t>(BLOCKS) * EXPERTS);
    for (size_t i = 0; i < experts[g].size(); ++i)
      experts[g][i] = expert_at((i * 7) % (ARENA / servers) + g * (ARENA / servers));
    shared[g] = new (std::align_val_t(64)) Shared;
    std::memset(static_cast<void*>(shared[g]), 0, sizeof(Shared));
    boards[g] = new (std::align_val_t(64)) Board;
    std::memset(static_cast<void*>(boards[g]), 0, sizeof(Board));
    handles[g] = nemo_server_start(shared[g], experts[g].data(), groups[g].data(), static_cast<int>(groups[g].size()));
  }
  if (steal) {
    // All servers know all experts' addresses: expert e of a block belongs to server e % servers (below)
    for (int g = 1; g < servers; ++g)
      for (size_t i = 0; i < experts[0].size(); ++i)
        if (static_cast<int>(i % EXPERTS) % servers == g) experts[0][i] = experts[g][i];
    for (int g = 1; g < servers; ++g) experts[g] = experts[0];
    for (int g = 0; g < servers; ++g) nemo_server_share(handles[g], boards.data(), servers, g);
  }
  // NEMOCHONK_PREDICT=1 (with STEAL=1): the requests come with a prediction of the next one's experts. RECALL of them are
  // in it, and wrong ones so that PRECISION of it are right (by default as in the model's answers).
  const auto option = [](const char* name, double value) {
    return std::getenv(name) ? std::atof(std::getenv(name)) : value;
  };
  const bool predict = option("NEMOCHONK_PREDICT", 0) > 0;
  const double recall = option("RECALL", 0.56), precision = option("PRECISION", 0.47);
  std::mt19937 guess(2);
  std::uniform_real_distribution<double> uniform;
  std::mt19937 split(1);
  const auto draw = [&] {
    std::vector<int> share(servers, n_experts);
    if (uneven) {
      std::fill(share.begin(), share.end(), 0);
      for (int k = 0; k < servers * n_experts; ++k) ++share[split() % servers];
      for (int& n : share) n = std::min(n, tokens * TOP_K / shared_by);
    }
    return share;
  };
  const auto expert_of = [&](int it, int k, int g) {
    return ((it * 13 + k * 37) * servers + g) % (EXPERTS / servers * servers);
  };
  std::vector<int> next_share = draw();
  std::vector<double> times;
  std::vector<std::vector<double>> each(servers);
  std::vector<double> took(servers);
  for (int it = 1; it <= requests + warmup; ++it) {
    const int block = it % BLOCKS;
    const std::vector<int> share = next_share;
    next_share = draw();
    for (int g = 0; g < servers; ++g) {
      Prediction& p = shared[g]->predictions[block];
      p.block = (it + 1) % BLOCKS;
      p.n = 0;
      for (int k = 0; predict && k < next_share[g]; ++k) {
        if (uniform(guess) < recall && p.n < PREDICTED) p.ids[p.n++] = expert_of(it + 1, k, g);
        if (uniform(guess) < recall * (1 / precision - 1) && p.n < PREDICTED)
          p.ids[p.n++] = expert_of(it + 1, k + 100, g);
      }
      if (predict) __atomic_store_n(&p.bell, static_cast<uint64_t>(it) * 64 + block, __ATOMIC_RELEASE);
      Request& r = shared[g]->requests[block];
      r.tokens = tokens;
      r.block = block;
      std::fill(r.ids, r.ids + tokens * TOP_K, -1);
      std::vector<int> used(tokens, 0);  // the experts of each token so far
      for (int k = 0; k < share[g]; ++k)  // distinct experts, each for `shared_by` tokens, spread over the tokens
        for (int j = 0; j < shared_by; ++j) {
          int t = (k + j) % tokens;
          while (used[t] == TOP_K) t = (t + 1) % tokens;
          const int slot = t * TOP_K + used[t]++;
          r.ids[slot] = expert_of(it, k, g);
          r.weights[slot] = 0.1f;
        }
      for (int i = 0; i < tokens * LATENT; ++i) {
        const float f = normal(rng);
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        r.x[i] = static_cast<uint16_t>(bits >> 16);
      }
    }
    const auto start = Clock::now();
    for (int g = 0; g < servers; ++g)
      __atomic_store_n(&shared[g]->doorbell, static_cast<uint64_t>(it) * 64 + block, __ATOMIC_RELEASE);
    for (int left = servers; left;) {
      left = 0;
      for (int g = 0; g < servers; ++g) {
        if (__atomic_load_n(&shared[g]->responses[block].number, __ATOMIC_ACQUIRE) == static_cast<uint64_t>(it)) {
          if (took[g] == 0) took[g] = us_since(start);
        } else {
          ++left;
        }
      }
      _mm_pause();
    }
    if (it > warmup) {
      times.push_back(*std::max_element(took.begin(), took.end()));
      for (int g = 0; g < servers; ++g) each[g].push_back(took[g]);
    }
    std::fill(took.begin(), took.end(), 0.0);
    const auto answered = Clock::now();
    while (us_since(answered) < gap_us) _mm_pause();  // the GPUs' work until the next block
  }
  for (int g = 0; g < servers; ++g) nemo_server_stop(handles[g]);
  for (int g = 0; g < servers; ++g) {
    const Stats s = stats(each[g]);
    std::printf("server %d (%zu threads), %d experts, %d tokens, %d per expert: median %.0f us (%.1f GB/s of weights), "
                "p10 %.0f, p90 %.0f\n", g, groups[g].size(), n_experts, tokens, shared_by, s.median,
                n_experts * EXPERT_BYTES / s.median / 1e3, s.p10, s.p90);
  }
  if (servers > 1) {
    const Stats s = stats(times);
    std::printf("the slower of %d servers: median %.0f us (%.1f GB/s of weights in all), p10 %.0f, p90 %.0f\n", servers,
                s.median, servers * n_experts * EXPERT_BYTES / s.median / 1e3, s.p10, s.p90);
  }
  std::printf("RAM read bandwidth of all %zu cores: %.1f GB/s\n", all.size(), read_bandwidth(all));
  for (Shared* p : shared) ::operator delete(p, std::align_val_t(64));
  for (void* p : boards) ::operator delete(p, std::align_val_t(64));
}
