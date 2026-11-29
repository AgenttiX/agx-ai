// SPDX-License-Identifier: Apache-2.0
// agx-ai: The scheduling priority of the CPU expert threads (QWEN38_CPU_EXPERTS_FIFO, QWEN38_CPU_EXPERTS_NICE).
// Included by cpu_moe.cpp inside its anonymous namespace, before the thread pool.
// (vllm-rtx3090-flash-next/cpu_moe/, copied next to it by the Dockerfile; see cpu-moe.patch)

// agx-ai: the scheduling priority of the pool's, the loaders' and the request server's threads, so that other
// programs on their CPUs give way to them while they compute (they sleep between requests, so the CPUs are free for
// other programs then): QWEN38_CPU_EXPERTS_NICE=<-20..19> (SCHED_OTHER with this nice value) or
// QWEN38_CPU_EXPERTS_FIFO=<1..99> (SCHED_FIFO with this priority; the kernel keeps 5 % of each CPU for normal
// threads that are waiting). Both need the capability CAP_SYS_NICE (docker: cap_add: SYS_NICE); without it, the
// threads keep the default priority (with a warning).
static void set_thread_priority(const char* who) {
  static const int fifo = [] { const char* v = std::getenv("QWEN38_CPU_EXPERTS_FIFO"); return v ? std::atoi(v) : 0; }();
  static const char* nice_env = std::getenv("QWEN38_CPU_EXPERTS_NICE");
  static std::atomic<bool> warned{false};
  int rc = 0;
  if (fifo > 0) {
    sched_param sp{};
    sp.sched_priority = fifo;
    rc = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
  } else if (nice_env && *nice_env) {
    rc = setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), std::atoi(nice_env)) == 0 ? 0 : errno;
  } else {
    return;
  }
  if (rc != 0 && !warned.exchange(true))
    std::fprintf(stderr, "cpu_moe: could not set the priority of the %s threads (%s); is CAP_SYS_NICE missing?\n",
                 who, std::strerror(rc));
}
