// The layout of an expert in the RAM and on the Radeon VII (expert_kernel.h), and how the vLLM process shares its experts.
//
// w1 [4096][384], s1 [4096][24] as in the checkpoint, then w2 [4096][384], s2 [128][768] transposed: one row of 768 output
// weights per neuron, so that the rows of the neurons with a zero activation do not have to be read.
//
// The vLLM process has all experts in one anonymous file in the RAM (memfd), block by block, and passes its descriptor to
// the Radeon VII's worker over a Unix socket in /dev/shm (both containers use ipc: host). The memory is freed when the
// vLLM process has ended and the worker, which then sees the end of the connection, has unmapped it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <sys/socket.h>
#include <sys/un.h>

namespace nemo_layout {

constexpr int OUTPUTS = 768, NEURONS = 4096;
constexpr char SOCKET[] = "/dev/shm/nemochonk-experts.sock";

// The checkpoint's w2 [768][2048] (the even neuron in the low nibble) and s2 [768][128], transposed
inline void transpose_w2(const uint8_t* w, const uint8_t* s, uint8_t* wt, uint8_t* st) {
  for (int j = 0; j < OUTPUTS; j += 2)
    for (int n = 0; n < NEURONS; n += 2) {
      const uint8_t a = w[j * static_cast<size_t>(NEURONS / 2) + n / 2];
      const uint8_t b = w[(j + 1) * static_cast<size_t>(NEURONS / 2) + n / 2];
      wt[n * static_cast<size_t>(OUTPUTS / 2) + j / 2] = static_cast<uint8_t>((a & 15) | (b << 4));
      wt[(n + 1) * static_cast<size_t>(OUTPUTS / 2) + j / 2] = static_cast<uint8_t>((a >> 4) | (b & 0xf0));
    }
  for (int j = 0; j < OUTPUTS; ++j)
    for (int b = 0; b < NEURONS / 32; ++b)
      st[b * static_cast<size_t>(OUTPUTS) + j] = s[j * static_cast<size_t>(NEURONS / 32) + b];
}

inline sockaddr_un socket_address() {
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  std::strcpy(a.sun_path, SOCKET);
  return a;
}

// Send a file descriptor and the size of its file. Returns whether it has succeeded.
inline bool send_file(int connection, int fd, uint64_t bytes) {
  iovec io{&bytes, sizeof(bytes)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  msghdr m{};
  m.msg_iov = &io;
  m.msg_iovlen = 1;
  m.msg_control = control;
  m.msg_controllen = sizeof(control);
  cmsghdr* c = CMSG_FIRSTHDR(&m);
  c->cmsg_level = SOL_SOCKET;
  c->cmsg_type = SCM_RIGHTS;
  c->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(c), &fd, sizeof(int));
  return sendmsg(connection, &m, MSG_NOSIGNAL) == sizeof(bytes);
}

// Receive what send_file() sent. Returns the descriptor, or -1.
inline int receive_file(int connection, uint64_t* bytes) {
  iovec io{bytes, sizeof(*bytes)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  msghdr m{};
  m.msg_iov = &io;
  m.msg_iovlen = 1;
  m.msg_control = control;
  m.msg_controllen = sizeof(control);
  if (recvmsg(connection, &m, MSG_CMSG_CLOEXEC) != sizeof(*bytes)) return -1;
  const cmsghdr* c = CMSG_FIRSTHDR(&m);
  if (!c || c->cmsg_type != SCM_RIGHTS) return -1;
  int fd;
  std::memcpy(&fd, CMSG_DATA(c), sizeof(int));
  return fd;
}

}  // namespace nemo_layout
