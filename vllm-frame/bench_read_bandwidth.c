// Read bandwidth of a set of CPU cores from DRAM (changelog.md#qwen4-35b-a3b-energy-heat-and-the-ram-bandwidth-2026-12-14):
//   gcc -O2 -march=armv8.2-a -o bench_read_bandwidth bench_read_bandwidth.c -lpthread
//   ./bench_read_bandwidth CPULIST MB_PER_THREAD SECONDS [seq|nt|pf|streams4]
// Each thread reads its own buffer with 128-bit loads: seq plain, nt non-temporal pairs (ldnp), pf with a software
// prefetch 1 KiB ahead, streams4 four interleaved streams. On the Frame (2026-12-14), plain reads of any set of two or
// more cores reached 42-43 GB/s (the X4 alone 33, an A720 29, an A520 13), the cluster's limit; on CPUs 3-7, nt 42.6,
// pf 41.3 and streams4 39.7 GB/s.

#define _GNU_SOURCE
#include <arm_neon.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int ncpu, cpus[16]; static size_t bytes; static double secs; static const char*mode;
static volatile int go; static double res[16]; static volatile float sink[16*16];
static void* run(void*a){ int i=(int)(long)a; cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[i],&s); sched_setaffinity(0,sizeof s,&s);
  char*p=mmap(0,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_POPULATE,-1,0); memset(p,1,bytes);
  while(!go); double t0=now(), t; size_t total=0; uint8x16_t acc0=vdupq_n_u8(0),acc1=acc0,acc2=acc0,acc3=acc0;
  int m = !strcmp(mode,"nt")?1: !strcmp(mode,"streams4")?2: !strcmp(mode,"pf")?3:0;
  do { if(m==2){ size_t q=bytes/4; for(size_t o=0;o<q;o+=64){ const uint8_t*b=(const uint8_t*)p+o;
          acc0=veorq_u8(acc0,vld1q_u8(b)); acc1=veorq_u8(acc1,vld1q_u8(b+q)); acc2=veorq_u8(acc2,vld1q_u8(b+2*q)); acc3=veorq_u8(acc3,vld1q_u8(b+3*q));
          acc0=veorq_u8(acc0,vld1q_u8(b+16)); acc1=veorq_u8(acc1,vld1q_u8(b+q+16)); acc2=veorq_u8(acc2,vld1q_u8(b+2*q+16)); acc3=veorq_u8(acc3,vld1q_u8(b+3*q+16));
          acc0=veorq_u8(acc0,vld1q_u8(b+32)); acc1=veorq_u8(acc1,vld1q_u8(b+q+32)); acc2=veorq_u8(acc2,vld1q_u8(b+2*q+32)); acc3=veorq_u8(acc3,vld1q_u8(b+3*q+32));
          acc0=veorq_u8(acc0,vld1q_u8(b+48)); acc1=veorq_u8(acc1,vld1q_u8(b+q+48)); acc2=veorq_u8(acc2,vld1q_u8(b+2*q+48)); acc3=veorq_u8(acc3,vld1q_u8(b+3*q+48)); } }
       else for(size_t o=0;o<bytes;o+=64){ const uint8_t*b=(const uint8_t*)p+o;
          if(m==3) __builtin_prefetch(b+1024);
          if(m==1){ uint8x16_t x0,x1,x2,x3; asm volatile("ldnp %q0,%q1,[%4]\n ldnp %q2,%q3,[%4,#32]":"=w"(x0),"=w"(x1),"=w"(x2),"=w"(x3):"r"(b));
            acc0=veorq_u8(acc0,x0);acc1=veorq_u8(acc1,x1);acc2=veorq_u8(acc2,x2);acc3=veorq_u8(acc3,x3);}
          else { acc0=veorq_u8(acc0,vld1q_u8(b));acc1=veorq_u8(acc1,vld1q_u8(b+16));acc2=veorq_u8(acc2,vld1q_u8(b+32));acc3=veorq_u8(acc3,vld1q_u8(b+48)); } }
       total+=bytes; t=now(); } while(t-t0<secs);
  sink[i*16]=vgetq_lane_u8(veorq_u8(veorq_u8(acc0,acc1),veorq_u8(acc2,acc3)),0); res[i]=total/(t-t0)/1e9; return 0; }
int main(int c,char**v){ char*s=strdup(v[1]); for(char*t=strtok(s,",");t;t=strtok(0,",")) cpus[ncpu++]=atoi(t);
  bytes=(size_t)atoi(v[2])<<20; secs=atof(v[3]); mode=c>4?v[4]:"seq"; pthread_t th[16];
  for(int i=0;i<ncpu;i++) pthread_create(&th[i],0,run,(void*)(long)i); struct timespec w={1,0}; nanosleep(&w,0); go=1;
  double sum=0; for(int i=0;i<ncpu;i++){pthread_join(th[i],0); sum+=res[i];}
  printf("%s %s: %.1f GB/s (", v[1], mode, sum); for(int i=0;i<ncpu;i++) printf(" %.1f",res[i]); printf(" )\n"); }
