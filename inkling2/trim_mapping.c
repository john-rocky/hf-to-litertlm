// Limit resident pages of one immutable file mapping during MLIR export.
// Run outside the interpreter because the native file writer holds the GIL.
#define _GNU_SOURCE
#include <stdio.h>
#include <sys/mman.h>
#include <pthread.h>
#include <unistd.h>
#include <stdatomic.h>
#include <stdint.h>
static _Atomic int active;
static pthread_t worker;
static void *data;
static size_t length;
static void *watch(void *arg) {
  long ps=sysconf(_SC_PAGESIZE);
  while (atomic_load(&active)) {
    usleep(250000);
    FILE *f=fopen("/proc/self/statm","r");
    unsigned long pages=0;
    if (f) {
      int read_ok=fscanf(f,"%*u %lu",&pages);
      fclose(f);
      if (read_ok==1 && pages * ps > (24ULL<<30)) {
        if(madvise(data,length,MADV_DONTNEED)) perror("madvise");
      }
    }
  }
  return NULL;
}
int start_trim(void *address, size_t bytes) {
  data=address;
  length=bytes;
  atomic_store(&active,1);
  return pthread_create(&worker,NULL,watch,NULL);
}
void stop_trim(void) {
  if(atomic_exchange(&active,0)) pthread_join(worker,NULL);
}
