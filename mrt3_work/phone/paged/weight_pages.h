// Drop clean pages from stable read-only mappings while a single synchronous
// CPU invocation runs. The backend owns both mappings until this guard joins.
#pragma once
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

class WeightPages {
  struct Range { void* base; size_t bytes; };
  std::vector<Range> ranges_;
  std::atomic<bool> done_{false};
  std::thread worker_;
  int status_fd_ = -1;
  size_t page_size_ = 0;
  unsigned discards_ = 0;
  int error_ = 0;

  bool discard() {
    for (const Range& r : ranges_) {
      if (madvise(r.base, r.bytes, MADV_DONTNEED) != 0) {
        error_ = errno;
        return false;
      }
    }
    ++discards_;
    return true;
  }

 public:
  bool start(void* model, size_t model_size, const char* cache, std::string* err) {
    struct stat st{};
    if (stat(cache, &st) != 0) { *err = std::string("stat packed cache: ") + strerror(errno); return false; }
    FILE* maps = fopen("/proc/self/maps", "r");
    if (!maps) { *err = "open /proc/self/maps"; return false; }
    char line[4096];
    while (fgets(line, sizeof(line), maps)) {
      unsigned long begin, end, inode;
      unsigned dev_major, dev_minor;
      char perm[5]{};
      if (sscanf(line, "%lx-%lx %4s %*lx %x:%x %lu", &begin, &end, perm, &dev_major, &dev_minor, &inode) != 6) continue;
      if (inode == st.st_ino && dev_major == major(st.st_dev) && dev_minor == minor(st.st_dev)
          && strncmp(perm, "r--", 3) == 0)
        ranges_.push_back({reinterpret_cast<void*>(begin), end - begin});
    }
    fclose(maps);
    if (ranges_.empty()) { *err = "no read-only XNNPACK cache mapping after compilation"; return false; }
    ranges_.push_back({model, model_size});
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) { *err = "invalid system page size"; return false; }
    page_size_ = static_cast<size_t>(page);
    status_fd_ = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
    if (status_fd_ < 0 || !discard()) { *err = "cannot monitor RSS or discard clean weight pages"; return false; }
    worker_ = std::thread([this] {
      constexpr uint64_t trigger = uint64_t{3} << 30;
      while (!done_.load(std::memory_order_relaxed)) {
        char buf[128];
        const auto n = pread(status_fd_, buf, sizeof(buf)-1, 0);
        if (n <= 0) { error_ = errno ? errno : EIO; break; }
        buf[n] = 0;
        unsigned long rss = 0;
        if (sscanf(buf, "%*lu %lu", &rss) != 1) { error_ = EINVAL; break; }
        if (rss * page_size_ > trigger && !discard()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });
    return true;
  }

  bool finish(std::string* err) {
    done_.store(true, std::memory_order_relaxed);
    if (worker_.joinable()) worker_.join();
    if (error_) { *err = std::string("weight page monitor: ") + strerror(error_); return false; }
    fprintf(stderr, "weight page discards %u\n", discards_);
    return true;
  }

  ~WeightPages() {
    done_.store(true, std::memory_order_relaxed);
    if (worker_.joinable()) worker_.join();
    if (status_fd_ >= 0) close(status_fd_);
  }
};
