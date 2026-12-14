// Serialize first use, and publish only a successfully exercised cache.
#pragma once
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

class CacheFile {
  std::string final_;
  std::string active_;
  int lock_ = -1;
  bool building_ = false;

 public:
  bool open_for_run(const char* path) {
    final_ = path;
    if (final_.empty() || final_.find_first_of("\"\r\n") != std::string::npos) {
      errno = EINVAL;
      return false;
    }
    lock_ = open((final_ + ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (lock_ < 0 || flock(lock_, LOCK_EX) != 0) return false;
    active_ = final_;
    struct stat st{};
    if (stat(final_.c_str(), &st) == 0) {
      if (!S_ISREG(st.st_mode) || st.st_size <= 0) { errno = EINVAL; return false; }
      fprintf(stderr, "Reusing packed cache %s\n", final_.c_str());
      return true;
    }
    if (errno != ENOENT) return false;
    active_ += ".building";
    if (unlink(active_.c_str()) != 0 && errno != ENOENT) return false;
    building_ = true;
    fprintf(stderr, "Building packed cache %s\n", active_.c_str());
    return true;
  }
  const std::string& path() const { return active_; }

  bool publish() {
    if (building_ && rename(active_.c_str(), final_.c_str()) != 0) return false;
    building_ = false;
    return true;
  }
  ~CacheFile() {
    if (building_) unlink(active_.c_str());
    if (lock_ >= 0) close(lock_);
  }
};
