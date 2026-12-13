#ifndef MBUFO_CORE_ENGINE_DEVICE_MEMORY_OWNER_HPP_
#define MBUFO_CORE_ENGINE_DEVICE_MEMORY_OWNER_HPP_

#include <cstddef>

namespace mbufo::core::engine {

/// Contract every model engine must honor so eject actually returns device
/// (UMA/VRAM) residency to the OS. An engine implements
/// ReleaseAllDeviceMemory() to free every device allocation it owns
/// (weights, arenas, KV caches, scratch). It must be safe to call more than
/// once and after partial construction failure (uninitialized pointers are
/// null-checked). The serve layer calls it from the runner/backend
/// destructor path before dropping the model, and the base-class pure
/// virtual makes a missing implementation a compile error.
class DeviceMemoryOwner {
 public:
  virtual ~DeviceMemoryOwner() = default;
  DeviceMemoryOwner(const DeviceMemoryOwner&) = delete;
  DeviceMemoryOwner& operator=(const DeviceMemoryOwner&) = delete;
  DeviceMemoryOwner(DeviceMemoryOwner&&) = delete;
  DeviceMemoryOwner& operator=(DeviceMemoryOwner&&) = delete;

  /// Free all device memory owned by this model. Idempotent; device pointers
  /// must be nulled after freeing so a second call is a no-op. Declared const
  /// so holders of `shared_ptr<const Model>` (e.g. QwenGpuModel) can release
  /// without const_cast; implementations mark the freed members `mutable`.
  virtual void ReleaseAllDeviceMemory() const = 0;

 protected:
  DeviceMemoryOwner() = default;
};

/// Helper for engines: free a device pointer and null it (no-op if null).
/// Engines call this for each owned allocation inside
/// ReleaseAllDeviceMemory() so the "free and forget" discipline is uniform.
template <typename T>
inline void FreeDevicePtr(T*& ptr, void (*free_fn)(void*)) {
  if (ptr != nullptr) {
    free_fn(static_cast<void*>(ptr));
    ptr = nullptr;
  }
}

}  // namespace mbufo::core::engine

#endif  // MBUFO_CORE_ENGINE_DEVICE_MEMORY_OWNER_HPP_
