/**
 * @file gray_texture.h
 * @brief Gray image in a CUDA array, read through a texture object.
 */

#ifndef LAB3_GRAY_TEXTURE_H
#define LAB3_GRAY_TEXTURE_H

#include <cuda_runtime.h>

#include <cstdint>

namespace lab3 {

/**
 * Copy of a device gray image in a CUDA array, read through a texture object.
 * Point sampling, integer coordinates; reads outside the image return 0.
 * Not copyable.
 */
class GrayTexture {
 public:
  GrayTexture(const std::uint8_t* d_gray, int width, int height);
  ~GrayTexture();

  GrayTexture(const GrayTexture&) = delete;
  GrayTexture& operator=(const GrayTexture&) = delete;

  cudaTextureObject_t Get() const { return texture_; }

 private:
  cudaArray_t array_ = nullptr;
  cudaTextureObject_t texture_ = 0;
};

}  // namespace lab3

#endif  // LAB3_GRAY_TEXTURE_H
