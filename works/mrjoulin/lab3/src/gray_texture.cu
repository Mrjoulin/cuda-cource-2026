/**
 * @file gray_texture.cu
 * @brief CUDA array and texture object for the texture modes.
 */

#include "gray_texture.h"

// Standard library and project headers.
#include <cstddef>

#include "cuda_utils.h"

namespace lab3 {

GrayTexture::GrayTexture(const std::uint8_t* d_gray, int width, int height) {
  const cudaChannelFormatDesc channel = cudaCreateChannelDesc<std::uint8_t>();
  CUDA_CHECK(cudaMallocArray(&array_, &channel, width, height));
  const auto row_bytes = static_cast<std::size_t>(width);
  cudaError_t err =
      cudaMemcpy2DToArray(array_, 0, 0, d_gray, row_bytes, row_bytes, height,
                          cudaMemcpyDeviceToDevice);
  if (err == cudaSuccess) {
    cudaResourceDesc resource = {};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array_;
    cudaTextureDesc description = {};
    description.addressMode[0] = cudaAddressModeBorder;  // 0 outside the image
    description.addressMode[1] = cudaAddressModeBorder;
    description.filterMode = cudaFilterModePoint;
    description.readMode = cudaReadModeElementType;
    description.normalizedCoords = 0;
    err = cudaCreateTextureObject(&texture_, &resource, &description, nullptr);
  }
  if (err != cudaSuccess) {
    cudaFreeArray(array_);  // the destructor does not run after a throw
    CUDA_CHECK(err);
  }
}

GrayTexture::~GrayTexture() {
  cudaDestroyTextureObject(texture_);
  cudaFreeArray(array_);
}

}  // namespace lab3
