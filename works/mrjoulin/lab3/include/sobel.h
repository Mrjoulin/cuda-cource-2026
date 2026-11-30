/**
 * @file sobel.h
 * @brief Grayscale conversion and the Sobel edge filter on the GPU.
 *
 * Images are 8-bit, row-major, without row padding. All pointers are device
 * pointers. Kernels run on the default stream. The texture modes read a copy
 * of the gray image held in a CUDA array (GrayTexture, gray_texture.h).
 */

#ifndef LAB3_SOBEL_H
#define LAB3_SOBEL_H

#include <cuda_runtime.h>

#include <cstdint>

namespace lab3 {

/** Where the filter reads the 3x3 neighbourhood from. */
enum class Mode {
  Global,        /**< every thread reads its pixels from global memory */
  Shared,        /**< the block stages a tile with a 1-pixel halo in shared */
  Texture,       /**< every thread reads its pixels with tex2D */
  TextureShared, /**< as Shared, but the tile is loaded with tex2D */
  Shuffle /**< horizontal neighbours come from other lanes with shuffles */
};

constexpr Mode all_modes[] = {Mode::Global, Mode::Shared, Mode::Texture,
                              Mode::TextureShared, Mode::Shuffle};

/** Command line name: global, shared, texture, texture-shared or shuffle. */
const char* ModeName(Mode mode);

/** True for the modes that need a GrayTexture. */
bool UsesTexture(Mode mode);

/** Default block shape: one warp along a row, 8 rows. */
constexpr int default_block_x = 32;
constexpr int default_block_y = 8;

/** Output pixels per thread, stacked vertically. 1 is one pixel per thread. */
constexpr int default_rows_per_thread = 8;

/** rows_per_thread values the kernels are compiled for: 1, 2, 4 and 8. */
bool IsSupportedRows(int rows_per_thread);

/** Y = (299 R + 587 G + 114 B + 500) / 1000 for interleaved RGB input. */
void LaunchGrayscale(const std::uint8_t* d_rgb, std::uint8_t* d_gray, int width,
                     int height);

/**
 * Sobel magnitude, rounded and clamped to 255. The outer frame is zero, and
 * the whole output is zero when width or height is below 3. Each thread
 * computes rows_per_thread vertically adjacent pixels, so a block covers
 * block.x x (block.y * rows_per_thread) pixels. The texture modes read
 * `texture`, the others read d_gray; the unused one may be null or 0.
 * Shuffle additionally requires block.x % 32 == 0 (one warp per row).
 */
void LaunchSobel(Mode mode, const std::uint8_t* d_gray,
                 cudaTextureObject_t texture, std::uint8_t* d_edges, int width,
                 int height, dim3 block, int rows_per_thread);

}  // namespace lab3

#endif  // LAB3_SOBEL_H
