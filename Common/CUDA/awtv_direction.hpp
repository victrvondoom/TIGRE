#ifndef AWTV_DIRECTION_HPP
#define AWTV_DIRECTION_HPP

#include <cmath>
#include <cstddef>

#ifdef __CUDACC__
#define TIGRE_AWTV_INLINE __host__ __device__ inline
#else
#define TIGRE_AWTV_INLINE inline
#endif

namespace tigre_awtv {

// Physical axis order, independent of the front end's volume layout.
struct DeltaXYZ {
    float x, y, z;
};

TIGRE_AWTV_INLINE float awtv_weight(float difference, float delta) {
    const float scaled = difference / delta;
#ifdef __CUDA_ARCH__
    return __expf(-(scaled * scaled));
#else
    return std::exp(-(scaled * scaled));
#endif
}

// Backward differences at voxel (z,y,x) of the buffer; 0 outside the image. In z the image is the slots [zlo,zhi)
// of the buffer (see TVPiece in tv_gradient_descent.hpp).
TIGRE_AWTV_INLINE void awtv_backward_differences(const float* u, float* grad, long z, long y, long x,
                                    long zlo, long zhi, long rows, long cols){
    if (z < zlo || z >= zhi || y >= rows || x >= cols)
        return;
    unsigned long size2d = rows*cols;
    std::size_t idx = (std::size_t)z * size2d + y * cols + x;

    float uidx = u[idx];

    if ( z - 1 >= zlo) {
        grad[0] = (uidx-u[(std::size_t)(z-1)*size2d + y*cols + x]) ;
    }

    if ( y - 1 >= 0){
        grad[1] = (uidx-u[(std::size_t)z*size2d + (y-1)*cols + x]) ;
    }

    if ( x - 1 >= 0) {
        grad[2] = (uidx-u[(std::size_t)z*size2d + y*cols + (x-1)]);
    }
}

struct WeightedDifference {
    float z, y, x, norm;
};

TIGRE_AWTV_INLINE WeightedDifference weighted_difference(const float* d, DeltaXYZ delta) {
    const float z = awtv_weight(d[0], delta.z) * d[0];
    const float y = awtv_weight(d[1], delta.y) * d[1];
    const float x = awtv_weight(d[2], delta.x) * d[2];
    return {z, y, x, sqrtf(z * d[0] + y * d[1] + x * d[2]) + 1e-8f};
}

// One step direction, shared with the CPU test harness. Backward differences
// are indexed z,y,x, but delta is supplied in physical x,y,z order.
TIGRE_AWTV_INLINE float direction_at(const float* f, long z, long y, long x,
                                    long zlo, long zhi, long rows, long cols, DeltaXYZ delta) {
    float center[3] = {};
    float next_x[3] = {};
    float next_y[3] = {};
    float next_z[3] = {};
    awtv_backward_differences(f, center, z, y, x, zlo, zhi, rows, cols);
    awtv_backward_differences(f, next_x, z, y, x + 1, zlo, zhi, rows, cols);
    awtv_backward_differences(f, next_y, z, y + 1, x, zlo, zhi, rows, cols);
    awtv_backward_differences(f, next_z, z + 1, y, x, zlo, zhi, rows, cols);

    // Weighted backward-difference flux at each voxel; the weights are frozen
    // during this step. Subtract the outgoing flux along each physical axis.
    const auto c = weighted_difference(center, delta);
    const auto fx = weighted_difference(next_x, delta);
    const auto fy = weighted_difference(next_y, delta);
    const auto fz = weighted_difference(next_z, delta);
    return (c.z + c.y + c.x) / c.norm - fx.x / fx.norm - fy.y / fy.norm - fz.z / fz.norm;
}

}  // namespace tigre_awtv

#undef TIGRE_AWTV_INLINE
#endif
