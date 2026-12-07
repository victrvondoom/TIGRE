/*-------------------------------------------------------------------------
 *
 * Adaptive-weighted TV minimization (AwminTV): steepest descent on the
 * adaptive-weighted total variation of the image, using GPUs.
 *
 * This file has the AwTV maths: the step direction. The GPU bookkeeping
 * (several GPUs, images larger than the GPU memory, halos, the norm) is shared
 * with minTV and PICCS: tv_gradient_descent (tv_gradient_descent.hpp, in
 * GD_TV.cu), which calls awStepDirection for each piece of the image. Until
 * 3.3 this file had its own copy of that bookkeeping.
 *
 * CODE by       Ander Biguri
 *
 * ---------------------------------------------------------------------------
 * ---------------------------------------------------------------------------
 * Copyright (c) 2015, University of Bath and CERN- European Organization for
 * Nuclear Research
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its contributors
 * may be used to endorse or promote products derived from this software without
 * specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 * ---------------------------------------------------------------------------
 *
 * Contact: tigre.toolbox@gmail.com
 * Codes  : https://github.com/CERN/TIGRE
 * ---------------------------------------------------------------------------
 */

#include "GD_AwTV.hpp"
#include "awtv_direction.hpp"
#include "tv_gradient_descent.hpp"

namespace {

// Dispatch the same stencil on each voxel, including the pieces' halo slots.
__global__ void gradientAwTV(const float* f, float* dftv, long depth, long zlo,
                             long zhi, long rows, long cols, tigre_awtv::DeltaXYZ delta) {
    const long x = threadIdx.x + blockIdx.x * blockDim.x;
    const long y = threadIdx.y + blockIdx.y * blockDim.y;
    const long z = threadIdx.z + blockIdx.z * blockDim.z;
    if (x >= cols || y >= rows || z >= depth)
        return;

    const size_t idx = (size_t)z * (rows * cols) + y * cols + x;
    dftv[idx] = tigre_awtv::direction_at(f, z, y, x, zlo, zhi, rows, cols, delta);
}

void awStepDirection(const TVPiece& pc, const void* params){
    const auto delta = *static_cast<const tigre_awtv::DeltaXYZ*>(params);
    dim3 block(10, 10, 10);
    dim3 grid((pc.cols+block.x-1)/block.x, (pc.rows+block.y-1)/block.y, (pc.depth+block.z-1)/block.z);
    gradientAwTV<<<grid, block, 0, pc.stream>>>(pc.image, pc.direction, pc.depth, pc.zlo, pc.zhi, pc.rows, pc.cols, delta);
}

}  // namespace

void aw_pocs_tv(float* img,float* dst,float alpha,const long* image_size, int maxIter,const float* delta_xyz, const GpuIds& gpuids){
    const tigre_awtv::DeltaXYZ params = {delta_xyz[0], delta_xyz[1], delta_xyz[2]};
    tv_gradient_descent(img, NULL, 0, awStepDirection, &params, dst, alpha, image_size, maxIter, gpuids,
                        "Adaptive-weighted total variation minimization (AwminTV)");
}
