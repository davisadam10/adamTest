/*
 * ocio_tensor/cuda/lut3d_kernel.cu
 *
 * Tetrahedral 3-D LUT interpolation CUDA kernel.
 *
 * The tetrahedral method decomposes the unit cube into 6 tetrahedra and
 * performs a 4-point linear interpolation (barycentric weights) inside the
 * tetrahedron that contains each sample.  It produces smoother results than
 * trilinear interpolation for colour LUTs and matches the algorithm used by
 * many professional grading applications.
 *
 * Algorithm reference:
 *   Sakamoto, "Method and apparatus for tetrahedral and pruned tetrahedral
 *   interpolation", US patent 6,4​04,4​26 (2002).
 *
 * Tensor conventions
 * ------------------
 *   x   : (B, 3, H, W)  float32 input in [0, 1]
 *   lut : (S, S, S, 3)  float32  where index [r][g][b] gives the RGB output
 *                                for (r/(S-1), g/(S-1), b/(S-1)).
 *   out : (B, 3, H, W)  float32
 *
 * Shared memory tile caching
 * --------------------------
 *   When size <= 17, the entire LUT (<=17^3*3*4 = 59,535 bytes) fits in
 *   shared memory (48 KB is the safe minimum across SM generations).  In
 *   this case each thread block cooperatively loads the LUT into shared mem
 *   before processing pixels.  For larger LUTs global memory is used.
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Utility macros
// ---------------------------------------------------------------------------
#define CHECK_CUDA(x)  TORCH_CHECK(x.is_cuda(),  #x " must be a CUDA tensor")
#define CHECK_FLOAT(x) TORCH_CHECK(x.scalar_type() == torch::kFloat32, #x " must be float32")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_FLOAT(x); CHECK_CONTIGUOUS(x)

// Maximum LUT size to cache in shared memory.
// 17^3 * 3 * 4 bytes = 59,535 bytes < 64 KB.
#define MAX_SHARED_LUT_SIZE 17
#define MAX_SHARED_ENTRIES  (MAX_SHARED_LUT_SIZE * MAX_SHARED_LUT_SIZE * MAX_SHARED_LUT_SIZE * 3)

// ---------------------------------------------------------------------------
// Inline device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ int lut_idx(int r, int g, int b, int c, int S) {
    // LUT layout: (R, G, B, C)
    return ((r * S + g) * S + b) * 3 + c;
}

__device__ __forceinline__ float lut_val(const float* __restrict__ lut,
                                          int r, int g, int b, int c, int S) {
    return lut[lut_idx(r, g, b, c, S)];
}

// ---------------------------------------------------------------------------
// Forward kernel
// ---------------------------------------------------------------------------

/*
 * Each thread processes one pixel (all 3 channels) in the (B, H, W) space.
 *
 * Tetrahedral interpolation — 6 tetrahedra decomposition:
 *   Let rx = frac_r, gx = frac_g, bx = frac_b (all in [0,1]).
 *   Sort the three fractions and select one of 6 cases.
 *
 * Corner naming:  c000 = lut[ri  ][gi  ][bi  ]
 *                 c100 = lut[ri+1][gi  ][bi  ]
 *                 c010 = lut[ri  ][gi+1][bi  ]
 *                 c110 = lut[ri+1][gi+1][bi  ]
 *                 c001 = lut[ri  ][gi  ][bi+1]
 *                 c101 = lut[ri+1][gi  ][bi+1]
 *                 c011 = lut[ri  ][gi+1][bi+1]
 *                 c111 = lut[ri+1][gi+1][bi+1]
 */
template<bool USE_SHARED>
__global__ void lut3d_forward_kernel(
    const float* __restrict__ x,       // (B, 3, H, W)
    const float* __restrict__ lut_g,   // (S, S, S, 3)  global mem
    float*       __restrict__ out,     // (B, 3, H, W)
    int B, int H, int W, int S
) {
    // Optional shared-memory LUT cache.
    extern __shared__ float shm[];
    float* lut_s = shm;  // only used when USE_SHARED=true

    if (USE_SHARED) {
        // Cooperative load: every thread in the block loads a few LUT floats.
        int lut_len = S * S * S * 3;
        for (int i = threadIdx.x; i < lut_len; i += blockDim.x) {
            lut_s[i] = lut_g[i];
        }
        __syncthreads();
    }

    const float* lut = USE_SHARED ? lut_s : lut_g;

    int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    int total  = B * H * W;
    if (pixel >= total) return;

    int b_idx  = pixel / (H * W);
    int hw     = pixel % (H * W);
    int h_idx  = hw / W;
    int w_idx  = hw % W;

    // Channel stride in NCHW layout.
    int chw = 3 * H * W;
    int hw_stride = H * W;

    // Read RGB values.
    float rin = x[b_idx * chw + 0 * hw_stride + hw];
    float gin = x[b_idx * chw + 1 * hw_stride + hw];
    float bin = x[b_idx * chw + 2 * hw_stride + hw];

    // Clamp to [0, 1].
    rin = fminf(fmaxf(rin, 0.f), 1.f);
    gin = fminf(fmaxf(gin, 0.f), 1.f);
    bin = fminf(fmaxf(bin, 0.f), 1.f);

    float Sm1 = (float)(S - 1);

    // Continuous index in LUT space.
    float rf = rin * Sm1;
    float gf = gin * Sm1;
    float bff = bin * Sm1;

    // Integer cell corner (clamped so hi corners stay in [0, S-1]).
    int ri = (int)rf;  ri = min(ri, S - 2);
    int gi = (int)gf;  gi = min(gi, S - 2);
    int bi = (int)bff; bi = min(bi, S - 2);

    // Fractional parts.
    float rx = rf  - (float)ri;
    float gx = gf  - (float)gi;
    float bx = bff - (float)bi;

    // Read 8 cube corners for each output channel.
    // Then do tetrahedral interp.
    float result[3];

#pragma unroll
    for (int c = 0; c < 3; c++) {
        float c000 = lut_val(lut, ri,   gi,   bi,   c, S);
        float c100 = lut_val(lut, ri+1, gi,   bi,   c, S);
        float c010 = lut_val(lut, ri,   gi+1, bi,   c, S);
        float c110 = lut_val(lut, ri+1, gi+1, bi,   c, S);
        float c001 = lut_val(lut, ri,   gi,   bi+1, c, S);
        float c101 = lut_val(lut, ri+1, gi,   bi+1, c, S);
        float c011 = lut_val(lut, ri,   gi+1, bi+1, c, S);
        float c111 = lut_val(lut, ri+1, gi+1, bi+1, c, S);

        // Tetrahedral interpolation — 6-case sort.
        float v;
        if (rx >= gx && gx >= bx) {
            // Tetrahedron 0: rx >= gx >= bx
            v = (1-rx)*c000 + (rx-gx)*c100 + (gx-bx)*c110 + bx*c111;
        } else if (rx >= bx && bx >= gx) {
            // Tetrahedron 1: rx >= bx >= gx
            v = (1-rx)*c000 + (rx-bx)*c100 + (bx-gx)*c101 + gx*c111;
        } else if (bx >= rx && rx >= gx) {
            // Tetrahedron 2: bx >= rx >= gx
            v = (1-bx)*c000 + (bx-rx)*c001 + (rx-gx)*c101 + gx*c111;
        } else if (gx >= rx && rx >= bx) {
            // Tetrahedron 3: gx >= rx >= bx
            v = (1-gx)*c000 + (gx-rx)*c010 + (rx-bx)*c110 + bx*c111;
        } else if (gx >= bx && bx >= rx) {
            // Tetrahedron 4: gx >= bx >= rx
            v = (1-gx)*c000 + (gx-bx)*c010 + (bx-rx)*c011 + rx*c111;
        } else {
            // Tetrahedron 5: bx >= gx >= rx
            v = (1-bx)*c000 + (bx-gx)*c001 + (gx-rx)*c011 + rx*c111;
        }
        result[c] = v;
    }

    // Write output NCHW.
    out[b_idx * chw + 0 * hw_stride + hw] = result[0];
    out[b_idx * chw + 1 * hw_stride + hw] = result[1];
    out[b_idx * chw + 2 * hw_stride + hw] = result[2];
}

// ---------------------------------------------------------------------------
// Backward kernel
// ---------------------------------------------------------------------------
/*
 * Computes:
 *   grad_x   : (B, 3, H, W)  gradients w.r.t. input x
 *   grad_lut : (S, S, S, 3)  gradients w.r.t. LUT entries (via atomicAdd)
 *
 * For the forward pass  out_c = sum_i  w_i * corner_i(c),  the chain rule
 * gives:
 *   d(loss)/d(corner_i(c)) += grad_out[c] * w_i          → grad_lut
 *   d(loss)/d(rx) += grad_out[c] * d(out_c)/d(rx)        → grad_x[:, 0]
 *
 * The partial derivatives of v w.r.t. (rx, gx, bx) are computed analytically
 * for each tetrahedral case.
 */
template<bool USE_SHARED>
__global__ void lut3d_backward_kernel(
    const float* __restrict__ grad_out,   // (B, 3, H, W)
    const float* __restrict__ x,          // (B, 3, H, W)
    const float* __restrict__ lut_g,      // (S, S, S, 3)
    float*       __restrict__ grad_x,     // (B, 3, H, W)
    float*       __restrict__ grad_lut,   // (S, S, S, 3)
    int B, int H, int W, int S
) {
    extern __shared__ float shm[];
    float* lut_s = shm;

    if (USE_SHARED) {
        int lut_len = S * S * S * 3;
        for (int i = threadIdx.x; i < lut_len; i += blockDim.x) {
            lut_s[i] = lut_g[i];
        }
        __syncthreads();
    }

    const float* lut = USE_SHARED ? lut_s : lut_g;

    int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    int total  = B * H * W;
    if (pixel >= total) return;

    int b_idx  = pixel / (H * W);
    int hw     = pixel % (H * W);

    int chw       = 3 * H * W;
    int hw_stride = H * W;

    float rin = x[b_idx * chw + 0 * hw_stride + hw];
    float gin = x[b_idx * chw + 1 * hw_stride + hw];
    float bin = x[b_idx * chw + 2 * hw_stride + hw];

    rin = fminf(fmaxf(rin, 0.f), 1.f);
    gin = fminf(fmaxf(gin, 0.f), 1.f);
    bin = fminf(fmaxf(bin, 0.f), 1.f);

    float Sm1 = (float)(S - 1);

    float rf  = rin * Sm1;
    float gf  = gin * Sm1;
    float bff = bin * Sm1;

    int ri = (int)rf;  ri = min(ri, S - 2);
    int gi = (int)gf;  gi = min(gi, S - 2);
    int bi = (int)bff; bi = min(bi, S - 2);

    float rx = rf  - (float)ri;
    float gx = gf  - (float)gi;
    float bx = bff - (float)bi;

    // Accumulated gradient w.r.t. continuous indices.
    float g_rf = 0.f, g_gf = 0.f, g_bf = 0.f;

#pragma unroll
    for (int c = 0; c < 3; c++) {
        float go = grad_out[b_idx * chw + c * hw_stride + hw];
        if (go == 0.f) continue;

        float c000 = lut_val(lut, ri,   gi,   bi,   c, S);
        float c100 = lut_val(lut, ri+1, gi,   bi,   c, S);
        float c010 = lut_val(lut, ri,   gi+1, bi,   c, S);
        float c110 = lut_val(lut, ri+1, gi+1, bi,   c, S);
        float c001 = lut_val(lut, ri,   gi,   bi+1, c, S);
        float c101 = lut_val(lut, ri+1, gi,   bi+1, c, S);
        float c011 = lut_val(lut, ri,   gi+1, bi+1, c, S);
        float c111 = lut_val(lut, ri+1, gi+1, bi+1, c, S);

        // Weights and partial derivatives depend on the tetrahedron.
        // w[i]: barycentric weight for corner i;  d_rx, d_gx, d_bx: ∂v/∂(rx,gx,bx)
        float w000, w100, w010, w110, w001, w101, w011, w111;
        float d_rx, d_gx, d_bx;

        if (rx >= gx && gx >= bx) {
            // v = (1-rx)*c000 + (rx-gx)*c100 + (gx-bx)*c110 + bx*c111
            w000 = 1.f - rx;
            w100 = rx - gx;
            w010 = 0.f;
            w110 = gx - bx;
            w001 = 0.f;
            w101 = 0.f;
            w011 = 0.f;
            w111 = bx;
            d_rx = -c000 + c100;
            d_gx = -c100 + c110;
            d_bx = -c110 + c111;
        } else if (rx >= bx && bx >= gx) {
            // v = (1-rx)*c000 + (rx-bx)*c100 + (bx-gx)*c101 + gx*c111
            w000 = 1.f - rx;
            w100 = rx - bx;
            w010 = 0.f;
            w110 = 0.f;
            w001 = 0.f;
            w101 = bx - gx;
            w011 = 0.f;
            w111 = gx;
            d_rx = -c000 + c100;
            d_gx = -c101 + c111;
            d_bx = -c100 + c101;
        } else if (bx >= rx && rx >= gx) {
            // v = (1-bx)*c000 + (bx-rx)*c001 + (rx-gx)*c101 + gx*c111
            w000 = 1.f - bx;
            w100 = 0.f;
            w010 = 0.f;
            w110 = 0.f;
            w001 = bx - rx;
            w101 = rx - gx;
            w011 = 0.f;
            w111 = gx;
            d_rx = -c001 + c101;
            d_gx = -c101 + c111;
            d_bx = -c000 + c001;
        } else if (gx >= rx && rx >= bx) {
            // v = (1-gx)*c000 + (gx-rx)*c010 + (rx-bx)*c110 + bx*c111
            w000 = 1.f - gx;
            w100 = 0.f;
            w010 = gx - rx;
            w110 = rx - bx;
            w001 = 0.f;
            w101 = 0.f;
            w011 = 0.f;
            w111 = bx;
            d_rx = -c010 + c110;
            d_gx = -c000 + c010;
            d_bx = -c110 + c111;
        } else if (gx >= bx && bx >= rx) {
            // v = (1-gx)*c000 + (gx-bx)*c010 + (bx-rx)*c011 + rx*c111
            w000 = 1.f - gx;
            w100 = 0.f;
            w010 = gx - bx;
            w110 = 0.f;
            w001 = 0.f;
            w101 = 0.f;
            w011 = bx - rx;
            w111 = rx;
            d_rx = -c011 + c111;
            d_gx = -c000 + c010;
            d_bx = -c010 + c011;
        } else {
            // bx >= gx >= rx
            // v = (1-bx)*c000 + (bx-gx)*c001 + (gx-rx)*c011 + rx*c111
            w000 = 1.f - bx;
            w100 = 0.f;
            w010 = 0.f;
            w110 = 0.f;
            w001 = bx - gx;
            w101 = 0.f;
            w011 = gx - rx;
            w111 = rx;
            d_rx = -c011 + c111;
            d_gx = -c001 + c011;
            d_bx = -c000 + c001;
        }

        // Accumulate grad_lut via atomicAdd (global mem).
        int base = lut_idx(ri, gi, bi, c, S);
        atomicAdd(&grad_lut[lut_idx(ri,   gi,   bi,   c, S)], go * w000);
        atomicAdd(&grad_lut[lut_idx(ri+1, gi,   bi,   c, S)], go * w100);
        atomicAdd(&grad_lut[lut_idx(ri,   gi+1, bi,   c, S)], go * w010);
        atomicAdd(&grad_lut[lut_idx(ri+1, gi+1, bi,   c, S)], go * w110);
        atomicAdd(&grad_lut[lut_idx(ri,   gi,   bi+1, c, S)], go * w001);
        atomicAdd(&grad_lut[lut_idx(ri+1, gi,   bi+1, c, S)], go * w101);
        atomicAdd(&grad_lut[lut_idx(ri,   gi+1, bi+1, c, S)], go * w011);
        atomicAdd(&grad_lut[lut_idx(ri+1, gi+1, bi+1, c, S)], go * w111);

        // Accumulate gradient w.r.t. continuous indices.
        g_rf += go * d_rx;
        g_gf += go * d_gx;
        g_bf += go * d_bx;
    }

    // Chain rule: d(continuous_index)/d(x) = (S-1).
    grad_x[b_idx * chw + 0 * hw_stride + hw] = g_rf * Sm1;
    grad_x[b_idx * chw + 1 * hw_stride + hw] = g_gf * Sm1;
    grad_x[b_idx * chw + 2 * hw_stride + hw] = g_bf * Sm1;
}

// ---------------------------------------------------------------------------
// C++ wrapper — forward
// ---------------------------------------------------------------------------
torch::Tensor lut3d_forward(torch::Tensor x, torch::Tensor lut) {
    CHECK_INPUT(x);
    CHECK_INPUT(lut);

    TORCH_CHECK(x.dim() == 4 && x.size(1) == 3,
                "x must be (B, 3, H, W) float32 CUDA tensor");
    TORCH_CHECK(lut.dim() == 4 && lut.size(3) == 3,
                "lut must be (S, S, S, 3) float32 CUDA tensor");

    int B = x.size(0);
    int H = x.size(2);
    int W = x.size(3);
    int S = lut.size(0);

    TORCH_CHECK(lut.size(0) == S && lut.size(1) == S && lut.size(2) == S,
                "lut must be cubic: (S, S, S, 3)");

    auto out = torch::empty_like(x);

    int total = B * H * W;
    const int threads = 256;
    const int blocks  = (total + threads - 1) / threads;

    bool use_shared = (S <= MAX_SHARED_LUT_SIZE);
    size_t shm_bytes = use_shared ? (size_t)(S * S * S * 3) * sizeof(float) : 0;

    if (use_shared) {
        lut3d_forward_kernel<true><<<blocks, threads, shm_bytes,
                at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            lut.data_ptr<float>(),
            out.data_ptr<float>(),
            B, H, W, S
        );
    } else {
        lut3d_forward_kernel<false><<<blocks, threads, 0,
                at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            lut.data_ptr<float>(),
            out.data_ptr<float>(),
            B, H, W, S
        );
    }

    AT_CUDA_CHECK(cudaGetLastError());
    return out;
}

// ---------------------------------------------------------------------------
// C++ wrapper — backward
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> lut3d_backward(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor lut
) {
    CHECK_INPUT(grad_out);
    CHECK_INPUT(x);
    CHECK_INPUT(lut);

    int B = x.size(0);
    int H = x.size(2);
    int W = x.size(3);
    int S = lut.size(0);

    auto grad_x   = torch::zeros_like(x);
    auto grad_lut = torch::zeros_like(lut);

    int total = B * H * W;
    const int threads = 256;
    const int blocks  = (total + threads - 1) / threads;

    bool use_shared = (S <= MAX_SHARED_LUT_SIZE);
    size_t shm_bytes = use_shared ? (size_t)(S * S * S * 3) * sizeof(float) : 0;

    if (use_shared) {
        lut3d_backward_kernel<true><<<blocks, threads, shm_bytes,
                at::cuda::getCurrentCUDAStream()>>>(
            grad_out.data_ptr<float>(),
            x.data_ptr<float>(),
            lut.data_ptr<float>(),
            grad_x.data_ptr<float>(),
            grad_lut.data_ptr<float>(),
            B, H, W, S
        );
    } else {
        lut3d_backward_kernel<false><<<blocks, threads, 0,
                at::cuda::getCurrentCUDAStream()>>>(
            grad_out.data_ptr<float>(),
            x.data_ptr<float>(),
            lut.data_ptr<float>(),
            grad_x.data_ptr<float>(),
            grad_lut.data_ptr<float>(),
            B, H, W, S
        );
    }

    AT_CUDA_CHECK(cudaGetLastError());
    return {grad_x, grad_lut};
}

// ---------------------------------------------------------------------------
// pybind11 module
// ---------------------------------------------------------------------------
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Tetrahedral 3-D LUT CUDA extension for ocio_tensor";

    m.def(
        "lut3d_forward",
        &lut3d_forward,
        "Tetrahedral 3-D LUT forward pass.\n\n"
        "Args:\n"
        "    x   (Tensor): (B, 3, H, W) float32 CUDA input in [0, 1].\n"
        "    lut (Tensor): (S, S, S, 3) float32 CUDA LUT indexed [r][g][b].\n"
        "Returns:\n"
        "    Tensor: (B, 3, H, W) float32 output."
    );

    m.def(
        "lut3d_backward",
        &lut3d_backward,
        "Tetrahedral 3-D LUT backward pass.\n\n"
        "Args:\n"
        "    grad_out (Tensor): (B, 3, H, W) upstream gradient.\n"
        "    x        (Tensor): (B, 3, H, W) saved forward input.\n"
        "    lut      (Tensor): (S, S, S, 3) saved LUT.\n"
        "Returns:\n"
        "    List[Tensor]: [grad_x, grad_lut]."
    );
}
