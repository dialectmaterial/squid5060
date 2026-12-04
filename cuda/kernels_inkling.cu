#include "kernels.hpp"
#include "kernels_common.cuh"

namespace squid {

namespace {

struct Ptr3 {
    const float* p[3];
};
struct MutPtr3 {
    float* p[3];
};
struct HalfPtr3 {
    __half* p[3];
};
struct BF16Ptr3 {
    const __nv_bfloat16* p[3];
};
struct CtrlPtr3 {
    const __nv_bfloat16* down[3];
    const __nv_bfloat16* forget[3];
    const __nv_bfloat16* gain[3];
};

// Embed lookup + RMSNorm(embed_norm)
__global__ void embed_norm_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 256 threads
    int tok = tokens[b];
    if (tok < 0) tok = 0; // Synthetic negative image token IDs are overwritten immediately by inject_active_images
    const __nv_bfloat16* row = embed + (size_t)tok * HIDDEN;
    float sum_sq = 0.0f;
    for (int d = tid; d < HIDDEN; d += 256) {
        float v = __bfloat162float(row[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_sum(sum_sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sum_sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    float s = inv_rms;
    float* o = out + (size_t)b * HIDDEN;
    for (int d = tid; d < HIDDEN; d += 256) {
        float v = __bfloat162float(row[d]) * s;
        v = round_bf16(v) * __bfloat162float(norm_w[d]);
        o[d] = round_bf16(v);
    }
}

// Generic RMSNorm per group
__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ out,
    int width, int group_size, float eps) {
    int groups_per_row = width / group_size;
    int b = blockIdx.x / groups_per_row;
    int g = blockIdx.x % groups_per_row;
    int tid = threadIdx.x;
    const float* xi = x + (size_t)b * width + g * group_size;
    float* xo = out + (size_t)b * width + g * group_size;

    float sum_sq = 0.0f;
    for (int d = tid; d < group_size; d += blockDim.x) {
        float v = xi[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_sum(sum_sq);
    __shared__ float sm[8];
    int nwarps = blockDim.x >> 5;
    if ((tid & 31) == 0) sm[tid >> 5] = sum_sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nwarps; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot / float(group_size) + eps);
    }
    __syncthreads();
    float s = inv_rms;
    for (int d = tid; d < group_size; d += blockDim.x) {
        float v = xi[d] * s;
        if (weight) v *= __bfloat162float(weight[d]);
        xo[d] = v;
    }
}

// Depth attention over [blocks[b, 0..n_blocks-1], partial[b]] with F32 query
__global__ void depth_attn_kernel(
    const float* __restrict__ blocks,
    int max_blocks,
    int n_blocks,
    const float* __restrict__ partial,
    const float* __restrict__ query,
    float* __restrict__ out) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_cand = n_blocks + 1;

    __shared__ float partials[8][8];
    __shared__ float weights[8];

    const float* blk_b = blocks + (size_t)b * max_blocks * HIDDEN;
    const float* par_b = partial + (size_t)b * HIDDEN;

    for (int c = 0; c < n_cand; ++c) {
        const float* src = (c < n_blocks) ? (blk_b + (size_t)c * HIDDEN) : par_b;
        float acc = 0.0f;
        for (int d = tid; d < HIDDEN; d += 256) acc = fmaf(query[d], src[d], acc);
        acc = warp_sum(acc);
        if (lane == 0) partials[warp][c] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float logits[8], mx = -1e30f;
        for (int c = 0; c < n_cand; ++c) {
            float dot = 0.0f;
            for (int w = 0; w < 8; ++w) dot += partials[w][c];
            logits[c] = dot * INV_SQRT_HIDDEN;
            mx = fmaxf(mx, logits[c]);
        }
        float den = 0.0f;
        for (int c = 0; c < n_cand; ++c) { weights[c] = expf(logits[c] - mx); den += weights[c]; }
        float inv_den = 1.0f / den;
        for (int c = 0; c < n_cand; ++c) weights[c] *= inv_den;
    }
    __syncthreads();

    float* o = out + (size_t)b * HIDDEN;
    for (int d = tid; d < HIDDEN; d += 256) {
        float val = 0.0f;
        for (int c = 0; c < n_cand; ++c) {
            const float* src = (c < n_blocks) ? (blk_b + (size_t)c * HIDDEN) : par_b;
            val = fmaf(weights[c], src[d], val);
        }
        o[d] = val;
    }
}

// FUSED: partial = rmsnorm(hidden, null) + depth_attn(blocks, partial, queries[s]) + optional rmsnorm(norms[s])!
// Vectorized 576-thread float4 zero-SMEM 1-pass kernel (2304 / 4 = 576 exact!).
// Grid: dim3(B, n_out), Block: 576 threads.
__global__ void __launch_bounds__(576)
fused_depth_norm_kernel(
    const float* __restrict__ hidden,
    float* __restrict__ partial_out,
    const float* __restrict__ blocks,
    int n_blocks,
    const float* __restrict__ queries,
    BF16Ptr3 norms,
    MutPtr3 outs,
    HalfPtr3 outs_h) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int c4 = tid << 2;

    __shared__ float sm[18];
    __shared__ float inv_rms;

    float4 hv = *reinterpret_cast<const float4*>(hidden + (size_t)b * HIDDEN + c4);
    float sum_sq = warp_sum(hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w);
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 18) ? sm[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();

    float ir = inv_rms;
    float4 pv = make_float4(hv.x * ir, hv.y * ir, hv.z * ir, hv.w * ir);
    if (s == 0 && partial_out) {
        *reinterpret_cast<float4*>(partial_out + (size_t)b * HIDDEN + c4) = pv;
    }

    __half* oh = outs_h.p[s] ? (outs_h.p[s] + (size_t)b * HIDDEN + c4) : nullptr;
    const __nv_bfloat16* nw = norms.p[s];
    float* ob = outs.p[s] + (size_t)b * HIDDEN + c4;

    if (queries) {
        float4 qv = *reinterpret_cast<const float4*>(queries + (size_t)s * HIDDEN + c4);
        const float* blk_b = blocks + (size_t)b * 4 * HIDDEN + c4;
        int n_cand = n_blocks + 1;
        __shared__ float partials[18][5];
        __shared__ float weights[5];

        float4 blk_reg[4];
        for (int c = 0; c < n_blocks; ++c) {
            blk_reg[c] = *reinterpret_cast<const float4*>(blk_b + (size_t)c * HIDDEN);
            float acc = warp_sum(qv.x * blk_reg[c].x + qv.y * blk_reg[c].y + qv.z * blk_reg[c].z + qv.w * blk_reg[c].w);
            if (lane == 0) partials[warp][c] = acc;
        }
        {
            float acc = warp_sum(qv.x * pv.x + qv.y * pv.y + qv.z * pv.z + qv.w * pv.w);
            if (lane == 0) partials[warp][n_blocks] = acc;
        }
        __syncthreads();
        if (warp == 0) {
            float logits[5], mx = -1e30f;
            for (int c = 0; c < n_cand; ++c) {
                float dot = warp_sum((lane < 18) ? partials[lane][c] : 0.0f);
                logits[c] = dot * INV_SQRT_HIDDEN;
                mx = fmaxf(mx, logits[c]);
            }
            if (lane == 0) {
                float den = 0.0f;
                for (int c = 0; c < n_cand; ++c) { weights[c] = expf(logits[c] - mx); den += weights[c]; }
                float inv_d = 1.0f / den;
                for (int c = 0; c < n_cand; ++c) weights[c] *= inv_d;
            }
        }
        __syncthreads();

        float w_last = weights[n_blocks];
        float4 vv = make_float4(w_last * pv.x, w_last * pv.y, w_last * pv.z, w_last * pv.w);
        for (int c = 0; c < n_blocks; ++c) {
            float wc = weights[c];
            vv.x = fmaf(wc, blk_reg[c].x, vv.x);
            vv.y = fmaf(wc, blk_reg[c].y, vv.y);
            vv.z = fmaf(wc, blk_reg[c].z, vv.z);
            vv.w = fmaf(wc, blk_reg[c].w, vv.w);
        }

        if (nw) {
            float n_sq = warp_sum(vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w);
            if (lane == 0) sm[warp] = n_sq;
            __syncthreads();
            if (warp == 0) {
                float tot = warp_sum((lane < 18) ? sm[lane] : 0.0f);
                if (lane == 0) inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
            }
            __syncthreads();
            float s2 = inv_rms;
            uint2 nw4 = *reinterpret_cast<const uint2*>(nw + c4);
            float2 n01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw4.x));
            float2 n23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw4.y));
            vv = make_float4(vv.x * s2 * n01.x, vv.y * s2 * n01.y, vv.z * s2 * n23.x, vv.w * s2 * n23.y);
        }
        *reinterpret_cast<float4*>(ob) = vv;
        if (oh) {
            __half2 h01 = __floats2half2_rn(vv.x, vv.y);
            __half2 h23 = __floats2half2_rn(vv.z, vv.w);
            *reinterpret_cast<uint2*>(oh) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
    } else {
        float4 vv = pv;
        if (nw) {
            uint2 nw4 = *reinterpret_cast<const uint2*>(nw + c4);
            float2 n01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw4.x));
            float2 n23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw4.y));
            vv = make_float4(
                round_bf16(vv.x) * n01.x,
                round_bf16(vv.y) * n01.y,
                round_bf16(vv.z) * n23.x,
                round_bf16(vv.w) * n23.y);
        }
        *reinterpret_cast<float4*>(ob) = vv;
        if (oh) {
            __half2 h01 = __floats2half2_rn(vv.x, vv.y);
            __half2 h23 = __floats2half2_rn(vv.z, vv.w);
            *reinterpret_cast<uint2*>(oh) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
    }
}

// ============================================================================
// High-Occupancy Batched Cross-Pass Controllers (all 3 attn streams in parallel!)
// ============================================================================

// Kernel 1: msg = depth_attn(saved[1], prior_last, q[s]), cat = [norm(x), norm(msg)]
// Grid: dim3(B, n_streams), Block: 256
__global__ void __launch_bounds__(256)
ctrl_prep_cat_batched_kernel(
    MutPtr3 xs,
    const float* __restrict__ saved,
    const float* __restrict__ prior_last,
    Ptr3 cp_queries,
    float* __restrict__ out_msg, // [n_streams, B, HIDDEN]
    float* __restrict__ out_cat, // [n_streams, B, 2*HIDDEN]
    int B) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const float* q = cp_queries.p[s];
    const float* sv = saved + (size_t)b * HIDDEN;
    const float* pl = prior_last + (size_t)b * HIDDEN;
    const float* xb = xs.p[s] + (size_t)b * HIDDEN;

    float d0 = 0.0f, d1 = 0.0f, xsq = 0.0f;
    for (int d = tid; d < HIDDEN; d += 256) {
        float qv = q[d];
        d0 = fmaf(qv, sv[d], d0);
        d1 = fmaf(qv, pl[d], d1);
        float xv = xb[d];
        xsq = fmaf(xv, xv, xsq);
    }
    d0 = warp_sum(d0); d1 = warp_sum(d1); xsq = warp_sum(xsq);
    __shared__ float sm0[8], sm1[8], smx[8];
    if (lane == 0) { sm0[warp] = d0; sm1[warp] = d1; smx[warp] = xsq; }
    __syncthreads();

    __shared__ float w0, w1, inv_x;
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f, tx = 0.0f;
        for (int i = 0; i < 8; ++i) { t0 += sm0[i]; t1 += sm1[i]; tx += smx[i]; }
        float l0 = t0 * INV_SQRT_HIDDEN;
        float l1 = t1 * INV_SQRT_HIDDEN;
        float mx = fmaxf(l0, l1);
        float e0 = expf(l0 - mx), e1 = expf(l1 - mx);
        float inv = 1.0f / (e0 + e1);
        w0 = e0 * inv;
        w1 = e1 * inv;
        inv_x = rsqrtf(tx / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();

    float ww0 = w0, ww1 = w1, ix = inv_x;
    float* msg_b = out_msg + ((size_t)s * B + b) * HIDDEN;
    float* cat_b = out_cat + ((size_t)s * B + b) * (2 * HIDDEN);

    float msq = 0.0f;
    for (int d = tid; d < HIDDEN; d += 256) {
        float mv = ww0 * sv[d] + ww1 * pl[d];
        msg_b[d] = mv;
        cat_b[d] = xb[d] * ix;
        msq = fmaf(mv, mv, msq);
    }
    msq = warp_sum(msq);
    if (lane == 0) sm0[warp] = msq;
    __syncthreads();
    __shared__ float inv_m;
    if (tid == 0) {
        float tm = 0.0f;
        for (int i = 0; i < 8; ++i) tm += sm0[i];
        inv_m = rsqrtf(tm / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    float im = inv_m;
    for (int d = tid; d < HIDDEN; d += 256) {
        cat_b[HIDDEN + d] = msg_b[d] * im;
    }
}

// Kernel 2: Batched down projection d[s, b, 64] = down_w[s] @ cat[s, b, 4608] (templated on B -> 0 spills!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
ctrl_down_batched_kernel(
    CtrlPtr3 cws,
    const float* __restrict__ cat,
    float* __restrict__ out_d) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int s = blockIdx.y;
    if (row >= GATE_RANK) return;

    constexpr int K = 2 * HIDDEN;
    const uint4* wr = reinterpret_cast<const uint4*>(cws.down[s] + (size_t)row * K);

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int v = lane; v < (K >> 3); v += 32) {
        uint4 w8 = __ldg(wr + v);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 wf0 = __bfloat1622float2(wb[0]);
        float2 wf1 = __bfloat1622float2(wb[1]);
        float2 wf2 = __bfloat1622float2(wb[2]);
        float2 wf3 = __bfloat1622float2(wb[3]);
        int koff = v << 3;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            const float4* xf = reinterpret_cast<const float4*>(cat + ((size_t)s * B_CONST + b) * K + koff);
            float4 x0 = __ldg(xf), x1 = __ldg(xf + 1);
            acc[b] = fmaf(wf0.x, x0.x, acc[b]); acc[b] = fmaf(wf0.y, x0.y, acc[b]);
            acc[b] = fmaf(wf1.x, x0.z, acc[b]); acc[b] = fmaf(wf1.y, x0.w, acc[b]);
            acc[b] = fmaf(wf2.x, x1.x, acc[b]); acc[b] = fmaf(wf2.y, x1.y, acc[b]);
            acc[b] = fmaf(wf3.x, x1.z, acc[b]); acc[b] = fmaf(wf3.y, x1.w, acc[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float val = warp_sum(acc[b]);
        if (lane == 0) out_d[((size_t)s * B_CONST + b) * GATE_RANK + row] = val;
    }
}

// Kernel 3: Batched forget_w @ d + gain_w @ d + (1-tanh(f))*x + tanh(g)*msg!
// Grid: dim3(36, n_streams), Block: 256 (each block computes 64 output rows: 4 threads per row, 16 elems/thread!)
// 36 * 3 = 108 blocks at B=1 -> full RTX 5090 bandwidth!
__global__ void __launch_bounds__(256)
ctrl_up_merge_batched_kernel(
    CtrlPtr3 cws,
    MutPtr3 xs,
    const float* __restrict__ msg, // [n_streams, B, HIDDEN]
    const float* __restrict__ d_in,// [n_streams, B, 64]
    MutPtr3 outs,
    int B) {
    int s = blockIdx.y;
    int tid = threadIdx.x;
    __shared__ float s_d[MAX_VERIFY_B][GATE_RANK];
    for (int b = 0; b < B; ++b) {
        if (tid < GATE_RANK) s_d[b][tid] = d_in[((size_t)s * B + b) * GATE_RANK + tid];
    }
    __syncthreads();

    // 4 threads per row -> 64 rows per block (256 / 4 = 64)
    int row_in_blk = tid >> 2; // 0..63
    int sub = tid & 3;         // 0..3 (each loads 2x uint4 = 16 BF16s = 16 of 64!)
    int row = blockIdx.x * 64 + row_in_blk;
    if (row >= HIDDEN) return;

    const uint4* wf = reinterpret_cast<const uint4*>(cws.forget[s] + (size_t)row * GATE_RANK);
    const uint4* wg = reinterpret_cast<const uint4*>(cws.gain[s]   + (size_t)row * GATE_RANK);

    uint4 f0 = __ldg(wf + sub * 2),     f1 = __ldg(wf + sub * 2 + 1);
    uint4 g0 = __ldg(wg + sub * 2),     g1 = __ldg(wg + sub * 2 + 1);

    const __nv_bfloat162* fb0 = reinterpret_cast<const __nv_bfloat162*>(&f0);
    const __nv_bfloat162* fb1 = reinterpret_cast<const __nv_bfloat162*>(&f1);
    const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&g1);

    float2 ff[8] = {
        __bfloat1622float2(fb0[0]), __bfloat1622float2(fb0[1]), __bfloat1622float2(fb0[2]), __bfloat1622float2(fb0[3]),
        __bfloat1622float2(fb1[0]), __bfloat1622float2(fb1[1]), __bfloat1622float2(fb1[2]), __bfloat1622float2(fb1[3])
    };
    float2 gg[8] = {
        __bfloat1622float2(gb0[0]), __bfloat1622float2(gb0[1]), __bfloat1622float2(gb0[2]), __bfloat1622float2(gb0[3]),
        __bfloat1622float2(gb1[0]), __bfloat1622float2(gb1[1]), __bfloat1622float2(gb1[2]), __bfloat1622float2(gb1[3])
    };

    int koff = sub * 16;
    for (int b = 0; b < B; ++b) {
        const float* db = &s_d[b][koff];
        float af = 0.0f, ag = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float d0 = db[2 * i], d1 = db[2 * i + 1];
            af = fmaf(ff[i].x, d0, fmaf(ff[i].y, d1, af));
            ag = fmaf(gg[i].x, d0, fmaf(gg[i].y, d1, ag));
        }
        // Reduce across the 4 threads of this row using butterfly XOR 1, 2
        af += __shfl_xor_sync(0xffffffffu, af, 1);
        af += __shfl_xor_sync(0xffffffffu, af, 2);
        ag += __shfl_xor_sync(0xffffffffu, ag, 1);
        ag += __shfl_xor_sync(0xffffffffu, ag, 2);
        if (sub == 0) {
            float xv = xs.p[s][(size_t)b * HIDDEN + row];
            float mv = msg[((size_t)s * B + b) * HIDDEN + row];
            outs.p[s][(size_t)b * HIDDEN + row] = (1.0f - fast_tanh(af)) * xv + fast_tanh(ag) * mv;
        }
    }
}

// Batched RMSNorm for n_streams (1 or 3) in ONE launch (+ optional half copy!)
__global__ void __launch_bounds__(256)
batched_rmsnorm_kernel(MutPtr3 xs, HalfPtr3 xs_h, BF16Ptr3 norms) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    float* xb = xs.p[s] + (size_t)b * HIDDEN;
    __half* xhb = xs_h.p[s] ? (xs_h.p[s] + (size_t)b * HIDDEN) : nullptr;
    const __nv_bfloat16* nw = norms.p[s];
    float sq = 0.0f;
    for (int d = tid; d < HIDDEN; d += 256) { float v = xb[d]; sq = fmaf(v, v, sq); }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    float ir = inv_rms;
    for (int d = tid; d < HIDDEN; d += 256) {
        float v = xb[d] * ir * __bfloat162float(nw[d]);
        xb[d] = v;
        if (xhb) xhb[d] = __float2half(v);
    }
}

// Static Short Conv (16-slot ring buffer, safe under speculative verify B<=8!)
__global__ void static_sconv_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ ring,
    float* __restrict__ out,
    int B, int width, const int32_t* __restrict__ d_pos) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;

    int pos0 = *d_pos;
    float wc0 = __bfloat162float(w[c * 4 + 0]);
    float wc1 = __bfloat162float(w[c * 4 + 1]);
    float wc2 = __bfloat162float(w[c * 4 + 2]);
    float wc3 = __bfloat162float(w[c * 4 + 3]);

    float h0 = (pos0 >= 3) ? ring[((pos0 - 3) & 15) * width + c] : 0.0f;
    float h1 = (pos0 >= 2) ? ring[((pos0 - 2) & 15) * width + c] : 0.0f;
    float h2 = (pos0 >= 1) ? ring[((pos0 - 1) & 15) * width + c] : 0.0f;

    for (int b = 0; b < B; ++b) {
        float cur = x[(size_t)b * width + c];
        int p = pos0 + b;
        ring[(p & 15) * width + c] = cur;
        float acc = wc0 * h0 + wc1 * h1 + wc2 * h2 + wc3 * cur;
        out[(size_t)b * width + c] = (acc + cur) * INV_SQRT_5;
        h0 = h1; h1 = h2; h2 = cur;
    }
}

// Dynamic Short Conv (global layer K & V, 16-slot ring)
__global__ void dynamic_sconv_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ static_w,
    const float* __restrict__ dyn_taps,
    float* __restrict__ ring,
    float* __restrict__ out,
    int B, const int32_t* __restrict__ d_pos) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= KV_DIM) return;
    int head = c / HEAD_DIM;
    int pos0 = *d_pos;

    float sw0 = __bfloat162float(static_w[0 * KV_DIM + c]);
    float sw1 = __bfloat162float(static_w[1 * KV_DIM + c]);
    float sw2 = __bfloat162float(static_w[2 * KV_DIM + c]);
    float sw3 = __bfloat162float(static_w[3 * KV_DIM + c]);

    float h1 = (pos0 >= 1) ? ring[((pos0 - 1) & 15) * KV_DIM + c] : 0.0f;
    float h2 = (pos0 >= 2) ? ring[((pos0 - 2) & 15) * KV_DIM + c] : 0.0f;
    float h3 = (pos0 >= 3) ? ring[((pos0 - 3) & 15) * KV_DIM + c] : 0.0f;

    for (int b = 0; b < B; ++b) {
        float cur = x[(size_t)b * KV_DIM + c];
        int p = pos0 + b;
        ring[(p & 15) * KV_DIM + c] = cur;
        const float* dt = dyn_taps + b * 32 + head * 4;
        float acc = cur * (sw0 + dt[0])
                  + h1  * (sw1 + dt[1])
                  + h2  * (sw2 + dt[2])
                  + h3  * (sw3 + dt[3]);
        out[(size_t)b * KV_DIM + c] = (acc + cur) * INV_SQRT_9;
        h3 = h2; h2 = h1; h1 = cur;
    }
}

// Fused Q/R/K/V prep + KV cache store (BF16/FP8/Q4)
template <int KV_FMT>
__global__ void attn_prep_store_kernel(
    float* __restrict__ qrgs,
    const float* __restrict__ ck,
    const float* __restrict__ cv,
    const __nv_bfloat16* __restrict__ q_clip_scale,
    const __nv_bfloat16* __restrict__ rel_clip_scale,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    __half* __restrict__ k_scale,
    __half* __restrict__ v_scale,
    int kv_cap,
    bool is_global,
    const int32_t* __restrict__ d_pos) {
    int b = blockIdx.x;
    int kind_id = blockIdx.y;
    int tid = threadIdx.x;
    int pos = (*d_pos) + b;
    float tau = 1.0f;
    if (is_global) {
        float ratio = fmaxf(float(pos + 1) / float(LOG_SCALE_FLOOR), 1.0f);
        tau = 1.0f + LOG_SCALE_ALPHA * logf(ratio);
    }

    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;

    if (kind_id < 24) {
        int h = kind_id;
        float* qp = qrgs + (size_t)b * QRGS_STRIDE + h * HEAD_DIM;
        float val = qp[tid] * __bfloat162float(q_clip_scale[h * HEAD_DIM + tid]);
        float sq = warp_sum(val * val);
        __shared__ float sm[4];
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        __shared__ float factor;
        if (tid == 0) factor = fminf(QK_CLIP / (sqrtf(sm[0] + sm[1] + sm[2] + sm[3]) + 1e-6f), 1.0f) * tau;
        __syncthreads();
        qp[tid] = val * factor;
    } else if (kind_id < 48) {
        if (tid >= D_REL) return;
        int h = kind_id - 24;
        float* rp = qrgs + (size_t)b * QRGS_STRIDE + Q_DIM + h * D_REL;
        float val = rp[tid] * __bfloat162float(rel_clip_scale[h * D_REL + tid]);
        float sq = val * val;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFu, sq, off);
        float factor = fminf(REL_CLIP / (sqrtf(sq) + 1e-6f), 1.0f) * tau;
        rp[tid] = val * factor;
    } else if (kind_id < 56) {
        int h = kind_id - 48;
        const float* kp = ck + (size_t)b * KV_DIM + h * HEAD_DIM;
        float val = kp[tid];
        float sq = warp_sum(val * val);
        __shared__ float sm[4];
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        __shared__ float factor;
        if (tid == 0) factor = fminf(QK_CLIP / (sqrtf(sm[0] + sm[1] + sm[2] + sm[3]) + 1e-6f), 1.0f);
        __syncthreads();
        int slot = pos % kv_cap;
        store_kv_head_128<KV_FMT>(val * factor, slot, h, tid, k_cache, k_scale, sm);
    } else {
        int h = kind_id - 56;
        const float* vp = cv + (size_t)b * KV_DIM + h * HEAD_DIM;
        float val = vp[tid];
        float sq = warp_sum(val * val);
        __shared__ float sm[4];
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        __shared__ float inv_rms;
        if (tid == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(HEAD_DIM) + RMS_EPS);
        __syncthreads();
        int slot = pos % kv_cap;
        store_kv_head_128<KV_FMT>(val * inv_rms, slot, h, tid, v_cache, v_scale, sm);
    }
}

// ============================================================================
// LEVER 7A: 256-CTA Blackwell Tensor Core (m16n8k16) Split-K Bulk FlashDecoding!
// Loads EVERY K and V token from global KV cache ONCE across all 3*B queries,
// computing QK^T and PV on FP16 Tensor Cores (~350 TFLOPS) -> 100% HBM-BW bound up to 1M!
// ============================================================================
template <int KV_FMT, int B_CONST>
__global__ void __launch_bounds__((GQA_RATIO * B_CONST > 16) ? 128 : 64)
global_attn_bulk_splitk_kernel(
    const float* __restrict__ qrgs,     // [B, 6552]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    int kv_cap,
    const int32_t* __restrict__ d_pos,
    float* __restrict__ split_buf) {
    int pos0 = *d_pos;
    int tail_start = pos0 - REL_EXTENT + 1;
    if (tail_start <= 0) return;

    int split = blockIdx.y;
    int chunk = (tail_start + KV_SPLIT_K - 1) / KV_SPLIT_K;
    int t_start = split * chunk;
    int t_end = min(tail_start, t_start + chunk);

    constexpr int Q_CNT = GQA_RATIO * B_CONST;
    constexpr int THREADS = (Q_CNT > 16) ? 128 : 64;
    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;
    run_tc_bulk_splitk<KV_FMT, Q_CNT, QRGS_STRIDE, THREADS>(
        qrgs, k_cache, v_cache, k_scale, v_scale, kv_cap,
        blockIdx.x, split, t_start, t_end, split_buf);
}

// ============================================================================
// LEVER 7B: 136-CTA Blackwell Tensor Core (m16n8k16) Local SWA / Global Tail Attention!
// Handles <= 1024+B tokens with EXACT causal + window mask + inline relative bias!
// Grid = dim3(NUM_KV_HEADS=8, KV_LOCAL_SPLITS=17) -> 1 single 64-token tile per CTA!
// Replaces slow scalar 48-visit attention (3,223 us -> ~450 us at pos >= 1024!).
// ============================================================================
template <int KV_FMT, int B_CONST>
__global__ void __launch_bounds__((GQA_RATIO * B_CONST > 16) ? 256 : 128)
local_tail_attn_tc_kernel(
    const float* __restrict__ qrgs,
    const __nv_bfloat16* __restrict__ rel_proj,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    int kv_cap,
    int window,
    const int32_t* __restrict__ d_pos,
    float* __restrict__ split_buf) {
    constexpr int Q_CNT = GQA_RATIO * B_CONST;
    constexpr int NM = (Q_CNT > 16) ? 2 : 1;
    constexpr int THREADS = (NM == 2) ? 256 : 128;
    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;

    int kvh = blockIdx.x;
    int lsplit = blockIdx.y; // 0..16
    int split_slot = (window == 0) ? (KV_SPLIT_K + lsplit) : lsplit;
    int tid = threadIdx.x;

    int pos0 = *d_pos;
    int win_start = (window > 0) ? max(0, pos0 + 1 - window) : max(0, pos0 - REL_EXTENT + 1);
    int win_end = pos0 + B_CONST;
    int t0 = win_start + lsplit * 64;
    int tile_len = min(64, max(0, win_end - t0));

    float* s_m_out = split_buf + SPLIT_M_OFF;
    float* s_d_out = split_buf + SPLIT_D_OFF;
    float* s_o_out = split_buf + SPLIT_O_OFF;

    if (tile_len <= 0) {
        if (tid < Q_CNT) {
            int gqa = tid % GQA_RATIO;
            int b = tid / GQA_RATIO;
            int h = kvh * GQA_RATIO + gqa;
            int idx = (h * 8 + b) * KV_TOTAL_SPLITS + split_slot;
            s_m_out[idx] = -1e30f;
            s_d_out[idx] = 0.0f;
        }
        return;
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int tid4 = lane & 3;
    int slice = warp & 3;
    int m_tile = warp >> 2;

    // 20.7 KB SMEM total -> 4 blocks/SM on RTX 5090!
    __shared__ __half s_r[32][D_REL];      // 1,024 B
    __shared__ __half s_rp[72][D_REL];     // 2,304 B
    __shared__ union {
        __half s_kv[64][HEAD_DIM + 8];     // 17,408 B
        struct {
            float m[8][4];
            float d[8][4];
            float o[4][8][HEAD_DIM];       // 16,384 B
        } red;
    } smem;

    // 1. Load R[0..Q_CNT-1][0..15] into SMEM
    for (int i = tid; i < Q_CNT * D_REL; i += THREADS) {
        int qi = i >> 4;
        int k = i & 15;
        int h = kvh * GQA_RATIO + (qi % GQA_RATIO);
        int b = qi / GQA_RATIO;
        s_r[qi][k] = __float2half(qrgs[(size_t)b * QRGS_STRIDE + Q_DIM + h * D_REL + k]);
    }

    // 2. Load relevant rel_proj columns [d_min .. d_max] transposed into s_rp[0..d_span-1][0..15]
    int d_min = max(0, pos0 - (t0 + tile_len - 1));
    int d_max = min(REL_EXTENT - 1, pos0 + B_CONST - 1 - t0);
    int d_span = (d_max >= d_min) ? (d_max - d_min + 1) : 0;
    for (int i = tid; i < d_span * D_REL; i += THREADS) {
        int di = i >> 4;
        int k = i & 15;
        int dist = d_min + di;
        s_rp[di][k] = __float2half(__bfloat162float(__ldg(&rel_proj[k * REL_EXTENT + dist])));
    }

    // 3. Load K tile into SMEM
    #pragma unroll
    for (int idx = tid; idx < 1024; idx += THREADS) {
        int t_loc = idx >> 4;
        int sub = idx & 15;
        if (t_loc < tile_len) {
            int slot = (t0 + t_loc) % kv_cap;
            *reinterpret_cast<uint4*>(&smem.s_kv[t_loc][sub * 8]) =
                load_kv_8elems_h2x4<KV_FMT>(k_cache, k_scale, slot, kvh, sub);
        } else {
            *reinterpret_cast<uint4*>(&smem.s_kv[t_loc][sub * 8]) = make_uint4(0, 0, 0, 0);
        }
    }

    // 4. Load Q[16, 128] * INV_SQRT_HEAD_DIM into registers
    int q0 = m_tile * 16 + grp;
    int q1 = m_tile * 16 + grp + 8;
    const float* qp0 = nullptr;
    const float* qp1 = nullptr;
    int pos_q0 = pos0, pos_q1 = pos0;
    if (q0 < Q_CNT) {
        int h0 = kvh * GQA_RATIO + (q0 % GQA_RATIO);
        int b0 = q0 / GQA_RATIO;
        pos_q0 = pos0 + b0;
        qp0 = qrgs + (size_t)b0 * QRGS_STRIDE + h0 * HEAD_DIM;
    }
    if (q1 < Q_CNT) {
        int h1 = kvh * GQA_RATIO + (q1 % GQA_RATIO);
        int b1 = q1 / GQA_RATIO;
        pos_q1 = pos0 + b1;
        qp1 = qrgs + (size_t)b1 * QRGS_STRIDE + h1 * HEAD_DIM;
    }

    uint32_t q_reg[8][4];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int k_off = kt * 16;
        if (qp0) {
            __half2 h0 = __floats2half2_rn(qp0[k_off + tid4 * 2] * INV_SQRT_HEAD_DIM,
                                           qp0[k_off + tid4 * 2 + 1] * INV_SQRT_HEAD_DIM);
            __half2 h2 = __floats2half2_rn(qp0[k_off + tid4 * 2 + 8] * INV_SQRT_HEAD_DIM,
                                           qp0[k_off + tid4 * 2 + 9] * INV_SQRT_HEAD_DIM);
            q_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
            q_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
        } else {
            q_reg[kt][0] = 0u;
            q_reg[kt][2] = 0u;
        }
        if (qp1) {
            __half2 h1 = __floats2half2_rn(qp1[k_off + tid4 * 2] * INV_SQRT_HEAD_DIM,
                                           qp1[k_off + tid4 * 2 + 1] * INV_SQRT_HEAD_DIM);
            __half2 h3 = __floats2half2_rn(qp1[k_off + tid4 * 2 + 8] * INV_SQRT_HEAD_DIM,
                                           qp1[k_off + tid4 * 2 + 9] * INV_SQRT_HEAD_DIM);
            q_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
            q_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
        } else {
            q_reg[kt][1] = 0u;
            q_reg[kt][3] = 0u;
        }
    }
    __syncthreads();

    int c0 = tid4 * 2;
    int c1 = tid4 * 2 + 1;
    int c4 = tid4 * 2 + 8;
    int c5 = tid4 * 2 + 9;
    int t_base = slice * 16;
    int w_len = min(16, max(0, tile_len - t_base));

    float m0 = -1e30f, m1 = -1e30f;
    float d0 = 0.0f, d1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    }

    uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;
    if (w_len > 0) {
        // 5. QK^T via 8x ldmatrix.x4 + 16x Tensor Core m16n8k16 MMAs
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        int k_ld_row = t_base + ((lane & 16) >> 1) + (lane & 7);
        int k_ld_col = (lane & 8);
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t kb0, kb1, kb2, kb3;
            ldmatrix_x4(kb0, kb1, kb2, kb3, &smem.s_kv[k_ld_row][kt * 16 + k_ld_col]);
            mma_m16n8k16_f32_f16(s0, s1, s2, s3,
                                 q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                                 kb0, kb1, s0, s1, s2, s3);
            mma_m16n8k16_f32_f16(s4, s5, s6, s7,
                                 q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                                 kb2, kb3, s4, s5, s6, s7);
        }

        // 6. Add exact relative bias + causal/window mask!
        auto apply_rel = [&](float& s, int col, int qi, int pos_q) {
            if (qi >= Q_CNT || col >= w_len) { s = -1e30f; return; }
            int t = t0 + t_base + col;
            if (t > pos_q || (window > 0 && t < pos_q + 1 - window)) { s = -1e30f; return; }
            int dist = pos_q - t;
            if (dist < REL_EXTENT) {
                const __half2* rh = reinterpret_cast<const __half2*>(&s_r[qi][0]);
                const __half2* ph = reinterpret_cast<const __half2*>(&s_rp[dist - d_min][0]);
                __half2 a0 = __hmul2(rh[0], ph[0]), a1 = __hmul2(rh[1], ph[1]);
                a0 = __hfma2(rh[2], ph[2], a0); a1 = __hfma2(rh[3], ph[3], a1);
                a0 = __hfma2(rh[4], ph[4], a0); a1 = __hfma2(rh[5], ph[5], a1);
                a0 = __hfma2(rh[6], ph[6], a0); a1 = __hfma2(rh[7], ph[7], a1);
                float2 f = __half22float2(__hadd2(a0, a1));
                s += (f.x + f.y);
            }
        };
        apply_rel(s0, c0, q0, pos_q0);
        apply_rel(s1, c1, q0, pos_q0);
        apply_rel(s4, c4, q0, pos_q0);
        apply_rel(s5, c5, q0, pos_q0);
        apply_rel(s2, c0, q1, pos_q1);
        apply_rel(s3, c1, q1, pos_q1);
        apply_rel(s6, c4, q1, pos_q1);
        apply_rel(s7, c5, q1, pos_q1);

        // 7. Single-tile softmax (NaN-safe for all-masked rows!)
        float rmax0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        float rmax1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

        float ps0 = (s0 > -1e29f) ? __expf(s0 - rmax0) : 0.0f;
        float ps1 = (s1 > -1e29f) ? __expf(s1 - rmax0) : 0.0f;
        float ps4 = (s4 > -1e29f) ? __expf(s4 - rmax0) : 0.0f;
        float ps5 = (s5 > -1e29f) ? __expf(s5 - rmax0) : 0.0f;
        float ps2 = (s2 > -1e29f) ? __expf(s2 - rmax1) : 0.0f;
        float ps3 = (s3 > -1e29f) ? __expf(s3 - rmax1) : 0.0f;
        float ps6 = (s6 > -1e29f) ? __expf(s6 - rmax1) : 0.0f;
        float ps7 = (s7 > -1e29f) ? __expf(s7 - rmax1) : 0.0f;

        float rsum0 = ps0 + ps1 + ps4 + ps5;
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        float rsum1 = ps2 + ps3 + ps6 + ps7;
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        m0 = rmax0; d0 = rsum0;
        m1 = rmax1; d1 = rsum1;

        __half2 hp0 = __floats2half2_rn(ps0, ps1);
        __half2 hp1 = __floats2half2_rn(ps2, ps3);
        __half2 hp2 = __floats2half2_rn(ps4, ps5);
        __half2 hp3 = __floats2half2_rn(ps6, ps7);
        pa0 = *reinterpret_cast<uint32_t*>(&hp0);
        pa1 = *reinterpret_cast<uint32_t*>(&hp1);
        pa2 = *reinterpret_cast<uint32_t*>(&hp2);
        pa3 = *reinterpret_cast<uint32_t*>(&hp3);
    }
    __syncthreads();

    // 8. Load V tile into the SAME SMEM buffer!
    #pragma unroll
    for (int idx = tid; idx < 1024; idx += THREADS) {
        int t_loc = idx >> 4;
        int sub = idx & 15;
        if (t_loc < tile_len) {
            int slot = (t0 + t_loc) % kv_cap;
            *reinterpret_cast<uint4*>(&smem.s_kv[t_loc][sub * 8]) =
                load_kv_8elems_h2x4<KV_FMT>(v_cache, v_scale, slot, kvh, sub);
        } else {
            *reinterpret_cast<uint4*>(&smem.s_kv[t_loc][sub * 8]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    // 9. P @ V via 16x hardware ldmatrix.x2.trans + 16x Tensor Core m16n8k16 MMAs
    if (w_len > 0) {
        int v_ld_row = t_base + (lane & 15);
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            uint32_t vb0, vb1;
            ldmatrix_x2_trans(vb0, vb1, &smem.s_kv[v_ld_row][nt * 8]);
            mma_m16n8k16_f32_f16(o[nt][0], o[nt][1], o[nt][2], o[nt][3],
                                 pa0, pa1, pa2, pa3,
                                 vb0, vb1,
                                 o[nt][0], o[nt][1], o[nt][2], o[nt][3]);
        }
    }
    __syncthreads();

    // 10. Reduce 4 token-slices (8 queries at a time) into split_buf[split_slot]
    for (int mt = 0; mt < NM; ++mt) {
        for (int half_m = 0; half_m < 2; ++half_m) {
            if (mt * 16 + half_m * 8 >= Q_CNT) break;
            if (m_tile == mt) {
                if (tid4 == 0) {
                    smem.red.m[grp][slice] = (half_m == 0) ? m0 : m1;
                    smem.red.d[grp][slice] = (half_m == 0) ? d0 : d1;
                }
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    smem.red.o[slice][grp][nt * 8 + c0] = (half_m == 0) ? o[nt][0] : o[nt][2];
                    smem.red.o[slice][grp][nt * 8 + c1] = (half_m == 0) ? o[nt][1] : o[nt][3];
                }
            }
            __syncthreads();

            for (int i = tid; i < 8 * HEAD_DIM; i += THREADS) {
                int qi = i >> 7;
                int dim = i & 127;
                int q_glob = mt * 16 + half_m * 8 + qi;
                if (q_glob < Q_CNT) {
                    int gqa = q_glob % GQA_RATIO;
                    int b = q_glob / GQA_RATIO;
                    int h = kvh * GQA_RATIO + gqa;
                    int idx = (h * 8 + b) * KV_TOTAL_SPLITS + split_slot;
                    float gm = fmaxf(fmaxf(smem.red.m[qi][0], smem.red.m[qi][1]),
                                     fmaxf(smem.red.m[qi][2], smem.red.m[qi][3]));
                    float gd = 0.0f, go = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        if (smem.red.d[qi][s] > 0.0f) {
                            float sc = __expf(smem.red.m[qi][s] - gm);
                            gd += smem.red.d[qi][s] * sc;
                            go += smem.red.o[s][qi][dim] * sc;
                        }
                    }
                    if (dim == 0) { s_m_out[idx] = gm; s_d_out[idx] = gd; }
                    s_o_out[(size_t)idx * HEAD_DIM + dim] = go;
                }
            }
            __syncthreads();
        }
    }
}

// Fast 128-thread Merge + Attention Sink + Gated Output kernel for BOTH local & global visits!
__global__ void __launch_bounds__(128)
attn_merge_sink_gate_kernel(
    const float* __restrict__ qrgs,
    const float* __restrict__ split_buf,
    float* __restrict__ out_gated,
    __half* __restrict__ out_gated_h,
    int window,
    const int32_t* __restrict__ d_pos) {
    pdl_wait();
    pdl_trigger();
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127

    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;
    const float* qrgs_b = qrgs + (size_t)b * QRGS_STRIDE;
    const float* gate_p = qrgs_b + Q_DIM + R_DIM + h * HEAD_DIM;
    float sink_logit = qrgs_b[Q_DIM + R_DIM + Q_DIM + h];

    int base_hb = (h * 8 + b) * KV_TOTAL_SPLITS;
    const float* s_m_in = split_buf + SPLIT_M_OFF + base_hb;
    const float* s_d_in = split_buf + SPLIT_D_OFF + base_hb;
    const float* s_o_in = split_buf + SPLIT_O_OFF;

    int s_begin, s_end;
    if (window > 0) {
        s_begin = 0;
        s_end = KV_LOCAL_SPLITS;
    } else {
        int tail_start = (*d_pos) - REL_EXTENT + 1;
        s_begin = (tail_start > 0) ? 0 : KV_SPLIT_K;
        s_end = KV_TOTAL_SPLITS;
    }

    float g_m = sink_logit;
    for (int s = s_begin; s < s_end; ++s) {
        g_m = fmaxf(g_m, s_m_in[s]);
    }

    float g_d = __expf(sink_logit - g_m);
    float g_o = 0.0f;
    for (int s = s_begin; s < s_end; ++s) {
        float sd = s_d_in[s];
        if (sd > 0.0f) {
            float sc = __expf(s_m_in[s] - g_m);
            g_d += sd * sc;
            g_o += s_o_in[(size_t)(base_hb + s) * HEAD_DIM + tid] * sc;
        }
    }

    float val = (g_o / g_d) * fast_sigmoid(gate_p[tid]);
    size_t oidx = (size_t)b * Q_DIM + h * HEAD_DIM + tid;
    if (out_gated) out_gated[oidx] = val;
    if (out_gated_h) out_gated_h[oidx] = __float2half(val);
}

// Legacy inline kernel kept for fallback when split_buf == nullptr
template <int KV_FMT>
__global__ void __launch_bounds__(256)
relative_attention_gated_inline_kernel(
    const float* __restrict__ qrgs,
    const __nv_bfloat16* __restrict__ rel_proj,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    const float* __restrict__ split_buf,
    float* __restrict__ out_gated,
    __half* __restrict__ out_gated_h,
    int kv_cap,
    int window,
    const int32_t* __restrict__ d_pos) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;
    const float* qrgs_b = qrgs + (size_t)b * QRGS_STRIDE;
    const float* qp = qrgs_b + h * HEAD_DIM;
    const float* rp = qrgs_b + Q_DIM + h * D_REL;
    const float* gate_p = qrgs_b + Q_DIM + R_DIM + h * HEAD_DIM;
    float sink_logit = qrgs_b[Q_DIM + R_DIM + Q_DIM + h];

    int pos0 = *d_pos;
    int pos = pos0 + b;
    int max_d = min(pos + 1, REL_EXTENT);

    // Cooperatively compute s_bias[0..max_d-1] directly into 4 KB SMEM!
    __shared__ float s_r[D_REL];
    __shared__ float s_bias[REL_EXTENT];
    if (tid < D_REL) s_r[tid] = rp[tid];
    __syncthreads();
    for (int d = tid; d < max_d; d += 256) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < D_REL; ++k) {
            sum = fmaf(s_r[k], __bfloat162float(__ldg(&rel_proj[k * REL_EXTENT + d])), sum);
        }
        s_bias[d] = sum;
    }
    __syncthreads();

    int tail_start = pos0 - REL_EXTENT + 1;
    bool has_bulk = (window == 0 && split_buf != nullptr && tail_start > 0);
    int first = (window > 0) ? ((pos + 1 > window) ? (pos + 1 - window) : 0)
                             : (has_bulk ? tail_start : 0);
    int kvh = h / GQA_RATIO;

    int d_off = lane * 4;
    float4 qv = *reinterpret_cast<const float4*>(qp + d_off);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_val = (warp == 0) ? sink_logit : -1e30f;
    float d_val = (warp == 0) ? 1.0f : 0.0f;

    for (int t = first + warp; t <= pos; t += 8) {
        int slot = t % kv_cap;
        float2 kf0, kf1, vf0, vf1;
        load_kv_4elems<KV_FMT>(k_cache, k_scale, slot, kvh, d_off, kf0, kf1);
        load_kv_4elems<KV_FMT>(v_cache, v_scale, slot, kvh, d_off, vf0, vf1);

        float dot = fmaf(qv.x, kf0.x, fmaf(qv.y, kf0.y, fmaf(qv.z, kf1.x, qv.w * kf1.y)));
        dot = warp_sum(dot);

        int dist = pos - t;
        float rel = (dist < REL_EXTENT) ? s_bias[dist] : 0.0f;
        float score = dot * INV_SQRT_HEAD_DIM + rel;

        float m_new = fmaxf(m_val, score);
        float alpha = __expf(m_val - m_new);
        float p_w = __expf(score - m_new);
        d_val = d_val * alpha + p_w;
        acc0 = fmaf(p_w, vf0.x, acc0 * alpha);
        acc1 = fmaf(p_w, vf0.y, acc1 * alpha);
        acc2 = fmaf(p_w, vf1.x, acc2 * alpha);
        acc3 = fmaf(p_w, vf1.y, acc3 * alpha);
        m_val = m_new;
    }

    __shared__ float sm_m[8], sm_d[8], sm_acc[8][HEAD_DIM];
    if (lane == 0) { sm_m[warp] = m_val; sm_d[warp] = d_val; }
    sm_acc[warp][d_off + 0] = acc0;
    sm_acc[warp][d_off + 1] = acc1;
    sm_acc[warp][d_off + 2] = acc2;
    sm_acc[warp][d_off + 3] = acc3;
    __syncthreads();

    if (tid < HEAD_DIM) {
        float g_m = sm_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) g_m = fmaxf(g_m, sm_m[w]);

        int base_hb = (h * MAX_VERIFY_B + b) * KV_TOTAL_SPLITS;
        const float* s_m_in = split_buf + SPLIT_M_OFF;
        const float* s_d_in = split_buf + SPLIT_D_OFF;
        const float* s_o_in = split_buf + SPLIT_O_OFF;
        if (has_bulk) {
            #pragma unroll
            for (int s = 0; s < KV_SPLIT_K; ++s) {
                g_m = fmaxf(g_m, s_m_in[base_hb + s]);
            }
        }

        float g_d = 0.0f, g_o = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_d[w] > 0.0f) {
                float sc = __expf(sm_m[w] - g_m);
                g_d += sm_d[w] * sc;
                g_o += sm_acc[w][tid] * sc;
            }
        }
        if (has_bulk) {
            #pragma unroll
            for (int s = 0; s < KV_SPLIT_K; ++s) {
                float sd = s_d_in[base_hb + s];
                if (sd > 0.0f) {
                    float sc = __expf(s_m_in[base_hb + s] - g_m);
                    g_d += sd * sc;
                    g_o += s_o_in[(size_t)(base_hb + s) * HEAD_DIM + tid] * sc;
                }
            }
        }
        float val = (g_o / g_d) * fast_sigmoid(gate_p[tid]);
        size_t oidx = (size_t)b * Q_DIM + h * HEAD_DIM + tid;
        if (out_gated) out_gated[oidx] = val;
        if (out_gated_h) out_gated_h[oidx] = __float2half(val);
    }
}

// ============================================================================
// ZERO-SMEM, ZERO-SPILL High-Occupancy Parallel MoE Router: 64 blocks (2 warps/block -> 128 experts!)
// ============================================================================

template <int B_CONST>
__global__ void __launch_bounds__(64)
route_logits_parallel_kernel(
    const float* __restrict__ m,               // [B, HIDDEN]
    const __nv_bfloat16* __restrict__ router_w,// [128, HIDDEN]
    float* __restrict__ out_logits,            // [B, 128]
    float* __restrict__ moe_down_zero) {       // optional [B, HIDDEN] zeroed in parallel!
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 2 + warp;
    if (e < NUM_EXPERTS) {
        const uint4* wr = reinterpret_cast<const uint4*>(router_w + (size_t)e * HIDDEN);
        float acc[B_CONST];
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

        for (int v = lane; v < (HIDDEN >> 3); v += 32) {
            uint4 w8 = __ldg(wr + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            float2 wf0 = __bfloat1622float2(wb[0]);
            float2 wf1 = __bfloat1622float2(wb[1]);
            float2 wf2 = __bfloat1622float2(wb[2]);
            float2 wf3 = __bfloat1622float2(wb[3]);
            int koff = v << 3;
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const float4* xf = reinterpret_cast<const float4*>(m + (size_t)b * HIDDEN + koff);
                float4 x0 = __ldg(xf), x1 = __ldg(xf + 1);
                acc[b] = fmaf(wf0.x, x0.x, acc[b]); acc[b] = fmaf(wf0.y, x0.y, acc[b]);
                acc[b] = fmaf(wf1.x, x0.z, acc[b]); acc[b] = fmaf(wf1.y, x0.w, acc[b]);
                acc[b] = fmaf(wf2.x, x1.x, acc[b]); acc[b] = fmaf(wf2.y, x1.y, acc[b]);
                acc[b] = fmaf(wf3.x, x1.z, acc[b]); acc[b] = fmaf(wf3.y, x1.w, acc[b]);
            }
        }
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float val = warp_sum(acc[b]);
            if (lane == 0) out_logits[b * NUM_EXPERTS + e] = val;
        }
    }
    if constexpr (B_CONST > 1) {
        if (moe_down_zero) {
            float4* md4 = reinterpret_cast<float4*>(moe_down_zero);
            constexpr int N4 = (B_CONST * HIDDEN) >> 2;
            for (int i = blockIdx.x * 64 + threadIdx.x; i < N4; i += 64 * 64) {
                md4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
}

// 64-block HALF-WARP NVFP4 MoE Router (64 SMs, 2 experts/block, 16 threads/expert = 9 EXACT iters!)
// Pre-issues all 9 NVFP4 weight & scale loads BEFORE pdl_wait_fenced(zero) to overlap predecessor tail!
template <int B_CONST>
__global__ void __launch_bounds__(32)
route_logits_nvfp4_parallel_kernel(
    const __half* __restrict__ m_h,            // [B, HIDDEN]
    const uint8_t* __restrict__ w_data,        // [128, HIDDEN/2]
    const uint8_t* __restrict__ w_scales,      // [128, HIDDEN/16]
    float gscale,
    float* __restrict__ out_logits,            // [B, 128]
    float* __restrict__ /*moe_down_zero*/,
    uint32_t zero) {
    int sub_e = threadIdx.x >> 4;  // 0 or 1
    int lane = threadIdx.x & 15;   // 0..15
    int e = blockIdx.x * 2 + sub_e;

    constexpr int W_STRIDE = HIDDEN >> 1;
    constexpr int S_STRIDE = HIDDEN >> 4; // 144 = 9 * 16 EXACT!
    const uint2* wr = reinterpret_cast<const uint2*>(w_data + (size_t)e * W_STRIDE);
    const uint8_t* sr = w_scales + (size_t)e * S_STRIDE;

    uint2 w8[9];
    uint8_t s8[9];
    #pragma unroll
    for (int iter = 0; iter < 9; ++iter) {
        int blk = lane + iter * 16;
        w8[iter] = ld_stream_u2(wr + blk);
        s8[iter] = ld_scale_u8(sr + blk);
    }
    pdl_wait_fenced(zero);
    pdl_trigger();

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 9; ++iter) {
        int blk = lane + iter * 16;
        float sc = cvt_e4m3_to_float(s8[iter]);
        __half2 wh[8];
        cvt_e2m1x8_to_half2x4(w8[iter].x, wh[0], wh[1], wh[2], wh[3]);
        cvt_e2m1x8_to_half2x4(w8[iter].y, wh[4], wh[5], wh[6], wh[7]);
        int koff = blk << 4;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            uint4 xv0 = ld_dep_u4(m_h + (size_t)b * HIDDEN + koff);
            uint4 xv1 = ld_dep_u4(m_h + (size_t)b * HIDDEN + koff + 8);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 p0 = __hmul2(wh[0], xb0[0]), p1 = __hmul2(wh[1], xb0[1]);
            p0 = __hfma2(wh[2], xb0[2], p0); p1 = __hfma2(wh[3], xb0[3], p1);
            p0 = __hfma2(wh[4], xb1[0], p0); p1 = __hfma2(wh[5], xb1[1], p1);
            p0 = __hfma2(wh[6], xb1[2], p0); p1 = __hfma2(wh[7], xb1[3], p1);
            float2 pf = __half22float2(__hadd2(p0, p1));
            acc[b] = fmaf(pf.x + pf.y, sc, acc[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float val = half_warp_sum(acc[b]) * gscale;
        if (lane == 0) out_logits[b * NUM_EXPERTS + e] = val;
    }
}

// FUSED Top-8 Selection + SMEM-staged ExpertGroups Deduplication in ONE single launch!
// Grid: 1 block, Block: B_CONST * 32 threads (1 warp per token b!).
__device__ __forceinline__ void st_release_sys_u32_ink(volatile uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

template <int B_CONST>
__global__ void __launch_bounds__(B_CONST * 32)
route_select_and_group_kernel(
    const float* __restrict__ logits,      // [B, 128]
    const float* __restrict__ router_bias, // [128]
    int32_t* __restrict__ out_ids,         // [B, TOP_K]
    float* __restrict__ out_weights,       // [B, TOP_K]
    ExpertGroups* __restrict__ g,
    const int32_t* __restrict__ slot_map,
    int layer_idx,
    const __half* __restrict__ x_h,
    CpuMoeBell* __restrict__ bell,
    CpuMoeDevState* __restrict__ cpu_st,
    uint32_t zero) {
    int b = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float rb[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) rb[i] = __ldg(router_bias + lane + 32 * i);
    pdl_wait_fenced(zero);
    pdl_trigger();

    float sc[4], bi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e = lane + 32 * i;
        float raw = fast_sigmoid(ld_dep_f32(logits + b * NUM_EXPERTS + e));
        sc[i] = raw;
        bi[i] = raw + rb[i];
    }
    int winners[TOP_K];
    float chosen[TOP_K];
    for (int k = 0; k < TOP_K; ++k) {
        float best = -1e30f;
        int best_e = NUM_EXPERTS;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int e = lane + 32 * i;
            if (bi[i] > best || (bi[i] == best && e < best_e)) { best = bi[i]; best_e = e; }
        }
        float top = warp_max(best);
        int cand = (best == top) ? best_e : NUM_EXPERTS;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            cand = min(cand, __shfl_xor_sync(0xffffffffu, cand, off));
        }
        cand = min(cand, NUM_EXPERTS - 1);
        float sel = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (lane + 32 * i == cand) { sel = sc[i]; bi[i] = -1e30f; }
        }
        chosen[k] = warp_sum(sel);
        winners[k] = cand;
    }

    __shared__ int32_t s_ids[B_CONST][TOP_K];
    __shared__ float s_w[B_CONST][TOP_K];
    if (lane == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) total += chosen[k];
        float inv = ROUTE_SCALE / (total + 1e-20f);
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            float w = chosen[k] * inv;
            out_ids[b * TOP_K + k] = winners[k];
            out_weights[b * TOP_K + k] = w;
            s_ids[b][k] = winners[k];
            s_w[b][k] = w;
        }
    }

    __shared__ ExpertGroups sg;
    if constexpr (B_CONST > 1) {
        if (g) {
            __shared__ int8_t exp_to_u[NUM_EXPERTS];
            if (threadIdx.x < 32) {
                reinterpret_cast<uint32_t*>(exp_to_u)[threadIdx.x] = 0xFFFFFFFFu;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int n_uniq = 0;
                #pragma unroll
                for (int tb = 0; tb < B_CONST; ++tb) {
                    #pragma unroll
                    for (int s = 0; s < TOP_K; ++s) {
                        int e = s_ids[tb][s];
                        float rw = s_w[tb][s];
                        int u = (int)exp_to_u[e];
                        if (u < 0) {
                            u = n_uniq++;
                            exp_to_u[e] = (int8_t)u;
                            sg.expert_id[u] = e;
                            sg.token_mask[u] = 0;
                        }
                        sg.token_mask[u] |= uint8_t(1u << tb);
                        sg.slot_idx[u][tb] = uint8_t(s);
                        sg.route_w[u][tb] = rw;
                    }
                }
                sg.num_unique = n_uniq;
            }
            __syncthreads();
            constexpr int NWORDS = sizeof(ExpertGroups) / sizeof(uint32_t);
            const uint32_t* src_u = reinterpret_cast<const uint32_t*>(&sg);
            uint32_t* dst_u = reinterpret_cast<uint32_t*>(g);
            for (int i = threadIdx.x; i < NWORDS; i += B_CONST * 32) {
                dst_u[i] = src_u[i];
            }
        }
    }

    // Optional fused Hybrid CPU+GPU MoE miss dispatcher (eliminates 48 separate kernel launches/step!)
    if (cpu_st != nullptr && bell != nullptr && slot_map != nullptr && x_h != nullptr) {
        __shared__ int s_n_tasks;
        __shared__ uint32_t s_next_seq;
        __syncthreads();
        if (threadIdx.x == 0) {
            s_n_tasks = 0;
            if (cpu_st->enabled == 0 || B_CONST > (int)cpu_st->max_batch || cpu_st->split_num == 0 || bell->abort_flag != 0) {
                cpu_st->n_tasks = 0;
                cpu_st->n_outs = 0;
                cpu_st->skip_mask = 0ULL;
            } else {
                int miss_idx[CPU_MOE_MAX_TASKS];
                int miss_pop[CPU_MOE_MAX_TASKS];
                int n_miss = 0;
                int n_total_u = 0;

                if constexpr (B_CONST == 1) {
                    n_total_u = TOP_K;
                    #pragma unroll
                    for (int s = 0; s < TOP_K; ++s) {
                        int exp_id = s_ids[0][s];
                        if (slot_map[exp_id] < 0) {
                            miss_idx[n_miss] = s;
                            miss_pop[n_miss] = 1;
                            n_miss++;
                        }
                    }
                } else {
                    int nu = g ? sg.num_unique : 0;
                    if (nu > CPU_MOE_MAX_TASKS) nu = CPU_MOE_MAX_TASKS;
                    n_total_u = nu;
                    for (int u = 0; u < nu; ++u) {
                        int exp_id = sg.expert_id[u];
                        if (slot_map[exp_id] < 0) {
                            miss_idx[n_miss] = u;
                            miss_pop[n_miss] = __popc((uint32_t)sg.token_mask[u]);
                            n_miss++;
                        }
                    }
                }

                int cpu_take = 0;
                if (n_miss > 0) {
                    int n_hits = n_total_u - n_miss;
                    uint32_t hw_q8 = (B_CONST == 1) ? cpu_st->hit_weight_b1_q8 : cpu_st->hit_weight_bn_q8;
                    if (hw_q8 > 0u) {
                        uint32_t num = ((uint32_t)n_miss * 256u + (uint32_t)n_hits * hw_q8) * cpu_st->split_num + cpu_st->split_round * 256u;
                        uint32_t den = cpu_st->split_den * 256u;
                        cpu_take = (int)(num / den);
                        if (cpu_take < 1) cpu_take = 1;
                    } else {
                        cpu_take = (int)(((uint32_t)n_miss * cpu_st->split_num + cpu_st->split_round) / cpu_st->split_den);
                    }
                    if (cpu_take > n_miss) cpu_take = n_miss;
                    if (cpu_take > CPU_MOE_MAX_TASKS) cpu_take = CPU_MOE_MAX_TASKS;
                }

                if (cpu_take <= 0) {
                    cpu_st->n_tasks = 0;
                    cpu_st->n_outs = 0;
                    cpu_st->skip_mask = 0ULL;
                } else {
                    if constexpr (B_CONST > 1) {
                        if (cpu_take < n_miss) {
                            for (int i = 1; i < n_miss; ++i) {
                                int kidx = miss_idx[i];
                                int kpop = miss_pop[i];
                                int j = i - 1;
                                while (j >= 0 && miss_pop[j] > kpop) {
                                    miss_idx[j + 1] = miss_idx[j];
                                    miss_pop[j + 1] = miss_pop[j];
                                    --j;
                                }
                                miss_idx[j + 1] = kidx;
                                miss_pop[j + 1] = kpop;
                            }
                        }
                    }

                    uint64_t skip = 0ULL;
                    int out_cursor = 0;
                    for (int t = 0; t < cpu_take; ++t) {
                        int idx = miss_idx[t];
                        skip |= (1ULL << idx);
                        bell->task_out_base[t] = (uint8_t)out_cursor;
                        if constexpr (B_CONST == 1) {
                            bell->task_expert[t] = s_ids[0][idx];
                            bell->task_token_mask[t] = 1u;
                            bell->out_tok[out_cursor] = 0;
                            bell->out_slot[out_cursor] = (uint8_t)idx;
                            bell->out_rw[out_cursor] = s_w[0][idx];
                            out_cursor++;
                        } else {
                            bell->task_expert[t] = sg.expert_id[idx];
                            uint8_t mask = sg.token_mask[idx];
                            bell->task_token_mask[t] = mask;
                            for (int tb = 0; tb < B_CONST; ++tb) {
                                if (mask & (1u << tb)) {
                                    bell->out_tok[out_cursor] = (uint8_t)tb;
                                    bell->out_slot[out_cursor] = sg.slot_idx[idx][tb];
                                    bell->out_rw[out_cursor] = sg.route_w[idx][tb];
                                    out_cursor++;
                                }
                            }
                        }
                    }
                    bell->layer_idx = layer_idx;
                    bell->batch_size = B_CONST;
                    bell->n_tasks = cpu_take;
                    bell->n_outs = out_cursor;

                    uint32_t next_seq = cpu_st->seq + 1u;
                    cpu_st->seq = next_seq;
                    cpu_st->n_tasks = (uint32_t)cpu_take;
                    cpu_st->n_outs = (uint32_t)out_cursor;
                    cpu_st->skip_mask = skip;
                    s_n_tasks = cpu_take;
                    s_next_seq = next_seq;
                }
            }
        }
        __syncthreads();
        if (s_n_tasks > 0) {
            constexpr int N_U4 = (B_CONST * HIDDEN) >> 3; // 288 * B_CONST (exact 9 uint4/thread!)
            const uint4* src4 = reinterpret_cast<const uint4*>(x_h);
            uint4* dst4 = reinterpret_cast<uint4*>(bell->x_h);
            for (int i = threadIdx.x; i < N_U4; i += B_CONST * 32) {
                dst4[i] = src4[i];
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                __threadfence_system();
                st_release_sys_u32_ink(&bell->req_seq, s_next_seq);
            }
        }
    }
}

struct CtrlNVFP4Ptr3 {
    const uint8_t* down_d[3];   const uint8_t* down_s[3];   float down_gs[3];
    const uint8_t* forget_d[3]; const uint8_t* forget_s[3]; float forget_gs[3];
    const uint8_t* gain_d[3];   const uint8_t* gain_s[3];   float gain_gs[3];
};

// MEGA-FUSION 1 (v2): 1024-thread (32-warp!) COALESCED single-kernel NVFP4 cross-pass controller!
// Step 2: 32 warps -> ONLY 2 rows/warp for down_w[64, 4608]!
// Step 3: 4 threads/row (256 rows simultaneously!) -> 100% coalesced uint2 loads for forget/gain[2304, 64]!
// Grid: dim3(B, n_streams), Block: 1024 threads (32 warps).
__global__ void __launch_bounds__(1024)
mega_controller_nvfp4_kernel(
    MutPtr3 xs,
    const float* __restrict__ saved,
    const float* __restrict__ prior_last,
    Ptr3 cp_queries,
    CtrlNVFP4Ptr3 cws,
    BF16Ptr3 post_norms,
    MutPtr3 outs,
    HalfPtr3 outs_h) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x; // 0..1023
    int lane = tid & 31;
    int warp = tid >> 5;   // 0..31

    __shared__ __half s_cat[2 * HIDDEN]; // 9,216 B
    __shared__ float s_msg[HIDDEN];      // 9,216 B
    __shared__ float s_m[HIDDEN];        // 9,216 B
    __shared__ __half s_d[GATE_RANK];    // 128 B
    __shared__ float sm0[32], sm1[32], smx[32];

    const float* q = cp_queries.p[s];
    const float* sv = saved + (size_t)b * HIDDEN;
    const float* pl = prior_last + (size_t)b * HIDDEN;
    const float* xb = xs.p[s] + (size_t)b * HIDDEN;

    // 1. Depth attention + norm(x)
    float d0 = 0.0f, d1 = 0.0f, xsq = 0.0f;
    for (int d = tid; d < HIDDEN; d += 1024) {
        float qv = q[d];
        d0 = fmaf(qv, sv[d], d0);
        d1 = fmaf(qv, pl[d], d1);
        float xv = xb[d];
        s_m[d] = xv;
        xsq = fmaf(xv, xv, xsq);
    }
    d0 = warp_sum(d0); d1 = warp_sum(d1); xsq = warp_sum(xsq);
    if (lane == 0) { sm0[warp] = d0; sm1[warp] = d1; smx[warp] = xsq; }
    __syncthreads();

    __shared__ float w0, w1, inv_x;
    if (warp == 0) {
        float t0 = warp_sum(sm0[lane]);
        float t1 = warp_sum(sm1[lane]);
        float tx = warp_sum(smx[lane]);
        if (lane == 0) {
            float l0 = t0 * INV_SQRT_HIDDEN, l1 = t1 * INV_SQRT_HIDDEN;
            float mx = fmaxf(l0, l1);
            float e0 = expf(l0 - mx), e1 = expf(l1 - mx);
            float inv = 1.0f / (e0 + e1);
            w0 = e0 * inv; w1 = e1 * inv;
            inv_x = rsqrtf(tx / float(HIDDEN) + RMS_EPS);
        }
    }
    __syncthreads();

    float ww0 = w0, ww1 = w1, ix = inv_x, msq = 0.0f;
    for (int d = tid; d < HIDDEN; d += 1024) {
        float mv = ww0 * sv[d] + ww1 * pl[d];
        s_msg[d] = mv;
        s_cat[d] = __float2half(s_m[d] * ix);
        msq = fmaf(mv, mv, msq);
    }
    msq = warp_sum(msq);
    if (lane == 0) sm0[warp] = msq;
    __syncthreads();
    __shared__ float inv_m;
    if (warp == 0) {
        float tm = warp_sum(sm0[lane]);
        if (lane == 0) inv_m = rsqrtf(tm / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    float im = inv_m;
    for (int d = tid; d < HIDDEN; d += 1024) s_cat[HIDDEN + d] = __float2half(s_msg[d] * im);
    __syncthreads();

    // 2. Down projection: 64 rows x 4608 -> 32 warps = ONLY 2 rows per warp (9 EXACT iters!)
    const uint8_t* dd = cws.down_d[s];
    const uint8_t* ds = cws.down_s[s];
    float dgs = cws.down_gs[s];
    constexpr int D_NBLK = (2 * HIDDEN) >> 4; // 288 = 9 * 32 EXACT!
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int r = warp + pass * 32;
        const uint2* wr = reinterpret_cast<const uint2*>(dd + (size_t)r * HIDDEN);
        const uint8_t* sr = ds + (size_t)r * D_NBLK;
        float acc = 0.0f;
        #pragma unroll
        for (int iter = 0; iter < 9; ++iter) {
            int blk = lane + iter * 32;
            uint2 w8 = __ldg(wr + blk);
            float sc = cvt_e4m3_to_float(__ldg(sr + blk));
            const __half2* xh = reinterpret_cast<const __half2*>(s_cat + (blk << 4));
            acc = fmaf(nvfp4_block16_dot(w8, xh), sc, acc);
        }
        float val = warp_sum(acc) * dgs;
        if (lane == 0) s_d[r] = __float2half(val);
    }
    __syncthreads();

    // 3. COALESCED Up projections (4 threads/row = 256 rows in parallel, 9 iterations!)
    const uint8_t* fd = cws.forget_d[s]; const uint8_t* fs = cws.forget_s[s]; float fgs = cws.forget_gs[s];
    const uint8_t* gd = cws.gain_d[s];   const uint8_t* gs = cws.gain_s[s];   float ggs = cws.gain_gs[s];
    int sub = tid & 3;         // 0..3
    int row_grp = tid >> 2;    // 0..255
    const __half2* dh_sub = reinterpret_cast<const __half2*>(s_d + (sub << 4));

    float out_sq = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 9; ++iter) {
        int c = row_grp + iter * 256;
        uint2 fw8 = __ldg(reinterpret_cast<const uint2*>(fd + (size_t)c * 32) + sub);
        uint2 gw8 = __ldg(reinterpret_cast<const uint2*>(gd + (size_t)c * 32) + sub);
        float fsc = cvt_e4m3_to_float(__ldg(fs + (size_t)c * 4 + sub));
        float gsc = cvt_e4m3_to_float(__ldg(gs + (size_t)c * 4 + sub));
        float af = nvfp4_block16_dot(fw8, dh_sub) * fsc;
        float ag = nvfp4_block16_dot(gw8, dh_sub) * gsc;
        af += __shfl_xor_sync(0xffffffffu, af, 1);
        af += __shfl_xor_sync(0xffffffffu, af, 2);
        ag += __shfl_xor_sync(0xffffffffu, ag, 1);
        ag += __shfl_xor_sync(0xffffffffu, ag, 2);
        if (sub == 0) {
            float merged = (1.0f - fast_tanh(af * fgs)) * s_m[c] + fast_tanh(ag * ggs) * s_msg[c];
            s_m[c] = merged;
            out_sq = fmaf(merged, merged, out_sq);
        }
    }
    out_sq = warp_sum(out_sq);
    if (lane == 0) sm0[warp] = out_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum(sm0[lane]);
        if (lane == 0) inv_x = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    float ir = inv_x;
    const __nv_bfloat16* nw = post_norms.p[s];
    float* ob = outs.p[s] + (size_t)b * HIDDEN;
    __half* ohb = outs_h.p[s] ? (outs_h.p[s] + (size_t)b * HIDDEN) : nullptr;
    for (int c = tid; c < HIDDEN; c += 1024) {
        float v = s_m[c] * ir * __bfloat162float(nw[c]);
        ob[c] = v;
        if (ohb) ohb[c] = __float2half(v);
    }
}

// Vectorized 4-channel short-conv helper (2x uint4 weight loads + float4 data loads!)
__device__ __forceinline__ float f4_dot(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ void store_f4_and_h4(float4 v, float* dst_f, __half* dst_h) {
    *reinterpret_cast<float4*>(dst_f) = v;
    if (dst_h) {
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&h0);
        packed.y = *reinterpret_cast<uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst_h) = packed;
    }
}

__device__ __forceinline__ float4 load_moe_f4_dep(const float* __restrict__ src, int b, int c4, bool is_slotted) {
    if (!is_slotted) {
        return ld_dep_f4(src + (size_t)b * HIDDEN + c4);
    }
    const float* base = src + (size_t)b * TOP_K * HIDDEN + c4;
    float4 acc = ld_dep_f4(base);
    #pragma unroll
    for (int s = 1; s < TOP_K; ++s) {
        float4 v = ld_dep_f4(base + (size_t)s * HIDDEN);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    return acc;
}

__device__ __forceinline__ float4 sconv_eval_f4(
    float4 t0, float4 t1, float4 t2, float4 cur, uint4 sw0, uint4 sw1) {
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&sw0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&sw1);
    float2 w0a = __bfloat1622float2(b0[0]), w0b = __bfloat1622float2(b0[1]);
    float2 w1a = __bfloat1622float2(b0[2]), w1b = __bfloat1622float2(b0[3]);
    float2 w2a = __bfloat1622float2(b1[0]), w2b = __bfloat1622float2(b1[1]);
    float2 w3a = __bfloat1622float2(b1[2]), w3b = __bfloat1622float2(b1[3]);
    float4 out;
    out.x = (fmaf(w0a.x, t0.x, fmaf(w0a.y, t1.x, fmaf(w0b.x, t2.x, w0b.y * cur.x))) + cur.x) * INV_SQRT_5;
    out.y = (fmaf(w1a.x, t0.y, fmaf(w1a.y, t1.y, fmaf(w1b.x, t2.y, w1b.y * cur.y))) + cur.y) * INV_SQRT_5;
    out.z = (fmaf(w2a.x, t0.z, fmaf(w2a.y, t1.z, fmaf(w2b.x, t2.z, w2b.y * cur.z))) + cur.z) * INV_SQRT_5;
    out.w = (fmaf(w3a.x, t0.w, fmaf(w3a.y, t1.w, fmaf(w3b.x, t2.w, w3b.y * cur.w))) + cur.w) * INV_SQRT_5;
    return out;
}

// MEGA-FUSION 6: Global-layer dynamic k_sconv + v_sconv + Q/R/K clip + log-pos tau + V norm + KV store (BF16/FP8/Q4)!
// Replaces 5 sequential kernels per global visit (40 launches -> 8 launches!) with ONE parallel kernel!
// Grid = dim3(64, B), Block = 128 threads (4 warps).
template <int KV_FMT>
__global__ void __launch_bounds__(128)
mega_global_sconv_prep_store_kernel(
    float* __restrict__ qrgs,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ in_k,
    const float* __restrict__ in_v,
    const __nv_bfloat16* __restrict__ k_sconv_w,    // [4, KV_DIM]
    const __nv_bfloat16* __restrict__ v_sconv_w,    // [4, KV_DIM]
    const __nv_bfloat16* __restrict__ k_sconv_proj, // [32, HIDDEN]
    const __nv_bfloat16* __restrict__ v_sconv_proj, // [32, HIDDEN]
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    const __nv_bfloat16* __restrict__ q_clip_scale,
    const __nv_bfloat16* __restrict__ rel_clip_scale,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    __half* __restrict__ k_scale,
    __half* __restrict__ v_scale,
    int kv_cap, const int32_t* __restrict__ d_pos) {
    int kind_id = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    pdl_wait();
    pdl_trigger();
    int p = (*d_pos) + b;
    float ratio = fmaxf(float(p + 1) / float(LOG_SCALE_FLOOR), 1.0f);
    float tau = 1.0f + LOG_SCALE_ALPHA * logf(ratio);
    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;
    __shared__ float sm[4];
    __shared__ float s_dt[4];
    __shared__ float factor;

    if (kind_id < 24) {
        int h = kind_id;
        float* qp = qrgs + (size_t)b * QRGS_STRIDE + h * HEAD_DIM;
        float val = qp[tid] * __bfloat162float(q_clip_scale[h * HEAD_DIM + tid]);
        float sq = warp_sum(val * val);
        if (lane == 0) sm[warp] = sq;
        __syncthreads();
        if (tid == 0) factor = fminf(QK_CLIP / (sqrtf(sm[0] + sm[1] + sm[2] + sm[3]) + 1e-6f), 1.0f) * tau;
        __syncthreads();
        qp[tid] = val * factor;
    } else if (kind_id < 48) {
        if (tid >= D_REL) return;
        int h = kind_id - 24;
        float* rp = qrgs + (size_t)b * QRGS_STRIDE + Q_DIM + h * D_REL;
        float val = rp[tid] * __bfloat162float(rel_clip_scale[h * D_REL + tid]);
        float sq = val * val;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFu, sq, off);
        rp[tid] = val * fminf(REL_CLIP / (sqrtf(sq) + 1e-6f), 1.0f) * tau;
    } else if (kind_id < 56) {
        int h = kind_id - 48;
        // 4 warps compute the 4 dynamic taps dt[0..3] for KV head `h` in parallel!
        const uint4* wr = reinterpret_cast<const uint4*>(k_sconv_proj + (size_t)(h * 4 + warp) * HIDDEN);
        const float* x_in = in_k + (size_t)b * HIDDEN;
        float dacc = 0.0f;
        #pragma unroll
        for (int iter = 0; iter < 9; ++iter) {
            int v = lane + iter * 32; // 288 = 9 * 32 EXACT (288 * 8 = 2304)!
            uint4 w8 = __ldg(wr + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            float2 wf0 = __bfloat1622float2(wb[0]), wf1 = __bfloat1622float2(wb[1]);
            float2 wf2 = __bfloat1622float2(wb[2]), wf3 = __bfloat1622float2(wb[3]);
            const float4* xf = reinterpret_cast<const float4*>(x_in + (v << 3));
            float4 x0 = __ldg(xf), x1 = __ldg(xf + 1);
            dacc = fmaf(wf0.x, x0.x, dacc); dacc = fmaf(wf0.y, x0.y, dacc);
            dacc = fmaf(wf1.x, x0.z, dacc); dacc = fmaf(wf1.y, x0.w, dacc);
            dacc = fmaf(wf2.x, x1.x, dacc); dacc = fmaf(wf2.y, x1.y, dacc);
            dacc = fmaf(wf3.x, x1.z, dacc); dacc = fmaf(wf3.y, x1.w, dacc);
        }
        dacc = warp_sum(dacc);
        if (lane == 0) s_dt[warp] = dacc;
        __syncthreads();

        int c = h * HEAD_DIM + tid;
        float cur = k_proj[(size_t)b * KV_DIM + c];
        float h1 = (b >= 1) ? k_proj[(size_t)(b - 1) * KV_DIM + c] : ((p >= 1) ? k_ring[((p - 1) & 15) * KV_DIM + c] : 0.0f);
        float h2 = (b >= 2) ? k_proj[(size_t)(b - 2) * KV_DIM + c] : ((p >= 2) ? k_ring[((p - 2) & 15) * KV_DIM + c] : 0.0f);
        float h3 = (b >= 3) ? k_proj[(size_t)(b - 3) * KV_DIM + c] : ((p >= 3) ? k_ring[((p - 3) & 15) * KV_DIM + c] : 0.0f);
        k_ring[(p & 15) * KV_DIM + c] = cur;
        float acc = cur * (__bfloat162float(k_sconv_w[0 * KV_DIM + c]) + s_dt[0])
                  + h1  * (__bfloat162float(k_sconv_w[1 * KV_DIM + c]) + s_dt[1])
                  + h2  * (__bfloat162float(k_sconv_w[2 * KV_DIM + c]) + s_dt[2])
                  + h3  * (__bfloat162float(k_sconv_w[3 * KV_DIM + c]) + s_dt[3]);
        float val = (acc + cur) * INV_SQRT_9;
        float sq = warp_sum(val * val);
        if (lane == 0) sm[warp] = sq;
        __syncthreads();
        if (tid == 0) factor = fminf(QK_CLIP / (sqrtf(sm[0] + sm[1] + sm[2] + sm[3]) + 1e-6f), 1.0f);
        __syncthreads();
        store_kv_head_128<KV_FMT>(val * factor, p % kv_cap, h, tid, k_cache, k_scale, sm);
    } else {
        int h = kind_id - 56;
        const uint4* wr = reinterpret_cast<const uint4*>(v_sconv_proj + (size_t)(h * 4 + warp) * HIDDEN);
        const float* x_in = in_v + (size_t)b * HIDDEN;
        float dacc = 0.0f;
        #pragma unroll
        for (int iter = 0; iter < 9; ++iter) {
            int v = lane + iter * 32;
            uint4 w8 = __ldg(wr + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            float2 wf0 = __bfloat1622float2(wb[0]), wf1 = __bfloat1622float2(wb[1]);
            float2 wf2 = __bfloat1622float2(wb[2]), wf3 = __bfloat1622float2(wb[3]);
            const float4* xf = reinterpret_cast<const float4*>(x_in + (v << 3));
            float4 x0 = __ldg(xf), x1 = __ldg(xf + 1);
            dacc = fmaf(wf0.x, x0.x, dacc); dacc = fmaf(wf0.y, x0.y, dacc);
            dacc = fmaf(wf1.x, x0.z, dacc); dacc = fmaf(wf1.y, x0.w, dacc);
            dacc = fmaf(wf2.x, x1.x, dacc); dacc = fmaf(wf2.y, x1.y, dacc);
            dacc = fmaf(wf3.x, x1.z, dacc); dacc = fmaf(wf3.y, x1.w, dacc);
        }
        dacc = warp_sum(dacc);
        if (lane == 0) s_dt[warp] = dacc;
        __syncthreads();

        int c = h * HEAD_DIM + tid;
        float cur = v_proj[(size_t)b * KV_DIM + c];
        float h1 = (b >= 1) ? v_proj[(size_t)(b - 1) * KV_DIM + c] : ((p >= 1) ? v_ring[((p - 1) & 15) * KV_DIM + c] : 0.0f);
        float h2 = (b >= 2) ? v_proj[(size_t)(b - 2) * KV_DIM + c] : ((p >= 2) ? v_ring[((p - 2) & 15) * KV_DIM + c] : 0.0f);
        float h3 = (b >= 3) ? v_proj[(size_t)(b - 3) * KV_DIM + c] : ((p >= 3) ? v_ring[((p - 3) & 15) * KV_DIM + c] : 0.0f);
        v_ring[(p & 15) * KV_DIM + c] = cur;
        float acc = cur * (__bfloat162float(v_sconv_w[0 * KV_DIM + c]) + s_dt[0])
                  + h1  * (__bfloat162float(v_sconv_w[1 * KV_DIM + c]) + s_dt[1])
                  + h2  * (__bfloat162float(v_sconv_w[2 * KV_DIM + c]) + s_dt[2])
                  + h3  * (__bfloat162float(v_sconv_w[3 * KV_DIM + c]) + s_dt[3]);
        float val = (acc + cur) * INV_SQRT_9;
        float sq = warp_sum(val * val);
        if (lane == 0) sm[warp] = sq;
        __syncthreads();
        if (tid == 0) factor = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(HEAD_DIM) + RMS_EPS);
        __syncthreads();
        store_kv_head_128<KV_FMT>(val * factor, p % kv_cap, h, tid, v_cache, v_scale, sm);
    }
}

// MEGA-FUSION 2 (v2): PARALLEL across B tokens! Grid = dim3(64, B), Block = 128!
// Safe on 16-slot ring because b=0..B-1 ONLY reads prior slots pos0-3..pos0-1 from ring and reads
// intra-batch history from read-only k_proj/v_proj, while writing distinct slots (pos0+b)&15!
template <int KV_FMT>
__global__ void __launch_bounds__(128)
mega_local_sconv_prep_store_kernel(
    float* __restrict__ qrgs,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const __nv_bfloat16* __restrict__ k_sconv_w,
    const __nv_bfloat16* __restrict__ v_sconv_w,
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    const __nv_bfloat16* __restrict__ q_clip_scale,
    const __nv_bfloat16* __restrict__ rel_clip_scale,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    __half* __restrict__ k_scale,
    __half* __restrict__ v_scale,
    int kv_cap, const int32_t* __restrict__ d_pos) {
    int kind_id = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    pdl_wait();
    pdl_trigger();
    int pos0 = *d_pos;
    int p = pos0 + b;
    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;
    __shared__ float sm[4];
    __shared__ float factor;

    if (kind_id < 24) {
        int h = kind_id;
        float* qp = qrgs + (size_t)b * QRGS_STRIDE + h * HEAD_DIM;
        float val = qp[tid] * __bfloat162float(q_clip_scale[h * HEAD_DIM + tid]);
        float sq = warp_sum(val * val);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) factor = fminf(QK_CLIP / (sqrtf(sm[0] + sm[1] + sm[2] + sm[3]) + 1e-6f), 1.0f);
        __syncthreads();
        qp[tid] = val * factor;
    } else if (kind_id < 48) {
        if (tid >= D_REL) return;
        int h = kind_id - 24;
        float* rp = qrgs + (size_t)b * QRGS_STRIDE + Q_DIM + h * D_REL;
        float val = rp[tid] * __bfloat162float(rel_clip_scale[h * D_REL + tid]);
        float sq = val * val;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFu, sq, off);
        rp[tid] = val * fminf(REL_CLIP / (sqrtf(sq) + 1e-6f), 1.0f);
    } else if (kind_id < 56) {
        int h = kind_id - 48;
        int c = h * HEAD_DIM + tid;
        float cur = k_proj[(size_t)b * KV_DIM + c];
        float t2 = (b >= 1) ? k_proj[(size_t)(b - 1) * KV_DIM + c] : ((p >= 1) ? k_ring[((p - 1) & 15) * KV_DIM + c] : 0.0f);
        float t1 = (b >= 2) ? k_proj[(size_t)(b - 2) * KV_DIM + c] : ((p >= 2) ? k_ring[((p - 2) & 15) * KV_DIM + c] : 0.0f);
        float t0 = (b >= 3) ? k_proj[(size_t)(b - 3) * KV_DIM + c] : ((p >= 3) ? k_ring[((p - 3) & 15) * KV_DIM + c] : 0.0f);
        k_ring[(p & 15) * KV_DIM + c] = cur;
        float val = (__bfloat162float(k_sconv_w[c * 4 + 0]) * t0
                   + __bfloat162float(k_sconv_w[c * 4 + 1]) * t1
                   + __bfloat162float(k_sconv_w[c * 4 + 2]) * t2
                   + __bfloat162float(k_sconv_w[c * 4 + 3]) * cur + cur) * INV_SQRT_5;
        float sq = warp_sum(val * val);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) factor = fminf(QK_CLIP / (sqrtf(sm[0] + sm[1] + sm[2] + sm[3]) + 1e-6f), 1.0f);
        __syncthreads();
        store_kv_head_128<KV_FMT>(val * factor, p % kv_cap, h, tid, k_cache, k_scale, sm);
    } else {
        int h = kind_id - 56;
        int c = h * HEAD_DIM + tid;
        float cur = v_proj[(size_t)b * KV_DIM + c];
        float t2 = (b >= 1) ? v_proj[(size_t)(b - 1) * KV_DIM + c] : ((p >= 1) ? v_ring[((p - 1) & 15) * KV_DIM + c] : 0.0f);
        float t1 = (b >= 2) ? v_proj[(size_t)(b - 2) * KV_DIM + c] : ((p >= 2) ? v_ring[((p - 2) & 15) * KV_DIM + c] : 0.0f);
        float t0 = (b >= 3) ? v_proj[(size_t)(b - 3) * KV_DIM + c] : ((p >= 3) ? v_ring[((p - 3) & 15) * KV_DIM + c] : 0.0f);
        v_ring[(p & 15) * KV_DIM + c] = cur;
        float val = (__bfloat162float(v_sconv_w[c * 4 + 0]) * t0
                   + __bfloat162float(v_sconv_w[c * 4 + 1]) * t1
                   + __bfloat162float(v_sconv_w[c * 4 + 2]) * t2
                   + __bfloat162float(v_sconv_w[c * 4 + 3]) * cur + cur) * INV_SQRT_5;
        float sq = warp_sum(val * val);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) factor = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(HEAD_DIM) + RMS_EPS);
        __syncthreads();
        store_kv_head_128<KV_FMT>(val * factor, p % kv_cap, h, tid, v_cache, v_scale, sm);
    }
}

// Runtime-gated directional ablation (adapted from satellitedown/inkling-2-mini-abliterated-ingine, Apache-2.0):
// y <- y - w * max(r . y - offset, floor) * r   if (!abl_d || abl_d . y > threshold)
__device__ __forceinline__ float4 apply_ablation_576(
    float4 y,
    const float* __restrict__ abl_r,
    const float* __restrict__ abl_d,
    const float* __restrict__ abl_p,
    int c4, int lane, int warp,
    float* sm_r, float* sm_d, float* s_coeff) {
    if (!abl_r) return y;
    float4 rv = *reinterpret_cast<const float4*>(abl_r + c4);
    float dr = warp_sum(f4_dot(y, rv));
    if (lane == 0) sm_r[warp] = dr;
    if (abl_d) {
        float4 dv = *reinterpret_cast<const float4*>(abl_d + c4);
        float dd = warp_sum(f4_dot(y, dv));
        if (lane == 0) sm_d[warp] = dd;
    }
    __syncthreads();
    if (warp == 0) {
        float tot_r = warp_sum((lane < 18) ? sm_r[lane] : 0.0f);
        float tot_d = abl_d ? warp_sum((lane < 18) ? sm_d[lane] : 0.0f) : 0.0f;
        if (lane == 0) {
            float4 ap = __ldg(reinterpret_cast<const float4*>(abl_p));
            *s_coeff = (!abl_d || tot_d > ap.w) ? (ap.x * fmaxf(tot_r - ap.y, ap.z)) : 0.0f;
        }
    }
    __syncthreads();
    float k = *s_coeff;
    return make_float4(y.x - k * rv.x, y.y - k * rv.y, y.z - k * rv.z, y.w - k * rv.w);
}

// MEGA-FUSION 3 (v4): 576-thread vectorized float4 + full PDL-overlapped prefetch!
// Preloads sconv_w, ring history, hidden/partial_prev, blocks[] + depth-attn dots, and mlp_norm_w
// BEFORE pdl_wait_fenced(0u) so almost the entire kernel latency hides behind w_o's tail!
__global__ void __launch_bounds__(576)
mega_attn_post_mlp_in_kernel(
    const float* __restrict__ o_proj,
    const __nv_bfloat16* __restrict__ attn_sconv_w,
    float* __restrict__ attn_ring,
    const float* __restrict__ hidden,
    const float* __restrict__ partial_prev,
    float* __restrict__ blocks,
    int block_count_before,
    bool is_boundary,
    float* __restrict__ residual_out,
    const float* __restrict__ mlp_query,
    const __nv_bfloat16* __restrict__ mlp_norm_w,
    float* __restrict__ mlp_out,
    __half* __restrict__ mlp_out_h,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ abl_r,
    const float* __restrict__ abl_d,
    const float* __restrict__ abl_p) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..575
    int lane = tid & 31;
    int warp = tid >> 5;   // 0..17
    int c4 = tid << 2;     // 0, 4, ..., 2300
    int p = (*d_pos) + b;
    int n_blocks = block_count_before + (is_boundary ? 1 : 0);
    int n_cand = n_blocks + 1;

    __shared__ float sm[18];
    __shared__ float sm_abl[18];
    __shared__ float partials[18][8];
    __shared__ float weights[8];
    __shared__ float inv_rms;

    // --- PRE-WAIT PREFETCH (all predecessor-independent!) ---
    const uint4* sw = reinterpret_cast<const uint4*>(attn_sconv_w + c4 * 4);
    uint4 sw0 = __ldg(sw), sw1 = __ldg(sw + 1);
    float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 rt2 = (b < 1 && p >= 1) ? *reinterpret_cast<const float4*>(attn_ring + (size_t)((p - 1) & 15) * HIDDEN + c4) : z4;
    float4 rt1 = (b < 2 && p >= 2) ? *reinterpret_cast<const float4*>(attn_ring + (size_t)((p - 2) & 15) * HIDDEN + c4) : z4;
    float4 rt0 = (b < 3 && p >= 3) ? *reinterpret_cast<const float4*>(attn_ring + (size_t)((p - 3) & 15) * HIDDEN + c4) : z4;

    float* blk_b = blocks + (size_t)b * 4 * HIDDEN;
    float4 hv_or_pp = is_boundary
        ? *reinterpret_cast<const float4*>(partial_prev + (size_t)b * HIDDEN + c4)
        : *reinterpret_cast<const float4*>(hidden + (size_t)b * HIDDEN + c4);
    if (is_boundary) {
        *reinterpret_cast<float4*>(blk_b + (size_t)block_count_before * HIDDEN + c4) = hv_or_pp;
    }

    float4 qv = *reinterpret_cast<const float4*>(mlp_query + c4);
    float4 r_blk[4];
    for (int c = 0; c < n_blocks; ++c) {
        r_blk[c] = (is_boundary && c == block_count_before)
            ? hv_or_pp
            : *reinterpret_cast<const float4*>(blk_b + (size_t)c * HIDDEN + c4);
        float d = warp_sum(f4_dot(qv, r_blk[c]));
        if (lane == 0) partials[warp][c] = d;
    }
    uint2 nw4 = mlp_norm_w ? __ldg(reinterpret_cast<const uint2*>(mlp_norm_w + c4)) : make_uint2(0, 0);

    // --- PDL WAIT FOR w_o ---
    pdl_wait_fenced(0u);
    pdl_trigger();

    // 1. Vectorized attn_sconv + optional runtime-gated ablation + residual -> r_mp in registers!
    float4 cur = ld_dep_f4(o_proj + (size_t)b * HIDDEN + c4);
    float4 t2 = (b >= 1) ? ld_dep_f4(o_proj + (size_t)(b - 1) * HIDDEN + c4) : rt2;
    float4 t1 = (b >= 2) ? ld_dep_f4(o_proj + (size_t)(b - 2) * HIDDEN + c4) : rt1;
    float4 t0 = (b >= 3) ? ld_dep_f4(o_proj + (size_t)(b - 3) * HIDDEN + c4) : rt0;
    *reinterpret_cast<float4*>(attn_ring + (size_t)(p & 15) * HIDDEN + c4) = cur;
    float4 ao = sconv_eval_f4(t0, t1, t2, cur, sw0, sw1);
    ao = apply_ablation_576(ao, abl_r, abl_d, abl_p, c4, lane, warp, sm, sm_abl, &inv_rms);
    float4 rv = is_boundary
        ? ao
        : make_float4(hv_or_pp.x + ao.x, hv_or_pp.y + ao.y, hv_or_pp.z + ao.z, hv_or_pp.w + ao.w);
    *reinterpret_cast<float4*>(residual_out + (size_t)b * HIDDEN + c4) = rv;

    float sum_sq = warp_sum(f4_dot(rv, rv));
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 18) ? sm[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    float ir = inv_rms;
    float4 r_mp = make_float4(rv.x * ir, rv.y * ir, rv.z * ir, rv.w * ir);

    // 2. Final depth attention candidate (r_mp) + softmax
    {
        float d = warp_sum(f4_dot(qv, r_mp));
        if (lane == 0) partials[warp][n_blocks] = d;
    }
    __syncthreads();
    if (warp == 0) {
        float logits[8];
        float mx = -1e30f;
        for (int c = 0; c < n_cand; ++c) {
            float dot = warp_sum((lane < 18) ? partials[lane][c] : 0.0f);
            if (lane == 0) {
                logits[c] = dot * INV_SQRT_HIDDEN;
                mx = fmaxf(mx, logits[c]);
            }
        }
        if (lane == 0) {
            float den = 0.0f;
            for (int c = 0; c < n_cand; ++c) { weights[c] = expf(logits[c] - mx); den += weights[c]; }
            float inv_d = 1.0f / den;
            for (int c = 0; c < n_cand; ++c) weights[c] *= inv_d;
        }
    }
    __syncthreads();

    // 3. Weighted sum ENTIRELY IN REGISTERS + optional mlp_norm (+ half!)
    float wm = weights[n_blocks];
    float4 v = make_float4(wm * r_mp.x, wm * r_mp.y, wm * r_mp.z, wm * r_mp.w);
    for (int c = 0; c < n_blocks; ++c) {
        float wc = weights[c];
        v.x = fmaf(wc, r_blk[c].x, v.x);
        v.y = fmaf(wc, r_blk[c].y, v.y);
        v.z = fmaf(wc, r_blk[c].z, v.z);
        v.w = fmaf(wc, r_blk[c].w, v.w);
    }

    float* mo = mlp_out + (size_t)b * HIDDEN + c4;
    __half* moh = mlp_out_h ? (mlp_out_h + (size_t)b * HIDDEN + c4) : nullptr;
    if (mlp_norm_w) {
        float n_sq = warp_sum(f4_dot(v, v));
        if (lane == 0) sm[warp] = n_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum((lane < 18) ? sm[lane] : 0.0f);
            if (lane == 0) inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
        }
        __syncthreads();
        float s2 = inv_rms;
        const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nw4);
        float2 nf0 = __bfloat1622float2(nb[0]), nf1 = __bfloat1622float2(nb[1]);
        v.x = v.x * s2 * nf0.x;
        v.y = v.y * s2 * nf0.y;
        v.z = v.z * s2 * nf1.x;
        v.w = v.w * s2 * nf1.y;
        store_f4_and_h4(v, mo, moh);
    } else {
        *reinterpret_cast<float4*>(mo) = v;
    }
}

// MEGA-FUSION 4 (v4): 576-thread vectorized float4 + PDL prefetch!
__global__ void __launch_bounds__(576)
mega_mlp_post_res_kernel(
    const float* __restrict__ moe_down_or_slots,
    bool moe_is_slotted,
    const __nv_bfloat16* __restrict__ mlp_sconv_w,
    float* __restrict__ mlp_ring,
    const float* __restrict__ residual,
    float* __restrict__ hidden_out,
    float* __restrict__ loopcd_save_out,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ abl_r,
    const float* __restrict__ abl_d,
    const float* __restrict__ abl_p) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int c4 = tid << 2;
    int p = (*d_pos) + b;

    const uint4* sw = reinterpret_cast<const uint4*>(mlp_sconv_w + c4 * 4);
    uint4 sw0 = __ldg(sw), sw1 = __ldg(sw + 1);
    float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 rt2 = (b < 1 && p >= 1) ? *reinterpret_cast<const float4*>(mlp_ring + (size_t)((p - 1) & 15) * HIDDEN + c4) : z4;
    float4 rt1 = (b < 2 && p >= 2) ? *reinterpret_cast<const float4*>(mlp_ring + (size_t)((p - 2) & 15) * HIDDEN + c4) : z4;
    float4 rt0 = (b < 3 && p >= 3) ? *reinterpret_cast<const float4*>(mlp_ring + (size_t)((p - 3) & 15) * HIDDEN + c4) : z4;
    float4 res = *reinterpret_cast<const float4*>(residual + (size_t)b * HIDDEN + c4);

    pdl_wait_fenced(0u);
    pdl_trigger();
    __shared__ float sm_r[18];
    __shared__ float sm_d[18];
    __shared__ float s_coeff;
    float4 cur = load_moe_f4_dep(moe_down_or_slots, b, c4, moe_is_slotted);
    float4 t2 = (b >= 1) ? load_moe_f4_dep(moe_down_or_slots, b - 1, c4, moe_is_slotted) : rt2;
    float4 t1 = (b >= 2) ? load_moe_f4_dep(moe_down_or_slots, b - 2, c4, moe_is_slotted) : rt1;
    float4 t0 = (b >= 3) ? load_moe_f4_dep(moe_down_or_slots, b - 3, c4, moe_is_slotted) : rt0;
    *reinterpret_cast<float4*>(mlp_ring + (size_t)(p & 15) * HIDDEN + c4) = cur;
    float4 ff = sconv_eval_f4(t0, t1, t2, cur, sw0, sw1);
    ff = apply_ablation_576(ff, abl_r, abl_d, abl_p, c4, lane, warp, sm_r, sm_d, &s_coeff);
    float4 hv = make_float4(res.x + ff.x, res.y + ff.y, res.z + ff.z, res.w + ff.w);
    *reinterpret_cast<float4*>(hidden_out + (size_t)b * HIDDEN + c4) = hv;
    if (loopcd_save_out) {
        *reinterpret_cast<float4*>(loopcd_save_out + (size_t)b * HIDDEN + c4) = hv;
    }
}

// LoopCD-Hidden (arXiv:2610.02185 Eq. 2) in-place update for batched prefill:
//   h' = h_R + omega * (h_R - h_ref), bit-exact FP32 fmaf matching decode kernel.
__global__ void __launch_bounds__(576)
loopcd_hidden_apply_kernel(
    float* __restrict__ hidden,
    const float* __restrict__ ref_hidden,
    float omega) {
    int b = blockIdx.x;
    int c4 = threadIdx.x << 2;
    size_t off = (size_t)b * HIDDEN + c4;
    float4 hv = *reinterpret_cast<const float4*>(hidden + off);
    float4 rv = *reinterpret_cast<const float4*>(ref_hidden + off);
    hv.x = fmaf(omega, hv.x - rv.x, hv.x);
    hv.y = fmaf(omega, hv.y - rv.y, hv.y);
    hv.z = fmaf(omega, hv.z - rv.z, hv.z);
    hv.w = fmaf(omega, hv.w - rv.w, hv.w);
    *reinterpret_cast<float4*>(hidden + off) = hv;
}

// ============================================================================
// Multi-SM Batched NVFP4 Cross-Pass Controller (32-108 SMs, weight-shared across B!)
// ============================================================================

__global__ void __launch_bounds__(256)
ctrl_prep_cat_h_batched_kernel(
    MutPtr3 xs,
    const float* __restrict__ saved,
    const float* __restrict__ prior_last,
    Ptr3 cp_queries,
    float* __restrict__ out_msg,     // [n_streams, B, HIDDEN]
    __half* __restrict__ out_cat_h,  // [n_streams, B, 2*HIDDEN]
    int B) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const float* q = cp_queries.p[s];
    const float* sv = saved + (size_t)b * HIDDEN;
    const float* pl = prior_last + (size_t)b * HIDDEN;
    const float* xb = xs.p[s] + (size_t)b * HIDDEN;

    float d0 = 0.0f, d1 = 0.0f, xsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float qv = q[d];
        d0 = fmaf(qv, sv[d], d0);
        d1 = fmaf(qv, pl[d], d1);
        float xv = xb[d];
        xsq = fmaf(xv, xv, xsq);
    }
    d0 = warp_sum(d0); d1 = warp_sum(d1); xsq = warp_sum(xsq);
    __shared__ float sm0[8], sm1[8], smx[8];
    if (lane == 0) { sm0[warp] = d0; sm1[warp] = d1; smx[warp] = xsq; }
    __syncthreads();

    __shared__ float w0, w1, inv_x;
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f, tx = 0.0f;
        for (int i = 0; i < 8; ++i) { t0 += sm0[i]; t1 += sm1[i]; tx += smx[i]; }
        float l0 = t0 * INV_SQRT_HIDDEN, l1 = t1 * INV_SQRT_HIDDEN;
        float mx = fmaxf(l0, l1);
        float e0 = expf(l0 - mx), e1 = expf(l1 - mx);
        float inv = 1.0f / (e0 + e1);
        w0 = e0 * inv; w1 = e1 * inv;
        inv_x = rsqrtf(tx / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();

    float ww0 = w0, ww1 = w1, ix = inv_x;
    float* msg_b = out_msg + ((size_t)s * B + b) * HIDDEN;
    __half* cat_b = out_cat_h + ((size_t)s * B + b) * (2 * HIDDEN);

    float msq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float mv = ww0 * sv[d] + ww1 * pl[d];
        msg_b[d] = mv;
        cat_b[d] = __float2half(xb[d] * ix);
        msq = fmaf(mv, mv, msq);
    }
    msq = warp_sum(msq);
    if (lane == 0) sm0[warp] = msq;
    __syncthreads();
    __shared__ float inv_m;
    if (tid == 0) {
        float tm = 0.0f;
        for (int i = 0; i < 8; ++i) tm += sm0[i];
        inv_m = rsqrtf(tm / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    float im = inv_m;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        cat_b[HIDDEN + d] = __float2half(msg_b[d] * im);
    }
}

// Grid: dim3(32, n_streams), Block: 32 (2 half-warps = 2 rows/CTA, 18 exact iters, weight-shared across B!)
template <int B_CONST>
__global__ void __launch_bounds__(32)
ctrl_down_nvfp4_batched_kernel(
    CtrlNVFP4Ptr3 cws,
    const __half* __restrict__ cat_h, // [n_streams, B, 4608]
    __half* __restrict__ out_d_h) {   // [n_streams, B, 64]
    int s = blockIdx.y;
    int sub = threadIdx.x >> 4;  // 0 or 1
    int lane = threadIdx.x & 15; // 0..15
    int row = blockIdx.x * 2 + sub;

    constexpr int K = 2 * HIDDEN;
    constexpr int D_NBLK = K >> 4; // 288 = 18 * 16 EXACT!
    const uint2* wr = reinterpret_cast<const uint2*>(cws.down_d[s] + (size_t)row * (K >> 1));
    const uint8_t* sr = cws.down_s[s] + (size_t)row * D_NBLK;

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 18; ++iter) {
        int blk = lane + iter * 16;
        uint2 w8 = __ldg(wr + blk);
        float sc = cvt_e4m3_to_float(__ldg(sr + blk));
        __half2 wh[8];
        cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
        cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
        int koff = blk << 4;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            const uint4* x4 = reinterpret_cast<const uint4*>(cat_h + ((size_t)s * B_CONST + b) * K + koff);
            uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 p0 = __hmul2(wh[0], xb0[0]), p1 = __hmul2(wh[1], xb0[1]);
            p0 = __hfma2(wh[2], xb0[2], p0); p1 = __hfma2(wh[3], xb0[3], p1);
            p0 = __hfma2(wh[4], xb1[0], p0); p1 = __hfma2(wh[5], xb1[1], p1);
            p0 = __hfma2(wh[6], xb1[2], p0); p1 = __hfma2(wh[7], xb1[3], p1);
            float2 pf = __half22float2(__hadd2(p0, p1));
            acc[b] = fmaf(pf.x + pf.y, sc, acc[b]);
        }
    }
    float dgs = cws.down_gs[s];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float val = half_warp_sum(acc[b]) * dgs;
        if (lane == 0) out_d_h[((size_t)s * B_CONST + b) * GATE_RANK + row] = __float2half(val);
    }
}

// Grid: dim3(36, n_streams), Block: 256 (64 rows/CTA, 4 threads/row = 1 single uint2 load shared across B!)
template <int B_CONST>
__global__ void __launch_bounds__(256)
ctrl_up_merge_nvfp4_batched_kernel(
    CtrlNVFP4Ptr3 cws,
    MutPtr3 xs,
    const float* __restrict__ msg,
    const __half* __restrict__ d_h,
    MutPtr3 outs) {
    int s = blockIdx.y;
    int tid = threadIdx.x;
    __shared__ __half s_d[B_CONST][GATE_RANK];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        if (tid < GATE_RANK) s_d[b][tid] = d_h[((size_t)s * B_CONST + b) * GATE_RANK + tid];
    }
    __syncthreads();

    int row_in_blk = tid >> 2; // 0..63
    int sub = tid & 3;         // 0..3
    int row = blockIdx.x * 64 + row_in_blk;
    if (row >= HIDDEN) return;

    uint2 fw8 = __ldg(reinterpret_cast<const uint2*>(cws.forget_d[s] + (size_t)row * 32) + sub);
    uint2 gw8 = __ldg(reinterpret_cast<const uint2*>(cws.gain_d[s]   + (size_t)row * 32) + sub);
    float fsc = cvt_e4m3_to_float(__ldg(cws.forget_s[s] + (size_t)row * 4 + sub)) * cws.forget_gs[s];
    float gsc = cvt_e4m3_to_float(__ldg(cws.gain_s[s]   + (size_t)row * 4 + sub)) * cws.gain_gs[s];

    __half2 fh[8], gh[8];
    cvt_e2m1x8_to_half2x4(fw8.x, fh[0], fh[1], fh[2], fh[3]);
    cvt_e2m1x8_to_half2x4(fw8.y, fh[4], fh[5], fh[6], fh[7]);
    cvt_e2m1x8_to_half2x4(gw8.x, gh[0], gh[1], gh[2], gh[3]);
    cvt_e2m1x8_to_half2x4(gw8.y, gh[4], gh[5], gh[6], gh[7]);

    int koff = sub << 4;
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        const __half2* dh = reinterpret_cast<const __half2*>(&s_d[b][koff]);
        __half2 pf0 = __hmul2(fh[0], dh[0]), pf1 = __hmul2(fh[1], dh[1]);
        __half2 pg0 = __hmul2(gh[0], dh[0]), pg1 = __hmul2(gh[1], dh[1]);
        pf0 = __hfma2(fh[2], dh[2], pf0); pf1 = __hfma2(fh[3], dh[3], pf1);
        pg0 = __hfma2(gh[2], dh[2], pg0); pg1 = __hfma2(gh[3], dh[3], pg1);
        pf0 = __hfma2(fh[4], dh[4], pf0); pf1 = __hfma2(fh[5], dh[5], pf1);
        pg0 = __hfma2(gh[4], dh[4], pg0); pg1 = __hfma2(gh[5], dh[5], pg1);
        pf0 = __hfma2(fh[6], dh[6], pf0); pf1 = __hfma2(fh[7], dh[7], pf1);
        pg0 = __hfma2(gh[6], dh[6], pg0); pg1 = __hfma2(gh[7], dh[7], pg1);
        float2 ff = __half22float2(__hadd2(pf0, pf1));
        float2 gg = __half22float2(__hadd2(pg0, pg1));
        float af = (ff.x + ff.y) * fsc;
        float ag = (gg.x + gg.y) * gsc;
        af += __shfl_xor_sync(0xffffffffu, af, 1);
        af += __shfl_xor_sync(0xffffffffu, af, 2);
        ag += __shfl_xor_sync(0xffffffffu, ag, 1);
        ag += __shfl_xor_sync(0xffffffffu, ag, 2);
        if (sub == 0) {
            float xv = xs.p[s][(size_t)b * HIDDEN + row];
            float mv = msg[((size_t)s * B_CONST + b) * HIDDEN + row];
            outs.p[s][(size_t)b * HIDDEN + row] = (1.0f - fast_tanh(af)) * xv + fast_tanh(ag) * mv;
        }
    }
}

// ============================================================================
// MEGA-FUSION 5 (v2): 576-thread (18-warp) VECTORIZED float4 REGISTER-CACHED!
// Fuses mlp_post_res(vi-1) + pre_tap + next attn_in_depth_norm(vi) (+ post_tap)!
// ZERO SMEM arrays, loads blocks[] ONCE into registers, 4x fewer LDG/STG!
// Grid: dim3(B, n_out), Block: 576 threads.
// ============================================================================
__global__ void __launch_bounds__(576)
mega_mlp_post_next_depth_norm_kernel(
    const float* __restrict__ moe_down_or_slots,
    bool moe_is_slotted,
    const __nv_bfloat16* __restrict__ prev_mlp_sconv_w,
    float* __restrict__ prev_mlp_ring,
    const float* __restrict__ residual,
    float* __restrict__ hidden_out,
    float* __restrict__ pre_tap_out,
    float* __restrict__ post_tap_out,
    float* __restrict__ partial_out,
    const float* __restrict__ blocks,
    int n_blocks,
    const float* __restrict__ queries,
    BF16Ptr3 norms,
    MutPtr3 outs,
    HalfPtr3 outs_h,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ abl_r,
    const float* __restrict__ abl_d,
    const float* __restrict__ abl_p,
    const float* __restrict__ loopcd_h1,
    const float* __restrict__ loopcd_h2,
    const LoopCDConfig* __restrict__ loopcd_cfg) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x; // 0..575
    int lane = tid & 31;
    int warp = tid >> 5;   // 0..17
    int c4 = tid << 2;     // 0, 4, ..., 2300

    __shared__ float sm[18];
    __shared__ float sm_abl[18];
    __shared__ float partials[18][8];
    __shared__ float weights[8];
    __shared__ float inv_rms;

    // --- PRE-WAIT PREFETCH (all predecessor-independent!) ---
    int p = (*d_pos) + b;
    const uint4* sw = reinterpret_cast<const uint4*>(prev_mlp_sconv_w + c4 * 4);
    uint4 sw0 = __ldg(sw), sw1 = __ldg(sw + 1);
    float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 rt2 = (b < 1 && p >= 1) ? *reinterpret_cast<const float4*>(prev_mlp_ring + (size_t)((p - 1) & 15) * HIDDEN + c4) : z4;
    float4 rt1 = (b < 2 && p >= 2) ? *reinterpret_cast<const float4*>(prev_mlp_ring + (size_t)((p - 2) & 15) * HIDDEN + c4) : z4;
    float4 rt0 = (b < 3 && p >= 3) ? *reinterpret_cast<const float4*>(prev_mlp_ring + (size_t)((p - 3) & 15) * HIDDEN + c4) : z4;
    float4 res = *reinterpret_cast<const float4*>(residual + (size_t)b * HIDDEN + c4);
    float4 qv = *reinterpret_cast<const float4*>(queries + (size_t)s * HIDDEN + c4);
    const float* blk_b = blocks + (size_t)b * 4 * HIDDEN;
    int n_cand = n_blocks + 1;
    float4 r_blk[4];
    for (int c = 0; c < n_blocks; ++c) {
        r_blk[c] = *reinterpret_cast<const float4*>(blk_b + (size_t)c * HIDDEN + c4);
        float d = warp_sum(f4_dot(qv, r_blk[c]));
        if (lane == 0) partials[warp][c] = d;
    }
    const __nv_bfloat16* nw = norms.p[s];
    uint2 nw4 = nw ? __ldg(reinterpret_cast<const uint2*>(nw + c4)) : make_uint2(0, 0);

    // --- PDL WAIT FOR moe_down ---
    pdl_wait_fenced(0u);
    pdl_trigger();

    // 1. Vectorized mlp_sconv (with deterministic 8-slot MoE sum when B>1!) + optional ablation + residual add -> hv in regs!
    float4 cur = load_moe_f4_dep(moe_down_or_slots, b, c4, moe_is_slotted);
    float4 t2 = (b >= 1) ? load_moe_f4_dep(moe_down_or_slots, b - 1, c4, moe_is_slotted) : rt2;
    float4 t1 = (b >= 2) ? load_moe_f4_dep(moe_down_or_slots, b - 2, c4, moe_is_slotted) : rt1;
    float4 t0 = (b >= 3) ? load_moe_f4_dep(moe_down_or_slots, b - 3, c4, moe_is_slotted) : rt0;
    if (s == 0) {
        *reinterpret_cast<float4*>(prev_mlp_ring + (size_t)(p & 15) * HIDDEN + c4) = cur;
    }
    float4 ff = sconv_eval_f4(t0, t1, t2, cur, sw0, sw1);
    ff = apply_ablation_576(ff, abl_r, abl_d, abl_p, c4, lane, warp, sm, sm_abl, &inv_rms);
    float4 hv = make_float4(res.x + ff.x, res.y + ff.y, res.z + ff.z, res.w + ff.w);
    // Optional LoopCD-Hidden (arXiv:2610.02185 Eq. 2) right at the Loop -> Coda boundary (vi == 42):
    if (loopcd_cfg) {
        float omega = loopcd_cfg->omega;
        if (omega != 0.0f) {
            const float* ref_buf = (loopcd_cfg->ref_pass == 2) ? loopcd_h2 : loopcd_h1;
            float4 rv = *reinterpret_cast<const float4*>(ref_buf + (size_t)b * HIDDEN + c4);
            hv.x = fmaf(omega, hv.x - rv.x, hv.x);
            hv.y = fmaf(omega, hv.y - rv.y, hv.y);
            hv.z = fmaf(omega, hv.z - rv.z, hv.z);
            hv.w = fmaf(omega, hv.w - rv.w, hv.w);
        }
    }
    if (s == 0) {
        if (hidden_out)  *reinterpret_cast<float4*>(hidden_out  + (size_t)b * HIDDEN + c4) = hv;
        if (pre_tap_out) *reinterpret_cast<float4*>(pre_tap_out + (size_t)b * HIDDEN + c4) = hv;
    }

    float sum_sq = warp_sum(f4_dot(hv, hv));
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 18) ? sm[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();

    float ir = inv_rms;
    float4 r_part = make_float4(hv.x * ir, hv.y * ir, hv.z * ir, hv.w * ir);
    if (s == 0 && partial_out) {
        *reinterpret_cast<float4*>(partial_out + (size_t)b * HIDDEN + c4) = r_part;
    }

    // 2. Depth attention: partial candidate dot (blocks[0..n_blocks-1] already computed before pdl_wait!)
    {
        float d = warp_sum(f4_dot(qv, r_part));
        if (lane == 0) partials[warp][n_blocks] = d;
    }
    __syncthreads();
    if (warp == 0) {
        float logits[8];
        float mx = -1e30f;
        for (int c = 0; c < n_cand; ++c) {
            float dot = warp_sum((lane < 18) ? partials[lane][c] : 0.0f);
            if (lane == 0) {
                logits[c] = dot * INV_SQRT_HIDDEN;
                mx = fmaxf(mx, logits[c]);
            }
        }
        if (lane == 0) {
            float den = 0.0f;
            for (int c = 0; c < n_cand; ++c) { weights[c] = expf(logits[c] - mx); den += weights[c]; }
            float inv_d = 1.0f / den;
            for (int c = 0; c < n_cand; ++c) weights[c] *= inv_d;
        }
    }
    __syncthreads();

    // 3. Weighted sum ENTIRELY IN REGISTERS + optional RMSNorm (+ half + post_tap!)
    float wp = weights[n_blocks];
    float4 v = make_float4(wp * r_part.x, wp * r_part.y, wp * r_part.z, wp * r_part.w);
    for (int c = 0; c < n_blocks; ++c) {
        float wc = weights[c];
        v.x = fmaf(wc, r_blk[c].x, v.x);
        v.y = fmaf(wc, r_blk[c].y, v.y);
        v.z = fmaf(wc, r_blk[c].z, v.z);
        v.w = fmaf(wc, r_blk[c].w, v.w);
    }

    float* ob = outs.p[s] + (size_t)b * HIDDEN + c4;
    __half* oh = outs_h.p[s] ? (outs_h.p[s] + (size_t)b * HIDDEN + c4) : nullptr;
    float* post_b = (s == 0 && post_tap_out) ? (post_tap_out + (size_t)b * HIDDEN + c4) : nullptr;
    if (nw) {
        float n_sq = warp_sum(f4_dot(v, v));
        if (lane == 0) sm[warp] = n_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum((lane < 18) ? sm[lane] : 0.0f);
            if (lane == 0) inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
        }
        __syncthreads();
        float s2 = inv_rms;
        const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nw4);
        float2 nf0 = __bfloat1622float2(nb[0]), nf1 = __bfloat1622float2(nb[1]);
        v.x = v.x * s2 * nf0.x;
        v.y = v.y * s2 * nf0.y;
        v.z = v.z * s2 * nf1.x;
        v.w = v.w * s2 * nf1.y;
    }
    store_f4_and_h4(v, ob, oh);
    if (post_b) *reinterpret_cast<float4*>(post_b) = v;
}

__global__ void vec_add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void copy_block_kernel(const float* __restrict__ src, float* __restrict__ blocks, int max_blocks, int slot_idx, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * HIDDEN;
    if (i < total) {
        int b = i / HIDDEN;
        int d = i % HIDDEN;
        blocks[((size_t)b * max_blocks + slot_idx) * HIDDEN + d] = src[i];
    }
}

__global__ void extract_block_kernel(const float* __restrict__ blocks, int max_blocks, int slot_idx, float* __restrict__ dst, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * HIDDEN;
    if (i < total) {
        int b = i / HIDDEN;
        int d = i % HIDDEN;
        dst[i] = blocks[((size_t)b * max_blocks + slot_idx) * HIDDEN + d];
    }
}

} // namespace

void launch_embed_norm(
    const __nv_bfloat16* embed, const __nv_bfloat16* embed_norm,
    const int32_t* tokens, float* out, int B, cudaStream_t stream) {
    embed_norm_kernel<<<B, 256, 0, stream>>>(embed, embed_norm, tokens, out);
}

void launch_rmsnorm(
    const float* x, const __nv_bfloat16* weight, float* out,
    int B, int width, int group_size, float eps, cudaStream_t stream) {
    int groups = B * (width / group_size);
    int threads = (group_size >= 256) ? 256 : 128;
    rmsnorm_kernel<<<groups, threads, 0, stream>>>(x, weight, out, width, group_size, eps);
}

void launch_depth_attn(
    const float* blocks, int max_blocks, int n_blocks, const float* partial,
    const float* query, int q_idx, float* out, int B, cudaStream_t stream) {
    depth_attn_kernel<<<B, 256, 0, stream>>>(
        blocks, max_blocks, n_blocks, partial, query + (size_t)q_idx * HIDDEN, out);
}

void launch_fused_depth_norm(
    const float* hidden, float* partial_out, const float* blocks, int n_blocks,
    const float* queries, const __nv_bfloat16* norm0, const __nv_bfloat16* norm1, const __nv_bfloat16* norm2,
    float* out0, float* out1, float* out2, __half* out_h0, __half* out_h1, __half* out_h2,
    int n_out, int B, cudaStream_t stream) {
    BF16Ptr3 np{{norm0, norm1, norm2}};
    MutPtr3 op{{out0, out1, out2}};
    HalfPtr3 ohp{{out_h0, out_h1, out_h2}};
    fused_depth_norm_kernel<<<dim3(B, n_out), 576, 0, stream>>>(
        hidden, partial_out, blocks, n_blocks, queries, np, op, ohp);
}

void launch_controller_merge_batched(
    float* const* xs, const float* saved, const float* prior_last,
    const float* cp_queries[3], const ControllerWeights* cws[3], const __nv_bfloat16* post_norms[3],
    float* const* outs, __half* const* outs_h, int n_streams,
    float* scratch_msg, float* scratch_cat, float* scratch_d, int B, cudaStream_t stream) {
    MutPtr3 xp{{xs[0], n_streams > 1 ? xs[1] : xs[0], n_streams > 2 ? xs[2] : xs[0]}};
    MutPtr3 op{{outs[0], n_streams > 1 ? outs[1] : outs[0], n_streams > 2 ? outs[2] : outs[0]}};
    HalfPtr3 ohp{{
        outs_h ? outs_h[0] : nullptr,
        (outs_h && n_streams > 1) ? outs_h[1] : nullptr,
        (outs_h && n_streams > 2) ? outs_h[2] : nullptr
    }};
    Ptr3 qp{{cp_queries[0], n_streams > 1 ? cp_queries[1] : cp_queries[0], n_streams > 2 ? cp_queries[2] : cp_queries[0]}};
    CtrlPtr3 cp;
    BF16Ptr3 np;
    for (int s = 0; s < 3; ++s) {
        int idx = (s < n_streams) ? s : 0;
        cp.down[s] = cws[idx]->down_w;
        cp.forget[s] = cws[idx]->forget_w;
        cp.gain[s] = cws[idx]->gain_w;
        np.p[s] = post_norms[idx];
    }
    ctrl_prep_cat_batched_kernel<<<dim3(B, n_streams), 256, 0, stream>>>(
        xp, saved, prior_last, qp, scratch_msg, scratch_cat, B);
    switch (B) {
        case 1: ctrl_down_batched_kernel<1><<<dim3(16, n_streams), 128, 0, stream>>>(cp, scratch_cat, scratch_d); break;
        case 2: ctrl_down_batched_kernel<2><<<dim3(16, n_streams), 128, 0, stream>>>(cp, scratch_cat, scratch_d); break;
        case 3: ctrl_down_batched_kernel<3><<<dim3(16, n_streams), 128, 0, stream>>>(cp, scratch_cat, scratch_d); break;
        case 4: ctrl_down_batched_kernel<4><<<dim3(16, n_streams), 128, 0, stream>>>(cp, scratch_cat, scratch_d); break;
        case 5: ctrl_down_batched_kernel<5><<<dim3(16, n_streams), 128, 0, stream>>>(cp, scratch_cat, scratch_d); break;
        case 6: ctrl_down_batched_kernel<6><<<dim3(16, n_streams), 128, 0, stream>>>(cp, scratch_cat, scratch_d); break;
        case 7: ctrl_down_batched_kernel<7><<<dim3(16, n_streams), 128, 0, stream>>>(cp, scratch_cat, scratch_d); break;
        case 8: ctrl_down_batched_kernel<8><<<dim3(16, n_streams), 128, 0, stream>>>(cp, scratch_cat, scratch_d); break;
    }
    ctrl_up_merge_batched_kernel<<<dim3(36, n_streams), 256, 0, stream>>>(
        cp, xp, scratch_msg, scratch_d, op, B);
    batched_rmsnorm_kernel<<<dim3(B, n_streams), 256, 0, stream>>>(op, ohp, np);
}

void launch_static_sconv(
    const float* x, const __nv_bfloat16* w, float* ring, float* out,
    int B, int width, const int32_t* d_pos, cudaStream_t stream) {
    static_sconv_kernel<<<(width + 255) / 256, 256, 0, stream>>>(x, w, ring, out, B, width, d_pos);
}

void launch_dynamic_sconv(
    const float* x, const float* dyn_in, const __nv_bfloat16* static_w, const __nv_bfloat16* weight_proj,
    float* ring, float* out, float* scratch_taps, int B, const int32_t* d_pos, cudaStream_t stream) {
    launch_bf16_linear(weight_proj, dyn_in, scratch_taps, B, NUM_KV_HEADS * CONV_TAPS, HIDDEN, stream);
    dynamic_sconv_kernel<<<(KV_DIM + 255) / 256, 256, 0, stream>>>(x, static_w, scratch_taps, ring, out, B, d_pos);
}

void launch_attn_prep_store(
    float* qrgs, const float* ck, const float* cv,
    const __nv_bfloat16* q_clip_scale, const __nv_bfloat16* rel_clip_scale,
    void* k_cache, void* v_cache, __half* k_scale, __half* v_scale, KVFormat kv_fmt,
    int kv_cap, bool is_global, int B, const int32_t* d_pos, cudaStream_t stream) {
    if (kv_fmt == KVFormat::FP8) {
        attn_prep_store_kernel<1><<<dim3(B, 64), 128, 0, stream>>>(
            qrgs, ck, cv, q_clip_scale, rel_clip_scale, k_cache, v_cache, k_scale, v_scale, kv_cap, is_global, d_pos);
    } else if (kv_fmt == KVFormat::Q4) {
        attn_prep_store_kernel<2><<<dim3(B, 64), 128, 0, stream>>>(
            qrgs, ck, cv, q_clip_scale, rel_clip_scale, k_cache, v_cache, k_scale, v_scale, kv_cap, is_global, d_pos);
    } else {
        attn_prep_store_kernel<0><<<dim3(B, 64), 128, 0, stream>>>(
            qrgs, ck, cv, q_clip_scale, rel_clip_scale, k_cache, v_cache, k_scale, v_scale, kv_cap, is_global, d_pos);
    }
}

template <int KV_FMT, int B_CONST>
static void dispatch_tc_attn_b(
    const float* qrgs, const __nv_bfloat16* rel_proj,
    const void* k_cache, const void* v_cache,
    const __half* k_scale, const __half* v_scale,
    const void* k_bulk, const void* v_bulk,
    const __half* ks_bulk, const __half* vs_bulk, int bulk_cap,
    float* split_buf, float* out_gated, __half* out_gated_h,
    int kv_cap, int window, const int32_t* d_pos, cudaStream_t stream) {
    constexpr int BULK_THREADS  = (GQA_RATIO * B_CONST > 16) ? 128 : 64;
    constexpr int LOCAL_THREADS = (GQA_RATIO * B_CONST > 16) ? 256 : 128;
    if (window == 0) {
        const void* bk = k_bulk ? k_bulk : k_cache;
        const void* bv = v_bulk ? v_bulk : v_cache;
        const __half* bks = k_bulk ? ks_bulk : k_scale;
        const __half* bvs = v_bulk ? vs_bulk : v_scale;
        int bcap = k_bulk ? bulk_cap : kv_cap;
        global_attn_bulk_splitk_kernel<KV_FMT, B_CONST><<<dim3(NUM_KV_HEADS, KV_SPLIT_K), BULK_THREADS, 0, stream>>>(
            qrgs, bk, bv, bks, bvs, bcap, d_pos, split_buf);
    }
    local_tail_attn_tc_kernel<KV_FMT, B_CONST><<<dim3(NUM_KV_HEADS, KV_LOCAL_SPLITS), LOCAL_THREADS, 0, stream>>>(
        qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, kv_cap, window, d_pos, split_buf);
    launch_pdl(attn_merge_sink_gate_kernel, dim3(NUM_HEADS, B_CONST), HEAD_DIM, stream,
        qrgs, split_buf, out_gated, out_gated_h, window, d_pos);
}

template <int KV_FMT>
static void dispatch_relative_attention_fmt(
    const float* qrgs, const __nv_bfloat16* rel_proj,
    const void* k_cache, const void* v_cache,
    const __half* k_scale, const __half* v_scale,
    const void* k_bulk, const void* v_bulk,
    const __half* ks_bulk, const __half* vs_bulk, int bulk_cap,
    float* split_buf, float* out_gated, __half* out_gated_h,
    int kv_cap, int window, int B, const int32_t* d_pos, cudaStream_t stream) {
    if (split_buf != nullptr) {
        switch (B) {
            case 1: dispatch_tc_attn_b<KV_FMT, 1>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk, v_bulk, ks_bulk, vs_bulk, bulk_cap, split_buf, out_gated, out_gated_h, kv_cap, window, d_pos, stream); break;
            case 2: dispatch_tc_attn_b<KV_FMT, 2>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk, v_bulk, ks_bulk, vs_bulk, bulk_cap, split_buf, out_gated, out_gated_h, kv_cap, window, d_pos, stream); break;
            case 3: dispatch_tc_attn_b<KV_FMT, 3>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk, v_bulk, ks_bulk, vs_bulk, bulk_cap, split_buf, out_gated, out_gated_h, kv_cap, window, d_pos, stream); break;
            case 4: dispatch_tc_attn_b<KV_FMT, 4>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk, v_bulk, ks_bulk, vs_bulk, bulk_cap, split_buf, out_gated, out_gated_h, kv_cap, window, d_pos, stream); break;
            case 5: dispatch_tc_attn_b<KV_FMT, 5>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk, v_bulk, ks_bulk, vs_bulk, bulk_cap, split_buf, out_gated, out_gated_h, kv_cap, window, d_pos, stream); break;
            case 6: dispatch_tc_attn_b<KV_FMT, 6>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk, v_bulk, ks_bulk, vs_bulk, bulk_cap, split_buf, out_gated, out_gated_h, kv_cap, window, d_pos, stream); break;
            case 7: dispatch_tc_attn_b<KV_FMT, 7>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk, v_bulk, ks_bulk, vs_bulk, bulk_cap, split_buf, out_gated, out_gated_h, kv_cap, window, d_pos, stream); break;
            case 8: dispatch_tc_attn_b<KV_FMT, 8>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk, v_bulk, ks_bulk, vs_bulk, bulk_cap, split_buf, out_gated, out_gated_h, kv_cap, window, d_pos, stream); break;
        }
        return;
    }
    relative_attention_gated_inline_kernel<KV_FMT><<<dim3(NUM_HEADS, B), 256, 0, stream>>>(
        qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, split_buf, out_gated, out_gated_h, kv_cap, window, d_pos);
}

void launch_relative_attention_gated(
    const float* qrgs, const __nv_bfloat16* rel_proj,
    const void* k_cache, const void* v_cache,
    const __half* k_scale, const __half* v_scale,
    const void* k_bulk_cache, const void* v_bulk_cache,
    const __half* k_bulk_scale, const __half* v_bulk_scale, int bulk_kv_cap,
    KVFormat kv_fmt, float* split_buf, float* out_gated, __half* out_gated_h,
    int kv_cap, int window, int B, const int32_t* d_pos, cudaStream_t stream) {
    if (kv_fmt == KVFormat::FP8) {
        dispatch_relative_attention_fmt<1>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk_cache, v_bulk_cache, k_bulk_scale, v_bulk_scale, bulk_kv_cap, split_buf, out_gated, out_gated_h, kv_cap, window, B, d_pos, stream);
    } else if (kv_fmt == KVFormat::Q4) {
        dispatch_relative_attention_fmt<2>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk_cache, v_bulk_cache, k_bulk_scale, v_bulk_scale, bulk_kv_cap, split_buf, out_gated, out_gated_h, kv_cap, window, B, d_pos, stream);
    } else {
        dispatch_relative_attention_fmt<0>(qrgs, rel_proj, k_cache, v_cache, k_scale, v_scale, k_bulk_cache, v_bulk_cache, k_bulk_scale, v_bulk_scale, bulk_kv_cap, split_buf, out_gated, out_gated_h, kv_cap, window, B, d_pos, stream);
    }
}

template <int B_CONST>
static void dispatch_route_bf16(
    const float* m, const __nv_bfloat16* router_w, const float* router_bias,
    float* scratch_logits, int32_t* out_ids, float* out_weights,
    ExpertGroups* groups, float* moe_down_zero,
    const int32_t* slot_map, int layer_idx, const __half* x_h,
    CpuMoeBell* cpu_bell, CpuMoeDevState* cpu_state, cudaStream_t stream) {
    route_logits_parallel_kernel<B_CONST><<<64, 64, 0, stream>>>(m, router_w, scratch_logits, moe_down_zero);
    launch_pdl(route_select_and_group_kernel<B_CONST>, dim3(1), B_CONST * 32, stream,
        scratch_logits, router_bias, out_ids, out_weights, groups,
        slot_map, layer_idx, x_h, cpu_bell, cpu_state, 0u);
}

void launch_route_topk(
    const float* m, const __nv_bfloat16* router_w, const float* router_bias,
    float* scratch_logits, int32_t* out_ids, float* out_weights,
    ExpertGroups* groups, float* moe_down_zero,
    const int32_t* slot_map, int layer_idx, const __half* x_h,
    CpuMoeBell* cpu_bell, CpuMoeDevState* cpu_state, int B, cudaStream_t stream) {
    switch (B) {
        case 1: dispatch_route_bf16<1>(m, router_w, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, x_h, cpu_bell, cpu_state, stream); break;
        case 2: dispatch_route_bf16<2>(m, router_w, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, x_h, cpu_bell, cpu_state, stream); break;
        case 3: dispatch_route_bf16<3>(m, router_w, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, x_h, cpu_bell, cpu_state, stream); break;
        case 4: dispatch_route_bf16<4>(m, router_w, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, x_h, cpu_bell, cpu_state, stream); break;
        case 5: dispatch_route_bf16<5>(m, router_w, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, x_h, cpu_bell, cpu_state, stream); break;
        case 6: dispatch_route_bf16<6>(m, router_w, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, x_h, cpu_bell, cpu_state, stream); break;
        case 7: dispatch_route_bf16<7>(m, router_w, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, x_h, cpu_bell, cpu_state, stream); break;
        case 8: dispatch_route_bf16<8>(m, router_w, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, x_h, cpu_bell, cpu_state, stream); break;
    }
}

template <int B_CONST>
static void dispatch_route_nvfp4(
    const __half* m_h, const LinearWeight& r, const float* router_bias,
    float* scratch_logits, int32_t* out_ids, float* out_weights,
    ExpertGroups* groups, float* moe_down_zero,
    const int32_t* slot_map, int layer_idx,
    CpuMoeBell* cpu_bell, CpuMoeDevState* cpu_state, cudaStream_t stream) {
    launch_pdl(route_logits_nvfp4_parallel_kernel<B_CONST>, dim3(64), 32, stream,
        m_h, static_cast<const uint8_t*>(r.data), r.scales, r.global_scale, scratch_logits, moe_down_zero, 0u);
    launch_pdl(route_select_and_group_kernel<B_CONST>, dim3(1), B_CONST * 32, stream,
        scratch_logits, router_bias, out_ids, out_weights, groups,
        slot_map, layer_idx, m_h, cpu_bell, cpu_state, 0u);
}

void launch_route_topk_nvfp4(
    const __half* m_h, const LinearWeight& router_nvfp4, const float* router_bias,
    float* scratch_logits, int32_t* out_ids, float* out_weights,
    ExpertGroups* groups, float* moe_down_zero,
    const int32_t* slot_map, int layer_idx,
    CpuMoeBell* cpu_bell, CpuMoeDevState* cpu_state, int B, cudaStream_t stream) {
    switch (B) {
        case 1: dispatch_route_nvfp4<1>(m_h, router_nvfp4, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, cpu_bell, cpu_state, stream); break;
        case 2: dispatch_route_nvfp4<2>(m_h, router_nvfp4, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, cpu_bell, cpu_state, stream); break;
        case 3: dispatch_route_nvfp4<3>(m_h, router_nvfp4, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, cpu_bell, cpu_state, stream); break;
        case 4: dispatch_route_nvfp4<4>(m_h, router_nvfp4, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, cpu_bell, cpu_state, stream); break;
        case 5: dispatch_route_nvfp4<5>(m_h, router_nvfp4, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, cpu_bell, cpu_state, stream); break;
        case 6: dispatch_route_nvfp4<6>(m_h, router_nvfp4, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, cpu_bell, cpu_state, stream); break;
        case 7: dispatch_route_nvfp4<7>(m_h, router_nvfp4, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, cpu_bell, cpu_state, stream); break;
        case 8: dispatch_route_nvfp4<8>(m_h, router_nvfp4, router_bias, scratch_logits, out_ids, out_weights, groups, moe_down_zero, slot_map, layer_idx, cpu_bell, cpu_state, stream); break;
    }
}

template <int B_CONST>
static void dispatch_ctrl_nvfp4_b(
    const CtrlNVFP4Ptr3& cp, const MutPtr3& xp, const MutPtr3& op,
    const float* scratch_msg, const __half* scratch_cat_h, __half* scratch_d_h,
    int n_streams, cudaStream_t stream) {
    ctrl_down_nvfp4_batched_kernel<B_CONST><<<dim3(32, n_streams), 32, 0, stream>>>(cp, scratch_cat_h, scratch_d_h);
    ctrl_up_merge_nvfp4_batched_kernel<B_CONST><<<dim3(36, n_streams), 256, 0, stream>>>(
        cp, xp, scratch_msg, scratch_d_h, op);
}

void launch_controller_nvfp4_batched(
    float* const* xs, const float* saved, const float* prior_last,
    const float* cp_queries[3], const ControllerWeights* cws[3], const __nv_bfloat16* post_norms[3],
    float* const* outs, __half* const* outs_h, int n_streams,
    float* scratch_msg, __half* scratch_cat_h, __half* scratch_d_h, int B, cudaStream_t stream) {
    MutPtr3 xp{{xs[0], n_streams > 1 ? xs[1] : xs[0], n_streams > 2 ? xs[2] : xs[0]}};
    MutPtr3 op{{outs[0], n_streams > 1 ? outs[1] : outs[0], n_streams > 2 ? outs[2] : outs[0]}};
    HalfPtr3 ohp{{
        outs_h ? outs_h[0] : nullptr,
        (outs_h && n_streams > 1) ? outs_h[1] : nullptr,
        (outs_h && n_streams > 2) ? outs_h[2] : nullptr
    }};
    Ptr3 qp{{cp_queries[0], n_streams > 1 ? cp_queries[1] : cp_queries[0], n_streams > 2 ? cp_queries[2] : cp_queries[0]}};
    CtrlNVFP4Ptr3 cp;
    BF16Ptr3 np;
    for (int s = 0; s < 3; ++s) {
        int idx = (s < n_streams) ? s : 0;
        cp.down_d[s] = static_cast<const uint8_t*>(cws[idx]->down_nvfp4.data);
        cp.down_s[s] = cws[idx]->down_nvfp4.scales;
        cp.down_gs[s] = cws[idx]->down_nvfp4.global_scale;
        cp.forget_d[s] = static_cast<const uint8_t*>(cws[idx]->forget_nvfp4.data);
        cp.forget_s[s] = cws[idx]->forget_nvfp4.scales;
        cp.forget_gs[s] = cws[idx]->forget_nvfp4.global_scale;
        cp.gain_d[s] = static_cast<const uint8_t*>(cws[idx]->gain_nvfp4.data);
        cp.gain_s[s] = cws[idx]->gain_nvfp4.scales;
        cp.gain_gs[s] = cws[idx]->gain_nvfp4.global_scale;
        np.p[s] = post_norms[idx];
    }
    ctrl_prep_cat_h_batched_kernel<<<dim3(B, n_streams), 256, 0, stream>>>(
        xp, saved, prior_last, qp, scratch_msg, scratch_cat_h, B);
    switch (B) {
        case 1: dispatch_ctrl_nvfp4_b<1>(cp, xp, op, scratch_msg, scratch_cat_h, scratch_d_h, n_streams, stream); break;
        case 2: dispatch_ctrl_nvfp4_b<2>(cp, xp, op, scratch_msg, scratch_cat_h, scratch_d_h, n_streams, stream); break;
        case 3: dispatch_ctrl_nvfp4_b<3>(cp, xp, op, scratch_msg, scratch_cat_h, scratch_d_h, n_streams, stream); break;
        case 4: dispatch_ctrl_nvfp4_b<4>(cp, xp, op, scratch_msg, scratch_cat_h, scratch_d_h, n_streams, stream); break;
        case 5: dispatch_ctrl_nvfp4_b<5>(cp, xp, op, scratch_msg, scratch_cat_h, scratch_d_h, n_streams, stream); break;
        case 6: dispatch_ctrl_nvfp4_b<6>(cp, xp, op, scratch_msg, scratch_cat_h, scratch_d_h, n_streams, stream); break;
        case 7: dispatch_ctrl_nvfp4_b<7>(cp, xp, op, scratch_msg, scratch_cat_h, scratch_d_h, n_streams, stream); break;
        case 8: dispatch_ctrl_nvfp4_b<8>(cp, xp, op, scratch_msg, scratch_cat_h, scratch_d_h, n_streams, stream); break;
    }
    batched_rmsnorm_kernel<<<dim3(B, n_streams), 256, 0, stream>>>(op, ohp, np);
}

void launch_controller_mega_nvfp4(
    float* const* xs, const float* saved, const float* prior_last,
    const float* cp_queries[3], const ControllerWeights* cws[3], const __nv_bfloat16* post_norms[3],
    float* const* outs, __half* const* outs_h, int n_streams, int B, cudaStream_t stream) {
    MutPtr3 xp{{xs[0], n_streams > 1 ? xs[1] : xs[0], n_streams > 2 ? xs[2] : xs[0]}};
    MutPtr3 op{{outs[0], n_streams > 1 ? outs[1] : outs[0], n_streams > 2 ? outs[2] : outs[0]}};
    HalfPtr3 ohp{{
        outs_h ? outs_h[0] : nullptr,
        (outs_h && n_streams > 1) ? outs_h[1] : nullptr,
        (outs_h && n_streams > 2) ? outs_h[2] : nullptr
    }};
    Ptr3 qp{{cp_queries[0], n_streams > 1 ? cp_queries[1] : cp_queries[0], n_streams > 2 ? cp_queries[2] : cp_queries[0]}};
    CtrlNVFP4Ptr3 cp;
    BF16Ptr3 np;
    for (int s = 0; s < 3; ++s) {
        int idx = (s < n_streams) ? s : 0;
        cp.down_d[s] = static_cast<const uint8_t*>(cws[idx]->down_nvfp4.data);
        cp.down_s[s] = cws[idx]->down_nvfp4.scales;
        cp.down_gs[s] = cws[idx]->down_nvfp4.global_scale;
        cp.forget_d[s] = static_cast<const uint8_t*>(cws[idx]->forget_nvfp4.data);
        cp.forget_s[s] = cws[idx]->forget_nvfp4.scales;
        cp.forget_gs[s] = cws[idx]->forget_nvfp4.global_scale;
        cp.gain_d[s] = static_cast<const uint8_t*>(cws[idx]->gain_nvfp4.data);
        cp.gain_s[s] = cws[idx]->gain_nvfp4.scales;
        cp.gain_gs[s] = cws[idx]->gain_nvfp4.global_scale;
        np.p[s] = post_norms[idx];
    }
    mega_controller_nvfp4_kernel<<<dim3(B, n_streams), 1024, 0, stream>>>(
        xp, saved, prior_last, qp, cp, np, op, ohp);
}

void launch_mega_global_sconv_prep_store(
    float* qrgs, const float* k_proj, const float* v_proj, const float* in_k, const float* in_v,
    const __nv_bfloat16* k_sconv_w, const __nv_bfloat16* v_sconv_w,
    const __nv_bfloat16* k_sconv_proj, const __nv_bfloat16* v_sconv_proj,
    float* k_ring, float* v_ring,
    const __nv_bfloat16* q_clip_scale, const __nv_bfloat16* rel_clip_scale,
    void* k_cache, void* v_cache, __half* k_scale, __half* v_scale, KVFormat kv_fmt,
    int kv_cap, int B, const int32_t* d_pos, cudaStream_t stream) {
    if (kv_fmt == KVFormat::FP8) {
        launch_pdl(mega_global_sconv_prep_store_kernel<1>, dim3(64, B), 128, stream,
            qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj,
            k_ring, v_ring, q_clip_scale, rel_clip_scale, k_cache, v_cache, k_scale, v_scale, kv_cap, d_pos);
    } else if (kv_fmt == KVFormat::Q4) {
        launch_pdl(mega_global_sconv_prep_store_kernel<2>, dim3(64, B), 128, stream,
            qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj,
            k_ring, v_ring, q_clip_scale, rel_clip_scale, k_cache, v_cache, k_scale, v_scale, kv_cap, d_pos);
    } else {
        launch_pdl(mega_global_sconv_prep_store_kernel<0>, dim3(64, B), 128, stream,
            qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj,
            k_ring, v_ring, q_clip_scale, rel_clip_scale, k_cache, v_cache, k_scale, v_scale, kv_cap, d_pos);
    }
}

void launch_mega_mlp_post_next_depth_norm(
    const float* moe_down_or_slots, bool moe_is_slotted,
    const __nv_bfloat16* prev_mlp_sconv_w, float* prev_mlp_ring,
    const float* residual, float* hidden_out, float* pre_tap_out, float* post_tap_out,
    float* partial_out, const float* blocks, int n_blocks, const float* queries,
    const __nv_bfloat16* norm0, const __nv_bfloat16* norm1, const __nv_bfloat16* norm2,
    float* out0, float* out1, float* out2, __half* out_h0, __half* out_h1, __half* out_h2,
    int n_out, int B, const int32_t* d_pos,
    const float* abl_r, const float* abl_d, const float* abl_p,
    const float* loopcd_h1, const float* loopcd_h2, const LoopCDConfig* loopcd_cfg,
    cudaStream_t stream) {
    BF16Ptr3 np{{norm0, norm1, norm2}};
    MutPtr3 op{{out0, out1, out2}};
    HalfPtr3 ohp{{out_h0, out_h1, out_h2}};
    launch_pdl(mega_mlp_post_next_depth_norm_kernel, dim3(B, n_out), 576, stream,
        moe_down_or_slots, moe_is_slotted, prev_mlp_sconv_w, prev_mlp_ring, residual, hidden_out,
        pre_tap_out, post_tap_out, partial_out, blocks, n_blocks, queries, np, op, ohp, d_pos,
        abl_r, abl_d, abl_p, loopcd_h1, loopcd_h2, loopcd_cfg);
}

void launch_mega_local_sconv_prep_store(
    float* qrgs, const float* k_proj, const float* v_proj,
    const __nv_bfloat16* k_sconv_w, const __nv_bfloat16* v_sconv_w,
    float* k_ring, float* v_ring,
    const __nv_bfloat16* q_clip_scale, const __nv_bfloat16* rel_clip_scale,
    void* k_cache, void* v_cache, __half* k_scale, __half* v_scale, KVFormat kv_fmt,
    int kv_cap, int B, const int32_t* d_pos, cudaStream_t stream) {
    if (kv_fmt == KVFormat::FP8) {
        launch_pdl(mega_local_sconv_prep_store_kernel<1>, dim3(64, B), 128, stream,
            qrgs, k_proj, v_proj, k_sconv_w, v_sconv_w, k_ring, v_ring,
            q_clip_scale, rel_clip_scale, k_cache, v_cache, k_scale, v_scale, kv_cap, d_pos);
    } else if (kv_fmt == KVFormat::Q4) {
        launch_pdl(mega_local_sconv_prep_store_kernel<2>, dim3(64, B), 128, stream,
            qrgs, k_proj, v_proj, k_sconv_w, v_sconv_w, k_ring, v_ring,
            q_clip_scale, rel_clip_scale, k_cache, v_cache, k_scale, v_scale, kv_cap, d_pos);
    } else {
        launch_pdl(mega_local_sconv_prep_store_kernel<0>, dim3(64, B), 128, stream,
            qrgs, k_proj, v_proj, k_sconv_w, v_sconv_w, k_ring, v_ring,
            q_clip_scale, rel_clip_scale, k_cache, v_cache, k_scale, v_scale, kv_cap, d_pos);
    }
}

void launch_mega_attn_post_mlp_in(
    const float* o_proj, const __nv_bfloat16* attn_sconv_w, float* attn_ring,
    const float* hidden, const float* partial_prev, float* blocks, int block_count_before, bool is_boundary,
    float* residual_out, const float* mlp_query, const __nv_bfloat16* mlp_norm_w,
    float* mlp_out, __half* mlp_out_h, int B, const int32_t* d_pos,
    const float* abl_r, const float* abl_d, const float* abl_p, cudaStream_t stream) {
    launch_pdl(mega_attn_post_mlp_in_kernel, dim3(B), 576, stream,
        o_proj, attn_sconv_w, attn_ring, hidden, partial_prev, blocks, block_count_before, is_boundary,
        residual_out, mlp_query, mlp_norm_w, mlp_out, mlp_out_h, d_pos, abl_r, abl_d, abl_p);
}

void launch_mega_mlp_post_res(
    const float* moe_down_or_slots, bool moe_is_slotted, const __nv_bfloat16* mlp_sconv_w, float* mlp_ring,
    const float* residual, float* hidden_out, float* loopcd_save_out, int B, const int32_t* d_pos,
    const float* abl_r, const float* abl_d, const float* abl_p, cudaStream_t stream) {
    launch_pdl(mega_mlp_post_res_kernel, dim3(B), 576, stream,
        moe_down_or_slots, moe_is_slotted, mlp_sconv_w, mlp_ring, residual, hidden_out, loopcd_save_out, d_pos,
        abl_r, abl_d, abl_p);
}

void launch_loopcd_hidden_apply(
    float* hidden, const float* ref_hidden, float omega, int B, cudaStream_t stream) {
    if (B <= 0 || omega == 0.0f) return;
    loopcd_hidden_apply_kernel<<<B, 576, 0, stream>>>(hidden, ref_hidden, omega);
}

// ============================================================================
// 1-Launch Cluster Fused Decode Attention (BF16 / FP8 / Q4 KV + Shared-Loop Global KV!)
// Adapted from satellitedown/inkling-2-mini-abliterated-ingine attn.cu (Apache-2.0)
// and extended to squid5060's local FP8/Q4/BF16 KV, Last-Loop Shared Global KV (k_bulk_cache),
// and GB206-safe CS=8 cluster launch on <64-SM GPUs (CS=16 on >=64-SM GPUs).
// Collapses 4 launches/visit (sconv+prep+store + bulk_splitk + tail_attn + merge_sink_gate)
// into ONE single PDL cluster kernel!
// ============================================================================

namespace {

constexpr int AC_NT = 256;            // 8 warps
constexpr int AC_U = 2;               // key pairs per warp per register buffer (M == 1)
constexpr int AC_KT = 32;             // keys per tile (M > 1)
constexpr int AC_PSTR = HEAD_DIM + 4; // 132 floats per partial (128 O + m + l + 2 pad)
constexpr float AC_LOG2E = 1.4426950408889634f;
constexpr float AC_QSCALE = INV_SQRT_HEAD_DIM * AC_LOG2E;
constexpr float AC_NEG_INIT = -1e30f;

static int get_attn_cluster_sm_count() {
    static int cached = 0;
    if (cached > 0) return cached;
    int dev = 0, sms = 26;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) sms = attr;
    }
    cached = sms;
    return cached;
}

template <int M, int CS>
struct AttnClusterSmem {
    static constexpr int OD = HEAD_DIM / CS; // 16 (CS=8) or 8 (CS=16)
    static constexpr int ROWS = GQA_RATIO * M;
    static constexpr int NRP = (M > 1) ? (((ROWS + 7) / 8) * 8) : 0;
    static constexpr int PSTRIDE = AC_KT + 8; // 40 halfs = 80 B (conflict-free ldmatrix)

    static constexpr int Q = 0;
    static constexpr int QS = Q + M * GQA_RATIO * HEAD_DIM;
    static constexpr int REL = QS + GQA_RATIO * HEAD_DIM;
    static constexpr int RS = REL + M * GQA_RATIO * D_REL;
    static constexpr int STAGE_A_END = RS + GQA_RATIO * D_REL;

    static constexpr int ST = (STAGE_A_END + 3) & ~3;
    static constexpr int SW = ST + 3 * 2 * HEAD_DIM;
    static constexpr int DYN = SW + 2 * HEAD_DIM * 4;
    static constexpr int KV_IN = (DYN + M * 2 * 4 + 3) & ~3;
    static constexpr int NKF = 0;
    static constexpr int NKF_M1 = KV_IN + M * 2 * HEAD_DIM;
    static constexpr int STAGE_END = (M == 1) ? (NKF_M1 + 2 * M * HEAD_DIM) : (KV_IN + M * 2 * HEAD_DIM);

    static constexpr int RED_O = 0;
    static constexpr int RED_ML = RED_O + 8 * GQA_RATIO * HEAD_DIM;
    static constexpr int M1_ATTN_END = RED_ML + 8 * GQA_RATIO * 2;

    static constexpr int SK = 0;
    static constexpr int SV = SK + (AC_KT * HEAD_DIM) / 2;
    static constexpr int PS = SV + (AC_KT * HEAD_DIM) / 2;
    static constexpr int ITM = PS + NRP * PSTRIDE;
    static constexpr int MG_ATTN_END = ITM + 4 * NRP;

    static constexpr int ATTN_END = (M == 1) ? M1_ATTN_END : MG_ATTN_END;
    static constexpr int UNION_END = ((STAGE_END > ATTN_END ? STAGE_END : ATTN_END) + 3) & ~3;

    static constexpr int GATE = UNION_END;
    static constexpr int SINK = GATE + ROWS * OD;
    static constexpr int NKV = (SINK + ROWS + 3) & ~3;
    static constexpr int NKV_RAW = NKV + M * HEAD_DIM;
    static constexpr int NKV_SC = NKV_RAW + M * HEAD_DIM;
    static constexpr int RELP0 = (NKV_SC + 2 * M + 3) & ~3;
    static constexpr int QH = RELP0 + D_REL * 8;
    static constexpr int RELD = QH + NRP * (HEAD_DIM / 2);
    static constexpr int END = (M > 1) ? (RELD + NRP * D_REL) : (RELP0 + D_REL * 8);
    static constexpr size_t BYTES = static_cast<size_t>(END) * sizeof(float);
};

struct AttnClusterParams {
    const float* qrgs;
    const float* k_proj;
    const float* v_proj;
    const float* in_k;
    const float* in_v;
    const __nv_bfloat16* k_sconv_w;
    const __nv_bfloat16* v_sconv_w;
    const __nv_bfloat16* k_sconv_proj;
    const __nv_bfloat16* v_sconv_proj;
    float* k_ring;
    float* v_ring;
    const __nv_bfloat16* q_clip_scale;
    const __nv_bfloat16* rel_clip_scale;
    const __nv_bfloat16* rel_proj;
    void* k_cache;
    void* v_cache;
    __half* k_scale;
    __half* v_scale;
    const void* k_bulk_cache;
    const void* v_bulk_cache;
    const __half* k_bulk_scale;
    const __half* v_bulk_scale;
    int bulk_kv_cap;
    float* split_buf;
    float* out_gated;
    __half* out_gated_h;
    const int32_t* d_pos;
    int kv_cap;
    uint32_t zero;
};

__device__ __forceinline__ void ac_ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ac_ldsm_x4_t(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ac_ldsm_x2(uint32_t addr, uint32_t (&r)[2]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ float ac_hsum16(float x) {
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ float ac_hmax16(float x) {
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

__device__ __forceinline__ float ac_clip_factor(float ss, float t) {
    return fminf(1.f, __fdividef(t, sqrtf(ss) + 1e-6f));
}

__device__ __forceinline__ uint32_t ac_half2_u32(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void ac_unpack8_half(const uint4 u, float f[8]) {
    const __half2* h = reinterpret_cast<const __half2*>(&u);
    float2 p0 = __half22float2(h[0]), p1 = __half22float2(h[1]);
    float2 p2 = __half22float2(h[2]), p3 = __half22float2(h[3]);
    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
}

template <int KV_FMT>
struct AcKvBuf {
    uint4 k[AC_U], v[AC_U];
    float ks[AC_U], vs[AC_U];
    int kp[AC_U];
    float rp[AC_U];
};

template <int KV_FMT>
__device__ __forceinline__ void ac_unpack8_kv(const uint4 raw, float sc, float f[8]) {
    if constexpr (KV_FMT == 0) {
        f[0] = __uint_as_float(raw.x << 16); f[1] = __uint_as_float(raw.x & 0xffff0000u);
        f[2] = __uint_as_float(raw.y << 16); f[3] = __uint_as_float(raw.y & 0xffff0000u);
        f[4] = __uint_as_float(raw.z << 16); f[5] = __uint_as_float(raw.z & 0xffff0000u);
        f[6] = __uint_as_float(raw.w << 16); f[7] = __uint_as_float(raw.w & 0xffff0000u);
    } else if constexpr (KV_FMT == 1) {
        float2 p0 = __half22float2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.x & 0xFFFFu)));
        float2 p1 = __half22float2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.x >> 16)));
        float2 p2 = __half22float2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.y & 0xFFFFu)));
        float2 p3 = __half22float2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.y >> 16)));
        f[0] = p0.x * sc; f[1] = p0.y * sc; f[2] = p1.x * sc; f[3] = p1.y * sc;
        f[4] = p2.x * sc; f[5] = p2.y * sc; f[6] = p3.x * sc; f[7] = p3.y * sc;
    } else {
        const uint32_t w = raw.x;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = float(int((w >> (i * 4)) & 0xFu) - 7) * sc;
        }
    }
}

template <int M, bool FULL, int KV_FMT, int CS>
__global__ void __launch_bounds__(AC_NT, 2)
attn_cluster_decode_kernel(const AttnClusterParams p) {
    using L = AttnClusterSmem<M, CS>;
    constexpr int OD = L::OD;
    constexpr int ROWS = L::ROWS;
    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;

    extern __shared__ __align__(16) float sm[];
    __half* const s_nkv = reinterpret_cast<__half*>(sm + L::NKV);
    uint16_t* const s_nkv_raw = reinterpret_cast<uint16_t*>(sm + L::NKV_RAW);
    __half* const s_nkv_sc = reinterpret_cast<__half*>(sm + L::NKV_SC);

    const int rank = blockIdx.x; // 0..CS-1
    const int g = blockIdx.y;    // 0..7 (KV head)
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int half = lane >> 4;  // 0..1
    const int c16 = lane & 15;   // 0..15
    const bool owner = (rank == 0);

    // ---- Phase 0: Pre-PDL-Wait prefetch of ALL predecessor-independent weights & prior history ----
    for (int i = tid; i < GQA_RATIO * HEAD_DIM; i += AC_NT) {
        sm[L::QS + i] = __bfloat162float(__ldg(p.q_clip_scale + g * GQA_RATIO * HEAD_DIM + i));
    }
    if (tid < GQA_RATIO * D_REL) {
        sm[L::RS + tid] = __bfloat162float(__ldg(p.rel_clip_scale + g * GQA_RATIO * D_REL + tid));
    }

    const int p0 = *p.d_pos;
    const int hist_start = FULL ? 0 : max(0, p0 + 1 - SWA_WINDOW);
    const int L_old = p0 - hist_start;
    const int tail_start = p0 - REL_EXTENT + 1;

    if (owner) {
        for (int i = tid; i < 2 * HEAD_DIM * 4; i += AC_NT) {
            const int kv = i / (HEAD_DIM * 4);
            const int rem = i % (HEAD_DIM * 4);
            const int ch = rem >> 2;
            const int tap = rem & 3;
            const __nv_bfloat16* w = kv ? p.v_sconv_w : p.k_sconv_w;
            const int c = g * HEAD_DIM + ch;
            sm[L::SW + i] = __bfloat162float(__ldg(FULL ? (w + tap * KV_DIM + c) : (w + c * 4 + tap)));
        }
        for (int i = tid; i < 3 * 2 * HEAD_DIM; i += AC_NT) {
            const int j = i / (2 * HEAD_DIM);
            const int kv = (i / HEAD_DIM) & 1;
            const int ch = i & (HEAD_DIM - 1);
            const int hp = p0 - 3 + j;
            const float* ring = kv ? p.v_ring : p.k_ring;
            sm[L::ST + i] = (hp >= 0) ? ring[(size_t)(hp & 15) * KV_DIM + g * HEAD_DIM + ch] : 0.0f;
        }
        if (tid < D_REL * 8) {
            const int k = tid >> 3, d = tid & 7;
            sm[L::RELP0 + tid] = __bfloat162float(__ldg(p.rel_proj + k * REL_EXTENT + d));
        }
        if constexpr (FULL) {
            const int kv = warp >> 2;
            const int lag = warp & 3;
            const __nv_bfloat16* sp = (kv ? p.v_sconv_proj : p.k_sconv_proj) + (size_t)(g * 4 + lag) * HIDDEN;
            const uint4* wr = reinterpret_cast<const uint4*>(sp);
            const float* x_in = kv ? p.in_v : p.in_k;
            float acc[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;
            #pragma unroll
            for (int iter = 0; iter < 9; ++iter) {
                const int v = lane + iter * 32;
                uint4 w8 = __ldg(wr + v);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
                float2 wf0 = __bfloat1622float2(wb[0]), wf1 = __bfloat1622float2(wb[1]);
                float2 wf2 = __bfloat1622float2(wb[2]), wf3 = __bfloat1622float2(wb[3]);
                const int koff = v << 3;
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float4* xf = reinterpret_cast<const float4*>(x_in + (size_t)m * HIDDEN + koff);
                    float4 x0 = __ldg(xf), x1 = __ldg(xf + 1);
                    acc[m] = fmaf(wf0.x, x0.x, acc[m]); acc[m] = fmaf(wf0.y, x0.y, acc[m]);
                    acc[m] = fmaf(wf1.x, x0.z, acc[m]); acc[m] = fmaf(wf1.y, x0.w, acc[m]);
                    acc[m] = fmaf(wf2.x, x1.x, acc[m]); acc[m] = fmaf(wf2.y, x1.y, acc[m]);
                    acc[m] = fmaf(wf3.x, x1.z, acc[m]); acc[m] = fmaf(wf3.y, x1.w, acc[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float val = warp_sum(acc[m]);
                if (lane == 0) sm[L::DYN + (m * 2 + kv) * 4 + lag] = val;
            }
        }
    }

    constexpr int M1_STEP = 8 * 2 * AC_U;  // 32 keys
    constexpr int M1_TILE = 2 * M1_STEP;   // 64 keys
    constexpr int M1_STRIDE = CS * M1_TILE;
    const int c0 = rank * M1_TILE;

    auto m1_load = [&](AcKvBuf<KV_FMT>& b, const int base) {
        #pragma unroll
        for (int u = 0; u < AC_U; ++u) {
            const int j = base + (warp * AC_U + u) * 2 + half;
            b.k[u] = make_uint4(0, 0, 0, 0);
            b.v[u] = make_uint4(0, 0, 0, 0);
            b.ks[u] = 1.0f; b.vs[u] = 1.0f;
            b.kp[u] = -1;
            b.rp[u] = 0.0f;
            if (j < L_old) {
                const int kp = hist_start + j;
                const bool use_bulk = FULL && (p.k_bulk_cache != nullptr) && (kp < tail_start);
                const void* kc = use_bulk ? p.k_bulk_cache : p.k_cache;
                const void* vc = use_bulk ? p.v_bulk_cache : p.v_cache;
                const __half* ks = use_bulk ? p.k_bulk_scale : p.k_scale;
                const __half* vs = use_bulk ? p.v_bulk_scale : p.v_scale;
                const int slot = kp % (use_bulk ? p.bulk_kv_cap : p.kv_cap);
                b.kp[u] = kp;
                if constexpr (KV_FMT == 0) {
                    const size_t off = ((size_t)slot * NUM_KV_HEADS + g) * HEAD_DIM + c16 * 8;
                    b.k[u] = ld_stream_u4(static_cast<const __nv_bfloat16*>(kc) + off);
                    b.v[u] = ld_stream_u4(static_cast<const __nv_bfloat16*>(vc) + off);
                } else if constexpr (KV_FMT == 1) {
                    const size_t off = ((size_t)slot * NUM_KV_HEADS + g) * HEAD_DIM + c16 * 8;
                    uint2 kk = ld_stream_u2(static_cast<const uint8_t*>(kc) + off);
                    uint2 vv = ld_stream_u2(static_cast<const uint8_t*>(vc) + off);
                    b.k[u] = make_uint4(kk.x, kk.y, 0, 0);
                    b.v[u] = make_uint4(vv.x, vv.y, 0, 0);
                    b.ks[u] = __half2float(__ldg(ks + (size_t)slot * NUM_KV_HEADS + g));
                    b.vs[u] = __half2float(__ldg(vs + (size_t)slot * NUM_KV_HEADS + g));
                } else {
                    const size_t off = ((size_t)slot * NUM_KV_HEADS + g) * 64 + c16 * 4;
                    b.k[u].x = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(kc) + off));
                    b.v[u].x = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(vc) + off));
                    const size_t soff = (size_t)slot * KV_Q4_SCALES_PER_TOK + g * 2 + (c16 >> 3);
                    b.ks[u] = __half2float(__ldg(ks + soff));
                    b.vs[u] = __half2float(__ldg(vs + soff));
                }
                const int dist = p0 - kp;
                if (dist >= 0 && dist < REL_EXTENT) {
                    b.rp[u] = __bfloat162float(__ldg(p.rel_proj + c16 * REL_EXTENT + dist));
                }
            }
        }
    };

    AcKvBuf<KV_FMT> bufA, bufB;
    if constexpr (M == 1) {
        if (c0 < L_old) m1_load(bufA, c0);
        if (c0 + M1_STEP < L_old) m1_load(bufB, c0 + M1_STEP);
    }

    // ---- Phase 1: PDL Wait for qkvrg_fused, stage qrgs / k_proj / v_proj, release w_o ----
    pdl_wait_fenced(p.zero);

    for (int i = tid; i < M * GQA_RATIO * (HEAD_DIM / 4); i += AC_NT) {
        const int m = i / (GQA_RATIO * (HEAD_DIM / 4));
        const int rem = i % (GQA_RATIO * (HEAD_DIM / 4));
        *reinterpret_cast<float4*>(sm + L::Q + 4 * i) =
            ld_dep_f4(p.qrgs + (size_t)m * QRGS_STRIDE + g * GQA_RATIO * HEAD_DIM + 4 * rem);
    }
    for (int i = tid; i < M * GQA_RATIO * (D_REL / 4); i += AC_NT) {
        const int m = i / (GQA_RATIO * (D_REL / 4));
        const int rem = i % (GQA_RATIO * (D_REL / 4));
        *reinterpret_cast<float4*>(sm + L::REL + 4 * i) =
            ld_dep_f4(p.qrgs + (size_t)m * QRGS_STRIDE + Q_DIM + g * GQA_RATIO * D_REL + 4 * rem);
    }
    for (int i = tid; i < ROWS * (OD / 4); i += AC_NT) {
        const int row = i / (OD / 4);
        const int part = i % (OD / 4);
        const int m = row / GQA_RATIO;
        const int h = g * GQA_RATIO + (row % GQA_RATIO);
        *reinterpret_cast<float4*>(sm + L::GATE + 4 * i) =
            ld_dep_f4(p.qrgs + (size_t)m * QRGS_STRIDE + Q_DIM + R_DIM + h * HEAD_DIM + rank * OD + 4 * part);
    }
    if (tid < ROWS) {
        const int m = tid / GQA_RATIO;
        const int h = g * GQA_RATIO + (tid % GQA_RATIO);
        sm[L::SINK + tid] = ld_dep_f32(p.qrgs + (size_t)m * QRGS_STRIDE + Q_DIM + R_DIM + Q_DIM + h);
    }
    if (owner) {
        for (int i = tid; i < M * 2 * (HEAD_DIM / 4); i += AC_NT) {
            const int m = i / (2 * (HEAD_DIM / 4));
            const int kv = (i / (HEAD_DIM / 4)) & 1;
            const int q4 = i & ((HEAD_DIM / 4) - 1);
            const float* src = kv ? p.v_proj : p.k_proj;
            *reinterpret_cast<float4*>(sm + L::KV_IN + 4 * i) =
                ld_dep_f4(src + (size_t)m * KV_DIM + g * HEAD_DIM + 4 * q4);
        }
    }
    __syncthreads();
    pdl_trigger();

    // ---- Phase 2A: Q & R clip + log-pos tau scaling ----
    auto tau_of = [&](int m) -> float {
        if constexpr (FULL) {
            float ratio = fmaxf(float(p0 + m + 1) * (1.0f / float(LOG_SCALE_FLOOR)), 1.0f);
            return 1.0f + LOG_SCALE_ALPHA * logf(ratio);
        } else {
            return 1.0f;
        }
    };

    if constexpr (M == 1) {
        if (warp < 2 * GQA_RATIO) {
            const int i = warp % GQA_RATIO;
            const float tau = tau_of(0);
            if (warp < GQA_RATIO) {
                float4* qa = reinterpret_cast<float4*>(sm + L::Q + i * HEAD_DIM) + lane;
                const float4 a = *qa;
                const float4 s = reinterpret_cast<const float4*>(sm + L::QS + i * HEAD_DIM)[lane];
                float4 x = make_float4(a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w);
                const float f = ac_clip_factor(warp_sum(f4_dot(x, x)), QK_CLIP) * tau * AC_QSCALE;
                *qa = make_float4(x.x * f, x.y * f, x.z * f, x.w * f);
            } else {
                float* ra = sm + L::REL + i * D_REL + c16;
                const float r = (*ra) * sm[L::RS + i * D_REL + c16];
                const float y = r * ac_clip_factor(ac_hsum16(r * r), REL_CLIP) * tau;
                __syncwarp();
                if (half == 0) *ra = y;
            }
        }
    } else {
        __half* s_qh = reinterpret_cast<__half*>(sm + L::QH);
        #pragma unroll
        for (int k = 0; k < (ROWS + 7) / 8; ++k) {
            const int rq = warp + 8 * k;
            const int row = min(rq, ROWS - 1);
            const int i = row % GQA_RATIO;
            const float tau = tau_of(row / GQA_RATIO);
            const float4 a = reinterpret_cast<const float4*>(sm + L::Q + row * HEAD_DIM)[lane];
            const float4 s = reinterpret_cast<const float4*>(sm + L::QS + i * HEAD_DIM)[lane];
            float4 x = make_float4(a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w);
            const float f = ac_clip_factor(warp_sum(f4_dot(x, x)), QK_CLIP) * tau;
            if (rq < ROWS) {
                reinterpret_cast<uint2*>(s_qh + row * HEAD_DIM + (((lane >> 1) ^ (row & 7)) * 8) + (lane & 1) * 4)[0] =
                    make_uint2(ac_half2_u32(x.x * f, x.y * f), ac_half2_u32(x.z * f, x.w * f));
            }
        }
        #pragma unroll
        for (int k = 0; k < (ROWS + 15) / 16; ++k) {
            const int rr = warp * 2 + half + 16 * k;
            const int row = min(rr, ROWS - 1);
            const int i = row % GQA_RATIO;
            const float r = sm[L::REL + row * D_REL + c16] * sm[L::RS + i * D_REL + c16];
            const float y = r * ac_clip_factor(ac_hsum16(r * r), REL_CLIP) * tau_of(row / GQA_RATIO);
            if (rr < ROWS) sm[L::RELD + row * D_REL + c16] = y;
        }
        for (int i = tid; i < (L::NRP - ROWS) * (HEAD_DIM / 2); i += AC_NT) sm[L::QH + ROWS * (HEAD_DIM / 2) + i] = 0.0f;
        for (int i = tid; i < (L::NRP - ROWS) * D_REL; i += AC_NT) sm[L::RELD + ROWS * D_REL + i] = 0.0f;
        __syncthreads();
    }

    // ---- Phase 2B: Owner K/V sconv + ring writeback + K clip + V RMSNorm + quant-round ----
    if (owner) {
        for (int i = tid; i < M * 2 * (HEAD_DIM / 4); i += AC_NT) {
            const int m = i / (2 * (HEAD_DIM / 4));
            const int kv_i = (i / (HEAD_DIM / 4)) & 1;
            const int q4 = i & ((HEAD_DIM / 4) - 1);
            float* ring = kv_i ? p.v_ring : p.k_ring;
            *reinterpret_cast<float4*>(ring + (size_t)((p0 + m) & 15) * KV_DIM + g * HEAD_DIM + 4 * q4) =
                *reinterpret_cast<const float4*>(sm + L::KV_IN + 4 * i);
        }
        float* nkf = sm + ((M == 1) ? L::NKF_M1 : L::NKF);
        const int kv = tid >> 7;
        const int ch = tid & 127;
        float e[3 + M];
        #pragma unroll
        for (int j = 0; j < 3; ++j) e[j] = sm[L::ST + (j * 2 + kv) * HEAD_DIM + ch];
        #pragma unroll
        for (int m = 0; m < M; ++m) e[3 + m] = sm[L::KV_IN + (m * 2 + kv) * HEAD_DIM + ch];
        const float* sw = sm + L::SW + (kv * HEAD_DIM + ch) * 4;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float val;
            if constexpr (FULL) {
                const float* dt = sm + L::DYN + (m * 2 + kv) * 4;
                float acc = e[m + 3] * (sw[0] + dt[0])
                          + e[m + 2] * (sw[1] + dt[1])
                          + e[m + 1] * (sw[2] + dt[2])
                          + e[m + 0] * (sw[3] + dt[3]);
                val = (acc + e[m + 3]) * INV_SQRT_9;
            } else {
                float acc = sw[0] * e[m + 0] + sw[1] * e[m + 1] + sw[2] * e[m + 2] + sw[3] * e[m + 3];
                val = (acc + e[m + 3]) * INV_SQRT_5;
            }
            nkf[(kv * M + m) * HEAD_DIM + ch] = val;
        }
        __syncthreads();

        for (int pr = warp; pr < 2 * M; pr += 8) {
            const int kv2 = pr / M;
            const float4 x = reinterpret_cast<const float4*>(nkf + pr * HEAD_DIM)[lane];
            const float ss = warp_sum(f4_dot(x, x));
            const float f = (kv2 == 0) ? ac_clip_factor(ss, QK_CLIP) : rsqrtf(ss / float(HEAD_DIM) + RMS_EPS);
            float y[4] = {x.x * f, x.y * f, x.z * f, x.w * f};
            __half* dst_h = s_nkv + pr * HEAD_DIM + lane * 4;

            if constexpr (KV_FMT == 0) {
                __nv_bfloat16 b0 = __float2bfloat16(y[0]), b1 = __float2bfloat16(y[1]);
                __nv_bfloat16 b2 = __float2bfloat16(y[2]), b3 = __float2bfloat16(y[3]);
                __nv_bfloat16* raw_dst = reinterpret_cast<__nv_bfloat16*>(s_nkv_raw) + pr * HEAD_DIM + lane * 4;
                raw_dst[0] = b0; raw_dst[1] = b1; raw_dst[2] = b2; raw_dst[3] = b3;
                *reinterpret_cast<uint2*>(dst_h) = make_uint2(
                    ac_half2_u32(__bfloat162float(b0), __bfloat162float(b1)),
                    ac_half2_u32(__bfloat162float(b2), __bfloat162float(b3)));
            } else if constexpr (KV_FMT == 1) {
                float amax = warp_max(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))));
                __half sc_h = __float2half(fmaxf(amax / 448.0f, 1e-7f));
                float sc_f = __half2float(sc_h);
                float inv_sc = 1.0f / sc_f;
                uint8_t q0 = float_to_e4m3(y[0] * inv_sc), q1 = float_to_e4m3(y[1] * inv_sc);
                uint8_t q2 = float_to_e4m3(y[2] * inv_sc), q3 = float_to_e4m3(y[3] * inv_sc);
                uint32_t packed = uint32_t(q0) | (uint32_t(q1) << 8) | (uint32_t(q2) << 16) | (uint32_t(q3) << 24);
                reinterpret_cast<uint32_t*>(s_nkv_raw + pr * 64)[lane] = packed;
                if (lane == 0) s_nkv_sc[pr * 2] = sc_h;
                __half2 hsc = __half2half2(sc_h);
                __half2 h0 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(packed & 0xFFFFu)), hsc);
                __half2 h1 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(packed >> 16)), hsc);
                *reinterpret_cast<uint2*>(dst_h) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
            } else {
                float gmax = ac_hmax16(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))));
                __half sc_h = __float2half(fmaxf(gmax / 7.0f, 1e-7f));
                float sc_f = __half2float(sc_h);
                float inv_sc = 1.0f / sc_f;
                int q0 = max(-7, min(7, __float2int_rn(y[0] * inv_sc))) + 7;
                int q1 = max(-7, min(7, __float2int_rn(y[1] * inv_sc))) + 7;
                int q2 = max(-7, min(7, __float2int_rn(y[2] * inv_sc))) + 7;
                int q3 = max(-7, min(7, __float2int_rn(y[3] * inv_sc))) + 7;
                uint16_t packed = static_cast<uint16_t>((q0 | (q1 << 4)) | ((q2 | (q3 << 4)) << 8));
                (s_nkv_raw + pr * 32)[lane] = packed;
                if ((lane & 15) == 0) s_nkv_sc[pr * 2 + (lane >> 4)] = sc_h;
                *reinterpret_cast<uint2*>(dst_h) = make_uint2(
                    ac_half2_u32(float(q0 - 7) * sc_f, float(q1 - 7) * sc_f),
                    ac_half2_u32(float(q2 - 7) * sc_f, float(q3 - 7) * sc_f));
            }
        }
    }
    __syncthreads();

    // ---- Phase 3: Attention Loop (M == 1 vectorized, M > 1 Tensor Core m16n8k16) ----
    if constexpr (M == 1) {
        float qv[GQA_RATIO][8], relv[GQA_RATIO];
        #pragma unroll
        for (int i = 0; i < GQA_RATIO; ++i) {
            const float4* qa = reinterpret_cast<const float4*>(sm + L::Q + i * HEAD_DIM + c16 * 8);
            float4 a0 = qa[0], a1 = qa[1];
            qv[i][0] = a0.x; qv[i][1] = a0.y; qv[i][2] = a0.z; qv[i][3] = a0.w;
            qv[i][4] = a1.x; qv[i][5] = a1.y; qv[i][6] = a1.z; qv[i][7] = a1.w;
            relv[i] = sm[L::REL + i * D_REL + c16];
        }

        float mrun[GQA_RATIO], lrun[GQA_RATIO], acc[GQA_RATIO][8];
        #pragma unroll
        for (int i = 0; i < GQA_RATIO; ++i) {
            mrun[i] = AC_NEG_INIT; lrun[i] = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][e] = 0.0f;
        }

        auto m1_step = [&](const AcKvBuf<KV_FMT>& b, const bool is_new) {
            float s[AC_U][GQA_RATIO];
            bool valid[AC_U], need[AC_U];
            bool any_need = false;
            #pragma unroll
            for (int u = 0; u < AC_U; ++u) {
                const int kp = b.kp[u];
                const int d = p0 - kp;
                const bool ok = (kp >= 0 && d >= 0 && (is_new || (kp < p0 && (FULL || d < SWA_WINDOW))));
                valid[u] = ok;
                need[u] = ok && (d < REL_EXTENT);
                any_need |= need[u];
                float kf[8];
                if (is_new) ac_unpack8_half(b.k[u], kf);
                else        ac_unpack8_kv<KV_FMT>(b.k[u], b.ks[u], kf);
                #pragma unroll
                for (int i = 0; i < GQA_RATIO; ++i) {
                    float t = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) t = fmaf(qv[i][e], kf[e], t);
                    s[u][i] = ac_hsum16(t);
                }
            }
            if (__any_sync(0xffffffffu, any_need)) {
                #pragma unroll
                for (int u = 0; u < AC_U; ++u) {
                    const float rp = is_new ? sm[L::RELP0 + c16 * 8 + 0] : b.rp[u];
                    #pragma unroll
                    for (int i = 0; i < GQA_RATIO; ++i) {
                        const float bias = ac_hsum16(relv[i] * rp);
                        if (need[u]) s[u][i] = fmaf(bias, AC_LOG2E, s[u][i]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < GQA_RATIO; ++i) {
                float mx = mrun[i];
                #pragma unroll
                for (int u = 0; u < AC_U; ++u) {
                    if (!valid[u]) s[u][i] = -INFINITY;
                    mx = fmaxf(mx, s[u][i]);
                }
                const float sc = exp2f(mrun[i] - mx);
                mrun[i] = mx;
                lrun[i] *= sc;
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[i][e] *= sc;
            }
            #pragma unroll
            for (int u = 0; u < AC_U; ++u) {
                float vf[8];
                if (valid[u]) {
                    if (is_new) ac_unpack8_half(b.v[u], vf);
                    else        ac_unpack8_kv<KV_FMT>(b.v[u], b.vs[u], vf);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) vf[e] = 0.0f;
                }
                #pragma unroll
                for (int i = 0; i < GQA_RATIO; ++i) {
                    const float pu = valid[u] ? exp2f(s[u][i] - mrun[i]) : 0.0f;
                    lrun[i] += pu;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[i][e] = fmaf(pu, vf[e], acc[i][e]);
                }
            }
        };

        if (owner) {
            AcKvBuf<KV_FMT> N;
            #pragma unroll
            for (int u = 0; u < AC_U; ++u) {
                const int m2 = (warp * AC_U + u) * 2 + half;
                N.k[u] = make_uint4(0, 0, 0, 0);
                N.v[u] = make_uint4(0, 0, 0, 0);
                N.ks[u] = 1.0f; N.vs[u] = 1.0f;
                N.kp[u] = -1; N.rp[u] = 0.0f;
                if (m2 == 0) {
                    N.k[u] = *reinterpret_cast<const uint4*>(s_nkv + 0 * HEAD_DIM + c16 * 8);
                    N.v[u] = *reinterpret_cast<const uint4*>(s_nkv + 1 * HEAD_DIM + c16 * 8);
                    N.kp[u] = p0;
                }
            }
            m1_step(N, true);
        }

        for (int base = c0; base < L_old; base += M1_STRIDE) {
            m1_step(bufA, false);
            if (base + M1_STRIDE < L_old) m1_load(bufA, base + M1_STRIDE);
            if (base + M1_STEP < L_old) {
                m1_step(bufB, false);
                if (base + M1_STRIDE + M1_STEP < L_old) m1_load(bufB, base + M1_STRIDE + M1_STEP);
            }
        }

        #pragma unroll
        for (int i = 0; i < GQA_RATIO; ++i) {
            const float mo = __shfl_xor_sync(0xffffffffu, mrun[i], 16);
            const float lo = __shfl_xor_sync(0xffffffffu, lrun[i], 16);
            const float mx = fmaxf(mrun[i], mo);
            const float f1 = exp2f(mrun[i] - mx), f2 = exp2f(mo - mx);
            lrun[i] = lrun[i] * f1 + lo * f2;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc[i][e] = acc[i][e] * f1 + __shfl_xor_sync(0xffffffffu, acc[i][e], 16) * f2;
            }
            mrun[i] = mx;
        }
        float* red_o = sm + L::RED_O;
        float* red_ml = sm + L::RED_ML;
        __syncthreads();
        if (half == 0) {
            #pragma unroll
            for (int i = 0; i < GQA_RATIO; ++i) {
                float4* dst = reinterpret_cast<float4*>(red_o + (warp * GQA_RATIO + i) * HEAD_DIM + c16 * 8);
                dst[0] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                dst[1] = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
                if (c16 == 0) {
                    red_ml[(warp * GQA_RATIO + i) * 2] = mrun[i];
                    red_ml[(warp * GQA_RATIO + i) * 2 + 1] = lrun[i];
                }
            }
        }
        __syncthreads();
        float* part = p.split_buf + size_t(g * CS + rank) * ROWS * AC_PSTR;
        const bool has_work = owner || (c0 < L_old);
        if (!has_work) {
            if (tid < ROWS) __stcg(reinterpret_cast<float2*>(part + tid * AC_PSTR + HEAD_DIM), make_float2(AC_NEG_INIT, 0.0f));
        } else {
            for (int idx = tid; idx < ROWS * (HEAD_DIM / 4); idx += AC_NT) {
                const int row = idx / (HEAD_DIM / 4), d4 = idx % (HEAD_DIM / 4);
                float mx = AC_NEG_INIT;
                #pragma unroll
                for (int k = 0; k < 8; ++k) mx = fmaxf(mx, red_ml[(k * GQA_RATIO + row) * 2]);
                float l = 0.0f;
                float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int w = k * GQA_RATIO + row;
                    const float f = exp2f(red_ml[w * 2] - mx);
                    l += red_ml[w * 2 + 1] * f;
                    const float4 a = reinterpret_cast<const float4*>(red_o + w * HEAD_DIM)[d4];
                    o.x += a.x * f; o.y += a.y * f; o.z += a.z * f; o.w += a.w * f;
                }
                __stcg(reinterpret_cast<float4*>(part + row * AC_PSTR) + d4, o);
                if (d4 == 0) __stcg(reinterpret_cast<float2*>(part + row * AC_PSTR + HEAD_DIM), make_float2(mx, l));
            }
        }
    } else {
        constexpr int NRP = L::NRP;
        constexpr int NTN = NRP / 8;
        constexpr int KM = AC_KT / 16;
        constexpr int PSTRIDE = L::PSTRIDE;

        __half* const sk = reinterpret_cast<__half*>(sm + L::SK);
        __half* const sv_sm = reinterpret_cast<__half*>(sm + L::SV);
        __half* const ps = reinterpret_cast<__half*>(sm + L::PS);
        float2* const itm = reinterpret_cast<float2*>(sm + L::ITM);
        const __half* const qh = reinterpret_cast<const __half*>(sm + L::QH);

        const int gid = lane >> 2;
        const int t4 = lane & 3;
        auto roff = [](int key, int ch8) -> int { return key * HEAD_DIM + ((ch8 ^ (key & 7)) * 8); };

        float oacc[NTN][4], mrow[NTN][2], lrow[NTN][2];
        #pragma unroll
        for (int n = 0; n < NTN; ++n) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) oacc[n][v] = 0.0f;
            mrow[n][0] = mrow[n][1] = AC_NEG_INIT;
            lrow[n][0] = lrow[n][1] = 0.0f;
        }

        auto consume = [&](const int nk, const int base, const bool is_new) {
            const int km = warp % nk;
            const int nn = warp / nk;
            if (nn < NTN) {
                float a4[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int ks = 0; ks < HEAD_DIM / 16; ++ks) {
                    uint32_t af[4], bfr[2];
                    const int q = lane >> 3;
                    const int key = km * 16 + (q & 1) * 8 + (lane & 7);
                    ac_ldsm_x4(cluster_smem_u32(sk + roff(key, ks * 2 + (q >> 1))), af);
                    const int row = nn * 8 + (lane & 7);
                    const int ch = ks * 2 + ((lane >> 3) & 1);
                    ac_ldsm_x2(cluster_smem_u32(qh + roff(row, ch)), bfr);
                    mma_m16n8k16_f32_f16(a4[0], a4[1], a4[2], a4[3],
                                         af[0], af[1], af[2], af[3],
                                         bfr[0], bfr[1],
                                         a4[0], a4[1], a4[2], a4[3]);
                }

                const int r0 = nn * 8 + 2 * t4;
                float scores[4];
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int key = km * 16 + gid + (v >> 1) * 8;
                    const int row = r0 + (v & 1);
                    const int t = row / GQA_RATIO;
                    const int j = base + key;
                    const int kp = is_new ? ((key < M) ? (p0 + key) : -1) : ((j < L_old) ? (hist_start + j) : -1);
                    const int d = p0 + t - kp;
                    const bool ok = (row < ROWS && kp >= 0 && d >= 0 && (is_new || (kp < p0 && (FULL || d < SWA_WINDOW))));
                    float s = a4[v] * AC_QSCALE;
                    if (ok && d < REL_EXTENT) {
                        const float* rl = sm + L::RELD + row * D_REL;
                        float bias = 0.0f;
                        if (is_new) {
                            #pragma unroll
                            for (int k = 0; k < D_REL; ++k) bias = fmaf(rl[k], sm[L::RELP0 + k * 8 + d], bias);
                        } else {
                            #pragma unroll
                            for (int k = 0; k < D_REL; ++k) bias = fmaf(rl[k], __bfloat162float(__ldg(p.rel_proj + k * REL_EXTENT + d)), bias);
                        }
                        s = fmaf(bias, AC_LOG2E, s);
                    }
                    scores[v] = ok ? s : -INFINITY;
                }
                float mx0 = fmaxf(scores[0], scores[2]), mx1 = fmaxf(scores[1], scores[3]);
                #pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                }
                mx0 = fmaxf(mx0, AC_NEG_INIT);
                mx1 = fmaxf(mx1, AC_NEG_INIT);
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int key = km * 16 + gid + (v >> 1) * 8;
                    const int row = r0 + (v & 1);
                    const float pf = exp2f(scores[v] - ((v & 1) ? mx1 : mx0));
                    const __half h = __float2half_rn(pf);
                    ps[row * PSTRIDE + key] = h;
                    ps[(NRP + row) * PSTRIDE + key] = __float2half_rn(pf - __half2float(h));
                    if (v & 1) s1 += pf; else s0 += pf;
                }
                #pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
                }
                if (gid == 0) {
                    itm[km * NRP + r0]     = make_float2(mx0, s0);
                    itm[km * NRP + r0 + 1] = make_float2(mx1, s1);
                }
            }
            __syncthreads();

            float f[KM][NTN][2];
            #pragma unroll
            for (int n = 0; n < NTN; ++n) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = n * 8 + 2 * t4 + h;
                    float2 it[KM];
                    float mn = mrow[n][h];
                    #pragma unroll
                    for (int k = 0; k < KM; ++k) {
                        it[k] = (k < nk) ? itm[k * NRP + r] : make_float2(AC_NEG_INIT, 0.0f);
                        mn = fmaxf(mn, it[k].x);
                    }
                    const float sc = exp2f(mrow[n][h] - mn);
                    float l = lrow[n][h] * sc;
                    #pragma unroll
                    for (int k = 0; k < KM; ++k) {
                        f[k][n][h] = exp2f(it[k].x - mn);
                        l += it[k].y * f[k][n][h];
                    }
                    oacc[n][h] *= sc;
                    oacc[n][h + 2] *= sc;
                    mrow[n][h] = mn;
                    lrow[n][h] = l;
                }
            }
            #pragma unroll
            for (int ks = 0; ks < KM; ++ks) {
                if (ks >= nk) break;
                uint32_t af[4];
                {
                    const int q = lane >> 3;
                    const int key = ks * 16 + (q >> 1) * 8 + (lane & 7);
                    ac_ldsm_x4_t(cluster_smem_u32(sv_sm + roff(key, warp * 2 + (q & 1))), af);
                }
                #pragma unroll
                for (int n = 0; n < NTN; ++n) {
                    uint32_t bfr[2];
                    float t[4] = {0.f, 0.f, 0.f, 0.f};
                    const __half* pr = ps + (n * 8 + (lane & 7)) * PSTRIDE + ks * 16 + ((lane >> 3) & 1) * 8;
                    ac_ldsm_x2(cluster_smem_u32(pr), bfr);
                    mma_m16n8k16_f32_f16(t[0], t[1], t[2], t[3],
                                         af[0], af[1], af[2], af[3],
                                         bfr[0], bfr[1],
                                         t[0], t[1], t[2], t[3]);
                    ac_ldsm_x2(cluster_smem_u32(pr + NRP * PSTRIDE), bfr);
                    mma_m16n8k16_f32_f16(t[0], t[1], t[2], t[3],
                                         af[0], af[1], af[2], af[3],
                                         bfr[0], bfr[1],
                                         t[0], t[1], t[2], t[3]);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) oacc[n][v] = fmaf(f[ks][n][v & 1], t[v], oacc[n][v]);
                }
            }
            __syncthreads();
        };

        if (owner) {
            for (int i = tid; i < 16 * (HEAD_DIM / 8); i += AC_NT) {
                const int key = i >> 4;
                const int ch8 = i & 15;
                if (key < M) {
                    *reinterpret_cast<uint4*>(sk + roff(key, ch8)) =
                        *reinterpret_cast<const uint4*>(s_nkv + key * HEAD_DIM + ch8 * 8);
                    *reinterpret_cast<uint4*>(sv_sm + roff(key, ch8)) =
                        *reinterpret_cast<const uint4*>(s_nkv + (M + key) * HEAD_DIM + ch8 * 8);
                } else {
                    *reinterpret_cast<uint4*>(sk + roff(key, ch8)) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(sv_sm + roff(key, ch8)) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();
            consume(1, 0, true);
        }

        for (int base = rank * AC_KT; base < L_old; base += CS * AC_KT) {
            for (int i = tid; i < AC_KT * (HEAD_DIM / 8); i += AC_NT) {
                const int key = i >> 4;
                const int ch8 = i & 15;
                const int j = base + key;
                if (j < L_old) {
                    const int kp = hist_start + j;
                    const bool use_bulk = FULL && (p.k_bulk_cache != nullptr) && (kp < tail_start);
                    const void* kc = use_bulk ? p.k_bulk_cache : p.k_cache;
                    const void* vc = use_bulk ? p.v_bulk_cache : p.v_cache;
                    const __half* ks = use_bulk ? p.k_bulk_scale : p.k_scale;
                    const __half* vs = use_bulk ? p.v_bulk_scale : p.v_scale;
                    const int slot = kp % (use_bulk ? p.bulk_kv_cap : p.kv_cap);
                    *reinterpret_cast<uint4*>(sk + roff(key, ch8)) =
                        load_kv_8elems_h2x4<KV_FMT>(kc, ks, slot, g, ch8);
                    *reinterpret_cast<uint4*>(sv_sm + roff(key, ch8)) =
                        load_kv_8elems_h2x4<KV_FMT>(vc, vs, slot, g, ch8);
                } else {
                    *reinterpret_cast<uint4*>(sk + roff(key, ch8)) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(sv_sm + roff(key, ch8)) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();
            consume(KM, base, false);
        }

        float* part = p.split_buf + size_t(g * CS + rank) * ROWS * AC_PSTR;
        const bool has_work = owner || (rank * AC_KT < L_old);
        if (!has_work) {
            if (tid < ROWS) __stcg(reinterpret_cast<float2*>(part + tid * AC_PSTR + HEAD_DIM), make_float2(AC_NEG_INIT, 0.0f));
        } else {
            #pragma unroll
            for (int n = 0; n < NTN; ++n) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int row = n * 8 + 2 * t4 + (v & 1);
                    const int dim = warp * 16 + gid + (v >> 1) * 8;
                    if (row < ROWS) __stcg(part + row * AC_PSTR + dim, oacc[n][v]);
                }
                if (warp == 0 && gid == 0) {
                    #pragma unroll
                    for (int v = 0; v < 2; ++v) {
                        const int row = n * 8 + 2 * t4 + v;
                        if (row < ROWS) __stcg(reinterpret_cast<float2*>(part + row * AC_PSTR + HEAD_DIM), make_float2(mrow[n][v], lrow[n][v]));
                    }
                }
            }
        }
    }

    // ---- Phase 4: Cluster Sync + Merge CS Partials + Sink + Sigmoid Gate + Owner Cache Writeback ----
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");

    for (int idx = tid; idx < ROWS * OD; idx += AC_NT) {
        const int row = idx / OD;
        const int dim = rank * OD + (idx % OD);
        const float* src = p.split_buf + size_t(g * CS) * ROWS * AC_PSTR + row * AC_PSTR;
        float2 ml[CS];
        #pragma unroll
        for (int q = 0; q < CS; ++q) {
            ml[q] = __ldcg(reinterpret_cast<const float2*>(src + (size_t)q * ROWS * AC_PSTR + HEAD_DIM));
        }
        const float sink = sm[L::SINK + row] * AC_LOG2E;
        float mx = sink;
        #pragma unroll
        for (int q = 0; q < CS; ++q) mx = fmaxf(mx, ml[q].x);
        float l = exp2f(sink - mx), a = 0.0f;
        #pragma unroll
        for (int q = 0; q < CS; ++q) {
            if (ml[q].y > 0.0f) {
                const float f = exp2f(ml[q].x - mx);
                l += ml[q].y * f;
                a += __ldcg(src + (size_t)q * ROWS * AC_PSTR + dim) * f;
            }
        }
        const float val = (a / l) * fast_sigmoid(sm[L::GATE + idx]);
        const size_t oidx = (size_t)(row / GQA_RATIO) * Q_DIM + (g * GQA_RATIO + (row % GQA_RATIO)) * HEAD_DIM + dim;
        if (p.out_gated) p.out_gated[oidx] = val;
        if (p.out_gated_h) p.out_gated_h[oidx] = __float2half(val);
    }

    if (owner) {
        if constexpr (KV_FMT == 0) {
            for (int idx = tid; idx < 2 * M * 16; idx += AC_NT) {
                const int kv = idx / (M * 16);
                const int m = (idx / 16) % M;
                const int c8 = idx & 15;
                const int slot = (p0 + m) % p.kv_cap;
                const uint4 u = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(s_nkv_raw) + (kv * M + m) * HEAD_DIM)[c8];
                __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(kv ? p.v_cache : p.k_cache) + ((size_t)slot * NUM_KV_HEADS + g) * HEAD_DIM;
                reinterpret_cast<uint4*>(dst)[c8] = u;
            }
        } else if constexpr (KV_FMT == 1) {
            for (int idx = tid; idx < 2 * M * 32; idx += AC_NT) {
                const int kv = idx / (M * 32);
                const int m = (idx / 32) % M;
                const int c4 = idx & 31;
                const int slot = (p0 + m) % p.kv_cap;
                uint32_t u = reinterpret_cast<const uint32_t*>(s_nkv_raw + (kv * M + m) * 64)[c4];
                uint8_t* dst = static_cast<uint8_t*>(kv ? p.v_cache : p.k_cache) + ((size_t)slot * NUM_KV_HEADS + g) * HEAD_DIM;
                reinterpret_cast<uint32_t*>(dst)[c4] = u;
                if (c4 == 0) {
                    __half* sc_dst = kv ? p.v_scale : p.k_scale;
                    sc_dst[(size_t)slot * NUM_KV_HEADS + g] = s_nkv_sc[(kv * M + m) * 2];
                }
            }
        } else {
            for (int idx = tid; idx < 2 * M * 32; idx += AC_NT) {
                const int kv = idx / (M * 32);
                const int m = (idx / 32) % M;
                const int c2 = idx & 31;
                const int slot = (p0 + m) % p.kv_cap;
                uint16_t u = (s_nkv_raw + (kv * M + m) * 32)[c2];
                uint8_t* dst = static_cast<uint8_t*>(kv ? p.v_cache : p.k_cache) + ((size_t)slot * NUM_KV_HEADS + g) * 64;
                reinterpret_cast<uint16_t*>(dst)[c2] = u;
                if ((c2 & 15) == 0) {
                    __half* sc_dst = kv ? p.v_scale : p.k_scale;
                    sc_dst[(size_t)slot * KV_Q4_SCALES_PER_TOK + g * 2 + (c2 >> 4)] = s_nkv_sc[(kv * M + m) * 2 + (c2 >> 4)];
                }
            }
        }
    }
}

template <int M, bool FULL, int KV_FMT, int CS>
static void dispatch_attn_cluster_inst(const AttnClusterParams& p, cudaStream_t stream) {
    constexpr size_t SMEM_BYTES = AttnClusterSmem<M, CS>::BYTES;
    static bool attr_set = false;
    if (!attr_set) {
        if constexpr (CS > 8) {
            CUDA_CHECK(cudaFuncSetAttribute(
                attn_cluster_decode_kernel<M, FULL, KV_FMT, CS>,
                cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        }
        if constexpr (SMEM_BYTES > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(
                attn_cluster_decode_kernel<M, FULL, KV_FMT, CS>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(SMEM_BYTES)));
        }
        attr_set = true;
    }
    launch_pdl_cluster(
        attn_cluster_decode_kernel<M, FULL, KV_FMT, CS>,
        dim3(CS, NUM_KV_HEADS), AC_NT, static_cast<int>(SMEM_BYTES), CS, stream, p);
}

template <bool FULL, int KV_FMT, int CS>
static void dispatch_attn_cluster_m_cs(const AttnClusterParams& p, int B, cudaStream_t stream) {
    switch (B) {
        case 1: dispatch_attn_cluster_inst<1, FULL, KV_FMT, CS>(p, stream); break;
        case 2: dispatch_attn_cluster_inst<2, FULL, KV_FMT, CS>(p, stream); break;
        case 3: dispatch_attn_cluster_inst<3, FULL, KV_FMT, CS>(p, stream); break;
        case 4: dispatch_attn_cluster_inst<4, FULL, KV_FMT, CS>(p, stream); break;
        case 5: dispatch_attn_cluster_inst<5, FULL, KV_FMT, CS>(p, stream); break;
        case 6: dispatch_attn_cluster_inst<6, FULL, KV_FMT, CS>(p, stream); break;
        case 7: dispatch_attn_cluster_inst<7, FULL, KV_FMT, CS>(p, stream); break;
        default: dispatch_attn_cluster_inst<8, FULL, KV_FMT, CS>(p, stream); break;
    }
}

template <int KV_FMT>
static bool supports_attn_cluster_16() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    if (get_attn_cluster_sm_count() < 64) {
        cached = 0;
        return false;
    }
    // Probe driver/hardware cluster limit using the largest M=8 smem footprint.
    // Cards like RTX 5080 (GB203, 84 SMs) cap cluster size below 16 (CUDA error 912);
    // fall back to CS=8 automatically whenever max_cluster < 16.
    constexpr size_t SMEM_MAX = AttnClusterSmem<8, 16>::BYTES;
    cudaError_t e1 = cudaFuncSetAttribute(
        attn_cluster_decode_kernel<8, true, KV_FMT, 16>,
        cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaError_t e2 = cudaSuccess;
    if constexpr (SMEM_MAX > 48 * 1024) {
        e2 = cudaFuncSetAttribute(
            attn_cluster_decode_kernel<8, true, KV_FMT, 16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(SMEM_MAX));
    }
    int max_cluster = 0;
    cudaError_t e3 = cudaErrorNotSupported;
    if (e1 == cudaSuccess && e2 == cudaSuccess) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(16, NUM_KV_HEADS);
        cfg.blockDim = AC_NT;
        cfg.dynamicSmemBytes = SMEM_MAX;
        e3 = cudaOccupancyMaxPotentialClusterSize(
            &max_cluster,
            attn_cluster_decode_kernel<8, true, KV_FMT, 16>,
            &cfg);
    }
    (void)cudaGetLastError();
    cached = (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess && max_cluster >= 16) ? 1 : 0;
    return cached != 0;
}

template <bool FULL, int KV_FMT>
static void dispatch_attn_cluster_m(const AttnClusterParams& p, int B, cudaStream_t stream) {
    const int sms = get_attn_cluster_sm_count();
    if constexpr (FULL) {
        if (supports_attn_cluster_16<KV_FMT>()) {
            dispatch_attn_cluster_m_cs<true, KV_FMT, 16>(p, B, stream);
            return;
        }
        dispatch_attn_cluster_m_cs<true, KV_FMT, 8>(p, B, stream);
    } else {
        // On 26-SM GPUs (RTX 5060), CS=4 (32 CTAs total across 8 KV heads) fits in 1-2 waves
        // with half the cluster barrier latency for window=512 local attention!
        if (sms < 64) {
            dispatch_attn_cluster_m_cs<false, KV_FMT, 4>(p, B, stream);
            return;
        }
        dispatch_attn_cluster_m_cs<false, KV_FMT, 8>(p, B, stream);
    }
}

} // namespace

void launch_attn_cluster_decode(
    const float* qrgs, const float* k_proj, const float* v_proj,
    const float* in_k, const float* in_v,
    const __nv_bfloat16* k_sconv_w, const __nv_bfloat16* v_sconv_w,
    const __nv_bfloat16* k_sconv_proj, const __nv_bfloat16* v_sconv_proj,
    float* k_ring, float* v_ring,
    const __nv_bfloat16* q_clip_scale, const __nv_bfloat16* rel_clip_scale,
    const __nv_bfloat16* rel_proj,
    void* k_cache, void* v_cache, __half* k_scale, __half* v_scale,
    const void* k_bulk_cache, const void* v_bulk_cache,
    const __half* k_bulk_scale, const __half* v_bulk_scale, int bulk_kv_cap,
    KVFormat kv_fmt, float* split_buf, float* out_gated, __half* out_gated_h,
    int kv_cap, bool is_global, int B, const int32_t* d_pos, cudaStream_t stream) {
    AttnClusterParams p{};
    p.qrgs = qrgs; p.k_proj = k_proj; p.v_proj = v_proj;
    p.in_k = in_k; p.in_v = in_v;
    p.k_sconv_w = k_sconv_w; p.v_sconv_w = v_sconv_w;
    p.k_sconv_proj = k_sconv_proj; p.v_sconv_proj = v_sconv_proj;
    p.k_ring = k_ring; p.v_ring = v_ring;
    p.q_clip_scale = q_clip_scale; p.rel_clip_scale = rel_clip_scale;
    p.rel_proj = rel_proj;
    p.k_cache = k_cache; p.v_cache = v_cache;
    p.k_scale = k_scale; p.v_scale = v_scale;
    p.k_bulk_cache = k_bulk_cache; p.v_bulk_cache = v_bulk_cache;
    p.k_bulk_scale = k_bulk_scale; p.v_bulk_scale = v_bulk_scale;
    p.bulk_kv_cap = bulk_kv_cap;
    p.split_buf = split_buf;
    p.out_gated = out_gated; p.out_gated_h = out_gated_h;
    p.d_pos = d_pos;
    p.kv_cap = kv_cap;
    p.zero = 0u;

    if (!is_global) {
        if (kv_fmt == KVFormat::FP8) dispatch_attn_cluster_m<false, 1>(p, B, stream);
        else if (kv_fmt == KVFormat::Q4) dispatch_attn_cluster_m<false, 2>(p, B, stream);
        else dispatch_attn_cluster_m<false, 0>(p, B, stream);
    } else if (kv_fmt == KVFormat::FP8) {
        dispatch_attn_cluster_m<true, 1>(p, B, stream);
    } else if (kv_fmt == KVFormat::Q4) {
        dispatch_attn_cluster_m<true, 2>(p, B, stream);
    } else {
        dispatch_attn_cluster_m<true, 0>(p, B, stream);
    }
}

void launch_vec_add(const float* a, const float* b, float* out, int n, cudaStream_t stream) {
    vec_add_kernel<<<(n + 255) / 256, 256, 0, stream>>>(a, b, out, n);
}

void launch_copy_block(const float* src, float* blocks, int max_blocks, int slot_idx, int B, cudaStream_t stream) {
    int total = B * HIDDEN;
    copy_block_kernel<<<(total + 255) / 256, 256, 0, stream>>>(src, blocks, max_blocks, slot_idx, B);
}

void launch_extract_block(const float* blocks, int max_blocks, int slot_idx, float* dst, int B, cudaStream_t stream) {
    int total = B * HIDDEN;
    extract_block_kernel<<<(total + 255) / 256, 256, 0, stream>>>(blocks, max_blocks, slot_idx, dst, B);
}

} // namespace squid
