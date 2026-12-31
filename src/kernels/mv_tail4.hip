// Device-grouped R11 prefill only. Keep the existing MMQ readers and their
// code generation independent of this experiment, including the flag-off case.
#include "common.cuh"
#include "vecdotq.cuh"
#include "r23_tail4.h"
#include "mv_share.h"
#include "tail4_asm.inc"
#include "prio.cuh"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace g9 {
namespace tail4 {

// Reuse the production load, R11 decoder and dot routines without instantiating
// the generic kernels. Their dependent QT<T> references only need a declaration.
template <ggml_type T> struct QT;
static constexpr int g_of(int bs) { return bs % 4 == 0 ? 1 : bs % 2 == 0 ? 2 : 4; }
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#define GAS __attribute__((address_space(1)))
#include "mv_fast.inc"
#include "mv_mmq.inc"

template <ggml_type T> constexpr int BS = T == GGML_TYPE_Q4_K ? sizeof(block_q4_K) :
                                           T == GGML_TYPE_Q5_K ? sizeof(block_q5_K) : sizeof(block_q6_K);
template <ggml_type T> constexpr int words = g_of(BS<T>) * BS<T> / 4;
static_assert(words<GGML_TYPE_Q4_K> == 36 && words<GGML_TYPE_Q5_K> == 44 && words<GGML_TYPE_Q6_K> == 105);
static_assert(QK8_1 == 32 && sizeof(block_q8_1) == 36);

// Same register windows as mmqk_block, including the shared Q6 scale word
// at 52. Each test is wave-uniform and covers a complete TB4 load and dot.
// ASM (Q4_K, Q5_K): each chunk's token loop as tail4_asm.py's asm block (y words of the next 2 tokens loading while 2
// compute), same arithmetic and order. PR: the G9_PRIO variant of the chunks (prio.cuh)
template <ggml_type T, int K, int b, bool ASM, int PR>
static __device__ __forceinline__ void block(const uint8_t * sb, int lane, const CAS int * y, int nr, float (&acc)[16]) {
    constexpr int W = words<T>, A = (b * BS<T> / 16) * 4, end = ((b + 1) * BS<T> + 3) / 4;
    constexpr int NW = (end <= W / 4 * 4 ? (end + 3) / 4 * 4 : end) - A;
    uint32_t wv[NW];
    mmqk_load<W, A, NW>(sb, lane, wv);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int q[16];
        float s[4];
        q4_r11_mmq_decode<T, b>(wv, c, q, s);
        const CAS int * yj = y + (b * 8 + 2 * c) * 9;
        if constexpr (ASM) {
            static_assert(T != GGML_TYPE_Q6_K, "tail4 asm: Q4_K / Q5_K");
            const uint64_t yb = (uint64_t) (uintptr_t) yj;
            if constexpr (K == 2048) G9_T4_Q45_2048(PR, acc, q, s, yb, nr);
            else G9_T4_Q45_512(PR, acc, q, s, yb, nr);
            continue;
        }
#pragma unroll
        for (int t = 0; t < 16; t += 4) {
            if (t >= nr) continue;
            int yv[4][18];
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int i = 0; i < 18; ++i) yv[u][i] = yj[(t + u) * (K / 32 * 9) + i];
#pragma unroll
            for (int u = 0; u < 4; ++u) Mmqk<T>::dot(q, s, (const int *) yv[u], acc[t + u]);
        }
    }
}

template <int K> constexpr int rows = K == 2048 ? 512 : 2048;
// WB waves a block, wave w on row group blockIdx.x * WB + w. With WB = 4 an item's row groups run as one block on one
// CU: its waves read the same y words, so the scalar cache fetches them from L2 once instead of once a row group.
// Waves a SIMD: 3 with the asm chunks (<= 84 VGPRs), else 4 (<= 64). Each lane's arithmetic is unchanged.
template <ggml_type T, int K, int WB, bool ASM, int PR = 0>
__global__ void __launch_bounds__(64 * WB) __attribute__((amdgpu_waves_per_eu(WB == 1 ? G9_MMQK_WPE : ASM ? 3 : 4)))
k_r23_tail4(const uint8_t * __restrict__ W, const int2 * __restrict__ items,
            const int * __restrict__ y, float * __restrict__ out) {
    constexpr int N = rows<K>, G = g_of(BS<T>), nsb = K / (256 * G), stride = words<T> * 256;
    const int2 it = items[blockIdx.y];
    const int nr = it.x >> 16;
    if (!nr) return; // (0,0) filler
    const int e = it.x & 0xffff, lane = threadIdx.x % 64;
    const int rg = blockIdx.x * WB + (WB == 1 ? 0 : __builtin_amdgcn_readfirstlane(threadIdx.x / 64));
    const uint8_t * base = W + ((size_t) e * (N / 64) + rg) * (nsb * stride);
    const CAS int * y0 = (const CAS int *) y + (size_t) it.y * (K / 32 * 9);
    float acc[16] = {};
    if constexpr (PR == 2) G9_SETPRIO(1);
    if constexpr (PR == 3) G9_SETPRIO(3);
#pragma unroll 1
    for (int j = 0; j < nsb; ++j) {
        const uint8_t * sb = base + j * stride;
        const CAS int * yj = y0 + j * G * 8 * 9;
        block<T, K, 0, ASM, PR>(sb, lane, yj, nr, acc);
        if constexpr (G == 2) block<T, K, 1, ASM, PR>(sb, lane, yj, nr, acc);
    }
    if constexpr (PR >= 2) G9_SETPRIO(0);
    float * o = out + (size_t) it.y * N + rg * 64 + lane;
#pragma unroll
    for (int t = 0; t < 16; t += 4)
        if (t < nr)
#pragma unroll
            for (int u = 0; u < 4; ++u) o[(t + u) * N] = acc[t + u];
}

// G9_TAIL4_WB (default 4; 1: a wave a block as before), G9_TAIL4_ASM (default 1; 0: the C++ token loop). Both off: as before.
template <ggml_type T, int K>
static void launch(const uint8_t * W, const int * items, int n, const void * y, float * out, hipStream_t stream) {
    if constexpr (T == GGML_TYPE_Q4_K || (T == GGML_TYPE_Q6_K && K == 2048)) {   // G9_MMQK_SHARE: Q5_K and the 512-column Q6_K measured no faster there
        static const V4Layout L = [] { V4Layout l = v4_layout(T, K, rows<K>); l.r11 = true; return l; }();   // match() checked it
        if (mv_mmqk_share(L, W, 16, items, n, y, K / 32, out, rows<K>, stream)) return;
    }
    static const int wb = getenv("G9_TAIL4_WB") && atoi(getenv("G9_TAIL4_WB")) == 1 ? 1 : 4;
    static const bool asm_ = T != GGML_TYPE_Q6_K && !(getenv("G9_TAIL4_ASM") && !strcmp(getenv("G9_TAIL4_ASM"), "0"));
    for (int i = 0; i < n; i += 65535) {
        const dim3 grid(rows<K> / 64 / wb, (unsigned) std::min(65535, n - i));
        const int2 * it = (const int2 *) items + i;
        if (wb == 1 && !asm_) k_r23_tail4<T, K, 1, false><<<grid, 64, 0, stream>>>(W, it, (const int *) y, out);
        else if (wb == 1) {
            if constexpr (T != GGML_TYPE_Q6_K) k_r23_tail4<T, K, 1, true><<<grid, 64, 0, stream>>>(W, it, (const int *) y, out);
        } else if (!asm_) k_r23_tail4<T, K, 4, false><<<grid, 256, 0, stream>>>(W, it, (const int *) y, out);
        else if constexpr (T != GGML_TYPE_Q6_K)
            G9_PRIO_LAUNCH(prio_variant(PRIO_TAIL4), PR, k_r23_tail4<T, K, 4, true, PR><<<grid, 256, 0, stream>>>(W, it, (const int *) y, out));
    }
}

template <ggml_type T, int K>
static R23Tail4Reader match(const V4Layout & L) {
    constexpr int N = rows<K>, G = g_of(BS<T>), nsb = K / (256 * G);
    constexpr size_t rg = nsb * words<T> * 256;
    if (L.K != K || L.N != N || L.n_rg != N / 64 || L.blck != 256 || L.bs != BS<T> || L.g != G ||
        L.W != words<T> || L.nsb_full != nsb || L.rg_bytes != rg || L.mat_bytes != rg * (N / 64)) return nullptr;
    return launch<T, K>;
}

template <int K>
static R23Tail4Reader pick(const V4Layout & L) {
    switch (L.type) {
        case GGML_TYPE_Q4_K: if constexpr (K == 2048) return match<GGML_TYPE_Q4_K, K>(L);
                             return nullptr;
        case GGML_TYPE_Q5_K: return match<GGML_TYPE_Q5_K, K>(L);
        case GGML_TYPE_Q6_K: return match<GGML_TYPE_Q6_K, K>(L);
        default: return nullptr;
    }
}

// G9_T4_SWIGLU: the up matrix with k_swiglu_q8 in the epilogue. Same item loop as k_r23_tail4 (same acc bits), then for each
// row t of the item: h = silu(g) * u with g from the gate launch's output, as q8_1 (q8_1_store's formula and reductions)
// straight into the down projection's input; the up floats are never written and k_swiglu_q8 does not run.
// A row's 32-groups are the 32-lane halves of a wave (column rg * 64 + lane).
template <int R> static __device__ __forceinline__ int ror_i(int x) { return __builtin_amdgcn_update_dpp(0, x, 0x120 + R, 0xf, 0xf, false); }

template <ggml_type T, int K, bool ASM, int PR = 0>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(ASM ? 3 : 4)))
k_r23_tail4_sw(const uint8_t * __restrict__ W, const int2 * __restrict__ items, const int * __restrict__ y,
               const float * __restrict__ gp, block_q8_1 * __restrict__ hq) {
    constexpr int N = rows<K>, G = g_of(BS<T>), nsb = K / (256 * G), stride = words<T> * 256;
    const int2 it = items[blockIdx.y];
    const int nr = it.x >> 16;
    if (!nr) return; // (0,0) filler
    const int e = it.x & 0xffff, lane = threadIdx.x % 64;
    const int rg = blockIdx.x * 4 + __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const uint8_t * base = W + ((size_t) e * (N / 64) + rg) * (nsb * stride);
    const CAS int * y0 = (const CAS int *) y + (size_t) it.y * (K / 32 * 9);
    float acc[16] = {};
    if constexpr (PR == 2) G9_SETPRIO(1);
    if constexpr (PR == 3) G9_SETPRIO(3);
#pragma unroll 1
    for (int j = 0; j < nsb; ++j) {
        const uint8_t * sb = base + j * stride;
        const CAS int * yj = y0 + j * G * 8 * 9;
        block<T, K, 0, ASM, PR>(sb, lane, yj, nr, acc);
        if constexpr (G == 2) block<T, K, 1, ASM, PR>(sb, lane, yj, nr, acc);
    }
    if constexpr (PR >= 2) G9_SETPRIO(0);
    const int k = rg * 64 + lane;
    const float * g = gp + (size_t) it.y * N + k;
    block_q8_1 * h = hq + (size_t) it.y * (N / 32) + k / 32;
    // 4 rows at a time (rows >= nr: row 0's values, not stored) so the loads, exps, divides and lane exchanges overlap;
    // max / sum over each 32-lane half: row_ror 8, 4, 2, 1 inside 16-lane rows, then the other row (exact in any order)
#pragma unroll
    for (int t0 = 0; t0 < 16; t0 += 4) {
        if (t0 >= nr) break;
        float v[4], am[4], d[4];
        int qs[4], sm[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float gg = g[(size_t) (t0 + u < nr ? t0 + u : 0) * N];
            v[u] = (gg / (1.0f + expf(-gg))) * acc[t0 + u];
            am[u] = fabsf(v[u]);
        }
        // amax >= 0: the largest bit pattern is the largest value (fmaxf's result for any non-NaN input)
        int ab[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) ab[u] = __float_as_int(am[u]);
#pragma unroll
        for (int u = 0; u < 4; ++u) ab[u] = max(ab[u], ror_i<8>(ab[u]));
#pragma unroll
        for (int u = 0; u < 4; ++u) ab[u] = max(ab[u], ror_i<4>(ab[u]));
#pragma unroll
        for (int u = 0; u < 4; ++u) ab[u] = max(ab[u], ror_i<2>(ab[u]));
#pragma unroll
        for (int u = 0; u < 4; ++u) ab[u] = max(ab[u], ror_i<1>(ab[u]));
#pragma unroll
        for (int u = 0; u < 4; ++u) am[u] = __int_as_float(max(ab[u], __shfl_xor(ab[u], 16, 32)));
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            d[u] = am[u] / 127.0f;
            const int8_t q = am[u] == 0.0f ? 0 : roundf(v[u] / d[u]);
            qs[u] = q; sm[u] = q;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) sm[u] += ror_i<8>(sm[u]);
#pragma unroll
        for (int u = 0; u < 4; ++u) sm[u] += ror_i<4>(sm[u]);
#pragma unroll
        for (int u = 0; u < 4; ++u) sm[u] += ror_i<2>(sm[u]);
#pragma unroll
        for (int u = 0; u < 4; ++u) sm[u] += ror_i<1>(sm[u]);
#pragma unroll
        for (int u = 0; u < 4; ++u) sm[u] += __shfl_xor(sm[u], 16, 32);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (t0 + u >= nr) break;
            block_q8_1 * b = h + (size_t) (t0 + u) * (N / 32);
            b->qs[k % 32] = (int8_t) qs[u];
            if (k % 32 == 0) b->ds = make_half2(d[u], d[u] * sm[u]);
        }
    }
}

template <ggml_type T, int K>
static bool sw_launch(const V4Layout & L, const uint8_t * W, const int * items, int n, const void * y, const float * gp,
                      void * hq, hipStream_t stream) {
    constexpr int N = rows<K>, G = g_of(BS<T>), nsb = K / (256 * G);
    constexpr size_t rgb = nsb * words<T> * 256;
    if (L.K != K || L.N != N || L.n_rg != N / 64 || L.blck != 256 || L.bs != BS<T> || L.g != G ||
        L.W != words<T> || L.nsb_full != nsb || L.rg_bytes != rgb || L.mat_bytes != rgb * (N / 64)) return false;
    static const bool asm_ = T != GGML_TYPE_Q6_K && !(getenv("G9_TAIL4_ASM") && !strcmp(getenv("G9_TAIL4_ASM"), "0"));
    for (int i = 0; i < n; i += 65535) {
        const dim3 grid(N / 64 / 4, (unsigned) std::min(65535, n - i));
        const int2 * it = (const int2 *) items + i;
        if (!asm_) k_r23_tail4_sw<T, K, false><<<grid, 256, 0, stream>>>(W, it, (const int *) y, gp, (block_q8_1 *) hq);
        else if constexpr (T != GGML_TYPE_Q6_K)
            G9_PRIO_LAUNCH(prio_variant(PRIO_TAIL4), PR, k_r23_tail4_sw<T, K, true, PR><<<grid, 256, 0, stream>>>(W, it, (const int *) y, gp, (block_q8_1 *) hq));
    }
    return true;
}

} // namespace tail4

bool r23_tail4_plan(const DevMat * const weights[3], const int nc[3], int E, int F, int ne, R23Tail4Reader readers[3]) {
    static const bool on = [] { const char * v = getenv("G9_R23_TAIL4"); return v && !strcmp(v, "1"); }();
    if (!on || E != 2048 || F != 512) return false;
    static const int tb = [] { const char * v = getenv("G9_MMQK_TB"); return v ? atoi(v) : 4; }();
    if (tb != 4) return false;
    // The caller has already checked standard MMQ (including the mmq_k tune override).
    for (int j = 0; j < 3; ++j) {
        const auto & L = weights[j]->L;
        if (nc[j] != 16 || !L.r11 || L.row || L.r4 || L.rem || L.W_tail || L.cut != 1 ||
            L.n_mat != ne || L.bytes != L.mat_bytes * ne) return false;
        readers[j] = j == 2 ? tail4::pick<512>(L) : tail4::pick<2048>(L);
        if (!readers[j]) return false;
    }
    return true;
}

// G9_T4_SWIGLU (default 1): the up launch of a tail4 layer with k_swiglu_q8 fused (k_r23_tail4_sw). Only when
// the tail4 gate tune is on and the up matrix has a tail4 layout and is not merged with the gate. False: nothing launched.
bool r23_tail4_up_swiglu(const DevMat & Wu, const int * items, int n, const void * y, const float * gp, void * hq, hipStream_t stream) {
    static const bool on = !getenv("G9_T4_SWIGLU") || atoi(getenv("G9_T4_SWIGLU")) != 0;
    const auto & L = Wu.L;
    if (!on || L.K != 2048) return false;
    switch (L.type) {
        case GGML_TYPE_Q4_K: return tail4::sw_launch<GGML_TYPE_Q4_K, 2048>(L, Wu.d, items, n, y, gp, hq, stream);
        case GGML_TYPE_Q5_K: return tail4::sw_launch<GGML_TYPE_Q5_K, 2048>(L, Wu.d, items, n, y, gp, hq, stream);
        case GGML_TYPE_Q6_K: return tail4::sw_launch<GGML_TYPE_Q6_K, 2048>(L, Wu.d, items, n, y, gp, hq, stream);
        default: return false;
    }
}

} // namespace g9
