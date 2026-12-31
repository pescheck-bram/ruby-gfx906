// k_mmq_sg (G9_MMQ_SG, default 1; 0: k_mmq_pf for every shape): the Q8_0 v4 prompt GEMM with lane = row and the
// activations in SGPRs, no LDS. A wave: the 64 rows of one v4 row group x 32 tokens; a block: 4 waves on 4 consecutive
// row groups and the same 32 tokens (they read the same activation words through one CU's scalar cache). The k loop is
// one generated asm block (mmq_sg_asm.py, which explains the schedule). Per output the arithmetic is k_mmq_pf's, with the
// same k range per split (kc): bit-identical outputs and partial sums.
// Why: at the 190 W cap k_mmq_pf holds ~1400 MHz; the same dot4/cvt/mul/fma per output with one operand from an SGPR and
// no LDS traffic costs less energy, so this kernel holds ~1580 MHz. Isolated, 190 W, T 1920: N 12288 K 2048 -12.7 %,
// N 9216 -11.8 %, N 8192 K 256 -10 %, N 2048 -3.9 %; N 1024 (+25 %: 240 blocks on 180 slots) and the split-K N 384
// (+27 %) stay on k_mmq_pf (launch: N >= 2048, no split-K).
// Block order: groups of 8 row blocks, the token tiles inside a group (a group's weights and the tiles' activations
// stay in L2): -12 % kernel time against plain token-fastest order. Block order only: same bits.
// G9_MMQ_SGS (default 0; 1: 16 tokens a wave, 2: 32): the shapes left on k_mmq_pf (N < 2048 or split-K: the hc down
// projection 260 x 8192 and the shared expert's gate + up 1024 x 2048) here too. k_mmq_pf computes whole 128-row tiles
// (384 rows for 260) on 30.7 KB of LDS. TB 16 doubles the blocks (512 for either shape at 2048 tokens: no short last
// round on 180 slots). Nw: the rows this launch computes (whole 64-row groups); the last group's N - Nw <= 8 rows run in
// k_mmq_sgt, a wave 64 tokens. The same k range per split and the same sums per output as k_mmq_pf: bit-identical.
#include "mmq_sg_asm.inc"
template <int TB>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(3, 3), amdgpu_num_vgpr(84)))
k_mmq_sg(const int8_t * __restrict__ xq, const float * __restrict__ xd, SplitOut so, int N, int K, int T, int kc,
         float * __restrict__ part, Q8Src q8, int Nw) {
    constexpr int GM = 8;
    static_assert(TB == 32 || TB == 16, "mmq_sg_asm.py's two token widths");
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int L = blockIdx.x + blockIdx.y * gridDim.x, per = GM * gridDim.x, g = L / per, rem = L % per;
    const int gm = min(GM, (int) gridDim.y - g * GM), rb = g * GM + rem % gm, tt = rem / gm;
    const int n0 = (rb * 4 + wave) * 64, t0 = tt * TB, nt = min(TB, T - t0);
    if (n0 >= Nw) return;   // the whole wave (no barriers)
    // the wave's matrix, from n0 (uniform). The launch requires every matrix start c0 % 128 == 0, so a 64-row group is
    // in one matrix; a clamped row (n0 + lane >= N) reads its lane of the last group and is not stored (k_mmq_pf)
    const uint8_t * wb = q8.base[0];
    size_t rgb = q8.rg_bytes[0];
    int64_t c0 = 0;
#pragma unroll
    for (int m = 1; m < 4; ++m)
        if (m < q8.n && n0 >= q8.c0[m]) { wb = q8.base[m]; rgb = q8.rg_bytes[m]; c0 = q8.c0[m]; }
    const int nr = (int) (min(n0 + lane, N - 1) - c0);
    const uint32_t wo = (uint32_t) ((size_t) (nr / 64) * rgb + 16 * lane);   // < 4 GiB: checked at launch
    const uint32_t wot = wo + 4096 - 12 * lane;   // the lane's tail word
    const int kb = blockIdx.z * kc, ke = min(K, kb + kc);
    typedef int i4v __attribute__((ext_vector_type(4)));
    const uint64_t wa = (uint64_t) (uintptr_t) wb;
    const i4v rw = {(int) (uint32_t) wa, (int) (uint32_t) (wa >> 32), -1, 0x00020000};   // raw buffer resource (gfx9)
    const uint32_t ns = (uint32_t) ((ke - kb) / 64);   // superblocks, even (kc % 128 == 0)
    uint32_t sw = (uint32_t) (kb / 64) * 4352u, cnt = ns;
    const uint32_t swl = (uint32_t) (kb / 64 + ns - 1) * 4352u;
    // activations: the tile's first token; byte offsets of token t, k: t K + k (quants), t K / 8 + k / 8 (scales):
    // < 2^31, checked at launch
    const uint64_t yq = (uint64_t) (uintptr_t) (xq + (size_t) t0 * K), yd = (uint64_t) (uintptr_t) (xd + (size_t) t0 * (K / 32));
    const uint32_t kq = (uint32_t) K, kd = (uint32_t) K / 8;
    uint32_t koq = (uint32_t) kb, kod = (uint32_t) kb / 8, oqm = (uint32_t) (nt - 1) * kq + koq, odm = (uint32_t) (nt - 1) * kd + kod;
    uint32_t oq, od;
    // the L2 prefetch's per-lane token offset (lane % 32: the tile's tokens, clamped) and its last k
    const uint32_t ptb = (uint32_t) min(lane % TB, nt - 1) * kq, ptm = ptb + (uint32_t) (ke - 64);
    float acc[TB] = {};
    if constexpr (TB == 32) G9_MMQ_SG_ASM(acc);
    else G9_MMQ_SG16_ASM(acc);
    const int n = n0 + lane;
    if (n >= Nw) return;
    if (part) {
        float * pz = part + (size_t) blockIdx.z * T * N + n;
#pragma unroll
        for (int t = 0; t < TB; ++t) if (t < nt) pz[(int64_t) (t0 + t) * N] = acc[t];
        return;
    }
    float * yb = so.y[0];   // the output of row n, as k_mmq_pf finds it
    int64_t d0 = 0, d1 = so.c0[1];
#pragma unroll
    for (int m = 1; m < 4; ++m)
        if (m < so.n && n >= so.c0[m]) { yb = so.y[m]; d0 = so.c0[m]; d1 = so.c0[m + 1]; }
    float * y = yb + (n - d0);
#pragma unroll
    for (int t = 0; t < TB; ++t) if (t < nt) y[(int64_t) (t0 + t) * (d1 - d0)] = acc[t];
}

// G9_MMQ_SGS: rows [Nw, N) of k_mmq_sg's launch, at most 8 (the first rows of the last 64-row group, in the last
// matrix). Lane = token, a wave 64 tokens; grid (token waves, splits). Per output k_mmq_pf's arithmetic: each 32-k
// block's exact int32 dot, then acc = fma(x scale * w scale, (float) dot, acc), blocks in k order within the split.
__global__ void __launch_bounds__(64)
k_mmq_sgt(const int8_t * __restrict__ xq, const float * __restrict__ xd, SplitOut so, int N, int K, int T, int kc,
          float * __restrict__ part, Q8Src q8, int Nw) {
    constexpr int RM = 8;
    const int lane = threadIdx.x, t = blockIdx.x * 64 + lane, tc = min(t, T - 1), R = N - Nw;
    const uint8_t * wb = q8.base[0];
    size_t rgb = q8.rg_bytes[0];
    int64_t c0 = 0;
#pragma unroll
    for (int m = 1; m < 4; ++m)
        if (m < q8.n && Nw >= q8.c0[m]) { wb = q8.base[m]; rgb = q8.rg_bytes[m]; c0 = q8.c0[m]; }
    const uint8_t * rgp = wb + (size_t) ((Nw - c0) / 64) * rgb;   // the tail rows' group: row r is its lane r
    const int kb = blockIdx.y * kc, ke = min(K, kb + kc);
    const uint32_t * xt = (const uint32_t *) (xq + (size_t) tc * K);
    const float * xs = xd + (size_t) tc * (K / 32);
    float acc[RM] = {};
    for (int k = kb; k < ke; k += 64) {
        uint32_t x[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = xt[k / 4 + i];
        const float d0 = xs[k / 32], d1 = xs[k / 32 + 1];
        const uint8_t * sb = rgp + (size_t) (k / 64) * 4352;
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (r >= R) continue;
            uint32_t w[17];
#pragma unroll
            for (int j = 0; j < 16; ++j) w[j] = ((const uint32_t *) (sb + (j / 4) * 1024 + 16 * r))[j % 4];
            w[16] = *(const uint32_t *) (sb + 4096 + 4 * r);
            __half_raw h0, h1;
            h0.x = (uint16_t) (w[0] & 0xffffu); h1.x = (uint16_t) (w[8] >> 16);
            const float s0 = __half2float(__half(h0)), s1 = __half2float(__half(h1));
            int a = 0, b = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                a = __builtin_amdgcn_sdot4((int) ((w[i] >> 16) | (w[i + 1] << 16)), (int) x[i], a, false);
                b = __builtin_amdgcn_sdot4((int) w[9 + i], (int) x[8 + i], b, false);
            }
            acc[r] = fmaf(d0 * s0, (float) a, acc[r]);
            acc[r] = fmaf(d1 * s1, (float) b, acc[r]);
        }
    }
    if (t >= T) return;
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        if (r >= R) continue;
        const int n = Nw + r;
        if (part) { part[(size_t) blockIdx.y * T * N + (int64_t) t * N + n] = acc[r]; continue; }
        float * yb = so.y[0];
        int64_t e0 = 0, e1 = so.c0[1];
#pragma unroll
        for (int m = 1; m < 4; ++m)
            if (m < so.n && n >= so.c0[m]) { yb = so.y[m]; e0 = so.c0[m]; e1 = so.c0[m + 1]; }
        yb[(n - e0) + (int64_t) t * (e1 - e0)] = acc[r];
    }
}
