// G9_PRIO (default 0: off; 1..3) and G9_PRIO_K (kernel mask, default all): s_setprio in the prefill GEMM kernels, an A/B
// switch. s_setprio p (0..3, a wave starts at 0) is the wave's priority for its SIMD's instruction issue; it moves no
// value, so every variant keeps the bits. Tensile's Vega20 kernels set 1 for their multiply loop (AggressivePerfMode).
//   1: priority 1 in the multiply loop
//   2: 1 from the kernel's first loads on
//   3: 2 in the multiply loop, 3 for the loads (first and next), so a wave asks for its data before others multiply
// After the loop every variant is back at 0: the stores of a wave that is done give way to the others' loops.
// No wave holds a raised priority at a barrier or while it writes what a barrier's waiters wait for (the generators
// mmq_pf_asm.py, mmq_sg_asm.py and tail4_asm.py say where for each kernel; k_mmqk_share: mv_share.hip).
#pragma once
#include <cstdlib>

namespace g9 {

enum { PRIO_SG = 1, PRIO_SHARE = 2, PRIO_PF = 4, PRIO_TAIL4 = 8 };   // G9_PRIO_K bits: k_mmq_sg, k_mmqk_share, k_mmq_pf, k_r23_tail4

static inline int prio_variant(int kernel) {
    static const int v = [] { const char * e = getenv("G9_PRIO"); const int p = e ? atoi(e) : 0; return p >= 1 && p <= 3 ? p : 0; }();
    static const int mask = [] { const char * e = getenv("G9_PRIO_K"); return e ? atoi(e) : 15; }();
    return mask & kernel ? v : 0;
}

} // namespace g9

#define G9_SETPRIO(p) asm volatile("s_setprio " #p)
// the statement launch (a kernel launch naming the constant PR) for variant v
#define G9_PRIO_LAUNCH(v, PR, ...) do { \
    switch (v) { \
        case 1: { constexpr int PR = 1; __VA_ARGS__; break; } \
        case 2: { constexpr int PR = 2; __VA_ARGS__; break; } \
        case 3: { constexpr int PR = 3; __VA_ARGS__; break; } \
        default: { constexpr int PR = 0; __VA_ARGS__; break; } \
    } } while (0)
