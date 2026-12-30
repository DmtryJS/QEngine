# lane_asm.S — hand-scheduled AVX2 inner loops for the Qwen3.8 host-lane spike (Haswell / E5-2678 v3).
#
# One "row" of a 16-row tile pair, 4 tokens, int4 weights (u = w + 8, kept unsigned) x int16 activations.
# Registers: ymm8..11 int32 accumulators (tokens 0..3), ymm12..15 float accumulators, ymm0..5 temps.
# Pointers advance by constants (no address arithmetic inside the loops).
#
# Activation layout (ActP): q[CHUNKS][4][64] int16 -> per gi: chunk stride 512 B, token stride 128 B, sub 32 B
#                          s[GROUPS][4] float, sumq[GROUPS][4] int32  (gi stride 16 B, token 4 B)
# Weight bytes: chunk stride 512 B, 16-byte sub-blocks; per gi stride 1024 B.
#
# struct GuArgs {
#   0  const char* p       weights (this row pair, gi 0)
#   8  const int16_t* act  activations q
#  16  const float* s
#  24  const int32_t* q
#  32  const char* sp      weight scales of this row (gi stride 32 B)
#  40  float* out          4 floats
#  48  int ngi
#  52  int shift           0 = low nibbles (row g), 1 = high nibbles (row g+8)
#  56  const char* pf      prefetch pointer: the same row-pair offset of the NEXT row pair (p + 64)
# }
# struct DnArgs {
#   0  const char* p        weights (2 chunks, +512)
#   8  const int16_t* act   activations dq
#  16  const float* ds      4 floats
#  24  const int32_t* dsumq 4 int32
#  32  const char* sp       weight scales: [gp] at +0, [gp+8] at +16
#  40  float* out           out[0..3] (row g)
#  48  int shift
#  56  const char* pf      prefetch pointer (p + 64 of the next row pair)
# }

    .intel_syntax noprefix
    .text

# one 16-byte sub-block: 16 weight slots -> 16 int16 (both rows) -> 4 token madds
# %1 = weight offset, %2 = act offset
.macro GUSUB woff, aoff, SHIFT
    vmovdqu   xmm0, [rbx + \woff]
    .if \SHIFT == 0
    vpand     xmm1, xmm0, xmm7
    .else
    vpsrlw    xmm1, xmm0, 4
    vpand     xmm1, xmm1, xmm7
    .endif
    vpmovzxbw ymm2, xmm1
    vpmaddwd  ymm3, ymm2, [r8 + \aoff]
    vpaddd    ymm8, ymm8, ymm3
    vpmaddwd  ymm3, ymm2, [r8 + \aoff + 128]
    vpaddd    ymm9, ymm9, ymm3
    vpmaddwd  ymm3, ymm2, [r8 + \aoff + 256]
    vpaddd    ymm10, ymm10, ymm3
    vpmaddwd  ymm3, ymm2, [r8 + \aoff + 384]
    vpaddd    ymm11, ymm11, ymm3
.endm

.macro GUCHUNK cbase, SHIFT
    GUSUB \cbase + 0,  \cbase + 0,   \SHIFT
    GUSUB \cbase + 16, \cbase + 32,  \SHIFT
    GUSUB \cbase + 32, \cbase + 64,  \SHIFT
    GUSUB \cbase + 48, \cbase + 96,  \SHIFT
.endm

# flush one token: acc ymm\a, bias q[4*t], scale s[4*t] * sp
.macro GUFLUSH acc, facc, toff
    vpbroadcastd ymm4, [r10 + \toff]
    vpsubd       \acc, \acc, ymm4
    vcvtdq2ps    \acc, \acc
    vmovss       xmm5, [r11]
    vmulss       xmm5, xmm5, [r9 + \toff]
    vbroadcastss ymm5, xmm5
    vfmadd231ps  \facc, \acc, ymm5
.endm

# hsum ymm<n> -> xmm0 (clobbers xmm0, xmm1)
.macro HSUM n
    vextractf128 xmm0, ymm\n, 1
    vaddps       xmm0, xmm0, xmm\n
    vmovhlps     xmm1, xmm0, xmm0
    vaddps       xmm0, xmm0, xmm1
    vpermilps    xmm1, xmm0, 1
    vaddss       xmm0, xmm0, xmm1
.endm

    .globl gu_row_asm
    .type gu_row_asm, @function
gu_row_asm:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov  r12, rdi
    mov  rbx, [r12]          # p
    mov  r8,  [r12 + 8]      # act
    mov  r9,  [r12 + 16]     # s
    mov  r10, [r12 + 24]     # q
    mov  r11, [r12 + 32]     # sp
    mov  r13, [r12 + 40]     # out
    mov  ecx, [r12 + 48]     # ngi
    mov  eax, [r12 + 52]     # shift
    mov  r14, [r12 + 56]     # pf
    vpxor ymm12, ymm12, ymm12
    vpxor ymm13, ymm13, ymm13
    vpxor ymm14, ymm14, ymm14
    vpxor ymm15, ymm15, ymm15
    mov  edx, 0x0f0f0f0f
    vmovd xmm7, edx
    vpbroadcastd ymm7, xmm7
    test eax, eax
    jnz  .Lgu_shift
.Lgu_plain:
    prefetcht0 [r14]
    prefetcht0 [r14 + 512]
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    vpxor ymm10, ymm10, ymm10
    vpxor ymm11, ymm11, ymm11
    GUCHUNK 0, 0
    GUCHUNK 512, 0
    GUFLUSH ymm8,  ymm12, 0
    GUFLUSH ymm9,  ymm13, 4
    GUFLUSH ymm10, ymm14, 8
    GUFLUSH ymm11, ymm15, 12
    add  rbx, 1024
    add  r8, 1024
    add  r9, 16
    add  r10, 16
    add  r11, 32
    add  r14, 1024
    dec  ecx
    jnz  .Lgu_plain
    jmp  .Lgu_done
.Lgu_shift:
    prefetcht0 [r14]
    prefetcht0 [r14 + 512]
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    vpxor ymm10, ymm10, ymm10
    vpxor ymm11, ymm11, ymm11
    GUCHUNK 0, 1
    GUCHUNK 512, 1
    GUFLUSH ymm8,  ymm12, 0
    GUFLUSH ymm9,  ymm13, 4
    GUFLUSH ymm10, ymm14, 8
    GUFLUSH ymm11, ymm15, 12
    add  rbx, 1024
    add  r8, 1024
    add  r9, 16
    add  r10, 16
    add  r11, 32
    add  r14, 1024
    dec  ecx
    jnz  .Lgu_shift
.Lgu_done:
    HSUM 12
    vmovss [r13], xmm0
    HSUM 13
    vmovss [r13 + 4], xmm0
    HSUM 14
    vmovss [r13 + 8], xmm0
    HSUM 15
    vmovss [r13 + 12], xmm0
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
    .size gu_row_asm, .-gu_row_asm

# ---------------------------------------------------------------- down (K = 128, one row, 4 tokens)
.macro DNFLUSH n, toff, ooff
    vpbroadcastd ymm4, [r10 + \toff]
    vpsubd       ymm\n, ymm\n, ymm4
    vcvtdq2ps    ymm\n, ymm\n
    HSUM         \n
    vmovss       xmm5, [r11]
    vmulss       xmm5, xmm5, [r9 + \toff]
    vmulss       xmm0, xmm0, xmm5
    vmovss       [r13 + \ooff], xmm0
.endm


# ---------------------------------------------------------------- down: one 16-row tile, 4 tokens (m == 4)
# struct DnTileArgs {
#   0  const char* p       weights of the tile (chunk 0; chunk 1 at +512), row pair gp at +gp*64
#   8  const int16_t* act  activations dq
#  16  const float* ds     4 floats (token scales)
#  24  const int32_t* dsumq 4 int32
#  32  const char* sp      tile scales: row g of pair gp at +gp*2, row g+8 at +(gp+8)*2
#  40  float* out          tile output: row (gp) at out + gp*16 bytes, row gp+8 at +128 more
# }
.macro DNFLUSH_OUT n, toff, ooff, roff
    vpbroadcastd ymm4, [r10 + \toff]
    vpsubd       ymm\n, ymm\n, ymm4
    vcvtdq2ps    ymm\n, ymm\n
    HSUM         \n
    vmovss       xmm5, [r11 + \roff]
    vmulss       xmm5, xmm5, [r9 + \toff]
    vmulss       xmm0, xmm0, xmm5
    vmovss       [r13 + \ooff], xmm0
.endm

.macro DNBODY SHIFT
    GUCHUNK 0, \SHIFT
    GUCHUNK 512, \SHIFT
.endm

    .globl dn_tile_asm
    .type dn_tile_asm, @function
dn_tile_asm:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov  r12, rdi
    mov  rbx, [r12]          # p (tile base)
    mov  r8,  [r12 + 8]      # act
    mov  r9,  [r12 + 16]     # ds
    mov  r10, [r12 + 24]     # dsumq
    mov  r11, [r12 + 32]     # sp
    mov  r13, [r12 + 40]     # out
    mov  edx, 0x0f0f0f0f
    vmovd xmm7, edx
    vpbroadcastd ymm7, xmm7
    mov  r15d, 8             # row pairs of the tile
.Ldn_gp:
    prefetcht0 [rbx + 64]
    prefetcht0 [rbx + 576]
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    vpxor ymm10, ymm10, ymm10
    vpxor ymm11, ymm11, ymm11
    DNBODY 0
    DNFLUSH_OUT 8,  0, 0,  0
    DNFLUSH_OUT 9,  4, 4,  0
    DNFLUSH_OUT 10, 8, 8,  0
    DNFLUSH_OUT 11, 12, 12, 0
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    vpxor ymm10, ymm10, ymm10
    vpxor ymm11, ymm11, ymm11
    DNBODY 1
    DNFLUSH_OUT 8,  0, 128, 16
    DNFLUSH_OUT 9,  4, 132, 16
    DNFLUSH_OUT 10, 8, 136, 16
    DNFLUSH_OUT 11, 12, 140, 16
    add  rbx, 64
    add  r11, 2
    add  r13, 16
    dec  r15d
    jnz  .Ldn_gp
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
    .size dn_tile_asm, .-dn_tile_asm

    .globl dn_row_asm
    .type dn_row_asm, @function
dn_row_asm:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov  r12, rdi
    mov  rbx, [r12]          # p
    mov  r8,  [r12 + 8]      # act
    mov  r9,  [r12 + 16]     # ds
    mov  r10, [r12 + 24]     # dsumq
    mov  r11, [r12 + 32]     # sp
    mov  r13, [r12 + 40]     # out
    mov  eax, [r12 + 48]     # shift
    mov  r14, [r12 + 56]     # pf
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    vpxor ymm10, ymm10, ymm10
    vpxor ymm11, ymm11, ymm11
    mov  edx, 0x0f0f0f0f
    vmovd xmm7, edx
    vpbroadcastd ymm7, xmm7
    prefetcht0 [r14]
    prefetcht0 [r14 + 512]
    test eax, eax
    jnz  .Ldn_shift
    GUCHUNK 0, 0
    GUCHUNK 512, 0
    jmp  .Ldn_flush
.Ldn_shift:
    GUCHUNK 0, 1
    GUCHUNK 512, 1
.Ldn_flush:
    DNFLUSH 8,  0, 0
    DNFLUSH 9,  4, 4
    DNFLUSH 10, 8, 8
    DNFLUSH 11, 12, 12
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
    .size dn_row_asm, .-dn_row_asm
    .section .note.GNU-stack,"",@progbits
