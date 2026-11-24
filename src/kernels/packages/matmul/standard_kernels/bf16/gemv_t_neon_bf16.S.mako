## SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
## SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)

<%namespace file="assembly_boilerplate.py.mako" import="prologue, epilogue" />
<%
def vreg(name, num):
	return f"""{name}v .req v{num}
{name}h .req h{num}
{name}s .req s{num}
{name}d .req d{num}
{name}q .req q{num} """

bf16_options = {
	"shift":               1,
	"bytes":               2,
	"vector_lanes":        8,
	"vector_load_bytes":   8 * 2,
}

r32_options = {
	"shift":               2,
	"bytes":               4,
	"vector_lanes":        4,
	"vector_load_bytes":   4 * 4,
}

bf16_to_r32_options = {
	"shift":               1,
	"bytes":               2,
	"vector_lanes":        4,
	"vector_load_bytes":   4 * 2,
}

functions={
	"bgemv_t_neon_bf16_kernel": {
		"in": bf16_options,
		"out": bf16_to_r32_options,
		"separated_streams": False
	},
	"sbgemv_t_neon_bf16_kernel": {
		"in": bf16_options,
		"out": r32_options,
		"separated_streams": False
	},
	"sbgemv_t_neon_bf16_4col_kernel": {
		"in": bf16_options,
		"out": r32_options,
		"separated_streams": True
	}
}
%>

a_cntg .req x0
a_strd .req x1
a_ptr  .req x2
lda    .req x3
b_ptr  .req x4
incx   .req x5
c_ptr  .req x6
incy   .req x7

as_idx      .req x8
as_idx_next .req x9

ac_idx      .req x10
ac_idx_next .req x11

a_ptr_0     .req x12
a_ptr_1     .req x13
a_ptr_2     .req x14
a_ptr_3     .req x15
b_ptr_0     .req x16
output_mode .req w17

stream_a_step .req x19
stream_y_step .req x20
stream_y_ptr  .req x21

${vreg("alpha_", 0)}
${vreg("beta_", 1)}

${vreg("c00", 2)}
${vreg("c01", 3)}
${vreg("c02", 4)}
${vreg("c10", 5)}
${vreg("c11", 6)}
${vreg("c12", 7)}
${vreg("c20", 8)}
${vreg("c21", 9)}
${vreg("c22", 10)}
${vreg("c30", 11)}
${vreg("c31", 12)}
${vreg("c32", 13)}

${vreg("a00", 14)}
${vreg("a01", 15)}
${vreg("a02", 16)}
${vreg("a10", 17)}
${vreg("a11", 18)}
${vreg("a12", 19)}
${vreg("a20", 20)}
${vreg("a21", 21)}
${vreg("a22", 22)}
${vreg("a30", 23)}
${vreg("a31", 24)}
${vreg("a32", 25)}

${vreg("b0", 26)}
${vreg("b1", 27)}
${vreg("b2", 28)}

%for func_name, opts in functions.items():
${prologue(func_name)}
%if func_name != "bgemv_t_neon_bf16_kernel":
	// Set bit 0 when beta == 0 to skip loading Y and accumulating beta * Y.
	// Set bit 1 when alpha == 1 to skip multiplying the dot product by alpha.
	fmov output_mode, alpha_s
	eor output_mode, output_mode, #0x3f800000
	cmp output_mode, #0
	cset output_mode, eq
	fcmp beta_s, #0.0
	cset w16, eq
	orr output_mode, w16, output_mode, lsl #1

%endif
%if func_name == "sbgemv_t_neon_bf16_kernel":
	cmp a_cntg, #8
	blo .L${func_name}_as_loop4_entry
	cmp a_strd, #8
	blo .L${func_name}_as_loop4_entry

	sub sp, sp, #64
	stp d8, d9, [sp, #0]
	stp d10, d11, [sp, #16]
	stp d12, d13, [sp, #32]
	stp d14, d15, [sp, #48]
	fmov s30, s0
	fmov s31, s1
	lsl x3, x3, #1
.L${func_name}_as_loop8_start:
	mov x8, x2
	add x9, x8, x3
	add x10, x8, x3, lsl #1
	add x12, x8, x3, lsl #2
	add x11, x10, x3
	add x13, x12, x3
	add x14, x12, x3, lsl #1
	add x15, x14, x3
	add x2, x2, x3, lsl #3
	mov x7, x4
	mov x5, x0
	movi v0.2d, #0
	movi v1.2d, #0
	movi v2.2d, #0
	movi v3.2d, #0
	movi v4.2d, #0
	movi v5.2d, #0
	movi v6.2d, #0
	movi v7.2d, #0
	cmp x5, #24
	b.lo .L${func_name}_as_loop8_ac_loop16_check
	movi v8.2d, #0
	movi v9.2d, #0
	movi v10.2d, #0
	movi v11.2d, #0
	movi v12.2d, #0
	movi v13.2d, #0
	movi v14.2d, #0
	movi v15.2d, #0
	movi v16.2d, #0
	movi v17.2d, #0
	movi v18.2d, #0
	movi v19.2d, #0
	movi v20.2d, #0
	movi v21.2d, #0
	movi v22.2d, #0
	movi v23.2d, #0
.p2align 5
.L${func_name}_as_loop8_ac_loop24_start:
.L${func_name}_as_loop8_ac_loop24_b_load_data:
	ldr q26, [x7, #32]
	ldp q24, q25, [x7], #48

.L${func_name}_as_loop8_ac_loop24_load_and_compute:
	ldp q27, q28, [x8]
	bfdot v0.4s, v24.8h, v27.8h
	bfdot v8.4s, v25.8h, v28.8h

	ldr q29, [x8, #32]
	ldp q27, q28, [x9]
	bfdot v16.4s, v26.8h, v29.8h
	bfdot v1.4s, v24.8h, v27.8h
	bfdot v9.4s, v25.8h, v28.8h
	add x8, x8, #48

	ldr q29, [x9, #32]
	ldp q27, q28, [x10]
	bfdot v17.4s, v26.8h, v29.8h
	bfdot v2.4s, v24.8h, v27.8h
	bfdot v10.4s, v25.8h, v28.8h
	add x9, x9, #48

	ldr q29, [x10, #32]
	ldp q27, q28, [x11]
	bfdot v18.4s, v26.8h, v29.8h
	bfdot v3.4s, v24.8h, v27.8h
	bfdot v11.4s, v25.8h, v28.8h
	add x10, x10, #48

	ldr q29, [x11, #32]
	ldp q27, q28, [x12]
	bfdot v19.4s, v26.8h, v29.8h
	bfdot v4.4s, v24.8h, v27.8h
	bfdot v12.4s, v25.8h, v28.8h
	add x11, x11, #48

	ldr q29, [x12, #32]
	ldp q27, q28, [x13]
	bfdot v20.4s, v26.8h, v29.8h
	bfdot v5.4s, v24.8h, v27.8h
	bfdot v13.4s, v25.8h, v28.8h
	add x12, x12, #48

	ldr q29, [x13, #32]
	ldp q27, q28, [x14]
	bfdot v21.4s, v26.8h, v29.8h
	bfdot v6.4s, v24.8h, v27.8h
	bfdot v14.4s, v25.8h, v28.8h
	add x13, x13, #48

	ldr q29, [x14, #32]
	ldp q27, q28, [x15]
	bfdot v22.4s, v26.8h, v29.8h
	bfdot v7.4s, v24.8h, v27.8h
	bfdot v15.4s, v25.8h, v28.8h
	add x14, x14, #48

	ldr q29, [x15, #32]
	add x15, x15, #48
	bfdot v23.4s, v26.8h, v29.8h

.L${func_name}_as_loop8_ac_loop24_end:
	sub x5, x5, #24
	cmp x5, #24
	b.hs .L${func_name}_as_loop8_ac_loop24_start

.L${func_name}_as_loop8_ac_loop24_reduce:
	fadd v8.4s, v8.4s, v16.4s
	fadd v9.4s, v9.4s, v17.4s
	fadd v10.4s, v10.4s, v18.4s
	fadd v11.4s, v11.4s, v19.4s
	fadd v12.4s, v12.4s, v20.4s
	fadd v13.4s, v13.4s, v21.4s
	fadd v14.4s, v14.4s, v22.4s
	fadd v15.4s, v15.4s, v23.4s

	fadd v0.4s, v0.4s, v8.4s
	fadd v1.4s, v1.4s, v9.4s
	fadd v2.4s, v2.4s, v10.4s
	fadd v3.4s, v3.4s, v11.4s
	fadd v4.4s, v4.4s, v12.4s
	fadd v5.4s, v5.4s, v13.4s
	fadd v6.4s, v6.4s, v14.4s
	fadd v7.4s, v7.4s, v15.4s
.L${func_name}_as_loop8_ac_loop16_check:
	cmp x5, #16
	b.lo .L${func_name}_as_loop8_ac_loop8_check

.L${func_name}_as_loop8_ac_loop16_start:
.L${func_name}_as_loop8_ac_loop16_b_load_data:
	ldp q8, q9, [x7], #32
.L${func_name}_as_loop8_ac_loop16_load_and_compute:
	ldp q10, q11, [x8], #32
	ldp q12, q13, [x9], #32
	ldp q14, q15, [x10], #32
	bfdot v0.4s, v8.8h, v10.8h
	ldp q16, q17, [x11], #32
	bfdot v1.4s, v8.8h, v12.8h
	ldp q18, q19, [x12], #32
	bfdot v2.4s, v8.8h, v14.8h
	ldp q20, q21, [x13], #32

	bfdot v3.4s, v8.8h, v16.8h
	bfdot v0.4s, v9.8h, v11.8h
	ldp q22, q23, [x14], #32
	bfdot v4.4s, v8.8h, v18.8h
	bfdot v1.4s, v9.8h, v13.8h
	ldp q24, q25, [x15], #32

	bfdot v5.4s, v8.8h, v20.8h
	bfdot v2.4s, v9.8h, v15.8h
	bfdot v6.4s, v8.8h, v22.8h
	bfdot v3.4s, v9.8h, v17.8h
	bfdot v7.4s, v8.8h, v24.8h
	bfdot v4.4s, v9.8h, v19.8h
	bfdot v5.4s, v9.8h, v21.8h
	bfdot v6.4s, v9.8h, v23.8h
	bfdot v7.4s, v9.8h, v25.8h
.L${func_name}_as_loop8_ac_loop16_end:
	sub x5, x5, #16

.L${func_name}_as_loop8_ac_loop8_check:
	cmp x5, #8
	b.lo .L${func_name}_as_loop8_ac_tail
.L${func_name}_as_loop8_ac_loop8_start:
.L${func_name}_as_loop8_ac_loop8_b_load_data:
	ldr q8, [x7], #16
.L${func_name}_as_loop8_ac_loop8_load_and_compute:
	sub x5, x5, #8
	ldr q9, [x8], #16
	ldr q10, [x9], #16
	ldr q11, [x10], #16
	bfdot v0.4s, v8.8h, v9.8h
	ldr q12, [x11], #16
	ldr q13, [x12], #16
	ldr q14, [x13], #16

	bfdot v1.4s, v8.8h, v10.8h
	bfdot v2.4s, v8.8h, v11.8h
	bfdot v3.4s, v8.8h, v12.8h
	ldr q15, [x14], #16
	ldr q16, [x15], #16

	bfdot v4.4s, v8.8h, v13.8h
	bfdot v5.4s, v8.8h, v14.8h
	bfdot v6.4s, v8.8h, v15.8h
	bfdot v7.4s, v8.8h, v16.8h
.L${func_name}_as_loop8_ac_tail:
	faddp v0.4s, v0.4s, v1.4s
	faddp v2.4s, v2.4s, v3.4s
	faddp v4.4s, v4.4s, v5.4s
	faddp v6.4s, v6.4s, v7.4s
	faddp v0.4s, v0.4s, v2.4s
	faddp v4.4s, v4.4s, v6.4s
	cbz x5, .L${func_name}_as_loop8_store
.L${func_name}_as_loop8_ac_loop1_start:
	// Each BF16 pair holds one tail element and a zero.
	ldr h24, [x7], #2
	ldr h27, [x8], #2
	ld1 {v27.h}[2], [x9], #2
	ld1 {v27.h}[4], [x10], #2
	ld1 {v27.h}[6], [x11], #2
	bfdot v0.4s, v27.8h, v24.2h[0]
	ldr h28, [x12], #2
	ld1 {v28.h}[2], [x13], #2
	ld1 {v28.h}[4], [x14], #2
	ld1 {v28.h}[6], [x15], #2
	bfdot v4.4s, v28.8h, v24.2h[0]
	subs x5, x5, #1
	b.ne .L${func_name}_as_loop8_ac_loop1_start
.L${func_name}_as_loop8_store:
	tbnz output_mode, #1, .L${func_name}_as_loop8_beta
	fmul v0.4s, v0.4s, v30.s[0]
	fmul v4.4s, v4.4s, v30.s[0]
.L${func_name}_as_loop8_beta:
	tbnz output_mode, #0, .L${func_name}_as_loop8_write
	ldp q27, q28, [x6]
	fmla v0.4s, v27.4s, v31.s[0]
	fmla v4.4s, v28.4s, v31.s[0]
.L${func_name}_as_loop8_write:
	stp q0, q4, [x6], #32
	sub x1, x1, #8
	cmp x1, #8
	b.hs .L${func_name}_as_loop8_start
	ldp d8, d9, [sp, #0]
	ldp d10, d11, [sp, #16]
	ldp d12, d13, [sp, #32]
	ldp d14, d15, [sp, #48]
	add sp, sp, #64
	cbnz x1, .L${func_name}_as_loop8_remainder
	ret

.L${func_name}_as_loop8_remainder:
	fmov s0, s30
	fmov s1, s31
	lsr x3, x3, #1

.L${func_name}_as_loop4_entry:
%endif

	stp     x29, x30, [sp, #-160]!
	mov     x29, sp

	stp     x19, x20, [sp, #16]
	stp     x21, x22, [sp, #32]
	stp     x23, x24, [sp, #48]
	stp     x25, x26, [sp, #64]
	stp     x27, x28, [sp, #80]

	stp     d8,  d9,  [sp, #96]
	stp     d10, d11, [sp, #112]
	stp     d12, d13, [sp, #128]
	stp     d14, d15, [sp, #144]

.L${func_name}_as_loop_preamble:
%if func_name == "bgemv_t_neon_bf16_kernel":
	shll alpha_v.4s, alpha_v.4h, #16
	shll beta_v.4s, beta_v.4h, #16
%endif

%if opts["separated_streams"]:
	// For q = floor(output_count / 4), Y advances 4*q bytes and A advances 2*q*lda bytes.
	bic stream_y_step, a_strd, #3
	lsr stream_a_step, stream_y_step, #1
	mul stream_a_step, lda, stream_a_step
%endif
	// Branch to the output-group test.
	mov as_idx, 0
	b .L${func_name}_as_loop4_end

.L${func_name}_as_loop4_start:
	mov as_idx, as_idx_next

.L${func_name}_as_loop4_calculate_matrix_offsets:
	mov b_ptr_0, b_ptr

	mov a_ptr_0, a_ptr
%if opts["separated_streams"]:
	add a_ptr_1, a_ptr,   stream_a_step
	add a_ptr_2, a_ptr,   stream_a_step, lsl #1
	add a_ptr_3, a_ptr_1, stream_a_step, lsl #1
	add a_ptr,   a_ptr,   lda, lsl #1
%else:
	add a_ptr_1, a_ptr,   lda, lsl  ${opts["in"]["shift"]}
	add a_ptr_2, a_ptr,   lda, lsl  ${opts["in"]["shift"]+1}
	add a_ptr_3, a_ptr_1, lda, lsl  ${opts["in"]["shift"]+1}
	add a_ptr,   a_ptr,   lda, lsl  ${opts["in"]["shift"]+2}
%endif

.L${func_name}_as_loop4_zero_accumulators:
	movi c00v.16b, #0
	movi c01v.16b, #0
	movi c02v.16b, #0
	movi c10v.16b, #0
	movi c11v.16b, #0
	movi c12v.16b, #0
	movi c20v.16b, #0
	movi c21v.16b, #0
	movi c22v.16b, #0
	movi c30v.16b, #0
	movi c31v.16b, #0
	movi c32v.16b, #0

.L${func_name}_as_loop4_ac_loop_preamble:
	mov ac_idx, 0

	add ac_idx_next, ac_idx, ${opts["in"]["vector_lanes"]*3}
	cmp ac_idx_next, a_cntg

	bls .L${func_name}_as_loop4_ac_loop24_start

	add ac_idx_next, ac_idx, ${opts["in"]["vector_lanes"]*1}
	cmp ac_idx_next, a_cntg

	bls .L${func_name}_as_loop4_ac_loop8_start

%if func_name == "bgemv_t_neon_bf16_kernel":
	mov ac_idx_next, ac_idx
	b .L${func_name}_as_loop4_ac_loop1_start
%else:
	b .L${func_name}_as_loop4_ac_loop1_reduce
%endif

.L${func_name}_as_loop4_ac_loop24_start:
	mov ac_idx, ac_idx_next

.L${func_name}_as_loop4_ac_loop24_b_load_data:
	ldr b0q, [b_ptr_0]
	ldr b1q, [b_ptr_0, #16]
	ldr b2q, [b_ptr_0, #32]
	add b_ptr_0, b_ptr_0, ${opts["in"]["vector_load_bytes"]*3}

.L${func_name}_as_loop4_ac_loop24_a_load_data:
	ldr a00q, [a_ptr_0]
	ldr a01q, [a_ptr_0, #16]
	ldr a02q, [a_ptr_0, #32]
	add a_ptr_0, a_ptr_0, ${opts["in"]["vector_load_bytes"]*3}

	ldr a10q, [a_ptr_1]
	ldr a11q, [a_ptr_1, #16]
	ldr a12q, [a_ptr_1, #32]
	add a_ptr_1, a_ptr_1, ${opts["in"]["vector_load_bytes"]*3}

	ldr a20q, [a_ptr_2]
	ldr a21q, [a_ptr_2, #16]
	ldr a22q, [a_ptr_2, #32]
	add a_ptr_2, a_ptr_2, ${opts["in"]["vector_load_bytes"]*3}

	ldr a30q, [a_ptr_3]
	ldr a31q, [a_ptr_3, #16]
	ldr a32q, [a_ptr_3, #32]
	add a_ptr_3, a_ptr_3, ${opts["in"]["vector_load_bytes"]*3}

.L${func_name}_as_loop4_ac_loop24_compute:
	bfdot c00v.4s, b0v.8h, a00v.8h
	bfdot c01v.4s, b1v.8h, a01v.8h
	bfdot c02v.4s, b2v.8h, a02v.8h

	bfdot c10v.4s, b0v.8h, a10v.8h
	bfdot c11v.4s, b1v.8h, a11v.8h
	bfdot c12v.4s, b2v.8h, a12v.8h

	bfdot c20v.4s, b0v.8h, a20v.8h
	bfdot c21v.4s, b1v.8h, a21v.8h
	bfdot c22v.4s, b2v.8h, a22v.8h

	bfdot c30v.4s, b0v.8h, a30v.8h
	bfdot c31v.4s, b1v.8h, a31v.8h
	bfdot c32v.4s, b2v.8h, a32v.8h

.L${func_name}_as_loop4_ac_loop24_end:
	add ac_idx_next, ac_idx, ${opts["in"]["vector_lanes"]*3}
	cmp ac_idx_next, a_cntg
	bls .L${func_name}_as_loop4_ac_loop24_start

.L${func_name}_as_loop4_ac_loop24_reduce:
%if func_name == "bgemv_t_neon_bf16_kernel":
	fadd c00v.4s, c00v.4s, c01v.4s
	fadd c10v.4s, c10v.4s, c11v.4s
	fadd c20v.4s, c20v.4s, c21v.4s
	fadd c30v.4s, c30v.4s, c31v.4s

	fadd c00v.4s, c00v.4s, c02v.4s
	fadd c10v.4s, c10v.4s, c12v.4s
	fadd c20v.4s, c20v.4s, c22v.4s
	fadd c30v.4s, c30v.4s, c32v.4s
%else:
	fadd c01v.4s, c01v.4s, c02v.4s
	fadd c11v.4s, c11v.4s, c12v.4s
	fadd c21v.4s, c21v.4s, c22v.4s
	fadd c31v.4s, c31v.4s, c32v.4s

	fadd c00v.4s, c00v.4s, c01v.4s
	fadd c10v.4s, c10v.4s, c11v.4s
	fadd c20v.4s, c20v.4s, c21v.4s
	fadd c30v.4s, c30v.4s, c31v.4s
%endif

	b .L${func_name}_as_loop4_ac_loop8_end

.L${func_name}_as_loop4_ac_loop8_start:
	mov ac_idx, ac_idx_next

.L${func_name}_as_loop4_ac_loop8_b_load_data:
	ldr b0q, [b_ptr_0]
	add b_ptr_0, b_ptr_0, ${opts["in"]["vector_load_bytes"]*1}

.L${func_name}_as_loop4_ac_loop8_a_load_data:
	ldr a00q, [a_ptr_0]
	add a_ptr_0, a_ptr_0, ${opts["in"]["vector_load_bytes"]*1}

	ldr a10q, [a_ptr_1]
	add a_ptr_1, a_ptr_1, ${opts["in"]["vector_load_bytes"]*1}

	ldr a20q, [a_ptr_2]
	add a_ptr_2, a_ptr_2, ${opts["in"]["vector_load_bytes"]*1}

	ldr a30q, [a_ptr_3]
	add a_ptr_3, a_ptr_3, ${opts["in"]["vector_load_bytes"]*1}

.L${func_name}_as_loop4_ac_loop8_compute:
	bfdot c00v.4s, b0v.8h, a00v.8h
	bfdot c10v.4s, b0v.8h, a10v.8h
	bfdot c20v.4s, b0v.8h, a20v.8h
	bfdot c30v.4s, b0v.8h, a30v.8h

.L${func_name}_as_loop4_ac_loop8_end:
	add ac_idx_next, ac_idx, ${opts["in"]["vector_lanes"]*1};
	cmp ac_idx_next, a_cntg
	bls .L${func_name}_as_loop4_ac_loop8_start

%if func_name == "bgemv_t_neon_bf16_kernel":
	b .L${func_name}_as_loop4_ac_loop1_end

.L${func_name}_as_loop4_ac_loop1_start:
	cmp ac_idx, a_cntg
	bhs .L${func_name}_as_loop4_ac_loop1_end

	movi b0v.8h,  #0
	movi a00v.8h, #0
	movi a10v.8h, #0
	movi a20v.8h, #0
	movi a30v.8h, #0

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[0], [b_ptr_0], #2
	ld1 {a00v.h}[0], [a_ptr_0], #2
	ld1 {a10v.h}[0], [a_ptr_1], #2
	ld1 {a20v.h}[0], [a_ptr_2], #2
	ld1 {a30v.h}[0], [a_ptr_3], #2
	bhs .L${func_name}_as_loop4_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[1], [b_ptr_0], #2
	ld1 {a00v.h}[1], [a_ptr_0], #2
	ld1 {a10v.h}[1], [a_ptr_1], #2
	ld1 {a20v.h}[1], [a_ptr_2], #2
	ld1 {a30v.h}[1], [a_ptr_3], #2
	bhs .L${func_name}_as_loop4_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[2], [b_ptr_0], #2
	ld1 {a00v.h}[2], [a_ptr_0], #2
	ld1 {a10v.h}[2], [a_ptr_1], #2
	ld1 {a20v.h}[2], [a_ptr_2], #2
	ld1 {a30v.h}[2], [a_ptr_3], #2
	bhs .L${func_name}_as_loop4_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[3], [b_ptr_0], #2
	ld1 {a00v.h}[3], [a_ptr_0], #2
	ld1 {a10v.h}[3], [a_ptr_1], #2
	ld1 {a20v.h}[3], [a_ptr_2], #2
	ld1 {a30v.h}[3], [a_ptr_3], #2
	bhs .L${func_name}_as_loop4_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[4], [b_ptr_0], #2
	ld1 {a00v.h}[4], [a_ptr_0], #2
	ld1 {a10v.h}[4], [a_ptr_1], #2
	ld1 {a20v.h}[4], [a_ptr_2], #2
	ld1 {a30v.h}[4], [a_ptr_3], #2
	bhs .L${func_name}_as_loop4_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[5], [b_ptr_0], #2
	ld1 {a00v.h}[5], [a_ptr_0], #2
	ld1 {a10v.h}[5], [a_ptr_1], #2
	ld1 {a20v.h}[5], [a_ptr_2], #2
	ld1 {a30v.h}[5], [a_ptr_3], #2
	bhs .L${func_name}_as_loop4_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[6], [b_ptr_0], #2
	ld1 {a00v.h}[6], [a_ptr_0], #2
	ld1 {a10v.h}[6], [a_ptr_1], #2
	ld1 {a20v.h}[6], [a_ptr_2], #2
	ld1 {a30v.h}[6], [a_ptr_3], #2
	bhs .L${func_name}_as_loop4_ac_loop1_compute

	add ac_idx, ac_idx, 1
	ld1 {b0v.h}[7], [b_ptr_0], #2
	ld1 {a00v.h}[7], [a_ptr_0], #2
	ld1 {a10v.h}[7], [a_ptr_1], #2
	ld1 {a20v.h}[7], [a_ptr_2], #2
	ld1 {a30v.h}[7], [a_ptr_3], #2

.L${func_name}_as_loop4_ac_loop1_compute:
	bfdot c00v.4s, b0v.8h, a00v.8h
	bfdot c10v.4s, b0v.8h, a10v.8h
	bfdot c20v.4s, b0v.8h, a20v.8h
	bfdot c30v.4s, b0v.8h, a30v.8h

.L${func_name}_as_loop4_ac_loop1_end:
	add ac_idx_next, ac_idx, 1
	cmp ac_idx_next, a_cntg
	bls .L${func_name}_as_loop4_ac_loop1_start

%endif

.L${func_name}_as_loop4_ac_loop1_reduce:
%if func_name == "bgemv_t_neon_bf16_kernel":
	ldr a00d, [c_ptr]
	shll a00v.4s, a00v.4h, #16

	faddp c00v.4s, c00v.4s, c00v.4s
	faddp c10v.4s, c10v.4s, c10v.4s
	faddp c20v.4s, c20v.4s, c20v.4s
	faddp c30v.4s, c30v.4s, c30v.4s

	faddp c00s, c00v.2s
	faddp c10s, c10v.2s
	faddp c20s, c20v.2s
	faddp c30s, c30v.2s

	mov c00v.s[1], c10v.s[0]
	mov c00v.s[2], c20v.s[0]
	mov c00v.s[3], c30v.s[0]
%else:
	faddp c00v.4s, c00v.4s, c10v.4s
	faddp c20v.4s, c20v.4s, c30v.4s
	faddp c00v.4s, c00v.4s, c20v.4s
	cmp ac_idx, a_cntg
	bhs .L${func_name}_as_loop4_scale

.L${func_name}_as_loop4_ac_loop1_scalar:
	ldr b0h, [b_ptr_0], #2
	ldr a00h, [a_ptr_0], #2
	ld1 {a00v.h}[2], [a_ptr_1], #2
	ld1 {a00v.h}[4], [a_ptr_2], #2
	ld1 {a00v.h}[6], [a_ptr_3], #2
	bfdot c00v.4s, a00v.8h, b0v.2h[0]
	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	blo .L${func_name}_as_loop4_ac_loop1_scalar

.L${func_name}_as_loop4_scale:
	tbnz output_mode, #1, .L${func_name}_as_loop4_beta
%endif

	fmul c00v.4s, c00v.4s, alpha_v.s[0]
%if func_name == "bgemv_t_neon_bf16_kernel":
	fmla c00v.4s, a00v.4s, beta_v.s[0]
	uzp2 c00v.8h, c00v.8h, c00v.8h
	str c00d, [c_ptr]
%else:
.L${func_name}_as_loop4_beta:
	tbnz output_mode, #0, .L${func_name}_as_loop4_write
%if opts["separated_streams"]:
	ldr a00s, [c_ptr]
	add stream_y_ptr, c_ptr, stream_y_step
	ld1 {a00v.s}[1], [stream_y_ptr], stream_y_step
	ld1 {a00v.s}[2], [stream_y_ptr], stream_y_step
	ld1 {a00v.s}[3], [stream_y_ptr]
%else:
	ldr a00q, [c_ptr]
%endif
	fmla c00v.4s, a00v.4s, beta_v.s[0]
.L${func_name}_as_loop4_write:
%if opts["separated_streams"]:
	str c00s, [c_ptr]
	add stream_y_ptr, c_ptr, stream_y_step
	st1 {c00v.s}[1], [stream_y_ptr], stream_y_step
	st1 {c00v.s}[2], [stream_y_ptr], stream_y_step
	st1 {c00v.s}[3], [stream_y_ptr]
%else:
	str c00q, [c_ptr]
%endif
%endif
	add c_ptr, c_ptr, ${opts["out"]["bytes"] if opts["separated_streams"] else opts["out"]["vector_load_bytes"]}

.L${func_name}_as_loop4_end:
	add as_idx_next, as_idx, 4
	cmp as_idx_next, a_strd
	bls .L${func_name}_as_loop4_start
%if opts["separated_streams"]:
	// The pointers now address column q. The one-column tail starts at 4*q.
	add a_ptr, a_ptr, stream_a_step, lsl #1
	add a_ptr, a_ptr, stream_a_step
	add c_ptr, c_ptr, stream_y_step, lsl #1
	add c_ptr, c_ptr, stream_y_step
%endif

	b .L${func_name}_as_loop1_end

.L${func_name}_as_loop1_start:
	mov as_idx, as_idx_next

.L${func_name}_as_loop1_calculate_matrix_offsets:
	mov b_ptr_0, b_ptr

	mov a_ptr_0, a_ptr
	add a_ptr,   a_ptr,   lda, lsl ${opts["in"]["shift"]}

.L${func_name}_as_loop1_zero_accumulators:
	movi c00v.16b, #0
	movi c01v.16b, #0
	movi c02v.16b, #0

.L${func_name}_as_loop1_ac_loop_preamble:
	mov ac_idx, 0

	add ac_idx_next, ac_idx, ${opts["in"]["vector_lanes"]*3}
	cmp ac_idx_next, a_cntg

	bls .L${func_name}_as_loop1_ac_loop24_start

	add ac_idx_next, ac_idx, ${opts["in"]["vector_lanes"]*1}
	cmp ac_idx_next, a_cntg

	bls .L${func_name}_as_loop1_ac_loop8_start

	mov ac_idx_next, ac_idx

	b .L${func_name}_as_loop1_ac_loop1_start

.L${func_name}_as_loop1_ac_loop24_start:
	mov ac_idx, ac_idx_next

.L${func_name}_as_loop1_ac_loop24_b_load_data:
	ldr b0q, [b_ptr_0]
	ldr b1q, [b_ptr_0, #16]
	ldr b2q, [b_ptr_0, #32]
	add b_ptr_0, b_ptr_0, ${opts["in"]["vector_load_bytes"]*3}

.L${func_name}_as_loop1_ac_loop24_a_load_data:
	ldr a00q, [a_ptr_0]
	ldr a01q, [a_ptr_0, #16]
	ldr a02q, [a_ptr_0, #32]
	add a_ptr_0, a_ptr_0, ${opts["in"]["vector_load_bytes"]*3}

.L${func_name}_as_loop1_ac_loop24_compute:
	bfdot c00v.4s, b0v.8h, a00v.8h
	bfdot c01v.4s, b1v.8h, a01v.8h
	bfdot c02v.4s, b2v.8h, a02v.8h

.L${func_name}_as_loop1_ac_loop24_end:
	add ac_idx_next, ac_idx, ${opts["in"]["vector_lanes"]*3}
	cmp ac_idx_next, a_cntg
	bls .L${func_name}_as_loop1_ac_loop24_start

.L${func_name}_as_loop1_ac_loop24_reduce:
%if func_name == "bgemv_t_neon_bf16_kernel":
	fadd c00v.4s, c00v.4s, c01v.4s

	fadd c00v.4s, c00v.4s, c02v.4s
%else:
	fadd c01v.4s, c01v.4s, c02v.4s
	fadd c00v.4s, c00v.4s, c01v.4s
%endif

	b .L${func_name}_as_loop1_ac_loop8_end

.L${func_name}_as_loop1_ac_loop8_start:
	mov ac_idx, ac_idx_next

.L${func_name}_as_loop1_ac_loop8_b_load_data:
	ldr b0q, [b_ptr_0]
	add b_ptr_0, b_ptr_0, ${opts["in"]["vector_load_bytes"]*1}

.L${func_name}_as_loop1_ac_loop8_a_load_data:
	ldr a00q, [a_ptr_0]
	add a_ptr_0, a_ptr_0, ${opts["in"]["vector_load_bytes"]*1}

.L${func_name}_as_loop1_ac_loop8_compute:
	bfdot c00v.4s, b0v.8h, a00v.8h

.L${func_name}_as_loop1_ac_loop8_end:
	add ac_idx_next, ac_idx, ${opts["in"]["vector_lanes"]*1}
	cmp ac_idx_next, a_cntg
	bls .L${func_name}_as_loop1_ac_loop8_start

	b .L${func_name}_as_loop1_ac_loop1_end

%if func_name == "bgemv_t_neon_bf16_kernel":
.L${func_name}_as_loop1_ac_loop1_start:
	cmp ac_idx, a_cntg
	bhs .L${func_name}_as_loop1_ac_loop1_end

	movi b0v.8h,  #0
	movi a00v.8h, #0

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[0], [b_ptr_0], #2
	ld1 {a00v.h}[0], [a_ptr_0], #2
	bhs .L${func_name}_as_loop1_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[1], [b_ptr_0], #2
	ld1 {a00v.h}[1], [a_ptr_0], #2
	bhs .L${func_name}_as_loop1_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[2], [b_ptr_0], #2
	ld1 {a00v.h}[2], [a_ptr_0], #2
	bhs .L${func_name}_as_loop1_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[3], [b_ptr_0], #2
	ld1 {a00v.h}[3], [a_ptr_0], #2
	bhs .L${func_name}_as_loop1_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[4], [b_ptr_0], #2
	ld1 {a00v.h}[4], [a_ptr_0], #2
	bhs .L${func_name}_as_loop1_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[5], [b_ptr_0], #2
	ld1 {a00v.h}[5], [a_ptr_0], #2
	bhs .L${func_name}_as_loop1_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	ld1 {b0v.h}[6], [b_ptr_0], #2
	ld1 {a00v.h}[6], [a_ptr_0], #2
	bhs .L${func_name}_as_loop1_ac_loop1_compute

	add ac_idx, ac_idx, 1
	ld1 {b0v.h}[7], [b_ptr_0], #2
	ld1 {a00v.h}[7], [a_ptr_0], #2

.L${func_name}_as_loop1_ac_loop1_compute:
	bfdot c00v.4s, b0v.8h, a00v.8h

.L${func_name}_as_loop1_ac_loop1_end:
	add ac_idx_next, ac_idx, 1
	cmp ac_idx_next, a_cntg
	bls .L${func_name}_as_loop1_ac_loop1_start

%else:
.L${func_name}_as_loop1_ac_loop1_start:
	cmp ac_idx, a_cntg
	bhs .L${func_name}_as_loop1_ac_loop1_reduce

	faddp c00v.4s, c00v.4s, c00v.4s
	faddp c00s, c00v.2s

.L${func_name}_as_loop1_ac_loop1_scalar:
	ldr b0h, [b_ptr_0], #2
	ldr a00h, [a_ptr_0], #2
	bfdot c00v.2s, b0v.4h, a00v.4h
	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	blo .L${func_name}_as_loop1_ac_loop1_scalar

	b .L${func_name}_as_loop1_ac_loop1_scalar_done

.L${func_name}_as_loop1_ac_loop1_end:
	cmp ac_idx, a_cntg
	blo .L${func_name}_as_loop1_ac_loop1_start

%endif

.L${func_name}_as_loop1_ac_loop1_reduce:
%if func_name == "bgemv_t_neon_bf16_kernel":
	ldr a00h, [c_ptr]
	shll a00v.4s, a00v.4h, #16
%endif

	faddp c00v.4s, c00v.4s, c00v.4s

	faddp c00s, c00v.2s

.L${func_name}_as_loop1_ac_loop1_scalar_done:
%if func_name == "bgemv_t_neon_bf16_kernel":
	fmul c00s, c00s, alpha_s
	fmadd c00s, a00s, beta_s, c00s
	st1 {c00v.h}[1], [c_ptr]
%else:
	tbnz output_mode, #1, .L${func_name}_as_loop1_beta
	fmul c00s, c00s, alpha_s
.L${func_name}_as_loop1_beta:
	tbnz output_mode, #0, .L${func_name}_as_loop1_write
	ldr a00s, [c_ptr]
	fmadd c00s, a00s, beta_s, c00s
.L${func_name}_as_loop1_write:
	str c00s, [c_ptr]
%endif
	add c_ptr, c_ptr, ${opts["out"]["bytes"]}

.L${func_name}_as_loop1_end:
	add as_idx_next, as_idx, 1
	cmp as_idx_next, a_strd
	bls .L${func_name}_as_loop1_start

.L${func_name}_epilogue:
	ldp     d14, d15, [sp, #144]
	ldp     d12, d13, [sp, #128]
	ldp     d10, d11, [sp, #112]
	ldp     d8,  d9,  [sp, #96]

	ldp     x27, x28, [sp, #80]
	ldp     x25, x26, [sp, #64]
	ldp     x23, x24, [sp, #48]
	ldp     x21, x22, [sp, #32]
	ldp     x19, x20, [sp, #16]

	ldp     x29, x30, [sp], #160

	ret
${epilogue(func_name)}
% endfor
