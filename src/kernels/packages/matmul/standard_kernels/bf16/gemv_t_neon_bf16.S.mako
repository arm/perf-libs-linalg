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
		"out": bf16_to_r32_options
	},
	"sbgemv_t_neon_bf16_kernel": {
		"in": bf16_options,
		"out": r32_options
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

	//branch to test condition, retruns to correct start
	mov as_idx, 0
	b .L${func_name}_as_loop4_end

.L${func_name}_as_loop4_start:
	mov as_idx, as_idx_next

.L${func_name}_as_loop4_calculate_matrix_offsets:
	mov b_ptr_0, b_ptr

	mov a_ptr_0, a_ptr
	add a_ptr_1, a_ptr,   lda, lsl  ${opts["in"]["shift"]}
	add a_ptr_2, a_ptr,   lda, lsl  ${opts["in"]["shift"]+1}
	add a_ptr_3, a_ptr_1, lda, lsl  ${opts["in"]["shift"]+1}
	add a_ptr,   a_ptr,   lda, lsl  ${opts["in"]["shift"]+2}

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

	mov ac_idx_next, ac_idx

	b .L${func_name}_as_loop4_ac_loop1_start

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
	fadd c00v.4s, c00v.4s, c01v.4s
	fadd c10v.4s, c10v.4s, c11v.4s
	fadd c20v.4s, c20v.4s, c21v.4s
	fadd c30v.4s, c30v.4s, c31v.4s

	fadd c00v.4s, c00v.4s, c02v.4s
	fadd c10v.4s, c10v.4s, c12v.4s
	fadd c20v.4s, c20v.4s, c22v.4s
	fadd c30v.4s, c30v.4s, c32v.4s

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

.L${func_name}_as_loop4_ac_loop1_reduce:
%if func_name == "bgemv_t_neon_bf16_kernel":
	ldr a00d, [c_ptr]
	shll a00v.4s, a00v.4h, #16
%else:
	ldr a00q, [c_ptr]
%endif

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

	fmul c00v.4s, c00v.4s, alpha_v.s[0]
	fmla c00v.4s, a00v.4s, beta_v.s[0]

%if func_name == "bgemv_t_neon_bf16_kernel":
	uzp2 c00v.8h, c00v.8h, c00v.8h
	str c00d, [c_ptr]
%else:
	str c00q, [c_ptr]
%endif
	add c_ptr, c_ptr, ${opts["out"]["vector_load_bytes"]}

.L${func_name}_as_loop4_end:
	add as_idx_next, as_idx, 4
	cmp as_idx_next, a_strd
	bls .L${func_name}_as_loop4_start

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
	fadd c00v.4s, c00v.4s, c01v.4s

	fadd c00v.4s, c00v.4s, c02v.4s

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

.L${func_name}_as_loop1_ac_loop1_reduce:
%if func_name == "bgemv_t_neon_bf16_kernel":
	ldr a00h, [c_ptr]
	shll a00v.4s, a00v.4h, #16
%else:
	ldr a00s, [c_ptr]
%endif

	faddp c00v.4s, c00v.4s, c00v.4s

	faddp c00s, c00v.2s

	fmul c00s, c00s, alpha_s
	fmadd c00s, a00s, beta_s, c00s

%if func_name == "bgemv_t_neon_bf16_kernel":
	st1 {c00v.h}[1], [c_ptr]
%else:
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
