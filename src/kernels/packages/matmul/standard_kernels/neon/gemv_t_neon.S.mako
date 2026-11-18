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

def load_vector(options, dst, ptr, offset=0):
	byte_offset = offset * options["vector_load_bytes"]
	address = f"{ptr}, #{byte_offset}" if byte_offset else ptr
	return options["load_vector"].format(dst, address)

def load_lane_increment(options, dst, lane, src):
	return options["load_lane_increment"].format(dst, lane, src)

r32_options = {
	"shift":               2,
	"bytes":               4,
	"vector_lanes":        4,
	"vector_load_bytes":   4 * 4,
	"load_vector":         "ldr {0}q, [{1}]",
	"load_lane_increment": "ld1 {{ {0}v.s }}[{1}], [ {2} ], #4",
}

bf16_to_r32_options = {
	"shift":               1,
	"bytes":               2,
	"vector_lanes":        4,
	"vector_load_bytes":   4 * 2,
	"load_vector":         "ldr {0}d, [{1}]\n\tshll {0}v.4s, {0}v.4h, #16",
	"load_lane_increment": "ld1 {{ {0}v.h }}[{1}*2+1], [ {2} ], #2",
}

functions={
	"bgemv_t_neon_kernel": {
		"in": bf16_to_r32_options,
		"out": bf16_to_r32_options,
	},
	"sbgemv_t_neon_kernel": {
		"in": bf16_to_r32_options,
		"out": r32_options,
	},
	"sgemv_t_neon_4x12_kernel": {
		"in":  r32_options,
		"out": r32_options,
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
<%
bf16_output = opts["out"] is bf16_to_r32_options
%>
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
%if bf16_output:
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
	${load_vector(opts["in"], "b0", "b_ptr_0", 0)}
	${load_vector(opts["in"], "b1", "b_ptr_0", 1)}
	${load_vector(opts["in"], "b2", "b_ptr_0", 2)}
	add b_ptr_0, b_ptr_0, ${opts["in"]["vector_load_bytes"]*3}

.L${func_name}_as_loop4_ac_loop24_a_load_data:
	${load_vector(opts["in"], "a00", "a_ptr_0", 0)}
	${load_vector(opts["in"], "a01", "a_ptr_0", 1)}
	${load_vector(opts["in"], "a02", "a_ptr_0", 2)}
	add a_ptr_0, a_ptr_0, ${opts["in"]["vector_load_bytes"]*3}

	${load_vector(opts["in"], "a10", "a_ptr_1", 0)}
	${load_vector(opts["in"], "a11", "a_ptr_1", 1)}
	${load_vector(opts["in"], "a12", "a_ptr_1", 2)}
	add a_ptr_1, a_ptr_1, ${opts["in"]["vector_load_bytes"]*3}

	${load_vector(opts["in"], "a20", "a_ptr_2", 0)}
	${load_vector(opts["in"], "a21", "a_ptr_2", 1)}
	${load_vector(opts["in"], "a22", "a_ptr_2", 2)}
	add a_ptr_2, a_ptr_2, ${opts["in"]["vector_load_bytes"]*3}

	${load_vector(opts["in"], "a30", "a_ptr_3", 0)}
	${load_vector(opts["in"], "a31", "a_ptr_3", 1)}
	${load_vector(opts["in"], "a32", "a_ptr_3", 2)}
	add a_ptr_3, a_ptr_3, ${opts["in"]["vector_load_bytes"]*3}

.L${func_name}_as_loop4_ac_loop24_compute:
	fmla c00v.4s, b0v.4s, a00v.4s
	fmla c01v.4s, b1v.4s, a01v.4s
	fmla c02v.4s, b2v.4s, a02v.4s

	fmla c10v.4s, b0v.4s, a10v.4s
	fmla c11v.4s, b1v.4s, a11v.4s
	fmla c12v.4s, b2v.4s, a12v.4s

	fmla c20v.4s, b0v.4s, a20v.4s
	fmla c21v.4s, b1v.4s, a21v.4s
	fmla c22v.4s, b2v.4s, a22v.4s

	fmla c30v.4s, b0v.4s, a30v.4s
	fmla c31v.4s, b1v.4s, a31v.4s
	fmla c32v.4s, b2v.4s, a32v.4s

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
	${load_vector(opts["in"], "b0", "b_ptr_0")}
	add b_ptr_0, b_ptr_0, ${opts["in"]["vector_load_bytes"]*1}

.L${func_name}_as_loop4_ac_loop8_a_load_data:
	${load_vector(opts["in"], "a00", "a_ptr_0")}
	add a_ptr_0, a_ptr_0, ${opts["in"]["vector_load_bytes"]*1}

	${load_vector(opts["in"], "a10", "a_ptr_1")}
	add a_ptr_1, a_ptr_1, ${opts["in"]["vector_load_bytes"]*1}

	${load_vector(opts["in"], "a20", "a_ptr_2")}
	add a_ptr_2, a_ptr_2, ${opts["in"]["vector_load_bytes"]*1}

	${load_vector(opts["in"], "a30", "a_ptr_3")}
	add a_ptr_3, a_ptr_3, ${opts["in"]["vector_load_bytes"]*1}

.L${func_name}_as_loop4_ac_loop8_compute:
	fmla c00v.4s, b0v.4s, a00v.4s
	fmla c10v.4s, b0v.4s, a10v.4s
	fmla c20v.4s, b0v.4s, a20v.4s
	fmla c30v.4s, b0v.4s, a30v.4s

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
	${load_lane_increment(opts["in"], "b0", 0, "b_ptr_0")}
	${load_lane_increment(opts["in"], "a00", 0, "a_ptr_0")}
	${load_lane_increment(opts["in"], "a10", 0, "a_ptr_1")}
	${load_lane_increment(opts["in"], "a20", 0, "a_ptr_2")}
	${load_lane_increment(opts["in"], "a30", 0, "a_ptr_3")}
	bhs .L${func_name}_as_loop4_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	${load_lane_increment(opts["in"], "b0", 1, "b_ptr_0")}
	${load_lane_increment(opts["in"], "a00", 1, "a_ptr_0")}
	${load_lane_increment(opts["in"], "a10", 1, "a_ptr_1")}
	${load_lane_increment(opts["in"], "a20", 1, "a_ptr_2")}
	${load_lane_increment(opts["in"], "a30", 1, "a_ptr_3")}
	bhs .L${func_name}_as_loop4_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	${load_lane_increment(opts["in"], "b0", 2, "b_ptr_0")}
	${load_lane_increment(opts["in"], "a00", 2, "a_ptr_0")}
	${load_lane_increment(opts["in"], "a10", 2, "a_ptr_1")}
	${load_lane_increment(opts["in"], "a20", 2, "a_ptr_2")}
	${load_lane_increment(opts["in"], "a30", 2, "a_ptr_3")}
	bhs .L${func_name}_as_loop4_ac_loop1_compute

	add ac_idx, ac_idx, 1
	${load_lane_increment(opts["in"], "b0", 3, "b_ptr_0")}
	${load_lane_increment(opts["in"], "a00", 3, "a_ptr_0")}
	${load_lane_increment(opts["in"], "a10", 3, "a_ptr_1")}
	${load_lane_increment(opts["in"], "a20", 3, "a_ptr_2")}
	${load_lane_increment(opts["in"], "a30", 3, "a_ptr_3")}

.L${func_name}_as_loop4_ac_loop1_compute:
	fmla c00v.4s, b0v.4s, a00v.4s
	fmla c10v.4s, b0v.4s, a10v.4s
	fmla c20v.4s, b0v.4s, a20v.4s
	fmla c30v.4s, b0v.4s, a30v.4s

.L${func_name}_as_loop4_ac_loop1_end:
	add ac_idx_next, ac_idx, 1
	cmp ac_idx_next, a_cntg
	bls .L${func_name}_as_loop4_ac_loop1_start

.L${func_name}_as_loop4_ac_loop1_reduce:
	${load_vector(opts["out"], "a00", "c_ptr")}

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

%if bf16_output:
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
	${load_vector(opts["in"], "b0", "b_ptr_0", 0)}
	${load_vector(opts["in"], "b1", "b_ptr_0", 1)}
	${load_vector(opts["in"], "b2", "b_ptr_0", 2)}
	add b_ptr_0, b_ptr_0, ${opts["in"]["vector_load_bytes"]*3}

.L${func_name}_as_loop1_ac_loop24_a_load_data:
	${load_vector(opts["in"], "a00", "a_ptr_0", 0)}
	${load_vector(opts["in"], "a01", "a_ptr_0", 1)}
	${load_vector(opts["in"], "a02", "a_ptr_0", 2)}
	add a_ptr_0, a_ptr_0, ${opts["in"]["vector_load_bytes"]*3}

.L${func_name}_as_loop1_ac_loop24_compute:
	fmla c00v.4s, b0v.4s, a00v.4s
	fmla c01v.4s, b1v.4s, a01v.4s
	fmla c02v.4s, b2v.4s, a02v.4s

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
	${load_vector(opts["in"], "b0", "b_ptr_0")}
	add b_ptr_0, b_ptr_0, ${opts["in"]["vector_load_bytes"]*1}

.L${func_name}_as_loop1_ac_loop8_a_load_data:
	${load_vector(opts["in"], "a00", "a_ptr_0")}
	add a_ptr_0, a_ptr_0, ${opts["in"]["vector_load_bytes"]*1}

.L${func_name}_as_loop1_ac_loop8_compute:
	fmla c00v.4s, b0v.4s, a00v.4s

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
	${load_lane_increment(opts["in"], "b0", 0, "b_ptr_0")}
	${load_lane_increment(opts["in"], "a00", 0, "a_ptr_0")}
	bhs .L${func_name}_as_loop1_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	${load_lane_increment(opts["in"], "b0", 1, "b_ptr_0")}
	${load_lane_increment(opts["in"], "a00", 1, "a_ptr_0")}
	bhs .L${func_name}_as_loop1_ac_loop1_compute

	add ac_idx, ac_idx, 1
	cmp ac_idx, a_cntg
	${load_lane_increment(opts["in"], "b0", 2, "b_ptr_0")}
	${load_lane_increment(opts["in"], "a00", 2, "a_ptr_0")}
	bhs .L${func_name}_as_loop1_ac_loop1_compute

	add ac_idx, ac_idx, 1
	${load_lane_increment(opts["in"], "b0", 3, "b_ptr_0")}
	${load_lane_increment(opts["in"], "a00", 3, "a_ptr_0")}

.L${func_name}_as_loop1_ac_loop1_compute:
	fmla c00v.4s, b0v.4s, a00v.4s

.L${func_name}_as_loop1_ac_loop1_end:
	add ac_idx_next, ac_idx, 1
	cmp ac_idx_next, a_cntg
	bls .L${func_name}_as_loop1_ac_loop1_start

.L${func_name}_as_loop1_ac_loop1_reduce:
%if bf16_output:
	ldr a00h, [c_ptr]
	shll a00v.4s, a00v.4h, #16
%else:
	ldr a00s, [c_ptr]
%endif

	faddp c00v.4s, c00v.4s, c00v.4s

	faddp c00s, c00v.2s

	fmul c00s, c00s, alpha_s
	fmadd c00s, a00s, beta_s, c00s

%if bf16_output:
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
