## SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
## SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)

<%namespace file="assembly_boilerplate.py.mako" import="prologue, epilogue"/>

/*
* CGEMM SVE KERNEL
*
* Operation:
* C <- alpha*A*B + beta*C
*
* C Interface:
* extern void cgemm(kernel_inttype m, kernel_inttype n, kernel_inttype k, T alpha, const T *a, kernel_inttype lda, const T *b, kernel_inttype ldb, T beta, T *c, kernel_inttype ldc);
* with 64 bit pointers, 32 bit floats for the real and imaginary parts of alpha and beta.
*
* Notes:
* We are assuming A, B, and C have an r i, r i, r i,... pattern in memory, and that
* A is row major, while B and C are column major. Additionally, the matrices A and B
* are expected to have been packed into the interleaved layout required by this
* kernel.
*
* The basic GEMM computation is:
* for row, i, in A:
*	for column, j, in B:
*		C[i,j] = dot_product(row, column)
*
* We can the unroll both loops explicitly, but
* the variable vector length of the z registers results in further
* "implicit" unrolling of the loops; a 256 bit z can fit more
* values than a 128 bit one, but the length of the vector registers
* isn't known to the kernel. Otherwise the code would not be portable.
*
* This passive unrolling is a slight issue, because the number of
* C values to compute grows linearly with the unrolling, implicit or
* explicit, in A and B, and thus quadratically overall. But we still
* have accumulate the dot products in z registers which grow linearly
* with, well, the size of the z registers. As a result we are forced
* to fix the number of values in the z registers holding
* A or B values. In this case we have chosen B, and since the smallest
* z register size is 128 bits and the single complex size is 64 bits
* (32+32), with a fixed two values.
*/

#################
# INPUT ARGUMENTS
x_A	.req	x0
x_B	.req 	x1
x_C	.req	x2

// NB, we assume these are equal to k by the
// time the gemm call reaches this kernel
x_lda	.req	x3
x_ldb	.req	x3
x_k	.req	x3

x_m	.req	x4
x_n	.req 	x5
x_ldc	.req	x6

s_alpha_re	.req	s0
s_alpha_im	.req	s1
s_beta_re	.req	s2
s_beta_im	.req	s3

#################
# LOCAL VARIABLES

// A value containers
// Aliases are overloaded, use carefully
z_A_i0z		.req	z0
z_A_i1z		.req	z1
z_A_i2z		.req	z2

// B value containers
// Aliases are overloaded, use carefully
z_B_j01		.req	z3
z_B_j23		.req	z4
z_B_j45		.req	z5
z_B_j67		.req	z6

// We don't need z_A_iXz by the time we need alpha and beta
// Aliases are overloaded, use carefully
z_alpha		.req	z0
z_beta		.req	z1

// Accumulators for FCMLA computations
z_AB_i0zj0	.req	z7
z_AB_i0zj1	.req	z8
z_AB_i0zj2	.req	z9
z_AB_i0zj3	.req	z10
z_AB_i0zj4	.req	z11
z_AB_i0zj5	.req	z12
z_AB_i0zj6	.req	z13
z_AB_i0zj7	.req	z14

z_AB_i1zj0	.req	z15
z_AB_i1zj1	.req	z16
z_AB_i1zj2	.req	z17
z_AB_i1zj3	.req	z18
z_AB_i1zj4	.req	z19
z_AB_i1zj5	.req	z20
z_AB_i1zj6	.req	z21
z_AB_i1zj7	.req	z22

z_AB_i2zj0	.req	z23
z_AB_i2zj1	.req	z24
z_AB_i2zj2	.req	z25
z_AB_i2zj3	.req	z26
z_AB_i2zj4	.req	z27
z_AB_i2zj5	.req	z28
z_AB_i2zj6	.req	z29
z_AB_i2zj7	.req	z30

// C value containers
// Aliases are overloaded, use carefully
z_C_i0zj0	.req	z2
z_C_i0zj1	.req	z2
z_C_i0zj2	.req	z2
z_C_i0zj3	.req	z2
z_C_i0zj4	.req	z2
z_C_i0zj5	.req	z2
z_C_i0zj6	.req	z2
z_C_i0zj7	.req	z2

z_C_i1zj0	.req	z3
z_C_i1zj1	.req	z3
z_C_i1zj2	.req	z3
z_C_i1zj3	.req	z3
z_C_i1zj4	.req	z3
z_C_i1zj5	.req	z3
z_C_i1zj6	.req	z3
z_C_i1zj7	.req	z3

z_C_i2zj0	.req	z4
z_C_i2zj1	.req	z4
z_C_i2zj2	.req	z4
z_C_i2zj3	.req	z4
z_C_i2zj4	.req	z4
z_C_i2zj5	.req	z4
z_C_i2zj6	.req	z4
z_C_i2zj7	.req	z4

// Aliases are overloaded, use carefully
z_temp_0	.req	z5
z_temp_1	.req	z6
z_temp_2	.req	z31

p_all		.req	p0
p_odd		.req	p1
p_even		.req	p2

p_C_i0		.req	p3
p_C_i1		.req	p4
p_C_i2		.req	p5

x_m_idx		.req	x7
x_n_idx		.req	x8
x_k_idx		.req	x9

x_A_addr	.req	x10
x_B_addr	.req	x11
x_C_addr_0	.req	x12
x_C_addr_1	.req	x13
x_C_addr_2	.req	x14

x_temp_0	.req	x28
x_temp_1	.req	x27
#

// Define rotation parameters for the FCMLAs
#define _ROT1 #0
#define _ROT2 #90

###############################################################################
	<% func_name = "cgemm_sve_big" %>
	${prologue(func_name)}
	// Save State
	stp x29, x30, [sp, #-320]!
	mov x29, sp
	stp x19, x20, [sp, #256 ]
	stp x21, x22, [sp, #240 ]
	stp x23, x24, [sp, #224 ]
	stp x25, x26, [sp, #208 ]
	stp x27, x28, [sp, #192 ]
	stp d8,  d9,  [sp, #112 ]
	stp d10, d11, [sp, #96 ]
	stp d12, d13, [sp, #80 ]
	stp d14, d15, [sp, #64 ]

	// Setup local variables
	# CONSTANTS
	ptrue	p_all.s
	ptrue	p_even.s
	pfalse	p_odd.b
	trn1	p_even.s, p_even.s, p_odd.s
	trn1	p_odd.s, p_odd.s, p_even.s

	// save alpha and beta
	stp s_alpha_re, s_alpha_im, [sp, #48]
	stp s_beta_re, s_beta_im, [sp, #32]

	# VARIABLES
	mov	x_m_idx, xzr
	#

// The zero and one cases both require a zero imaginary part.
fcmp s_beta_im, #0.0
bne .Lbgeneral_loop_m
fcmp s_beta_re, #0.0
beq .Lbzero_loop_m
fmov s4, #1.0
fcmp s_beta_re, s4
beq .Lbone_loop_m

%for beta in ["general", "one", "zero"]:
<% L = ".Lb{}".format(beta) %>\

	${L}_loop_m:	// loop over rows in A
		mov	x_n_idx, xzr
		${L}_loop_n:	// loop over columns in B
			mul x_A_addr, x_m_idx, x_lda
			add x_A_addr, x_A, x_A_addr, lsl #3
			mul x_B_addr, x_n_idx, x_ldb
			add x_B_addr, x_B, x_B_addr, lsl #3

			mov	x_k_idx, xzr
			dup	z_AB_i0zj0.s, #0
			dup	z_AB_i0zj1.s, #0
			dup	z_AB_i0zj2.s, #0
			dup	z_AB_i0zj3.s, #0
			dup	z_AB_i0zj4.s, #0
			dup	z_AB_i0zj5.s, #0
			dup	z_AB_i0zj6.s, #0
			dup	z_AB_i0zj7.s, #0

			dup	z_AB_i1zj0.s, #0
			dup	z_AB_i1zj1.s, #0
			dup	z_AB_i1zj2.s, #0
			dup	z_AB_i1zj3.s, #0
			dup	z_AB_i1zj4.s, #0
			dup	z_AB_i1zj5.s, #0
			dup	z_AB_i1zj6.s, #0
			dup	z_AB_i1zj7.s, #0

			dup	z_AB_i2zj0.s, #0
			dup	z_AB_i2zj1.s, #0
			dup	z_AB_i2zj2.s, #0
			dup	z_AB_i2zj3.s, #0
			dup	z_AB_i2zj4.s, #0
			dup	z_AB_i2zj5.s, #0
			dup	z_AB_i2zj6.s, #0
			dup	z_AB_i2zj7.s, #0

			// While computing the loads for a given iteration of
			// the k loop, we can perform the loads for the next iteration
			// of the loop. This should reduce the time that arithmetic
			// instructions must wait for loads to complete.
			ld1w	z_A_i0z.s, p_all/z, [x_A_addr]
			ld1w	z_A_i1z.s, p_all/z, [x_A_addr, #1, mul vl]
			ld1w	z_A_i2z.s, p_all/z, [x_A_addr, #2, mul vl]
			add	x_k_idx, x_k_idx, #1
			b	${L}_loop_k_cond // compute dot products
			${L}_loop_k:
				ld1rqw	z_B_j01.s, p_all/z, [x_B_addr]
				ld1rqw	z_B_j23.s, p_all/z, [x_B_addr, #16]
				ld1rqw	z_B_j45.s, p_all/z, [x_B_addr, #32]
				ld1rqw	z_B_j67.s, p_all/z, [x_B_addr, #48]
				add	x_B_addr, x_B_addr, #64
				addvl	x_A_addr, x_A_addr, #3

				fcmla	z_AB_i0zj0.s, z_A_i0z.s, z_B_j01.s[0], _ROT1
				fcmla	z_AB_i0zj1.s, z_A_i0z.s, z_B_j01.s[1], _ROT1
				fcmla	z_AB_i0zj2.s, z_A_i0z.s, z_B_j23.s[0], _ROT1
				fcmla	z_AB_i0zj3.s, z_A_i0z.s, z_B_j23.s[1], _ROT1
				fcmla	z_AB_i0zj4.s, z_A_i0z.s, z_B_j45.s[0], _ROT1
				fcmla	z_AB_i0zj5.s, z_A_i0z.s, z_B_j45.s[1], _ROT1
				fcmla	z_AB_i0zj6.s, z_A_i0z.s, z_B_j67.s[0], _ROT1
				fcmla	z_AB_i0zj7.s, z_A_i0z.s, z_B_j67.s[1], _ROT1
				fcmla	z_AB_i0zj0.s, z_A_i0z.s, z_B_j01.s[0], _ROT2
				fcmla	z_AB_i0zj1.s, z_A_i0z.s, z_B_j01.s[1], _ROT2
				fcmla	z_AB_i0zj2.s, z_A_i0z.s, z_B_j23.s[0], _ROT2
				fcmla	z_AB_i0zj3.s, z_A_i0z.s, z_B_j23.s[1], _ROT2
				fcmla	z_AB_i0zj4.s, z_A_i0z.s, z_B_j45.s[0], _ROT2
				fcmla	z_AB_i0zj5.s, z_A_i0z.s, z_B_j45.s[1], _ROT2
				fcmla	z_AB_i0zj6.s, z_A_i0z.s, z_B_j67.s[0], _ROT2
				fcmla	z_AB_i0zj7.s, z_A_i0z.s, z_B_j67.s[1], _ROT2
				ld1w	z_A_i0z.s, p_all/z, [x_A_addr]

				fcmla	z_AB_i1zj0.s, z_A_i1z.s, z_B_j01.s[0], _ROT1
				fcmla	z_AB_i1zj1.s, z_A_i1z.s, z_B_j01.s[1], _ROT1
				fcmla	z_AB_i1zj2.s, z_A_i1z.s, z_B_j23.s[0], _ROT1
				fcmla	z_AB_i1zj3.s, z_A_i1z.s, z_B_j23.s[1], _ROT1
				fcmla	z_AB_i1zj4.s, z_A_i1z.s, z_B_j45.s[0], _ROT1
				fcmla	z_AB_i1zj5.s, z_A_i1z.s, z_B_j45.s[1], _ROT1
				fcmla	z_AB_i1zj6.s, z_A_i1z.s, z_B_j67.s[0], _ROT1
				fcmla	z_AB_i1zj7.s, z_A_i1z.s, z_B_j67.s[1], _ROT1
				fcmla	z_AB_i1zj0.s, z_A_i1z.s, z_B_j01.s[0], _ROT2
				fcmla	z_AB_i1zj1.s, z_A_i1z.s, z_B_j01.s[1], _ROT2
				fcmla	z_AB_i1zj2.s, z_A_i1z.s, z_B_j23.s[0], _ROT2
				fcmla	z_AB_i1zj3.s, z_A_i1z.s, z_B_j23.s[1], _ROT2
				fcmla	z_AB_i1zj4.s, z_A_i1z.s, z_B_j45.s[0], _ROT2
				fcmla	z_AB_i1zj5.s, z_A_i1z.s, z_B_j45.s[1], _ROT2
				fcmla	z_AB_i1zj6.s, z_A_i1z.s, z_B_j67.s[0], _ROT2
				fcmla	z_AB_i1zj7.s, z_A_i1z.s, z_B_j67.s[1], _ROT2
				ld1w	z_A_i1z.s, p_all/z, [x_A_addr, #1, mul vl]

				fcmla	z_AB_i2zj0.s, z_A_i2z.s, z_B_j01.s[0], _ROT1
				fcmla	z_AB_i2zj1.s, z_A_i2z.s, z_B_j01.s[1], _ROT1
				fcmla	z_AB_i2zj2.s, z_A_i2z.s, z_B_j23.s[0], _ROT1
				fcmla	z_AB_i2zj3.s, z_A_i2z.s, z_B_j23.s[1], _ROT1
				fcmla	z_AB_i2zj4.s, z_A_i2z.s, z_B_j45.s[0], _ROT1
				fcmla	z_AB_i2zj5.s, z_A_i2z.s, z_B_j45.s[1], _ROT1
				fcmla	z_AB_i2zj6.s, z_A_i2z.s, z_B_j67.s[0], _ROT1
				fcmla	z_AB_i2zj7.s, z_A_i2z.s, z_B_j67.s[1], _ROT1
				fcmla	z_AB_i2zj0.s, z_A_i2z.s, z_B_j01.s[0], _ROT2
				fcmla	z_AB_i2zj1.s, z_A_i2z.s, z_B_j01.s[1], _ROT2
				fcmla	z_AB_i2zj2.s, z_A_i2z.s, z_B_j23.s[0], _ROT2
				fcmla	z_AB_i2zj3.s, z_A_i2z.s, z_B_j23.s[1], _ROT2
				fcmla	z_AB_i2zj4.s, z_A_i2z.s, z_B_j45.s[0], _ROT2
				fcmla	z_AB_i2zj5.s, z_A_i2z.s, z_B_j45.s[1], _ROT2
				fcmla	z_AB_i2zj6.s, z_A_i2z.s, z_B_j67.s[0], _ROT2
				fcmla	z_AB_i2zj7.s, z_A_i2z.s, z_B_j67.s[1], _ROT2
				ld1w	z_A_i2z.s, p_all/z, [x_A_addr, #2, mul vl]

				add	x_k_idx, x_k_idx, #1
			${L}_loop_k_cond:
				cmp	x_k_idx, x_k
				b.lt	${L}_loop_k	// do work for current element(s)
			${L}_loop_k_end:
				// Finish work for last elements
				ld1rqw	z_B_j01.s, p_all/z, [x_B_addr]
				ld1rqw	z_B_j23.s, p_all/z, [x_B_addr, #16]
				ld1rqw	z_B_j45.s, p_all/z, [x_B_addr, #32]
				ld1rqw	z_B_j67.s, p_all/z, [x_B_addr, #48]

				fcmla	z_AB_i0zj0.s, z_A_i0z.s, z_B_j01.s[0], _ROT1
				fcmla	z_AB_i0zj1.s, z_A_i0z.s, z_B_j01.s[1], _ROT1
				fcmla	z_AB_i0zj2.s, z_A_i0z.s, z_B_j23.s[0], _ROT1
				fcmla	z_AB_i0zj3.s, z_A_i0z.s, z_B_j23.s[1], _ROT1
				fcmla	z_AB_i0zj4.s, z_A_i0z.s, z_B_j45.s[0], _ROT1
				fcmla	z_AB_i0zj5.s, z_A_i0z.s, z_B_j45.s[1], _ROT1
				fcmla	z_AB_i0zj6.s, z_A_i0z.s, z_B_j67.s[0], _ROT1
				fcmla	z_AB_i0zj7.s, z_A_i0z.s, z_B_j67.s[1], _ROT1
				fcmla	z_AB_i0zj0.s, z_A_i0z.s, z_B_j01.s[0], _ROT2
				fcmla	z_AB_i0zj1.s, z_A_i0z.s, z_B_j01.s[1], _ROT2
				fcmla	z_AB_i0zj2.s, z_A_i0z.s, z_B_j23.s[0], _ROT2
				fcmla	z_AB_i0zj3.s, z_A_i0z.s, z_B_j23.s[1], _ROT2
				fcmla	z_AB_i0zj4.s, z_A_i0z.s, z_B_j45.s[0], _ROT2
				fcmla	z_AB_i0zj5.s, z_A_i0z.s, z_B_j45.s[1], _ROT2
				fcmla	z_AB_i0zj6.s, z_A_i0z.s, z_B_j67.s[0], _ROT2
				fcmla	z_AB_i0zj7.s, z_A_i0z.s, z_B_j67.s[1], _ROT2

				fcmla	z_AB_i1zj0.s, z_A_i1z.s, z_B_j01.s[0], _ROT1
				fcmla	z_AB_i1zj1.s, z_A_i1z.s, z_B_j01.s[1], _ROT1
				fcmla	z_AB_i1zj2.s, z_A_i1z.s, z_B_j23.s[0], _ROT1
				fcmla	z_AB_i1zj3.s, z_A_i1z.s, z_B_j23.s[1], _ROT1
				fcmla	z_AB_i1zj4.s, z_A_i1z.s, z_B_j45.s[0], _ROT1
				fcmla	z_AB_i1zj5.s, z_A_i1z.s, z_B_j45.s[1], _ROT1
				fcmla	z_AB_i1zj6.s, z_A_i1z.s, z_B_j67.s[0], _ROT1
				fcmla	z_AB_i1zj7.s, z_A_i1z.s, z_B_j67.s[1], _ROT1
				fcmla	z_AB_i1zj0.s, z_A_i1z.s, z_B_j01.s[0], _ROT2
				fcmla	z_AB_i1zj1.s, z_A_i1z.s, z_B_j01.s[1], _ROT2
				fcmla	z_AB_i1zj2.s, z_A_i1z.s, z_B_j23.s[0], _ROT2
				fcmla	z_AB_i1zj3.s, z_A_i1z.s, z_B_j23.s[1], _ROT2
				fcmla	z_AB_i1zj4.s, z_A_i1z.s, z_B_j45.s[0], _ROT2
				fcmla	z_AB_i1zj5.s, z_A_i1z.s, z_B_j45.s[1], _ROT2
				fcmla	z_AB_i1zj6.s, z_A_i1z.s, z_B_j67.s[0], _ROT2
				fcmla	z_AB_i1zj7.s, z_A_i1z.s, z_B_j67.s[1], _ROT2

				fcmla	z_AB_i2zj0.s, z_A_i2z.s, z_B_j01.s[0], _ROT1
				fcmla	z_AB_i2zj1.s, z_A_i2z.s, z_B_j01.s[1], _ROT1
				fcmla	z_AB_i2zj2.s, z_A_i2z.s, z_B_j23.s[0], _ROT1
				fcmla	z_AB_i2zj3.s, z_A_i2z.s, z_B_j23.s[1], _ROT1
				fcmla	z_AB_i2zj4.s, z_A_i2z.s, z_B_j45.s[0], _ROT1
				fcmla	z_AB_i2zj5.s, z_A_i2z.s, z_B_j45.s[1], _ROT1
				fcmla	z_AB_i2zj6.s, z_A_i2z.s, z_B_j67.s[0], _ROT1
				fcmla	z_AB_i2zj7.s, z_A_i2z.s, z_B_j67.s[1], _ROT1
				fcmla	z_AB_i2zj0.s, z_A_i2z.s, z_B_j01.s[0], _ROT2
				fcmla	z_AB_i2zj1.s, z_A_i2z.s, z_B_j01.s[1], _ROT2
				fcmla	z_AB_i2zj2.s, z_A_i2z.s, z_B_j23.s[0], _ROT2
				fcmla	z_AB_i2zj3.s, z_A_i2z.s, z_B_j23.s[1], _ROT2
				fcmla	z_AB_i2zj4.s, z_A_i2z.s, z_B_j45.s[0], _ROT2
				fcmla	z_AB_i2zj5.s, z_A_i2z.s, z_B_j45.s[1], _ROT2
				fcmla	z_AB_i2zj6.s, z_A_i2z.s, z_B_j67.s[0], _ROT2
				fcmla	z_AB_i2zj7.s, z_A_i2z.s, z_B_j67.s[1], _ROT2
			${L}_loop_k_store:
				ld1rd	z_alpha.d, p_all/z, [sp, #48]
%if beta == "general":
				ld1rd	z_beta.d, p_all/z, [sp, #32]
%endif

				mov	x_temp_0, x_m_idx
				mov	x_temp_1, x_m_idx
				incd	x_temp_0, all, mul #1
				incd	x_temp_1, all, mul #2

				whilelt	p_C_i0.d, x_m_idx,  x_m
				whilelt	p_C_i1.d, x_temp_0, x_m
				whilelt	p_C_i2.d, x_temp_1, x_m

				// Ideally we could give every .Lbx_iXzjY its own
				// set of registers, so the loads and stores in one section wouldn't
				// have to wait for the arithmetic instructions in another. However
				// we have a limited number of registers, so an alternating
				// series of registers is used to minimize this effect.

		// Prepare C addresses and start the required loads before the FCMLAs.
		${L}_j0:
			// Keep the three row groups in separate temporaries, as in later columns.
				madd	x_C_addr_0, x_ldc, x_n_idx, x_m_idx
				add	x_C_addr_0, x_C, x_C_addr_0, lsl #3
%if beta == "one":
				ld1d	z_temp_0.d, p_C_i0/z, [x_C_addr_0]
%elif beta == "general":
				ld1d	z_C_i0zj0.d, p_C_i0/z, [x_C_addr_0]
%endif
				madd	x_C_addr_1, x_ldc, x_n_idx, x_temp_0
				add	x_C_addr_1, x_C, x_C_addr_1, lsl #3
%if beta == "one":
				ld1d	z_temp_1.d, p_C_i1/z, [x_C_addr_1]
%elif beta == "general":
				ld1d	z_C_i1zj0.d, p_C_i1/z, [x_C_addr_1]
%endif
				madd	x_C_addr_2, x_ldc, x_n_idx, x_temp_1
				add	x_C_addr_2, x_C, x_C_addr_2, lsl #3
%if beta == "one":
				ld1d	z_temp_2.d, p_C_i2/z, [x_C_addr_2]
%elif beta == "general":
				ld1d	z_C_i2zj0.d, p_C_i2/z, [x_C_addr_2]
%endif
			${L}_i0zj0:

%if beta != "one":
				dup	z_temp_0.s, #0
%endif
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj0.s, z_alpha.s, #0
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj0.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj0.s, z_beta.s, #0
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj0.s, z_beta.s, #90
%endif
				st1d	z_temp_0.d, p_C_i0, [x_C_addr_0]
			${L}_i1zj0:

%if beta != "one":
				dup	z_temp_1.s, #0
%endif
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj0.s, z_alpha.s, #0
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj0.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj0.s, z_beta.s, #0
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj0.s, z_beta.s, #90
%endif
				st1d	z_temp_1.d, p_C_i1, [x_C_addr_1]
			${L}_i2zj0:

%if beta != "one":
				dup	z_temp_2.s, #0
%endif
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj0.s, z_alpha.s, #0
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj0.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj0.s, z_beta.s, #0
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj0.s, z_beta.s, #90
%endif
				st1d	z_temp_2.d, p_C_i2, [x_C_addr_2]
		${L}_j1:
			add	x_n_idx, x_n_idx, #1
			cmp	x_n_idx, x_n
			b.ge	${L}_row_end // skip if no columns remain
				madd	x_C_addr_0, x_ldc, x_n_idx, x_m_idx
				add	x_C_addr_0, x_C, x_C_addr_0, lsl #3
%if beta == "one":
				ld1d	z_temp_0.d, p_C_i0/z, [x_C_addr_0]
%elif beta == "general":
				ld1d	z_C_i0zj1.d, p_C_i0/z, [x_C_addr_0]
%endif
				madd	x_C_addr_1, x_ldc, x_n_idx, x_temp_0
				add	x_C_addr_1, x_C, x_C_addr_1, lsl #3
%if beta == "one":
				ld1d	z_temp_1.d, p_C_i1/z, [x_C_addr_1]
%elif beta == "general":
				ld1d	z_C_i1zj1.d, p_C_i1/z, [x_C_addr_1]
%endif
				madd	x_C_addr_2, x_ldc, x_n_idx, x_temp_1
				add	x_C_addr_2, x_C, x_C_addr_2, lsl #3
%if beta == "one":
				ld1d	z_temp_2.d, p_C_i2/z, [x_C_addr_2]
%elif beta == "general":
				ld1d	z_C_i2zj1.d, p_C_i2/z, [x_C_addr_2]
%endif
			${L}_i0zj1:

%if beta != "one":
				dup	z_temp_0.s, #0
%endif
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj1.s, z_alpha.s, #0
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj1.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj1.s, z_beta.s, #0
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj1.s, z_beta.s, #90
%endif
				st1d	z_temp_0.d, p_C_i0, [x_C_addr_0]
			${L}_i1zj1:

%if beta != "one":
				dup	z_temp_1.s, #0
%endif
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj1.s, z_alpha.s, #0
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj1.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj1.s, z_beta.s, #0
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj1.s, z_beta.s, #90
%endif
				st1d	z_temp_1.d, p_C_i1, [x_C_addr_1]
			${L}_i2zj1:

%if beta != "one":
				dup	z_temp_2.s, #0
%endif
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj1.s, z_alpha.s, #0
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj1.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj1.s, z_beta.s, #0
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj1.s, z_beta.s, #90
%endif
				st1d	z_temp_2.d, p_C_i2, [x_C_addr_2]
		${L}_j2:
			add	x_n_idx, x_n_idx, #1
			cmp	x_n_idx, x_n
			b.ge	${L}_row_end // skip if no columns remain
				madd	x_C_addr_0, x_ldc, x_n_idx, x_m_idx
				add	x_C_addr_0, x_C, x_C_addr_0, lsl #3
%if beta == "one":
				ld1d	z_temp_0.d, p_C_i0/z, [x_C_addr_0]
%elif beta == "general":
				ld1d	z_C_i0zj2.d, p_C_i0/z, [x_C_addr_0]
%endif
				madd	x_C_addr_1, x_ldc, x_n_idx, x_temp_0
				add	x_C_addr_1, x_C, x_C_addr_1, lsl #3
%if beta == "one":
				ld1d	z_temp_1.d, p_C_i1/z, [x_C_addr_1]
%elif beta == "general":
				ld1d	z_C_i1zj2.d, p_C_i1/z, [x_C_addr_1]
%endif
				madd	x_C_addr_2, x_ldc, x_n_idx, x_temp_1
				add	x_C_addr_2, x_C, x_C_addr_2, lsl #3
%if beta == "one":
				ld1d	z_temp_2.d, p_C_i2/z, [x_C_addr_2]
%elif beta == "general":
				ld1d	z_C_i2zj2.d, p_C_i2/z, [x_C_addr_2]
%endif
			${L}_i0zj2:

%if beta != "one":
				dup	z_temp_0.s, #0
%endif
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj2.s, z_alpha.s, #0
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj2.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj2.s, z_beta.s, #0
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj2.s, z_beta.s, #90
%endif
				st1d	z_temp_0.d, p_C_i0, [x_C_addr_0]
			${L}_i1zj2:

%if beta != "one":
				dup	z_temp_1.s, #0
%endif
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj2.s, z_alpha.s, #0
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj2.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj2.s, z_beta.s, #0
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj2.s, z_beta.s, #90
%endif
				st1d	z_temp_1.d, p_C_i1, [x_C_addr_1]
			${L}_i2zj2:

%if beta != "one":
				dup	z_temp_2.s, #0
%endif
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj2.s, z_alpha.s, #0
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj2.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj2.s, z_beta.s, #0
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj2.s, z_beta.s, #90
%endif
				st1d	z_temp_2.d, p_C_i2, [x_C_addr_2]
		${L}_j3:
			add	x_n_idx, x_n_idx, #1
			cmp	x_n_idx, x_n
			b.ge	${L}_row_end // skip if no columns remain
				madd	x_C_addr_0, x_ldc, x_n_idx, x_m_idx
				add	x_C_addr_0, x_C, x_C_addr_0, lsl #3
%if beta == "one":
				ld1d	z_temp_0.d, p_C_i0/z, [x_C_addr_0]
%elif beta == "general":
				ld1d	z_C_i0zj3.d, p_C_i0/z, [x_C_addr_0]
%endif
				madd	x_C_addr_1, x_ldc, x_n_idx, x_temp_0
				add	x_C_addr_1, x_C, x_C_addr_1, lsl #3
%if beta == "one":
				ld1d	z_temp_1.d, p_C_i1/z, [x_C_addr_1]
%elif beta == "general":
				ld1d	z_C_i1zj3.d, p_C_i1/z, [x_C_addr_1]
%endif
				madd	x_C_addr_2, x_ldc, x_n_idx, x_temp_1
				add	x_C_addr_2, x_C, x_C_addr_2, lsl #3
%if beta == "one":
				ld1d	z_temp_2.d, p_C_i2/z, [x_C_addr_2]
%elif beta == "general":
				ld1d	z_C_i2zj3.d, p_C_i2/z, [x_C_addr_2]
%endif
			${L}_i0zj3:

%if beta != "one":
				dup	z_temp_0.s, #0
%endif
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj3.s, z_alpha.s, #0
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj3.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj3.s, z_beta.s, #0
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj3.s, z_beta.s, #90
%endif
				st1d	z_temp_0.d, p_C_i0, [x_C_addr_0]
			${L}_i1zj3:

%if beta != "one":
				dup	z_temp_1.s, #0
%endif
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj3.s, z_alpha.s, #0
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj3.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj3.s, z_beta.s, #0
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj3.s, z_beta.s, #90
%endif
				st1d	z_temp_1.d, p_C_i1, [x_C_addr_1]
			${L}_i2zj3:

%if beta != "one":
				dup	z_temp_2.s, #0
%endif
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj3.s, z_alpha.s, #0
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj3.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj3.s, z_beta.s, #0
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj3.s, z_beta.s, #90
%endif
				st1d	z_temp_2.d, p_C_i2, [x_C_addr_2]
		${L}_j4:
			add	x_n_idx, x_n_idx, #1
			cmp	x_n_idx, x_n
			b.ge	${L}_row_end // skip if no columns remain
				madd	x_C_addr_0, x_ldc, x_n_idx, x_m_idx
				add	x_C_addr_0, x_C, x_C_addr_0, lsl #3
%if beta == "one":
				ld1d	z_temp_0.d, p_C_i0/z, [x_C_addr_0]
%elif beta == "general":
				ld1d	z_C_i0zj4.d, p_C_i0/z, [x_C_addr_0]
%endif
				madd	x_C_addr_1, x_ldc, x_n_idx, x_temp_0
				add	x_C_addr_1, x_C, x_C_addr_1, lsl #3
%if beta == "one":
				ld1d	z_temp_1.d, p_C_i1/z, [x_C_addr_1]
%elif beta == "general":
				ld1d	z_C_i1zj4.d, p_C_i1/z, [x_C_addr_1]
%endif
				madd	x_C_addr_2, x_ldc, x_n_idx, x_temp_1
				add	x_C_addr_2, x_C, x_C_addr_2, lsl #3
%if beta == "one":
				ld1d	z_temp_2.d, p_C_i2/z, [x_C_addr_2]
%elif beta == "general":
				ld1d	z_C_i2zj4.d, p_C_i2/z, [x_C_addr_2]
%endif
			${L}_i0zj4:

%if beta != "one":
				dup	z_temp_0.s, #0
%endif
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj4.s, z_alpha.s, #0
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj4.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj4.s, z_beta.s, #0
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj4.s, z_beta.s, #90
%endif
				st1d	z_temp_0.d, p_C_i0, [x_C_addr_0]
			${L}_i1zj4:

%if beta != "one":
				dup	z_temp_1.s, #0
%endif
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj4.s, z_alpha.s, #0
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj4.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj4.s, z_beta.s, #0
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj4.s, z_beta.s, #90
%endif
				st1d	z_temp_1.d, p_C_i1, [x_C_addr_1]
			${L}_i2zj4:

%if beta != "one":
				dup	z_temp_2.s, #0
%endif
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj4.s, z_alpha.s, #0
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj4.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj4.s, z_beta.s, #0
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj4.s, z_beta.s, #90
%endif
				st1d	z_temp_2.d, p_C_i2, [x_C_addr_2]
		${L}_j5:
			add	x_n_idx, x_n_idx, #1
			cmp	x_n_idx, x_n
			b.ge	${L}_row_end // skip if no columns remain
				madd	x_C_addr_0, x_ldc, x_n_idx, x_m_idx
				add	x_C_addr_0, x_C, x_C_addr_0, lsl #3
%if beta == "one":
				ld1d	z_temp_0.d, p_C_i0/z, [x_C_addr_0]
%elif beta == "general":
				ld1d	z_C_i0zj5.d, p_C_i0/z, [x_C_addr_0]
%endif
				madd	x_C_addr_1, x_ldc, x_n_idx, x_temp_0
				add	x_C_addr_1, x_C, x_C_addr_1, lsl #3
%if beta == "one":
				ld1d	z_temp_1.d, p_C_i1/z, [x_C_addr_1]
%elif beta == "general":
				ld1d	z_C_i1zj5.d, p_C_i1/z, [x_C_addr_1]
%endif
				madd	x_C_addr_2, x_ldc, x_n_idx, x_temp_1
				add	x_C_addr_2, x_C, x_C_addr_2, lsl #3
%if beta == "one":
				ld1d	z_temp_2.d, p_C_i2/z, [x_C_addr_2]
%elif beta == "general":
				ld1d	z_C_i2zj5.d, p_C_i2/z, [x_C_addr_2]
%endif
			${L}_i0zj5:

%if beta != "one":
				dup	z_temp_0.s, #0
%endif
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj5.s, z_alpha.s, #0
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj5.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj5.s, z_beta.s, #0
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj5.s, z_beta.s, #90
%endif
				st1d	z_temp_0.d, p_C_i0, [x_C_addr_0]
			${L}_i1zj5:

%if beta != "one":
				dup	z_temp_1.s, #0
%endif
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj5.s, z_alpha.s, #0
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj5.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj5.s, z_beta.s, #0
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj5.s, z_beta.s, #90
%endif
				st1d	z_temp_1.d, p_C_i1, [x_C_addr_1]
			${L}_i2zj5:

%if beta != "one":
				dup	z_temp_2.s, #0
%endif
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj5.s, z_alpha.s, #0
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj5.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj5.s, z_beta.s, #0
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj5.s, z_beta.s, #90
%endif
				st1d	z_temp_2.d, p_C_i2, [x_C_addr_2]
		${L}_j6:
			add	x_n_idx, x_n_idx, #1
			cmp	x_n_idx, x_n
			b.ge	${L}_row_end // skip if no columns remain
				madd	x_C_addr_0, x_ldc, x_n_idx, x_m_idx
				add	x_C_addr_0, x_C, x_C_addr_0, lsl #3
%if beta == "one":
				ld1d	z_temp_0.d, p_C_i0/z, [x_C_addr_0]
%elif beta == "general":
				ld1d	z_C_i0zj6.d, p_C_i0/z, [x_C_addr_0]
%endif
				madd	x_C_addr_1, x_ldc, x_n_idx, x_temp_0
				add	x_C_addr_1, x_C, x_C_addr_1, lsl #3
%if beta == "one":
				ld1d	z_temp_1.d, p_C_i1/z, [x_C_addr_1]
%elif beta == "general":
				ld1d	z_C_i1zj6.d, p_C_i1/z, [x_C_addr_1]
%endif
				madd	x_C_addr_2, x_ldc, x_n_idx, x_temp_1
				add	x_C_addr_2, x_C, x_C_addr_2, lsl #3
%if beta == "one":
				ld1d	z_temp_2.d, p_C_i2/z, [x_C_addr_2]
%elif beta == "general":
				ld1d	z_C_i2zj6.d, p_C_i2/z, [x_C_addr_2]
%endif
			${L}_i0zj6:

%if beta != "one":
				dup	z_temp_0.s, #0
%endif
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj6.s, z_alpha.s, #0
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj6.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj6.s, z_beta.s, #0
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj6.s, z_beta.s, #90
%endif
				st1d	z_temp_0.d, p_C_i0, [x_C_addr_0]
			${L}_i1zj6:

%if beta != "one":
				dup	z_temp_1.s, #0
%endif
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj6.s, z_alpha.s, #0
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj6.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj6.s, z_beta.s, #0
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj6.s, z_beta.s, #90
%endif
				st1d	z_temp_1.d, p_C_i1, [x_C_addr_1]
			${L}_i2zj6:

%if beta != "one":
				dup	z_temp_2.s, #0
%endif
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj6.s, z_alpha.s, #0
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj6.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj6.s, z_beta.s, #0
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj6.s, z_beta.s, #90
%endif
				st1d	z_temp_2.d, p_C_i2, [x_C_addr_2]
		${L}_j7:
			add	x_n_idx, x_n_idx, #1
			cmp	x_n_idx, x_n
			b.ge	${L}_row_end // skip if no columns remain
				madd	x_C_addr_0, x_ldc, x_n_idx, x_m_idx
				add	x_C_addr_0, x_C, x_C_addr_0, lsl #3
%if beta == "one":
				ld1d	z_temp_0.d, p_C_i0/z, [x_C_addr_0]
%elif beta == "general":
				ld1d	z_C_i0zj7.d, p_C_i0/z, [x_C_addr_0]
%endif
				madd	x_C_addr_1, x_ldc, x_n_idx, x_temp_0
				add	x_C_addr_1, x_C, x_C_addr_1, lsl #3
%if beta == "one":
				ld1d	z_temp_1.d, p_C_i1/z, [x_C_addr_1]
%elif beta == "general":
				ld1d	z_C_i1zj7.d, p_C_i1/z, [x_C_addr_1]
%endif
				madd	x_C_addr_2, x_ldc, x_n_idx, x_temp_1
				add	x_C_addr_2, x_C, x_C_addr_2, lsl #3
%if beta == "one":
				ld1d	z_temp_2.d, p_C_i2/z, [x_C_addr_2]
%elif beta == "general":
				ld1d	z_C_i2zj7.d, p_C_i2/z, [x_C_addr_2]
%endif
			${L}_i0zj7:

%if beta != "one":
				dup	z_temp_0.s, #0
%endif
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj7.s, z_alpha.s, #0
				fcmla	z_temp_0.s, p_all/m, z_AB_i0zj7.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj7.s, z_beta.s, #0
				fcmla	z_temp_0.s, p_all/m, z_C_i0zj7.s, z_beta.s, #90
%endif
				st1d	z_temp_0.d, p_C_i0, [x_C_addr_0]
			${L}_i1zj7:

%if beta != "one":
				dup	z_temp_1.s, #0
%endif
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj7.s, z_alpha.s, #0
				fcmla	z_temp_1.s, p_all/m, z_AB_i1zj7.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj7.s, z_beta.s, #0
				fcmla	z_temp_1.s, p_all/m, z_C_i1zj7.s, z_beta.s, #90
%endif
				st1d	z_temp_1.d, p_C_i1, [x_C_addr_1]
			${L}_i2zj7:

%if beta != "one":
				dup	z_temp_2.s, #0
%endif
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj7.s, z_alpha.s, #0
				fcmla	z_temp_2.s, p_all/m, z_AB_i2zj7.s, z_alpha.s, #90
%if beta == "general":
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj7.s, z_beta.s, #0
				fcmla	z_temp_2.s, p_all/m, z_C_i2zj7.s, z_beta.s, #90
%endif
				st1d	z_temp_2.d, p_C_i2, [x_C_addr_2]
		${L}_loop_n_cond:
			add	x_n_idx, x_n_idx, #1
			cmp	x_n_idx, x_n
			b.lt	${L}_loop_n		// do work for rest of row(s)
		${L}_row_end:
			incd	x_m_idx, all, mul #3
			//b	${L}_loop_m_cond	// no work left for current row(s)
	${L}_loop_m_cond:
		cmp	x_m_idx, x_m
		b.lt	${L}_loop_m // do work for next row(s)
		b	.Lreturn // no work left
%endfor
.Lreturn:
	// Restore State
	ldp x19, x20, [ sp, #256 ]
	ldp x21, x22, [ sp, #240 ]
	ldp x23, x24, [ sp, #224 ]
	ldp x25, x26, [ sp, #208 ]
	ldp x27, x28, [ sp, #192 ]
	ldp d8,  d9,  [ sp, #112 ]
	ldp d10, d11, [ sp, #96 ]
	ldp d12, d13, [ sp, #80 ]
	ldp d14, d15, [ sp, #64 ]
	ldp x29, x30, [sp], #320
	ret
	${epilogue(func_name)}
################################################################################
