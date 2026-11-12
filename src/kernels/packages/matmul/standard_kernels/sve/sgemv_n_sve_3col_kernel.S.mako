## SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
## SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)

<%namespace file="assembly_boilerplate.py.mako" import="prologue, epilogue"/>

## FP32 non-transposed GEMV, using three separated matrix-column streams.
## For q = reduction_len / 3, a group updates Y with columns j, j+q, j+2*q.
## The final zero, one or two columns are handled individually.
##
## Native GEMV ABI; unit A-output, X and Y strides.
## X is already alpha-scaled. Apply beta when initializing Y.
## Keep Y in registers when it fits; otherwise stream two output vectors at a time.

<%
func_name = "sgemv_n_sve_3col_kernel"
# Address setup is fixed to three streams.
num_columns = 3
resident_vector_counts = (1, 2, 4, 8, 12, 16, 20, 24)
resident_full_counts = (0,) + resident_vector_counts[:-1]
resident_vectors = resident_vector_counts[-1]
resident_bias = 8
%>

REDUCTION_LEN   .req x0
OUTPUT_COUNT   .req x1
A_ADDR_0       .req x2
LDA            .req x3
A_ADDR_1       .req x4  // a_strd_step is known to be one.
X_ADDR_0       .req x5
A_ADDR_2       .req x6  // x_cntg_step is known to be one.
Y              .req x7
ROW            .req x8
GROUPS         .req x9
X_ADDR_1       .req x10
X_ADDR_2       .req x11
FULL_OUTPUT    .req x12
VEC_SIZE       .req x13
REMAINING      .req x14
ISCRATCH       .req x15
SECOND_ROW     .req x15

BETA           .req s1
// X_REG_1 aliases BETA, so preserve beta before loading X.
BETA_REG       .req z7
Y_REG          .req z6
SECOND_Y_REG   .req z16
ALL_PRED       .req p0
TAIL_PRED      .req p1

% for c in range(num_columns):
X_REG_${c}     .req z${c}
A_REG_${c}     .req z${3 + c}
SECOND_A_REG_${c} .req z${17 + c}
% endfor

// Resident Y uses z16-z31, then z8-z15 for the 20/24-vector bodies.
% for r in range(resident_vectors):
RESIDENT_Y_REG_${r} .req z${16 + r if r < 16 else r - 8}
% endfor
// Additional bases are only live in the 20/24-vector resident bodies.
SECOND_A_ADDR_0 .req x16
SECOND_A_ADDR_1 .req x17
SECOND_A_ADDR_2 .req x12
SECOND_Y       .req x13
A_REG_3        .req z6
% for r in range(4):
RESIDENT_TAIL_PRED_${r} .req p${1 + r}
% endfor

<%def name="accumulate_resident(columns, count, predicates)">
% for c in columns:
  ld1rw X_REG_${c}.s, ALL_PRED/z, [X_ADDR_${c}]
% endfor
## Match the streaming loop's accumulation order for each output.
% for c in columns:
% for start in range(0, count, 4):
% for row in range(start, min(start + 4, count)):
<%
base = f"A_ADDR_{c}" if row < 16 else f"SECOND_A_ADDR_{c}"
offset = row % 16 - resident_bias
%>
  ld1w A_REG_${row - start}.s, ${predicates[row]}/z, [${base}, #${offset}, mul vl]
% endfor
% for row in range(start, min(start + 4, count)):
  fmla RESIDENT_Y_REG_${row}.s, ${predicates[row]}/m, X_REG_${c}.s, A_REG_${row - start}.s
% endfor
% endfor
% endfor
% for c in columns:
  add A_ADDR_${c}, A_ADDR_${c}, LDA
% if count > 16:
  add SECOND_A_ADDR_${c}, SECOND_A_ADDR_${c}, LDA
% endif
  add X_ADDR_${c}, X_ADDR_${c}, #4
% endfor
</%def>

<%def name="initialize_resident_y(count, predicates, func_name)">
  fcmp BETA, #0.0
  b.eq .L${func_name}_resident_v${count}_zero
  fmov s7, #1.0
  fcmp BETA, s7
  b.ne .L${func_name}_resident_v${count}_general
% for row in range(count):
<%
base = "Y" if row < 16 else "SECOND_Y"
offset = row % 16 - resident_bias
%>
  ld1w RESIDENT_Y_REG_${row}.s, ${predicates[row]}/z, [${base}, #${offset}, mul vl]
% endfor
  b .L${func_name}_resident_v${count}_initialized

.L${func_name}_resident_v${count}_zero:
  // Initialise from beta to preserve signed zero without reading Y.
  dup BETA_REG.s, z1.s[0]
% for row in range(count):
  mov RESIDENT_Y_REG_${row}.d, BETA_REG.d
% endfor
  b .L${func_name}_resident_v${count}_initialized

.L${func_name}_resident_v${count}_general:
  dup BETA_REG.s, z1.s[0]
% for row in range(count):
<%
base = "Y" if row < 16 else "SECOND_Y"
offset = row % 16 - resident_bias
%>
  ld1w RESIDENT_Y_REG_${row}.s, ${predicates[row]}/z, [${base}, #${offset}, mul vl]
  fmul RESIDENT_Y_REG_${row}.s, ${predicates[row]}/m, RESIDENT_Y_REG_${row}.s, BETA_REG.s
% endfor
.L${func_name}_resident_v${count}_initialized:
</%def>

## Streaming entry guarantees at least two full output vectors.
<%def name="update_streaming(columns, label, func_name, beta_mode='one')">
% for c in columns:
  ld1rw X_REG_${c}.s, ALL_PRED/z, [X_ADDR_${c}]
% endfor
  mov ROW, #0
% if len(columns) == 3:
  mov SECOND_ROW, VEC_SIZE

.L${func_name}_${label}_pair:
% if beta_mode == 'zero':
  mov Y_REG.d, BETA_REG.d
  mov SECOND_Y_REG.d, BETA_REG.d
% else:
  ld1w Y_REG.s, ALL_PRED/z, [Y, ROW, lsl #2]
  ld1w SECOND_Y_REG.s, ALL_PRED/z, [Y, SECOND_ROW, lsl #2]
% if beta_mode == 'general':
  fmul Y_REG.s, ALL_PRED/m, Y_REG.s, BETA_REG.s
  fmul SECOND_Y_REG.s, ALL_PRED/m, SECOND_Y_REG.s, BETA_REG.s
% endif
% endif
% for c in columns:
  ld1w A_REG_${c}.s, ALL_PRED/z, [A_ADDR_${c}, ROW, lsl #2]
  ld1w SECOND_A_REG_${c}.s, ALL_PRED/z, [A_ADDR_${c}, SECOND_ROW, lsl #2]
% endfor
% for c in columns:
  fmla Y_REG.s, ALL_PRED/m, X_REG_${c}.s, A_REG_${c}.s
  fmla SECOND_Y_REG.s, ALL_PRED/m, X_REG_${c}.s, SECOND_A_REG_${c}.s
% endfor
  st1w Y_REG.s, ALL_PRED, [Y, ROW, lsl #2]
  st1w SECOND_Y_REG.s, ALL_PRED, [Y, SECOND_ROW, lsl #2]
  incw ROW, all, mul #2
  add SECOND_ROW, ROW, VEC_SIZE
  cmp SECOND_ROW, FULL_OUTPUT
  b.lo .L${func_name}_${label}_pair

  cmp ROW, FULL_OUTPUT
  b.hs .L${func_name}_${label}_tail
% endif

.L${func_name}_${label}_full:
% if beta_mode == 'zero':
  mov Y_REG.d, BETA_REG.d
% else:
  ld1w Y_REG.s, ALL_PRED/z, [Y, ROW, lsl #2]
% if beta_mode == 'general':
  fmul Y_REG.s, ALL_PRED/m, Y_REG.s, BETA_REG.s
% endif
% endif
% for c in columns:
  ld1w A_REG_${c}.s, ALL_PRED/z, [A_ADDR_${c}, ROW, lsl #2]
% endfor
% for c in columns:
  fmla Y_REG.s, ALL_PRED/m, X_REG_${c}.s, A_REG_${c}.s
% endfor
  st1w Y_REG.s, ALL_PRED, [Y, ROW, lsl #2]
  incw ROW
% if len(columns) == 1:
  cmp ROW, FULL_OUTPUT
  b.lo .L${func_name}_${label}_full
% endif

.L${func_name}_${label}_tail:
  cmp ROW, OUTPUT_COUNT
  b.eq .L${func_name}_${label}_advance
% if beta_mode == 'zero':
  mov Y_REG.d, BETA_REG.d
% else:
  ld1w Y_REG.s, TAIL_PRED/z, [Y, ROW, lsl #2]
% if beta_mode == 'general':
  fmul Y_REG.s, TAIL_PRED/m, Y_REG.s, BETA_REG.s
% endif
% endif
% for c in columns:
  ld1w A_REG_${c}.s, TAIL_PRED/z, [A_ADDR_${c}, ROW, lsl #2]
% endfor
% for c in columns:
  fmla Y_REG.s, TAIL_PRED/m, X_REG_${c}.s, A_REG_${c}.s
% endfor
  st1w Y_REG.s, TAIL_PRED, [Y, ROW, lsl #2]

.L${func_name}_${label}_advance:
% for c in columns:
  add A_ADDR_${c}, A_ADDR_${c}, LDA
  add X_ADDR_${c}, X_ADDR_${c}, #4
% endfor
</%def>

${prologue(func_name)}
  cmp REDUCTION_LEN, #0
  b.le .L${func_name}_return
  cmp OUTPUT_COUNT, #0
  b.le .L${func_name}_return

  lsl LDA, LDA, #2
  cntw VEC_SIZE
  ptrue ALL_PRED.s

  mov ISCRATCH, #${num_columns}
  udiv GROUPS, REDUCTION_LEN, ISCRATCH
  msub REMAINING, GROUPS, ISCRATCH, REDUCTION_LEN

  // Start the matrix and input streams q columns apart.
  mul ISCRATCH, LDA, GROUPS
  add A_ADDR_1, A_ADDR_0, ISCRATCH
  add A_ADDR_2, A_ADDR_1, ISCRATCH
  add X_ADDR_1, X_ADDR_0, GROUPS, lsl #2
  add X_ADDR_2, X_ADDR_1, GROUPS, lsl #2

  // Select using this worker's output count and the runtime vector length.
  cntw ISCRATCH, all, mul #16
  cmp OUTPUT_COUNT, ISCRATCH
  b.gt .L${func_name}_wide_capacity

  // Bias by eight vectors so all sixteen use encodable offsets -8..7.
% for c in range(num_columns):
  addvl A_ADDR_${c}, A_ADDR_${c}, #${resident_bias}
% endfor
  addvl Y, Y, #${resident_bias}
% for shift, count in enumerate(resident_vector_counts[:4]):
  cmp OUTPUT_COUNT, VEC_SIZE${", lsl #" + str(shift) if shift else ""}
  b.le .L${func_name}_resident_v${count}
% endfor
  cntw ISCRATCH, all, mul #12
  cmp OUTPUT_COUNT, ISCRATCH
  b.le .L${func_name}_resident_v12
  b .L${func_name}_resident_v16

.L${func_name}_wide_capacity:
  cntw ISCRATCH, all, mul #12
  cmp OUTPUT_COUNT, ISCRATCH, lsl #1
  b.gt .L${func_name}_streaming
% for c in range(num_columns):
  addvl A_ADDR_${c}, A_ADDR_${c}, #${resident_bias}
% endfor
  addvl Y, Y, #${resident_bias}
  cntw ISCRATCH, all, mul #5
  cmp OUTPUT_COUNT, ISCRATCH, lsl #2
  b.le .L${func_name}_resident_v20
  b .L${func_name}_resident_v24

% for count, full in zip(resident_vector_counts, resident_full_counts):
<% predicates = ["ALL_PRED"] * full + ["RESIDENT_TAIL_PRED_" + str(i) for i in range(count - full)] %>
.L${func_name}_resident_v${count}:
% if count > 16:
  // Preserve the callee-saved parts of the additional Y registers.
  stp d8, d9, [sp, #-${8 * (count - 16)}]!
% for saved in range(2, count - 16, 2):
  stp d${8 + saved}, d${9 + saved}, [sp, #${8 * saved}]
% endfor
% endif
% for row in range(full, count):
% if row == 0:
  whilelt ${predicates[row]}.s, xzr, OUTPUT_COUNT
% else:
% if row <= 16:
  cntw ROW, all, mul #${row}
% else:
  mov ROW, #${row}
  mul ROW, ROW, VEC_SIZE
% endif
  whilelt ${predicates[row]}.s, ROW, OUTPUT_COUNT
% endif
% endfor
% if count > 16:
% for c in range(num_columns):
  addvl SECOND_A_ADDR_${c}, A_ADDR_${c}, #16
% endfor
  addvl SECOND_Y, Y, #16
% endif
${initialize_resident_y(count, predicates, func_name)}
  cbz GROUPS, .L${func_name}_resident_v${count}_remaining

.L${func_name}_resident_v${count}_group:
${accumulate_resident(range(num_columns), count, predicates)}
  subs GROUPS, GROUPS, #1
  b.ne .L${func_name}_resident_v${count}_group

.L${func_name}_resident_v${count}_remaining:
  cbz REMAINING, .L${func_name}_resident_v${count}_store
.L${func_name}_resident_v${count}_single:
${accumulate_resident([num_columns - 1], count, predicates)}
  subs REMAINING, REMAINING, #1
  b.ne .L${func_name}_resident_v${count}_single

.L${func_name}_resident_v${count}_store:
% for row in range(count):
<%
base = "Y" if row < 16 else "SECOND_Y"
offset = row % 16 - resident_bias
%>
  st1w RESIDENT_Y_REG_${row}.s, ${predicates[row]}, [${base}, #${offset}, mul vl]
% endfor
% if count > 16:
% for saved in range(2, count - 16, 2):
  ldp d${8 + saved}, d${9 + saved}, [sp, #${8 * saved}]
% endfor
  ldp d8, d9, [sp], #${8 * (count - 16)}
% endif
  ret
% endfor

.L${func_name}_streaming:
  udiv FULL_OUTPUT, OUTPUT_COUNT, VEC_SIZE
  mul FULL_OUTPUT, FULL_OUTPUT, VEC_SIZE
  whilelt TAIL_PRED.s, FULL_OUTPUT, OUTPUT_COUNT
  fcmp BETA, #0.0
  b.eq .L${func_name}_beta_zero
  fmov s7, #1.0
  fcmp BETA, s7
  b.ne .L${func_name}_beta_general
  cbz GROUPS, .L${func_name}_remaining_columns

.L${func_name}_group:
${update_streaming(range(num_columns), "group", func_name)}
  subs GROUPS, GROUPS, #1
  b.ne .L${func_name}_group

.L${func_name}_remaining_columns:
  cbz REMAINING, .L${func_name}_return
  // Stream 2 now starts at column 3*q, including the q == 0 case.
.L${func_name}_single:
${update_streaming([num_columns - 1], "single", func_name)}
  subs REMAINING, REMAINING, #1
  b.ne .L${func_name}_single

.L${func_name}_return:
  ret
% for beta_mode in ('zero', 'general'):
.L${func_name}_beta_${beta_mode}:
  dup BETA_REG.s, z1.s[0]
  cbz GROUPS, .L${func_name}_${beta_mode}_first_single
${update_streaming(range(num_columns), beta_mode + "_first", func_name, beta_mode)}
  subs GROUPS, GROUPS, #1
  b.ne .L${func_name}_group
  b .L${func_name}_remaining_columns

.L${func_name}_${beta_mode}_first_single:
  cbz REMAINING, .L${func_name}_return
${update_streaming([num_columns - 1], beta_mode + "_first_single_body", func_name, beta_mode)}
  subs REMAINING, REMAINING, #1
  b .L${func_name}_remaining_columns
% endfor
${epilogue(func_name)}

% for name in ("REDUCTION_LEN", "OUTPUT_COUNT", "LDA", "Y", "ROW", "GROUPS", "FULL_OUTPUT", "VEC_SIZE", "REMAINING", "ISCRATCH", "SECOND_ROW", "BETA", "BETA_REG", "Y_REG", "SECOND_Y_REG", "ALL_PRED", "TAIL_PRED"):
.unreq ${name}
% endfor
% for c in range(num_columns):
.unreq A_ADDR_${c}
.unreq X_ADDR_${c}
.unreq X_REG_${c}
.unreq A_REG_${c}
.unreq SECOND_A_REG_${c}
% endfor
.unreq A_REG_3
% for r in range(resident_vectors):
.unreq RESIDENT_Y_REG_${r}
% endfor
% for r in range(4):
.unreq RESIDENT_TAIL_PRED_${r}
% endfor

% for name in ("SECOND_A_ADDR_0", "SECOND_A_ADDR_1", "SECOND_A_ADDR_2", "SECOND_Y"):
.unreq ${name}
% endfor
