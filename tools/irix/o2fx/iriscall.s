/*
 * int iris_call(int number, ...): a host call to IRIS, up to seven arguments
 * after the number. Its result, or the error's number negated. IRIX answers
 * EINVAL itself where IRIS does not. For -n32: every argument is in a register.
 */
	.text
	.align	3
	.globl	iris_call
	.ent	iris_call
iris_call:
	.frame	$29, 0, $31
	.set	noreorder
	li	$2, 1000
	syscall
	beq	$7, $0, 1f
	nop
	subu	$2, $0, $2
1:	j	$31
	nop
	.set	reorder
	.end	iris_call
