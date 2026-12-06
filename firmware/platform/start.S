/* Bare-metal entry for a VexRiscv (rv32im) LiteX SoC.
 * Renode loads the ELF straight into DDR, so .data is already in place;
 * we only set sp/gp, zero .bss, run C++ constructors, and call main. */
    .section .text.start, "ax"
    .global _start
_start:
    .option push
    .option norelax
    la      gp, __global_pointer$
    .option pop
    la      sp, __stack_top

    la      t0, __bss_start
    la      t1, __bss_end
1:  bgeu    t0, t1, 2f
    sw      zero, 0(t0)
    addi    t0, t0, 4
    j       1b
2:
    call    platform_run_init_array
    call    main
    call    _exit
3:  wfi
    j       3b
