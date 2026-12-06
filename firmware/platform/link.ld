/* Everything runs from the LiteX DDR region (256 MB at 0x40000000 in Renode's
 * litex_vexriscv platform). Sizes of each section are what we report as
 * flash (.text + .rodata) and RAM (.data + .bss + stack). */
OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY
{
  DDR (rwx) : ORIGIN = 0x40000000, LENGTH = 16M
}

STACK_SIZE = 64K;

SECTIONS
{
  .text : {
    KEEP(*(.text.start))
    *(.text .text.*)
  } > DDR

  .rodata : ALIGN(16) {
    *(.rodata .rodata.* .srodata .srodata.*)
  } > DDR

  .preinit_array : ALIGN(4) {
    PROVIDE_HIDDEN(__preinit_array_start = .);
    KEEP(*(.preinit_array))
    PROVIDE_HIDDEN(__preinit_array_end = .);
  } > DDR

  .init_array : ALIGN(4) {
    PROVIDE_HIDDEN(__init_array_start = .);
    KEEP(*(SORT(.init_array.*)))
    KEEP(*(.init_array))
    PROVIDE_HIDDEN(__init_array_end = .);
  } > DDR

  .data : ALIGN(16) {
    *(.data .data.*)
    __global_pointer$ = . + 0x800;
    *(.sdata .sdata.*)
  } > DDR

  .bss (NOLOAD) : ALIGN(16) {
    __bss_start = .;
    *(.sbss .sbss.* .bss .bss.* COMMON)
    . = ALIGN(4);
    __bss_end = .;
  } > DDR

  .heap (NOLOAD) : ALIGN(16) {
    __heap_start = .;
    . += 64K;
    __heap_end = .;
  } > DDR

  .stack (NOLOAD) : ALIGN(16) {
    __stack_bottom = .;
    . += STACK_SIZE;
    __stack_top = .;
  } > DDR

  /DISCARD/ : { *(.eh_frame .eh_frame_hdr .comment .note .note.*) }
}
