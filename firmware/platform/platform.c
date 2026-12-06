/* LiteX UART driver, newlib syscall stubs and C++ constructor runner. */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>

#include "platform.h"

/* LiteX UART (CSR32 layout), uncached shadow address in Renode's litex_vexriscv. */
#define UART_BASE   0xE0001800u
#define UART_RXTX   (*(volatile uint32_t*)(UART_BASE + 0x00))
#define UART_TXFULL (*(volatile uint32_t*)(UART_BASE + 0x04))

void uart_putc(char c) {
  while (UART_TXFULL) {
  }
  UART_RXTX = (uint8_t)c;
}

void uart_puts(const char* s) {
  while (*s) uart_putc(*s++);
}

/* eyalroz/printf output hook (printf_ and friends). */
void putchar_(char c) { uart_putc(c); }

/* C++ static constructors (we link with -nostartfiles, so no crt0 does this). */
extern void (*__preinit_array_start[])(void);
extern void (*__preinit_array_end[])(void);
extern void (*__init_array_start[])(void);
extern void (*__init_array_end[])(void);

void platform_run_init_array(void) {
  for (void (**f)(void) = __preinit_array_start; f < __preinit_array_end; ++f) (*f)();
  for (void (**f)(void) = __init_array_start; f < __init_array_end; ++f) (*f)();
}

/* ---- minimal newlib syscalls ---- */
extern char __heap_start[], __heap_end[];
static char* heap_ptr = __heap_start;

void* _sbrk(ptrdiff_t incr) {
  if (heap_ptr + incr > __heap_end) {
    errno = ENOMEM;
    return (void*)-1;
  }
  char* prev = heap_ptr;
  heap_ptr += incr;
  return prev;
}

int _write(int fd, const char* buf, int len) {
  (void)fd;
  for (int i = 0; i < len; ++i) uart_putc(buf[i]);
  return len;
}

void _exit(int code) {
  (void)code;
  for (;;) __asm__ volatile("wfi");
}

int _close(int fd) { (void)fd; return -1; }
int _fstat(int fd, struct stat* st) { (void)fd; st->st_mode = S_IFCHR; return 0; }
int _isatty(int fd) { (void)fd; return 1; }
int _lseek(int fd, int off, int dir) { (void)fd; (void)off; (void)dir; return 0; }
int _read(int fd, char* buf, int len) { (void)fd; (void)buf; (void)len; return 0; }
int _kill(int pid, int sig) { (void)pid; (void)sig; errno = EINVAL; return -1; }
int _getpid(void) { return 1; }
