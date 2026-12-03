/* Prompt 104: which variant of log, exp and pow this machine's processes call.

   glibc's libm exports each of the three as a small wrapper (log@@GLIBC_2.29 and
   the others), which jumps through a PLT slot to the variant its IFUNC resolver
   chose when the library was loaded: the FMA variant on a processor with FMA and
   AVX2, otherwise FMA4's, AVX's or SSE2's. This program calls each once, finds
   the wrapper's jump (the first `jmp` or `call` to a PLT entry in its first 0x40
   bytes), reads the PLT entry's `jmp *disp(%rip)` and the slot it names, and
   prints the variant's offset in libm.so.6, which the disassembly
   (objdump --start-address) reads.

   Output: one line per function, "NAME wrapper 0x... plt 0x... slot 0x...
   variant 0x...". */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The target of a rel32 `jmp` (e9) or `call` (e8) at p, or 0. */
static uintptr_t branch_target(const unsigned char* p) {
    if (p[0] != 0xe9 && p[0] != 0xe8) {
        return 0;
    }
    int32_t rel;
    memcpy(&rel, p + 1, sizeof rel);
    return (uintptr_t)(p + 5) + (intptr_t)rel;
}

int main(void) {
    volatile double x = 2.5;
    volatile double y = 3.0;
    printf("values %a %a %a\n", log(x), exp(x), pow(x, y));
    void* handle = dlopen("libm.so.6", RTLD_NOW);
    const char* names[] = {"log", "exp", "pow"};
    for (int k = 0; k < 3; ++k) {
        const unsigned char* wrapper = (const unsigned char*)dlsym(handle, names[k]);
        Dl_info info;
        if (wrapper == NULL || dladdr(wrapper, &info) == 0) {
            printf("%s not found\n", names[k]);
            return 1;
        }
        const uintptr_t base = (uintptr_t)info.dli_fbase;
        uintptr_t plt = 0;
        for (int at = 0; at < 0x40 && plt == 0; ++at) {
            const uintptr_t target = branch_target(wrapper + at);
            /* A PLT entry: endbr64 (f3 0f 1e fa) then jmp *disp(%rip) (ff 25). */
            if (target != 0 && target > base && target - base < 0x20000) {
                const unsigned char* e = (const unsigned char*)target;
                if (e[0] == 0xf3 && e[1] == 0x0f && e[2] == 0x1e && e[3] == 0xfa &&
                    e[4] == 0xff && e[5] == 0x25) {
                    plt = target;
                }
            }
        }
        if (plt == 0) {
            printf("%s: no PLT jump found in the wrapper\n", names[k]);
            return 1;
        }
        int32_t disp;
        memcpy(&disp, (const unsigned char*)plt + 6, sizeof disp);
        const uintptr_t slot = plt + 10 + (intptr_t)disp;
        const uintptr_t variant = *(const uintptr_t*)slot;
        printf("%s wrapper 0x%lx plt 0x%lx slot 0x%lx variant 0x%lx\n", names[k],
               (unsigned long)((uintptr_t)wrapper - base), (unsigned long)(plt - base),
               (unsigned long)(slot - base), (unsigned long)(variant - base));
    }
    return 0;
}
