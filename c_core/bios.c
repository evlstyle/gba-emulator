/*
 * bios.c — GBA HLE BIOS (SWI handler)
 *
 * High-level emulation of GBA BIOS functions. Translates logic from
 * gba/bios.pyx.
 */

#include "gba_core.h"
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ====================================================================
 * Forward declarations of SWI handlers
 * ==================================================================== */

static void swi_soft_reset(GBACPU *cpu);
static void swi_register_ram_reset(GBACPU *cpu);
static void swi_halt(GBACPU *cpu);
static void swi_intr_wait(GBACPU *cpu);
static void swi_vblank_intr_wait(GBACPU *cpu);
static void swi_div(GBACPU *cpu);
static void swi_div_arm(GBACPU *cpu);
static void swi_sqrt(GBACPU *cpu);
static void swi_arctan(GBACPU *cpu);
static void swi_arctan2(GBACPU *cpu);
static void swi_cpu_set(GBACPU *cpu);
static void swi_cpu_fast_set(GBACPU *cpu);
static void swi_obj_affine_set(GBACPU *cpu);
static void lz77_decompress(GBACPU *cpu, int use_16bit);

/* ====================================================================
 * Main SWI dispatch
 * ==================================================================== */

void gba_hle_swi(GBACPU *cpu, int swi_num) {
    uint32_t return_addr, saved_cpsr, target_mode;

    /* SoftReset is special — it sets its own CPU state and doesn't return */
    if (swi_num == 0x00) {
        swi_soft_reset(cpu);
        return;
    }

    /* Dispatch to handler */
    switch (swi_num) {
        case 0x01: swi_register_ram_reset(cpu);  break;
        case 0x02: swi_halt(cpu);                break;
        case 0x04: swi_intr_wait(cpu);           break;
        case 0x05: swi_vblank_intr_wait(cpu);    break;
        case 0x06: swi_div(cpu);                 break;
        case 0x07: swi_div_arm(cpu);             break;
        case 0x08: swi_sqrt(cpu);                break;
        case 0x09: swi_arctan(cpu);              break;
        case 0x0A: swi_arctan2(cpu);             break;
        case 0x0B: swi_cpu_set(cpu);             break;
        case 0x0C: swi_cpu_fast_set(cpu);        break;
        case 0x0F: swi_obj_affine_set(cpu);      break;
        case 0x11: lz77_decompress(cpu, 0);      break;
        case 0x12: lz77_decompress(cpu, 1);      break;
        default:   break; /* Unknown SWI — just return */
    }

    /* Return from SWI (emulates MOVS PC, LR) */
    return_addr = cpu->regs[REG_LR];
    saved_cpsr = cpu->spsr[gba_mode_bank(MODE_SVC)];
    target_mode = saved_cpsr & 0x1F;
    gba_cpu_switch_mode(cpu, target_mode);
    cpu->cpsr = saved_cpsr;
    cpu->regs[REG_PC] = return_addr;
}

/* ====================================================================
 * SWI #0x00 — SoftReset
 * ==================================================================== */

static void swi_soft_reset(GBACPU *cpu) {
    int i;
    for (i = 0; i < 13; i++)
        cpu->regs[i] = 0;
    cpu->regs[REG_SP] = DEFAULT_SP;
    cpu->regs[REG_LR] = 0;
    cpu->regs[REG_PC] = ROM_START;
    cpu->cpsr = MODE_SYS | CPSR_I;
}

/* ====================================================================
 * SWI #0x01 — RegisterRamReset
 * ==================================================================== */

static void swi_register_ram_reset(GBACPU *cpu) {
    uint32_t flags = cpu->regs[0];
    GBAMemory *mem = cpu->mem;

    if (flags & 0x01) memset(mem->ewram, 0, EWRAM_SIZE);
    if (flags & 0x02) memset(mem->iwram, 0, IWRAM_SIZE - 0x200); /* preserve top 0x200 for stack */
    if (flags & 0x04) memset(mem->palette, 0, PALETTE_SIZE);
    if (flags & 0x08) memset(mem->vram, 0, VRAM_SIZE);
    if (flags & 0x10) memset(mem->oam, 0, OAM_SIZE);
}

/* ====================================================================
 * SWI #0x02 — Halt
 * ==================================================================== */

static void swi_halt(GBACPU *cpu) {
    cpu->halted = 1;
}

/* ====================================================================
 * SWI #0x04 — IntrWait
 * ==================================================================== */

static void swi_intr_wait(GBACPU *cpu) {
    uint32_t mask = cpu->regs[1];
    uint16_t ie;
    GBAMemory *mem = cpu->mem;

    ie = io_read16(mem, IO_IE);
    io_write16_raw(mem, IO_IE, ie | mask);
    io_write16_raw(mem, IO_IME, 1);
    cpu->halted = 1;
}

/* ====================================================================
 * SWI #0x05 — VBlankIntrWait
 * ==================================================================== */

static void swi_vblank_intr_wait(GBACPU *cpu) {
    uint16_t ie;
    GBAMemory *mem = cpu->mem;

    ie = io_read16(mem, IO_IE);
    io_write16_raw(mem, IO_IE, ie | 0x0001); /* VBlank IRQ = bit 0 */
    io_write16_raw(mem, IO_IME, 1);
    cpu->halted = 1;
}

/* ====================================================================
 * SWI #0x06 — Div
 * ==================================================================== */

static void swi_div(GBACPU *cpu) {
    int32_t num = (int32_t)cpu->regs[0];
    int32_t den = (int32_t)cpu->regs[1];
    int32_t quot, rem;

    if (den == 0)
        return;

    quot = num / den;
    rem  = num % den;

    cpu->regs[0] = (uint32_t)quot;
    cpu->regs[1] = (uint32_t)rem;
    cpu->regs[3] = (uint32_t)(quot < 0 ? -quot : quot);
}

/* ====================================================================
 * SWI #0x07 — DivArm
 * ==================================================================== */

static void swi_div_arm(GBACPU *cpu) {
    uint32_t tmp = cpu->regs[0];
    cpu->regs[0] = cpu->regs[1];
    cpu->regs[1] = tmp;
    swi_div(cpu);
}

/* ====================================================================
 * SWI #0x08 — Sqrt
 * ==================================================================== */

static void swi_sqrt(GBACPU *cpu) {
    uint32_t val = cpu->regs[0];
    cpu->regs[0] = (uint32_t)sqrt((double)val);
}

/* ====================================================================
 * SWI #0x09 — ArcTan
 * ==================================================================== */

static void swi_arctan(GBACPU *cpu) {
    int16_t val = (int16_t)(cpu->regs[0] & 0xFFFF);
    double angle = atan((double)val / 16384.0);
    int32_t result = (int32_t)(angle * (16384.0 / (M_PI / 2.0)));
    cpu->regs[0] = (uint32_t)result & MASK_32;
}

/* ====================================================================
 * SWI #0x0A — ArcTan2
 * ==================================================================== */

static void swi_arctan2(GBACPU *cpu) {
    int16_t x = (int16_t)(cpu->regs[0] & 0xFFFF);
    int16_t y = (int16_t)(cpu->regs[1] & 0xFFFF);
    double angle;
    int32_t result;

    if (x == 0 && y == 0) {
        cpu->regs[0] = 0;
        return;
    }

    angle = atan2((double)y, (double)x);
    result = (int32_t)(angle * (0x8000 / M_PI));
    cpu->regs[0] = (uint32_t)result & 0xFFFF;
}

/* ====================================================================
 * SWI #0x0B — CpuSet
 * ==================================================================== */

static void swi_cpu_set(GBACPU *cpu) {
    uint32_t src  = cpu->regs[0];
    uint32_t dst  = cpu->regs[1];
    uint32_t ctrl = cpu->regs[2];
    uint32_t count = ctrl & 0x1FFFFF;
    int is_fill  = (ctrl >> 26) & 1;
    int is_32bit = (ctrl >> 24) & 1;
    uint32_t val, i;
    GBAMemory *mem = cpu->mem;

    if (is_32bit) {
        if (is_fill) {
            val = gba_mem_read32(mem, src);
            for (i = 0; i < count; i++)
                gba_mem_write32(mem, dst + i * 4, val);
        } else {
            for (i = 0; i < count; i++) {
                val = gba_mem_read32(mem, src + i * 4);
                gba_mem_write32(mem, dst + i * 4, val);
            }
        }
    } else {
        if (is_fill) {
            val = gba_mem_read16(mem, src);
            for (i = 0; i < count; i++)
                gba_mem_write16(mem, dst + i * 2, (uint16_t)val);
        } else {
            for (i = 0; i < count; i++) {
                val = gba_mem_read16(mem, src + i * 2);
                gba_mem_write16(mem, dst + i * 2, (uint16_t)val);
            }
        }
    }
}

/* ====================================================================
 * SWI #0x0C — CpuFastSet
 * ==================================================================== */

static void swi_cpu_fast_set(GBACPU *cpu) {
    uint32_t src  = cpu->regs[0];
    uint32_t dst  = cpu->regs[1];
    uint32_t ctrl = cpu->regs[2];
    uint32_t count = ctrl & 0x1FFFFF;
    int is_fill = (ctrl >> 24) & 1;
    uint32_t val, i;
    GBAMemory *mem = cpu->mem;

    /* Round up to multiple of 8 */
    count = (count + 7) & ~7u;

    if (is_fill) {
        val = gba_mem_read32(mem, src);
        for (i = 0; i < count; i++)
            gba_mem_write32(mem, dst + i * 4, val);
    } else {
        for (i = 0; i < count; i++) {
            val = gba_mem_read32(mem, src + i * 4);
            gba_mem_write32(mem, dst + i * 4, val);
        }
    }
}

/* ====================================================================
 * SWI #0x0F — ObjAffineSet
 * ==================================================================== */

static void swi_obj_affine_set(GBACPU *cpu) {
    uint32_t src    = cpu->regs[0];
    uint32_t dst    = cpu->regs[1];
    uint32_t num    = cpu->regs[2];
    uint32_t offset = cpu->regs[3];
    uint32_t i, base;
    int16_t sx_raw, sy_raw;
    uint16_t angle_raw;
    double sx, sy, angle_d, cos_a, sin_a;
    uint16_t pa, pb, pc, pd;
    GBAMemory *mem = cpu->mem;

    for (i = 0; i < num; i++) {
        sx_raw    = (int16_t)gba_mem_read16(mem, src + i * 8);
        sy_raw    = (int16_t)gba_mem_read16(mem, src + i * 8 + 2);
        angle_raw = gba_mem_read16(mem, src + i * 8 + 4);

        sx = sx_raw / 256.0;
        sy = sy_raw / 256.0;
        angle_d = angle_raw / 65536.0 * 2.0 * M_PI;

        cos_a = cos(angle_d);
        sin_a = sin(angle_d);

        pa = (uint16_t)((int)(cos_a  * sx * 256.0) & 0xFFFF);
        pb = (uint16_t)((int)(-sin_a * sx * 256.0) & 0xFFFF);
        pc = (uint16_t)((int)(sin_a  * sy * 256.0) & 0xFFFF);
        pd = (uint16_t)((int)(cos_a  * sy * 256.0) & 0xFFFF);

        base = dst + i * offset;
        gba_mem_write16(mem, base, pa);
        gba_mem_write16(mem, base + (offset > 2 ? offset     : 2), pb);
        gba_mem_write16(mem, base + (offset > 2 ? offset * 2 : 4), pc);
        gba_mem_write16(mem, base + (offset > 2 ? offset * 3 : 6), pd);
    }
}

/* ====================================================================
 * LZ77 decompression (SWI #0x11 / #0x12)
 * ==================================================================== */

static void lz77_decompress(GBACPU *cpu, int use_16bit) {
    uint32_t src = cpu->regs[0];
    uint32_t dst = cpu->regs[1];
    uint32_t header = gba_mem_read32(cpu->mem, src);
    uint32_t decomp_size = header >> 8;
    uint32_t buf_pos = 0;
    uint8_t *buf;
    uint8_t flags, b1, b2;
    uint32_t length, offset;
    int bit;
    uint32_t i_iter;
    GBAMemory *mem = cpu->mem;

    src += 4;

    if (decomp_size == 0)
        return;

    buf = (uint8_t *)malloc(decomp_size);
    if (!buf)
        return;

    while (buf_pos < decomp_size) {
        flags = gba_mem_read8(mem, src++);
        for (bit = 0; bit < 8 && buf_pos < decomp_size; bit++) {
            if (flags & (0x80 >> bit)) {
                /* Compressed block */
                b1 = gba_mem_read8(mem, src++);
                b2 = gba_mem_read8(mem, src++);
                length = ((b1 >> 4) & 0xF) + 3;
                offset = ((b1 & 0xF) << 8) | b2;
                offset += 1;
                for (i_iter = 0; i_iter < length && buf_pos < decomp_size; i_iter++) {
                    buf[buf_pos] = (offset <= buf_pos) ? buf[buf_pos - offset] : 0;
                    buf_pos++;
                }
            } else {
                /* Uncompressed byte */
                buf[buf_pos++] = gba_mem_read8(mem, src++);
            }
        }
    }

    /* Write decompressed data */
    if (use_16bit) {
        for (i_iter = 0; i_iter + 1 < buf_pos; i_iter += 2) {
            gba_mem_write16(mem, dst + i_iter,
                            (uint16_t)(buf[i_iter] | (buf[i_iter + 1] << 8)));
        }
    } else {
        for (i_iter = 0; i_iter < buf_pos; i_iter++) {
            gba_mem_write8(mem, dst + i_iter, buf[i_iter]);
        }
    }

    free(buf);
}
