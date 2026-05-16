/*
 * thumb.c — GBA Thumb (16-bit) instruction decoder/executor
 *
 * Translates gba/thumb.pyx to C. Implements all 19 Thumb instruction formats
 * for the ARM7TDMI CPU.
 */

#include "gba_core.h"

/* ====================================================================
 * Shift helpers — return result via pointer, carry via return value
 * ==================================================================== */

static inline void shift_lsl(uint32_t val, int amount,
                              uint32_t *result, int *carry) {
    if (amount == 0) {
        *result = val; *carry = 0;
    } else if (amount < 32) {
        *carry = (val >> (32 - amount)) & 1;
        *result = (val << amount) & MASK_32;
    } else if (amount == 32) {
        *result = 0; *carry = val & 1;
    } else {
        *result = 0; *carry = 0;
    }
}

static inline void shift_lsr(uint32_t val, int amount,
                              uint32_t *result, int *carry) {
    if (amount == 0) {
        *result = val; *carry = 0;
    } else if (amount < 32) {
        *carry = (val >> (amount - 1)) & 1;
        *result = val >> amount;
    } else if (amount == 32) {
        *result = 0; *carry = (val >> 31) & 1;
    } else {
        *result = 0; *carry = 0;
    }
}

static inline void shift_asr(uint32_t val, int amount,
                              uint32_t *result, int *carry) {
    int32_t signed_val = (int32_t)val;
    if (amount == 0) {
        *result = val; *carry = 0;
    } else if (amount < 32) {
        *carry = (val >> (amount - 1)) & 1;
        *result = (uint32_t)(signed_val >> amount);
    } else {
        if (val & 0x80000000) {
            *result = 0xFFFFFFFF; *carry = 1;
        } else {
            *result = 0; *carry = 0;
        }
    }
}

static inline void shift_ror(uint32_t val, int amount,
                              uint32_t *result, int *carry) {
    if (amount == 0) {
        *result = val; *carry = 0;
        return;
    }
    amount &= 31;
    if (amount == 0) {
        *result = val; *carry = (val >> 31) & 1;
        return;
    }
    *result = ((val >> amount) | (val << (32 - amount))) & MASK_32;
    *carry = (*result >> 31) & 1;
}

/* ====================================================================
 * Arithmetic helpers
 * ==================================================================== */

static inline void add_with_carry(uint32_t a, uint32_t b, int carry_in,
                                   uint32_t *result, int *carry_out, int *overflow) {
    uint64_t full = (uint64_t)a + (uint64_t)b + (uint64_t)carry_in;
    *result = (uint32_t)(full & MASK_32);
    *carry_out = full > MASK_32;
    *overflow = (int)(((a ^ *result) & (b ^ *result) & 0x80000000) != 0);
}

static inline void sub_with_carry(uint32_t a, uint32_t b, int carry_in,
                                   uint32_t *result, int *carry_out, int *overflow) {
    int64_t full = (int64_t)a - (int64_t)b - (int64_t)(1 - carry_in);
    *carry_out = full >= 0;
    *result = (uint32_t)(full & MASK_32);
    *overflow = (int)(((a ^ b) & (a ^ *result) & 0x80000000) != 0);
}

/* ====================================================================
 * Condition code evaluator
 * ==================================================================== */

static inline int check_condition(uint32_t cpsr, uint32_t cond) {
    int n, z, c, v;
    if (cond == 0xE) return 1;  /* AL */
    n = (cpsr >> 31) & 1;
    z = (cpsr >> 30) & 1;
    c = (cpsr >> 29) & 1;
    v = (cpsr >> 28) & 1;
    switch (cond) {
        case 0x0: return z;
        case 0x1: return !z;
        case 0x2: return c;
        case 0x3: return !c;
        case 0x4: return n;
        case 0x5: return !n;
        case 0x6: return v;
        case 0x7: return !v;
        case 0x8: return c && !z;
        case 0x9: return !c || z;
        case 0xA: return n == v;
        case 0xB: return n != v;
        case 0xC: return !z && (n == v);
        case 0xD: return z || (n != v);
        default:  return 1;
    }
}

/* ====================================================================
 * Convenience macros for flag setting
 * ==================================================================== */

#define SET_NZ(cpsr_var, res) do { \
    (cpsr_var) = ((cpsr_var) & ~(CPSR_N | CPSR_Z)) \
               | (((res) & 0x80000000) ? CPSR_N : 0) \
               | (((res) == 0) ? CPSR_Z : 0); \
} while (0)

#define SET_NZC(cpsr_var, res, c) do { \
    (cpsr_var) = ((cpsr_var) & ~(CPSR_N | CPSR_Z | CPSR_C)) \
               | (((res) & 0x80000000) ? CPSR_N : 0) \
               | (((res) == 0) ? CPSR_Z : 0) \
               | ((c) ? CPSR_C : 0); \
} while (0)

#define SET_NZCV(cpsr_var, res, c, ov) do { \
    (cpsr_var) = ((cpsr_var) & 0x0FFFFFFF) \
               | (((res) & 0x80000000) ? CPSR_N : 0) \
               | (((res) == 0) ? CPSR_Z : 0) \
               | ((c) ? CPSR_C : 0) \
               | ((ov) ? CPSR_V : 0); \
} while (0)

/* ====================================================================
 * Format 1: Move shifted register (bits 15-13 = 000)
 * ==================================================================== */

static int format1_shifted_register(GBACPU *cpu, uint16_t instruction) {
    uint32_t op = (instruction >> 11) & 0x3;
    uint32_t offset5 = (instruction >> 6) & 0x1F;
    uint32_t rs = (instruction >> 3) & 0x7;
    uint32_t rd = instruction & 0x7;
    uint32_t rs_val = cpu->regs[rs];
    uint32_t result;
    int carry_out;

    if (op == 0) {          /* LSL */
        if (offset5 == 0) {
            result = rs_val;
            carry_out = (cpu->cpsr >> 29) & 1;
        } else {
            shift_lsl(rs_val, offset5, &result, &carry_out);
        }
    } else if (op == 1) {   /* LSR */
        if (offset5 == 0)
            shift_lsr(rs_val, 32, &result, &carry_out);
        else
            shift_lsr(rs_val, offset5, &result, &carry_out);
    } else {                 /* ASR (op == 2) */
        if (offset5 == 0)
            shift_asr(rs_val, 32, &result, &carry_out);
        else
            shift_asr(rs_val, offset5, &result, &carry_out);
    }

    cpu->regs[rd] = result & MASK_32;
    uint32_t cpsr = cpu->cpsr;
    SET_NZC(cpsr, result, carry_out);
    cpu->cpsr = cpsr;

    return 1;
}

/* ====================================================================
 * Format 2: Add/subtract (bits 15-11 = 00011)
 * ==================================================================== */

static int format2_add_sub(GBACPU *cpu, uint16_t instruction) {
    uint32_t is_imm = (instruction >> 10) & 1;
    uint32_t is_sub = (instruction >> 9) & 1;
    uint32_t rn_or_imm = (instruction >> 6) & 0x7;
    uint32_t rs = (instruction >> 3) & 0x7;
    uint32_t rd = instruction & 0x7;
    uint32_t rs_val = cpu->regs[rs];
    uint32_t operand2 = is_imm ? rn_or_imm : cpu->regs[rn_or_imm];
    uint32_t result;
    int carry, overflow;

    if (is_sub)
        sub_with_carry(rs_val, operand2, 1, &result, &carry, &overflow);
    else
        add_with_carry(rs_val, operand2, 0, &result, &carry, &overflow);

    cpu->regs[rd] = result;
    uint32_t cpsr = cpu->cpsr;
    SET_NZCV(cpsr, result, carry, overflow);
    cpu->cpsr = cpsr;

    return 1;
}

/* ====================================================================
 * Format 3: Move/compare/add/subtract immediate (bits 15-13 = 001)
 * ==================================================================== */

static int format3_immediate(GBACPU *cpu, uint16_t instruction) {
    uint32_t op = (instruction >> 11) & 0x3;
    uint32_t rd = (instruction >> 8) & 0x7;
    uint32_t imm8 = instruction & 0xFF;
    uint32_t rd_val, result;
    int carry, overflow;
    uint32_t cpsr = cpu->cpsr;

    switch (op) {
    case 0: /* MOV */
        cpu->regs[rd] = imm8;
        SET_NZ(cpsr, imm8);
        cpu->cpsr = cpsr;
        break;
    case 1: /* CMP */
        rd_val = cpu->regs[rd];
        sub_with_carry(rd_val, imm8, 1, &result, &carry, &overflow);
        SET_NZCV(cpsr, result, carry, overflow);
        cpu->cpsr = cpsr;
        break;
    case 2: /* ADD */
        rd_val = cpu->regs[rd];
        add_with_carry(rd_val, imm8, 0, &result, &carry, &overflow);
        cpu->regs[rd] = result;
        SET_NZCV(cpsr, result, carry, overflow);
        cpu->cpsr = cpsr;
        break;
    case 3: /* SUB */
        rd_val = cpu->regs[rd];
        sub_with_carry(rd_val, imm8, 1, &result, &carry, &overflow);
        cpu->regs[rd] = result;
        SET_NZCV(cpsr, result, carry, overflow);
        cpu->cpsr = cpsr;
        break;
    }

    return 1;
}

/* ====================================================================
 * Format 4: ALU operations (bits 15-10 = 010000)
 * ==================================================================== */

static int format4_alu(GBACPU *cpu, uint16_t instruction) {
    uint32_t op = (instruction >> 6) & 0xF;
    uint32_t rs = (instruction >> 3) & 0x7;
    uint32_t rd = instruction & 0x7;
    uint32_t rs_val = cpu->regs[rs];
    uint32_t rd_val = cpu->regs[rd];
    uint32_t result, shift_amount;
    int carry_out, carry, overflow;
    uint32_t cpsr = cpu->cpsr;

    switch (op) {
    case 0x0: /* AND */
        result = rd_val & rs_val;
        cpu->regs[rd] = result & MASK_32;
        SET_NZ(cpsr, result);
        break;
    case 0x1: /* EOR */
        result = rd_val ^ rs_val;
        cpu->regs[rd] = result & MASK_32;
        SET_NZ(cpsr, result);
        break;
    case 0x2: /* LSL */
        shift_amount = rs_val & 0xFF;
        if (shift_amount == 0) {
            result = rd_val;
            carry_out = (cpsr >> 29) & 1;
        } else {
            shift_lsl(rd_val, shift_amount, &result, &carry_out);
        }
        cpu->regs[rd] = result & MASK_32;
        SET_NZC(cpsr, result, carry_out);
        break;
    case 0x3: /* LSR */
        shift_amount = rs_val & 0xFF;
        if (shift_amount == 0) {
            result = rd_val;
            carry_out = (cpsr >> 29) & 1;
        } else {
            shift_lsr(rd_val, shift_amount, &result, &carry_out);
        }
        cpu->regs[rd] = result & MASK_32;
        SET_NZC(cpsr, result, carry_out);
        break;
    case 0x4: /* ASR */
        shift_amount = rs_val & 0xFF;
        if (shift_amount == 0) {
            result = rd_val;
            carry_out = (cpsr >> 29) & 1;
        } else {
            shift_asr(rd_val, shift_amount, &result, &carry_out);
        }
        cpu->regs[rd] = result & MASK_32;
        SET_NZC(cpsr, result, carry_out);
        break;
    case 0x5: /* ADC */
        carry_out = (cpsr >> 29) & 1;
        add_with_carry(rd_val, rs_val, carry_out, &result, &carry, &overflow);
        cpu->regs[rd] = result;
        SET_NZCV(cpsr, result, carry, overflow);
        break;
    case 0x6: /* SBC */
        carry_out = (cpsr >> 29) & 1;
        sub_with_carry(rd_val, rs_val, carry_out, &result, &carry, &overflow);
        cpu->regs[rd] = result;
        SET_NZCV(cpsr, result, carry, overflow);
        break;
    case 0x7: /* ROR */
        shift_amount = rs_val & 0xFF;
        if (shift_amount == 0) {
            result = rd_val;
            carry_out = (cpsr >> 29) & 1;
        } else {
            shift_ror(rd_val, shift_amount, &result, &carry_out);
        }
        cpu->regs[rd] = result & MASK_32;
        SET_NZC(cpsr, result, carry_out);
        break;
    case 0x8: /* TST */
        result = rd_val & rs_val;
        SET_NZ(cpsr, result);
        break;
    case 0x9: /* NEG */
        sub_with_carry(0, rs_val, 1, &result, &carry, &overflow);
        cpu->regs[rd] = result;
        SET_NZCV(cpsr, result, carry, overflow);
        break;
    case 0xA: /* CMP */
        sub_with_carry(rd_val, rs_val, 1, &result, &carry, &overflow);
        SET_NZCV(cpsr, result, carry, overflow);
        break;
    case 0xB: /* CMN */
        add_with_carry(rd_val, rs_val, 0, &result, &carry, &overflow);
        SET_NZCV(cpsr, result, carry, overflow);
        break;
    case 0xC: /* ORR */
        result = rd_val | rs_val;
        cpu->regs[rd] = result & MASK_32;
        SET_NZ(cpsr, result);
        break;
    case 0xD: /* MUL */
        result = rd_val * rs_val;
        cpu->regs[rd] = result & MASK_32;
        SET_NZ(cpsr, result);
        break;
    case 0xE: /* BIC */
        result = rd_val & ~rs_val;
        cpu->regs[rd] = result & MASK_32;
        SET_NZ(cpsr, result);
        break;
    case 0xF: /* MVN */
        result = ~rs_val;
        cpu->regs[rd] = result & MASK_32;
        SET_NZ(cpsr, result);
        break;
    }
    cpu->cpsr = cpsr;

    return 1;
}

/* ====================================================================
 * Format 5: Hi register operations / BX (bits 15-10 = 010001)
 * ==================================================================== */

static int format5_hi_reg_bx(GBACPU *cpu, uint16_t instruction) {
    uint32_t op = (instruction >> 8) & 0x3;
    uint32_t h1 = (instruction >> 7) & 1;
    uint32_t h2 = (instruction >> 6) & 1;
    uint32_t rs = (h2 << 3) | ((instruction >> 3) & 0x7);
    uint32_t rd = (h1 << 3) | (instruction & 0x7);
    uint32_t rs_val = cpu->regs[rs];
    uint32_t rd_val, result, target;
    int carry, overflow;
    uint32_t cpsr;

    switch (op) {
    case 0: /* ADD (no flags) */
        result = (cpu->regs[rd] + rs_val) & MASK_32;
        cpu->regs[rd] = result;
        if (rd == REG_PC) {
            cpu->regs[REG_PC] &= ~1u;
            cpu->branched = 1;
        }
        break;
    case 1: /* CMP */
        rd_val = cpu->regs[rd];
        sub_with_carry(rd_val, rs_val, 1, &result, &carry, &overflow);
        cpsr = cpu->cpsr;
        SET_NZCV(cpsr, result, carry, overflow);
        cpu->cpsr = cpsr;
        break;
    case 2: /* MOV (no flags) */
        cpu->regs[rd] = rs_val & MASK_32;
        if (rd == REG_PC) {
            cpu->regs[REG_PC] &= ~1u;
            cpu->branched = 1;
        }
        break;
    case 3: /* BX */
        target = rs_val;
        if (target & 1) {
            /* Stay in Thumb mode */
            cpu->regs[REG_PC] = (target & ~1u) & MASK_32;
        } else {
            /* Switch to ARM mode */
            cpu->cpsr &= ~CPSR_T;
            cpu->regs[REG_PC] = (target & ~3u) & MASK_32;
        }
        cpu->branched = 1;
        break;
    }

    return (op == 3) ? 3 : 1;
}

/* ====================================================================
 * Format 6: PC-relative load (bits 15-11 = 01001)
 * ==================================================================== */

static int format6_pc_relative_load(GBACPU *cpu, uint16_t instruction) {
    uint32_t rd = (instruction >> 8) & 0x7;
    uint32_t imm8 = instruction & 0xFF;
    uint32_t pc_val = cpu->regs[REG_PC] & ~2u;
    uint32_t address = (pc_val + (imm8 * 4)) & MASK_32;

    /* PC-relative load is always word-aligned, but apply rotation for safety */
    uint32_t aligned = address & ~3u;
    uint32_t data = gba_mem_read32(cpu->mem, aligned);
    int rotate = (int)(address & 3) * 8;
    if (rotate)
        data = (data >> rotate) | (data << (32 - rotate));
    cpu->regs[rd] = data;

    return 3;
}

/* ====================================================================
 * Format 7: Load/store with register offset (bits 15-12=0101, bit 9=0)
 * ==================================================================== */

static int format7_load_store_reg(GBACPU *cpu, uint16_t instruction) {
    uint32_t load = (instruction >> 11) & 1;
    uint32_t byte = (instruction >> 10) & 1;
    uint32_t ro = (instruction >> 6) & 0x7;
    uint32_t rb = (instruction >> 3) & 0x7;
    uint32_t rd = instruction & 0x7;
    uint32_t address = (cpu->regs[rb] + cpu->regs[ro]) & MASK_32;

    if (load) {
        if (byte) {
            cpu->regs[rd] = gba_mem_read8(cpu->mem, address);
        } else {
            /* ARM7TDMI: unaligned LDR does aligned read + rotate */
            uint32_t aligned = address & ~3u;
            uint32_t data = gba_mem_read32(cpu->mem, aligned);
            int rotate = (int)(address & 3) * 8;
            if (rotate)
                data = (data >> rotate) | (data << (32 - rotate));
            cpu->regs[rd] = data;
        }
    } else {
        if (byte)
            gba_mem_write8(cpu->mem, address, (uint8_t)(cpu->regs[rd] & 0xFF));
        else
            gba_mem_write32(cpu->mem, address, cpu->regs[rd]);
    }

    return 3;
}

/* ====================================================================
 * Format 8: Load/store sign-extended (bits 15-12=0101, bit 9=1)
 * ==================================================================== */

static int format8_load_store_sign_ext(GBACPU *cpu, uint16_t instruction) {
    uint32_t op = (instruction >> 10) & 0x3;
    uint32_t ro = (instruction >> 6) & 0x7;
    uint32_t rb = (instruction >> 3) & 0x7;
    uint32_t rd = instruction & 0x7;
    uint32_t address = (cpu->regs[rb] + cpu->regs[ro]) & MASK_32;
    uint32_t value;

    switch (op) {
    case 0: /* STRH */
        gba_mem_write16(cpu->mem, address, (uint16_t)(cpu->regs[rd] & 0xFFFF));
        break;
    case 1: /* LDSB */
        value = gba_mem_read8(cpu->mem, address);
        if (value & 0x80)
            value |= 0xFFFFFF00;
        cpu->regs[rd] = value & MASK_32;
        break;
    case 2: /* LDRH */
        cpu->regs[rd] = gba_mem_read16(cpu->mem, address);
        break;
    case 3: /* LDSH */
        value = gba_mem_read16(cpu->mem, address);
        if (value & 0x8000)
            value |= 0xFFFF0000;
        cpu->regs[rd] = value & MASK_32;
        break;
    }

    return 3;
}

/* ====================================================================
 * Format 9: Load/store with immediate offset (bits 15-13 = 011)
 * ==================================================================== */

static int format9_load_store_imm(GBACPU *cpu, uint16_t instruction) {
    uint32_t byte = (instruction >> 12) & 1;
    uint32_t load = (instruction >> 11) & 1;
    uint32_t offset5 = (instruction >> 6) & 0x1F;
    uint32_t rb = (instruction >> 3) & 0x7;
    uint32_t rd = instruction & 0x7;
    uint32_t address;

    if (byte)
        address = (cpu->regs[rb] + offset5) & MASK_32;
    else
        address = (cpu->regs[rb] + (offset5 * 4)) & MASK_32;

    if (load) {
        if (byte) {
            cpu->regs[rd] = gba_mem_read8(cpu->mem, address);
        } else {
            uint32_t aligned = address & ~3u;
            uint32_t data = gba_mem_read32(cpu->mem, aligned);
            int rotate = (int)(address & 3) * 8;
            if (rotate)
                data = (data >> rotate) | (data << (32 - rotate));
            cpu->regs[rd] = data;
        }
    } else {
        if (byte)
            gba_mem_write8(cpu->mem, address, (uint8_t)(cpu->regs[rd] & 0xFF));
        else
            gba_mem_write32(cpu->mem, address, cpu->regs[rd]);
    }

    return 3;
}

/* ====================================================================
 * Format 10: Load/store halfword (bits 15-12 = 1000)
 * ==================================================================== */

static int format10_load_store_halfword(GBACPU *cpu, uint16_t instruction) {
    uint32_t load = (instruction >> 11) & 1;
    uint32_t offset5 = (instruction >> 6) & 0x1F;
    uint32_t rb = (instruction >> 3) & 0x7;
    uint32_t rd = instruction & 0x7;
    uint32_t address = (cpu->regs[rb] + (offset5 * 2)) & MASK_32;

    if (load)
        cpu->regs[rd] = gba_mem_read16(cpu->mem, address);
    else
        gba_mem_write16(cpu->mem, address, (uint16_t)(cpu->regs[rd] & 0xFFFF));

    return 3;
}

/* ====================================================================
 * Format 11: SP-relative load/store (bits 15-12 = 1001)
 * ==================================================================== */

static int format11_sp_relative(GBACPU *cpu, uint16_t instruction) {
    uint32_t load = (instruction >> 11) & 1;
    uint32_t rd = (instruction >> 8) & 0x7;
    uint32_t imm8 = instruction & 0xFF;
    uint32_t address = (cpu->regs[REG_SP] + (imm8 * 4)) & MASK_32;

    if (load) {
        uint32_t aligned = address & ~3u;
        uint32_t data = gba_mem_read32(cpu->mem, aligned);
        int rotate = (int)(address & 3) * 8;
        if (rotate)
            data = (data >> rotate) | (data << (32 - rotate));
        cpu->regs[rd] = data;
    } else {
        gba_mem_write32(cpu->mem, address, cpu->regs[rd]);
    }

    return 3;
}

/* ====================================================================
 * Format 12: Load address (bits 15-12 = 1010)
 * ==================================================================== */

static int format12_load_address(GBACPU *cpu, uint16_t instruction) {
    uint32_t is_sp = (instruction >> 11) & 1;
    uint32_t rd = (instruction >> 8) & 0x7;
    uint32_t imm8 = instruction & 0xFF;

    if (is_sp)
        cpu->regs[rd] = (cpu->regs[REG_SP] + (imm8 * 4)) & MASK_32;
    else {
        uint32_t pc_val = cpu->regs[REG_PC] & ~2u;
        cpu->regs[rd] = (pc_val + (imm8 * 4)) & MASK_32;
    }

    return 1;
}

/* ====================================================================
 * Format 13: Add offset to stack pointer (bits 15-8 = 10110000)
 * ==================================================================== */

static int format13_add_offset_sp(GBACPU *cpu, uint16_t instruction) {
    uint32_t sign = (instruction >> 7) & 1;
    uint32_t imm7 = instruction & 0x7F;
    uint32_t offset = imm7 * 4;

    if (sign)
        cpu->regs[REG_SP] = (cpu->regs[REG_SP] - offset) & MASK_32;
    else
        cpu->regs[REG_SP] = (cpu->regs[REG_SP] + offset) & MASK_32;

    return 1;
}

/* ====================================================================
 * Format 14: Push/pop registers (bits 15-12=1011, bits 11-9=x10)
 * ==================================================================== */

static int format14_push_pop(GBACPU *cpu, uint16_t instruction) {
    uint32_t load = (instruction >> 11) & 1;
    uint32_t pc_lr = (instruction >> 8) & 1;
    uint32_t rlist = instruction & 0xFF;
    uint32_t address;
    int i, count;

    if (load) { /* POP */
        address = cpu->regs[REG_SP];
        for (i = 0; i < 8; i++) {
            if (rlist & (1 << i)) {
                cpu->regs[i] = gba_mem_read32(cpu->mem, address);
                address = (address + 4) & MASK_32;
            }
        }
        if (pc_lr) {
            cpu->regs[REG_PC] = gba_mem_read32(cpu->mem, address) & ~1u;
            cpu->branched = 1;
            address = (address + 4) & MASK_32;
        }
        cpu->regs[REG_SP] = address;
    } else { /* PUSH */
        /* Count registers to push */
        count = 0;
        for (i = 0; i < 8; i++)
            if (rlist & (1 << i)) count++;
        if (pc_lr) count++;

        address = (cpu->regs[REG_SP] - (count * 4)) & MASK_32;
        cpu->regs[REG_SP] = address;

        for (i = 0; i < 8; i++) {
            if (rlist & (1 << i)) {
                gba_mem_write32(cpu->mem, address, cpu->regs[i]);
                address = (address + 4) & MASK_32;
            }
        }
        if (pc_lr)
            gba_mem_write32(cpu->mem, address, cpu->regs[REG_LR]);
    }

    return 4;
}

/* ====================================================================
 * Format 15: Multiple load/store (bits 15-12 = 1100)
 * ==================================================================== */

static int format15_multiple_load_store(GBACPU *cpu, uint16_t instruction) {
    uint32_t load = (instruction >> 11) & 1;
    uint32_t rb = (instruction >> 8) & 0x7;
    uint32_t rlist = instruction & 0xFF;
    uint32_t address = cpu->regs[rb];
    int i;

    if (load) { /* LDMIA */
        for (i = 0; i < 8; i++) {
            if (rlist & (1 << i)) {
                cpu->regs[i] = gba_mem_read32(cpu->mem, address);
                address = (address + 4) & MASK_32;
            }
        }
    } else { /* STMIA */
        for (i = 0; i < 8; i++) {
            if (rlist & (1 << i)) {
                gba_mem_write32(cpu->mem, address, cpu->regs[i]);
                address = (address + 4) & MASK_32;
            }
        }
    }

    /* Writeback */
    cpu->regs[rb] = address;

    return 3;
}

/* ====================================================================
 * Format 16: Conditional branch (bits 15-12 = 1101)
 * ==================================================================== */

static int format16_conditional_branch(GBACPU *cpu, uint16_t instruction) {
    uint32_t cond = (instruction >> 8) & 0xF;
    uint32_t offset8 = instruction & 0xFF;

    if (check_condition(cpu->cpsr, cond)) {
        int32_t offset = (int32_t)sign_extend(offset8, 8) << 1;
        cpu->regs[REG_PC] = (cpu->regs[REG_PC] + offset) & MASK_32;
        cpu->branched = 1;
        return 3;
    }

    return 1;
}

/* ====================================================================
 * Format 17: Software interrupt (bits 15-8 = 11011111)
 * ==================================================================== */

static int format17_swi(GBACPU *cpu, uint16_t instruction) {
    uint32_t comment = instruction & 0xFF;
    uint32_t next_pc = (cpu->regs[REG_PC] - 2) & MASK_32;
    int bank = gba_mode_bank(MODE_SVC);

    /* Check if real BIOS is loaded */
    if (gba_mem_read32(cpu->mem, VECTOR_SWI) != 0) {
        /* Real BIOS path */
        cpu->spsr[bank] = cpu->cpsr;
        gba_cpu_switch_mode(cpu, MODE_SVC);
        cpu->regs[REG_LR] = next_pc;
        cpu->cpsr |= CPSR_I;
        cpu->cpsr &= ~CPSR_T;
        cpu->regs[REG_PC] = VECTOR_SWI;
        cpu->branched = 1;
    } else {
        /* HLE BIOS */
        cpu->spsr[bank] = cpu->cpsr;
        gba_cpu_switch_mode(cpu, MODE_SVC);
        cpu->regs[REG_LR] = next_pc;
        cpu->cpsr |= CPSR_I;
        cpu->cpsr &= ~CPSR_T;
        gba_hle_swi(cpu, comment);
        cpu->branched = 1;
    }

    return 3;
}

/* ====================================================================
 * Format 18: Unconditional branch (bits 15-11 = 11100)
 * ==================================================================== */

static int format18_unconditional_branch(GBACPU *cpu, uint16_t instruction) {
    uint32_t offset11 = instruction & 0x7FF;
    int32_t offset = (int32_t)sign_extend(offset11, 11) << 1;

    cpu->regs[REG_PC] = (cpu->regs[REG_PC] + offset) & MASK_32;
    cpu->branched = 1;

    return 3;
}

/* ====================================================================
 * Format 19: Long branch with link (bits 15-12 = 1111)
 * ==================================================================== */

static int format19_long_branch(GBACPU *cpu, uint16_t instruction) {
    uint32_t h = (instruction >> 11) & 1;
    uint32_t offset11 = instruction & 0x7FF;

    if (h == 0) {
        /* First instruction: set LR to PC + (sign-extended offset << 12) */
        int32_t offset = (int32_t)sign_extend(offset11, 11) << 12;
        cpu->regs[REG_LR] = (cpu->regs[REG_PC] + offset) & MASK_32;
    } else {
        /* Second instruction: BL */
        uint32_t addr_offset = offset11 << 1;
        uint32_t temp = (cpu->regs[REG_LR] + addr_offset) & MASK_32;
        cpu->regs[REG_LR] = ((cpu->regs[REG_PC] - 2) | 1) & MASK_32;
        cpu->regs[REG_PC] = temp;
        cpu->branched = 1;
    }

    return 3;
}

/* ====================================================================
 * Main Thumb decoder — public entry point
 * ==================================================================== */

int gba_execute_thumb(GBACPU *cpu, uint16_t instruction) {
    uint32_t cond;

    /* Decode from most specific to least specific,
     * matching the order from the Cython implementation */

    /* Format 17: SWI (11011111 xxxxxxxx) */
    if ((instruction & 0xFF00) == 0xDF00)
        return format17_swi(cpu, instruction);

    /* Format 14: PUSH/POP (1011x10x xxxxxxxx) */
    if ((instruction & 0xF600) == 0xB400)
        return format14_push_pop(cpu, instruction);

    /* Format 13: Add offset to SP (10110000 xxxxxxxx) */
    if ((instruction & 0xFF00) == 0xB000)
        return format13_add_offset_sp(cpu, instruction);

    /* Format 19: Long branch with link (1111xxxx xxxxxxxx) */
    if ((instruction & 0xF000) == 0xF000)
        return format19_long_branch(cpu, instruction);

    /* Format 18: Unconditional branch (11100xxx xxxxxxxx) */
    if ((instruction & 0xF800) == 0xE000)
        return format18_unconditional_branch(cpu, instruction);

    /* Format 16: Conditional branch (1101xxxx, not 1110/1111) */
    if ((instruction & 0xF000) == 0xD000) {
        cond = (instruction >> 8) & 0xF;
        if (cond != 0xE && cond != 0xF)
            return format16_conditional_branch(cpu, instruction);
    }

    /* Format 15: Multiple load/store (1100xxxx xxxxxxxx) */
    if ((instruction & 0xF000) == 0xC000)
        return format15_multiple_load_store(cpu, instruction);

    /* Format 11: SP-relative load/store (1001xxxx xxxxxxxx) */
    if ((instruction & 0xF000) == 0x9000)
        return format11_sp_relative(cpu, instruction);

    /* Format 10: Load/store halfword (1000xxxx xxxxxxxx) */
    if ((instruction & 0xF000) == 0x8000)
        return format10_load_store_halfword(cpu, instruction);

    /* Format 9: Load/store with immediate offset (011xxxxx xxxxxxxx) */
    if ((instruction & 0xE000) == 0x6000)
        return format9_load_store_imm(cpu, instruction);

    /* Format 8: Load/store sign-extended (0101xx1x xxxxxxxx) */
    if ((instruction & 0xF200) == 0x5200)
        return format8_load_store_sign_ext(cpu, instruction);

    /* Format 7: Load/store with register offset (0101xx0x xxxxxxxx) */
    if ((instruction & 0xF200) == 0x5000)
        return format7_load_store_reg(cpu, instruction);

    /* Format 6: PC-relative load (01001xxx xxxxxxxx) */
    if ((instruction & 0xF800) == 0x4800)
        return format6_pc_relative_load(cpu, instruction);

    /* Format 5: Hi register operations/BX (010001xx xxxxxxxx) */
    if ((instruction & 0xFC00) == 0x4400)
        return format5_hi_reg_bx(cpu, instruction);

    /* Format 4: ALU operations (010000xx xxxxxxxx) */
    if ((instruction & 0xFC00) == 0x4000)
        return format4_alu(cpu, instruction);

    /* Format 12: Load address (1010xxxx xxxxxxxx) */
    if ((instruction & 0xF000) == 0xA000)
        return format12_load_address(cpu, instruction);

    /* Format 3: Move/compare/add/subtract immediate (001xxxxx xxxxxxxx) */
    if ((instruction & 0xE000) == 0x2000)
        return format3_immediate(cpu, instruction);

    /* Format 2: Add/subtract (00011xxx xxxxxxxx) */
    if ((instruction & 0xF800) == 0x1800)
        return format2_add_sub(cpu, instruction);

    /* Format 1: Move shifted register (000xxxxx, not 00011) */
    if ((instruction & 0xE000) == 0x0000) {
        if ((instruction & 0x1800) != 0x1800)
            return format1_shifted_register(cpu, instruction);
    }

    /* Unknown instruction — return 1 cycle */
    return 1;
}
