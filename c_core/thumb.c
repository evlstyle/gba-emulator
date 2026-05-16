/*
 * thumb.c — GBA Thumb (16-bit) instruction decoder/executor
 *
 * Translates gba/thumb.pyx to C. Implements all 19 Thumb instruction formats
 * for the ARM7TDMI CPU.
 *
 * Thumb is a compressed instruction set where each instruction is 16 bits.
 * It accesses the same registers as ARM mode but most instructions can only
 * use r0-r7 (the "low" registers). Format 5 (Hi-reg/BX) can access r8-r15.
 *
 * Thumb trades off flexibility (fewer addressing modes, always sets flags)
 * for code density — important on GBA where ROM is accessed via a 16-bit bus
 * (Thumb code fetches in 1 sequential access vs. 2 for ARM).
 *
 * The 19 formats are decoded by checking the high bits of the instruction.
 * Each format function returns the cycle count for that instruction.
 */

#include "gba_core.h"

/* ====================================================================
 * Shift helpers — return result via pointer, carry via return value
 *
 * Same shift operations as ARM mode but with a different API signature
 * (result via out-parameter instead of return value). This matches the
 * Thumb ALU's usage pattern where shifts and arithmetic are combined.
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
 *
 * Thumb ALU instructions always set all condition flags (N, Z, C, V).
 * These helpers compute the result and all four flags in one pass.
 * The carry_in parameter enables ADC/SBC operations.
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
 *
 * Same 16 conditions as ARM mode (used by Format 16: conditional branch).
 * Thumb instructions don't have per-instruction condition codes — only
 * conditional branches check conditions.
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
 *
 * Thumb instructions always update flags (no S-bit choice like ARM).
 * These macros update only the relevant flags, preserving others.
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
 *
 * LSL/LSR/ASR Rd, Rs, #Offset5
 * Shifts Rs by a 5-bit immediate and stores in Rd. Always sets N, Z, C.
 * Special case: LSL #0 is a simple MOV (carry = old C flag).
 * LSR #0 and ASR #0 encode shift-by-32 (ARM7TDMI convention).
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
 *
 * ADD/SUB Rd, Rs, Rn/Imm3
 * Three-operand add/subtract with a 3-bit register or immediate source.
 * Always sets all four flags (N, Z, C, V).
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
 *
 * MOV/CMP/ADD/SUB Rd, #Imm8
 * Two-operand with 8-bit immediate. Very common for small constants.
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
 *
 * 16 register-register ALU operations: AND, EOR, LSL, LSR, ASR, ADC,
 * SBC, ROR, TST, NEG, CMP, CMN, ORR, MUL, BIC, MVN.
 * All operate on low registers (r0-r7), always update flags.
 * Shift operations use Rs[7:0] as the shift amount (register-specified).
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
 *
 * ADD/CMP/MOV between any registers (r0-r15) and BX for mode switching.
 * The H1/H2 bits extend the 3-bit register fields to access r8-r15.
 * ADD and MOV to PC cause a branch (no flag update).
 * BX Rm: branch to Rm, bit 0 selects Thumb(1) or ARM(0) mode.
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
 *
 * LDR Rd, [PC, #Imm8*4]
 * Loads a 32-bit word from a PC-relative address. The PC value used is
 * (current instruction address + 4) with bit 1 forced to 0 (word-aligned).
 * This is the primary mechanism for loading constants from literal pools.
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
 *
 * LDR/STR/LDRB/STRB Rd, [Rb, Ro]
 * Address = Rb + Ro. Supports byte and word transfers.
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
 *
 * STRH/LDSB/LDRH/LDSH Rd, [Rb, Ro]
 * Halfword store, signed byte load, unsigned halfword load, signed halfword load.
 * Signed loads extend the sign bit to fill the upper bits of the register.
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
 *
 * LDR/STR/LDRB/STRB Rd, [Rb, #Imm]
 * Word offset = Imm5 * 4; byte offset = Imm5 * 1.
 * Most common load/store format (accessing struct fields, local vars).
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
 *
 * LDRH/STRH Rd, [Rb, #Imm5*2]
 * Halfword (16-bit) transfers with 5-bit offset scaled by 2.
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
 *
 * LDR/STR Rd, [SP, #Imm8*4]
 * Word load/store relative to the stack pointer. Used for accessing
 * local variables on the stack frame.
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
 *
 * ADD Rd, PC/SP, #Imm8*4
 * Generates a pointer: either PC-relative (for string/data literals)
 * or SP-relative (for stack-allocated buffers).
 * PC value used is word-aligned (bit 1 cleared).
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
 *
 * ADD/SUB SP, #Imm7*4
 * Adjusts SP by a 7-bit unsigned immediate × 4 (range: 0-508 bytes).
 * Sign bit (bit 7) selects add (0) or subtract (1).
 * Used at function entry/exit for stack frame allocation.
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
 *
 * PUSH {Rlist, LR} / POP {Rlist, PC}
 * Compact stack operations for function prologue/epilogue.
 * POP with PC bit set causes a branch (function return).
 * PUSH decrements SP first, POP increments SP after.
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
 *
 * LDMIA/STMIA Rb!, {Rlist}
 * Block transfer with post-increment (IA) and mandatory writeback.
 * Used for memcpy-like operations and structure copies.
 * Only supports low registers (r0-r7) in the register list.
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
 *
 * B{cond} label
 * 8-bit signed offset × 2 (range: -256 to +254 bytes from PC).
 * Uses the same 16 condition codes as ARM mode.
 * Conditions 0xE (AL) and 0xF (SWI prefix) are excluded from this format.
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
 *
 * SWI #Imm8
 * Same as ARM SWI but the comment field is in bits[7:0] (not [23:16]).
 * Enters SVC mode, disables IRQs, switches to ARM, branches to 0x08.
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
 *
 * B label
 * 11-bit signed offset × 2 (range: -2048 to +2046 bytes from PC).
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
 *
 * Two-instruction sequence for BL (function call) with 22-bit range:
 *   1st instruction (H=0): LR = PC + (sign_extend(offset11) << 12)
 *   2nd instruction (H=1): temp = LR + (offset11 << 1);
 *                           LR = (PC - 2) | 1;  // return addr (Thumb bit set)
 *                           PC = temp;           // branch to target
 *
 * The two halves can be separated by interrupts — LR is the intermediate state.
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
 *
 * Decodes the 16-bit instruction by checking bit patterns from most to
 * least specific. The order is critical for correctness since some formats
 * overlap in their high bits (e.g., Format 2 vs Format 1 both start with 000).
 *
 * Returns the cycle count consumed by the instruction.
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
