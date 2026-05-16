/*
 * arm.c — GBA ARM (32-bit) instruction decoder/executor
 *
 * Translated from gba/arm.pyx (Cython) to C.
 *
 * Implements the full ARM instruction set used by the ARM7TDMI:
 *   - Data processing (ALU operations with barrel shifter)
 *   - Multiply and multiply-accumulate (32-bit and 64-bit)
 *   - Single data transfer (LDR/STR with addressing modes)
 *   - Halfword/signed data transfer (LDRH/LDRSH/LDRSB/STRH)
 *   - Block data transfer (LDM/STM with multiple addressing modes)
 *   - Branch (B/BL) and Branch Exchange (BX for ARM↔Thumb switch)
 *   - Software interrupt (SWI)
 *   - Status register access (MRS/MSR)
 *   - Atomic swap (SWP/SWPB)
 *
 * ARM instruction encoding: all instructions are 32-bit, condition-coded
 * in bits [31:28]. The condition is checked first; if it fails, the
 * instruction is a no-op (1 cycle). Bits [27:20] determine the category.
 *
 * Cycle counts returned are approximate (no waitstate modeling).
 */

#include "gba_core.h"

/* ====================================================================
 * Shift helpers — return result and carry via pointer
 *
 * The ARM barrel shifter can apply LSL, LSR, ASR, or ROR to any operand.
 * These functions implement the shift logic including the special cases
 * when shift_amount == 0 or >= 32 (which have defined behavior on ARM7TDMI).
 * The carry output feeds into the C flag for logical data processing ops.
 * ==================================================================== */

/* Logical Shift Left: shifts value left, vacated bits become 0.
 * Carry = last bit shifted out (bit 32-amount of original). */

static inline uint32_t shift_lsl(uint32_t val, int amount, int *carry) {
    val &= MASK_32;
    if (amount == 0) { *carry = 0; return val; }
    if (amount < 32) {
        *carry = (val >> (32 - amount)) & 1;
        return (val << amount) & MASK_32;
    }
    if (amount == 32) { *carry = val & 1; return 0; }
    *carry = 0; return 0;
}

/* Logical Shift Right: shifts value right, vacated bits become 0. */
static inline uint32_t shift_lsr(uint32_t val, int amount, int *carry) {
    val &= MASK_32;
    if (amount == 0) { *carry = 0; return val; }
    if (amount < 32) {
        *carry = (val >> (amount - 1)) & 1;
        return val >> amount;
    }
    if (amount == 32) { *carry = (val >> 31) & 1; return 0; }
    *carry = 0; return 0;
}

/* Arithmetic Shift Right: shifts right, preserving the sign bit. */
static inline uint32_t shift_asr(uint32_t val, int amount, int *carry) {
    val &= MASK_32;
    if (amount == 0) { *carry = 0; return val; }
    int64_t signed_val = (val & 0x80000000) ? (int64_t)val - 0x100000000LL : (int64_t)val;
    if (amount < 32) {
        *carry = (val >> (amount - 1)) & 1;
        return (uint32_t)((signed_val >> amount) & MASK_32);
    }
    if (val & 0x80000000) { *carry = 1; return 0xFFFFFFFF; }
    *carry = 0; return 0;
}

/* Rotate Right: circular rotation, bits shifted out re-enter from the top. */
static inline uint32_t shift_ror(uint32_t val, int amount, int *carry) {
    val &= MASK_32;
    if (amount == 0) { *carry = 0; return val; }
    amount &= 31;
    if (amount == 0) { *carry = (val >> 31) & 1; return val; }
    uint32_t result = (val >> amount) | (val << (32 - amount));
    result &= MASK_32;
    *carry = (result >> 31) & 1;
    return result;
}

/* ====================================================================
 * Condition check
 *
 * ARM instructions are conditionally executed based on bits [31:28].
 * 0xE = AL (always execute) is the most common and short-circuited first.
 * The 16 conditions test combinations of N, Z, C, V flags:
 *   0=EQ 1=NE 2=CS 3=CC 4=MI 5=PL 6=VS 7=VC
 *   8=HI 9=LS A=GE B=LT C=GT D=LE E=AL F=NV(never, reserved)
 * ==================================================================== */

static inline int check_cond(uint32_t cpsr, uint32_t cond) {
    if (cond == 0xE) return 1;
    int n = (cpsr >> 31) & 1;
    int z = (cpsr >> 30) & 1;
    int c = (cpsr >> 29) & 1;
    int v = (cpsr >> 28) & 1;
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
 * Operand2 decoder for data processing
 *
 * ARM data processing instructions have a flexible "operand 2" that can be:
 *   - An 8-bit immediate rotated right by 2×(4-bit field) (bit 25=1)
 *   - A register value shifted by an immediate or register amount (bit 25=0)
 *
 * The shifter also produces a carry output used by logical ops (AND, ORR, etc.)
 * when the S bit is set. Arithmetic ops (ADD, SUB) use the ALU carry instead.
 * ==================================================================== */

static inline uint32_t decode_operand2(GBACPU *cpu, uint32_t instruction,
                                       int *shifter_carry) {
    int is_immediate = (instruction >> 25) & 1;

    if (is_immediate) {
        uint32_t imm = instruction & 0xFF;
        uint32_t rotate = ((instruction >> 8) & 0xF) * 2;
        if (rotate == 0) {
            *shifter_carry = (cpu->cpsr >> 29) & 1;
            return imm;
        }
        return shift_ror(imm, (int)rotate, shifter_carry);
    }

    uint32_t rm_idx = instruction & 0xF;
    uint32_t shift_type = (instruction >> 5) & 3;
    int is_register_shift = (instruction >> 4) & 1;
    int shift_amount;

    uint32_t value = cpu->regs[rm_idx];

    if (is_register_shift) {
        uint32_t rs_idx = (instruction >> 8) & 0xF;
        shift_amount = (int)(cpu->regs[rs_idx] & 0xFF);
        /* Register-specified shift: amount=0 means no shift, carry = old C */
        if (shift_amount == 0) {
            *shifter_carry = (cpu->cpsr >> 29) & 1;
            return value;
        }
    } else {
        shift_amount = (int)((instruction >> 7) & 0x1F);
        /* Immediate-encoded shift: amount=0 has special meanings */
        if (shift_amount == 0) {
            switch (shift_type) {
                case 0: /* LSL #0 → identity, carry = old C */
                    *shifter_carry = (cpu->cpsr >> 29) & 1;
                    return value;
                case 1: /* LSR #0 → LSR #32 */
                    *shifter_carry = (value >> 31) & 1;
                    return 0;
                case 2: /* ASR #0 → ASR #32 */
                    *shifter_carry = (value >> 31) & 1;
                    return (value & 0x80000000) ? 0xFFFFFFFF : 0;
                case 3: /* ROR #0 → RRX (rotate right extended) */
                {
                    int old_c = (cpu->cpsr >> 29) & 1;
                    *shifter_carry = value & 1;
                    return ((uint32_t)old_c << 31) | (value >> 1);
                }
            }
        }
    }

    switch (shift_type) {
        case 0: return shift_lsl(value, shift_amount, shifter_carry);
        case 1: return shift_lsr(value, shift_amount, shifter_carry);
        case 2: return shift_asr(value, shift_amount, shifter_carry);
        default: return shift_ror(value, shift_amount, shifter_carry);
    }
}

/* ====================================================================
 * Data Processing (AND, EOR, SUB, RSB, ADD, ADC, SBC, RSC,
 *                  TST, TEQ, CMP, CMN, ORR, MOV, BIC, MVN)
 *
 * Encoding: bits [24:21] select the operation (16 total).
 * TST/TEQ/CMP/CMN are "compare" ops that only set flags (no Rd write).
 * When S=1 and Rd=PC, CPSR is restored from SPSR (exception return).
 * ==================================================================== */

static int do_data_processing(GBACPU *cpu, uint32_t instruction) {
    uint32_t opcode = (instruction >> 21) & 0xF;
    uint32_t s_bit  = (instruction >> 20) & 1;
    uint32_t rn_idx = (instruction >> 16) & 0xF;
    uint32_t rd_idx = (instruction >> 12) & 0xF;

    uint32_t rn = cpu->regs[rn_idx];
    int shifter_carry;
    uint32_t op2 = decode_operand2(cpu, instruction, &shifter_carry);

    uint32_t result = 0;
    int carry_out   = (cpu->cpsr >> 29) & 1;
    int overflow_out = (cpu->cpsr >> 28) & 1;
    int write_result = 1;

    uint32_t c_val;

    switch (opcode) {
    case 0x0: /* AND */
        result = rn & op2;
        carry_out = shifter_carry;
        break;
    case 0x1: /* EOR */
        result = rn ^ op2;
        carry_out = shifter_carry;
        break;
    case 0x2: /* SUB */
        result = (rn - op2) & MASK_32;
        carry_out = rn >= op2;
        overflow_out = ((rn ^ op2) & (rn ^ result) & 0x80000000) != 0;
        break;
    case 0x3: /* RSB */
        result = (op2 - rn) & MASK_32;
        carry_out = op2 >= rn;
        overflow_out = ((op2 ^ rn) & (op2 ^ result) & 0x80000000) != 0;
        break;
    case 0x4: /* ADD */
        result = (rn + op2) & MASK_32;
        carry_out = ((uint64_t)rn + (uint64_t)op2) > MASK_32;
        overflow_out = (~(rn ^ op2) & (rn ^ result) & 0x80000000) != 0;
        break;
    case 0x5: /* ADC */
        c_val = (cpu->cpsr >> 29) & 1;
        result = (rn + op2 + c_val) & MASK_32;
        carry_out = ((uint64_t)rn + (uint64_t)op2 + (uint64_t)c_val) > MASK_32;
        overflow_out = (~(rn ^ op2) & (rn ^ result) & 0x80000000) != 0;
        break;
    case 0x6: /* SBC */
        c_val = 1 - ((cpu->cpsr >> 29) & 1);
        result = (rn - op2 - c_val) & MASK_32;
        carry_out = ((int64_t)rn - (int64_t)op2 - (int64_t)c_val) >= 0;
        overflow_out = ((rn ^ op2) & (rn ^ result) & 0x80000000) != 0;
        break;
    case 0x7: /* RSC */
        c_val = 1 - ((cpu->cpsr >> 29) & 1);
        result = (op2 - rn - c_val) & MASK_32;
        carry_out = ((int64_t)op2 - (int64_t)rn - (int64_t)c_val) >= 0;
        overflow_out = ((op2 ^ rn) & (op2 ^ result) & 0x80000000) != 0;
        break;
    case 0x8: /* TST */
        result = rn & op2;
        carry_out = shifter_carry;
        write_result = 0;
        break;
    case 0x9: /* TEQ */
        result = rn ^ op2;
        carry_out = shifter_carry;
        write_result = 0;
        break;
    case 0xA: /* CMP */
        result = (rn - op2) & MASK_32;
        carry_out = rn >= op2;
        overflow_out = ((rn ^ op2) & (rn ^ result) & 0x80000000) != 0;
        write_result = 0;
        break;
    case 0xB: /* CMN */
        result = (rn + op2) & MASK_32;
        carry_out = ((uint64_t)rn + (uint64_t)op2) > MASK_32;
        overflow_out = (~(rn ^ op2) & (rn ^ result) & 0x80000000) != 0;
        write_result = 0;
        break;
    case 0xC: /* ORR */
        result = rn | op2;
        carry_out = shifter_carry;
        break;
    case 0xD: /* MOV */
        result = op2;
        carry_out = shifter_carry;
        break;
    case 0xE: /* BIC */
        result = rn & (~op2 & MASK_32);
        carry_out = shifter_carry;
        break;
    case 0xF: /* MVN */
        result = (~op2) & MASK_32;
        carry_out = shifter_carry;
        break;
    }

    if (write_result)
        cpu->regs[rd_idx] = result & MASK_32;

    if (s_bit) {
        if (rd_idx == REG_PC) {
            if ((cpu->cpsr & 0x1F) != MODE_USR) {
                uint32_t mode = cpu->cpsr & 0x1F;
                uint32_t new_cpsr = cpu->spsr[gba_mode_bank(mode)];
                uint32_t new_mode = new_cpsr & 0x1F;
                /* Must switch modes BEFORE setting CPSR to properly bank SP/LR */
                if (new_mode != mode)
                    gba_cpu_switch_mode(cpu, new_mode);
                cpu->cpsr = new_cpsr;
            }
        } else {
            uint32_t cpsr = cpu->cpsr & 0x0FFFFFFF;
            if (result & 0x80000000) cpsr |= CPSR_N;
            if ((result & MASK_32) == 0) cpsr |= CPSR_Z;
            if (carry_out) cpsr |= CPSR_C;
            if (overflow_out) cpsr |= CPSR_V;
            cpu->cpsr = cpsr;
        }
    }

    if (write_result && rd_idx == REG_PC) {
        cpu->branched = 1;
        return 3;
    }

    return 1;
}

/* ====================================================================
 * Multiply (MUL, MLA, UMULL, UMLAL, SMULL, SMLAL)
 *
 * The ARM7TDMI multiplier operates on 32×32→32 (MUL/MLA) or
 * 32×32→64 (long multiplies). Note the unusual register encoding:
 *   - MUL/MLA: Rd=bits[19:16], Rn=bits[15:12] (accumulator for MLA)
 *   - Long multiply: RdHi=bits[19:16], RdLo=bits[15:12]
 * Cycle cost varies: MUL=2, MLA=3, long=3-4 (simplified here).
 * ==================================================================== */

static int do_multiply(GBACPU *cpu, uint32_t instruction) {
    uint32_t variant = (instruction >> 21) & 0x7;
    uint32_t s_bit   = (instruction >> 20) & 1;
    uint32_t rd_idx  = (instruction >> 16) & 0xF;
    uint32_t rn_idx  = (instruction >> 12) & 0xF;
    uint32_t rs_idx  = (instruction >> 8) & 0xF;
    uint32_t rm_idx  = instruction & 0xF;

    uint32_t rm = cpu->regs[rm_idx];
    uint32_t rs = cpu->regs[rs_idx];
    uint32_t result;
    uint64_t result_64;
    int64_t  acc, rm_s, rs_s;
    uint32_t nz_val, cpsr;

    switch (variant) {
    case 0x0: /* MUL */
        result = (uint32_t)(((uint64_t)rm * (uint64_t)rs) & MASK_32);
        cpu->regs[rd_idx] = result;
        if (s_bit) {
            cpsr = cpu->cpsr & ~(CPSR_N | CPSR_Z);
            if (result & 0x80000000) cpsr |= CPSR_N;
            if (result == 0) cpsr |= CPSR_Z;
            cpu->cpsr = cpsr;
        }
        return 2;

    case 0x1: /* MLA */
        result = (uint32_t)(((uint64_t)rm * (uint64_t)rs + (uint64_t)cpu->regs[rn_idx]) & MASK_32);
        cpu->regs[rd_idx] = result;
        if (s_bit) {
            cpsr = cpu->cpsr & ~(CPSR_N | CPSR_Z);
            if (result & 0x80000000) cpsr |= CPSR_N;
            if (result == 0) cpsr |= CPSR_Z;
            cpu->cpsr = cpsr;
        }
        return 3;

    case 0x4: /* UMULL */
        result_64 = (uint64_t)rm * (uint64_t)rs;
        cpu->regs[rn_idx] = (uint32_t)(result_64 & MASK_32);
        cpu->regs[rd_idx] = (uint32_t)((result_64 >> 32) & MASK_32);
        if (s_bit) {
            nz_val = cpu->regs[rd_idx];
            cpsr = cpu->cpsr & ~(CPSR_N | CPSR_Z);
            if (nz_val & 0x80000000) cpsr |= CPSR_N;
            if ((nz_val & MASK_32) == 0) cpsr |= CPSR_Z;
            cpu->cpsr = cpsr;
        }
        return 3;

    case 0x5: /* UMLAL */
        result_64 = (uint64_t)rm * (uint64_t)rs;
        acc = ((int64_t)((uint64_t)cpu->regs[rd_idx] << 32)) | (int64_t)(uint64_t)cpu->regs[rn_idx];
        result_64 = (uint64_t)((int64_t)result_64 + acc);
        cpu->regs[rn_idx] = (uint32_t)(result_64 & MASK_32);
        cpu->regs[rd_idx] = (uint32_t)((result_64 >> 32) & MASK_32);
        if (s_bit) {
            nz_val = cpu->regs[rd_idx];
            cpsr = cpu->cpsr & ~(CPSR_N | CPSR_Z);
            if (nz_val & 0x80000000) cpsr |= CPSR_N;
            if ((nz_val & MASK_32) == 0) cpsr |= CPSR_Z;
            cpu->cpsr = cpsr;
        }
        return 4;

    case 0x6: /* SMULL */
        rm_s = (rm & 0x80000000) ? (int64_t)(int32_t)rm : (int64_t)rm;
        rs_s = (rs & 0x80000000) ? (int64_t)(int32_t)rs : (int64_t)rs;
        result_64 = (uint64_t)(rm_s * rs_s);
        cpu->regs[rn_idx] = (uint32_t)(result_64 & MASK_32);
        cpu->regs[rd_idx] = (uint32_t)((result_64 >> 32) & MASK_32);
        if (s_bit) {
            nz_val = cpu->regs[rd_idx];
            cpsr = cpu->cpsr & ~(CPSR_N | CPSR_Z);
            if (nz_val & 0x80000000) cpsr |= CPSR_N;
            if ((nz_val & MASK_32) == 0) cpsr |= CPSR_Z;
            cpu->cpsr = cpsr;
        }
        return 3;

    case 0x7: /* SMLAL */
        rm_s = (rm & 0x80000000) ? (int64_t)(int32_t)rm : (int64_t)rm;
        rs_s = (rs & 0x80000000) ? (int64_t)(int32_t)rs : (int64_t)rs;
        result_64 = (uint64_t)(rm_s * rs_s);
        acc = (int64_t)(((uint64_t)cpu->regs[rd_idx] << 32) | (uint64_t)cpu->regs[rn_idx]);
        result_64 = (uint64_t)((int64_t)result_64 + acc);
        cpu->regs[rn_idx] = (uint32_t)(result_64 & MASK_32);
        cpu->regs[rd_idx] = (uint32_t)((result_64 >> 32) & MASK_32);
        if (s_bit) {
            nz_val = cpu->regs[rd_idx];
            cpsr = cpu->cpsr & ~(CPSR_N | CPSR_Z);
            if (nz_val & 0x80000000) cpsr |= CPSR_N;
            if ((nz_val & MASK_32) == 0) cpsr |= CPSR_Z;
            cpu->cpsr = cpsr;
        }
        return 4;

    default:
        return 1;
    }
}

/* ====================================================================
 * Single Data Transfer (LDR, STR, LDRB, STRB)
 *
 * Flexible addressing modes: base ± offset (immediate 12-bit or shifted
 * register), pre/post-indexed, with optional writeback.
 *
 * ARM7TDMI quirk: unaligned LDR performs an aligned read then rotates
 * the result so the addressed byte ends up in bits [7:0]. This is NOT
 * a fault — many games rely on this behavior for byte extraction.
 *
 * LDR to PC: if bit 0 of loaded value is set, switches to Thumb mode
 * (ARMv4T BX-through-load behavior).
 * ==================================================================== */

static int do_single_transfer(GBACPU *cpu, uint32_t instruction) {
    int is_reg_offset = (instruction >> 25) & 1;
    int pre_index     = (instruction >> 24) & 1;
    int up            = (instruction >> 23) & 1;
    int byte_transfer = (instruction >> 22) & 1;
    int writeback     = (instruction >> 21) & 1;
    int load          = (instruction >> 20) & 1;
    uint32_t rn_idx   = (instruction >> 16) & 0xF;
    uint32_t rd_idx   = (instruction >> 12) & 0xF;

    uint32_t base = cpu->regs[rn_idx];
    uint32_t offset;
    int dummy_carry;

    if (is_reg_offset) {
        uint32_t rm_idx      = instruction & 0xF;
        uint32_t shift_type  = (instruction >> 5) & 3;
        int      shift_amount = (int)((instruction >> 7) & 0x1F);
        uint32_t value       = cpu->regs[rm_idx];

        /* Handle immediate shift_amount=0 special cases (same as decode_operand2) */
        if (shift_amount == 0) {
            switch (shift_type) {
            case 0: offset = value; break;  /* LSL #0 → identity */
            case 1: offset = 0; break;       /* LSR #0 → LSR #32 */
            case 2: offset = (value & 0x80000000) ? 0xFFFFFFFF : 0; break; /* ASR #0 → ASR #32 */
            case 3: /* ROR #0 → RRX */
            {
                int old_c = (cpu->cpsr >> 29) & 1;
                offset = ((uint32_t)old_c << 31) | (value >> 1);
                break;
            }
            }
        } else {
            switch (shift_type) {
            case 0: offset = shift_lsl(value, shift_amount, &dummy_carry); break;
            case 1: offset = shift_lsr(value, shift_amount, &dummy_carry); break;
            case 2: offset = shift_asr(value, shift_amount, &dummy_carry); break;
            default: offset = shift_ror(value, shift_amount, &dummy_carry); break;
            }
        }
    } else {
        offset = instruction & 0xFFF;
    }

    uint32_t address;
    if (pre_index) {
        address = up ? (base + offset) & MASK_32 : (base - offset) & MASK_32;
    } else {
        address = base;
    }

    if (load) {
        uint32_t data;
        if (byte_transfer) {
            data = gba_mem_read8(cpu->mem, address);
        } else {
            /* ARM7TDMI: unaligned LDR does aligned read + rotate */
            uint32_t aligned = address & ~3u;
            data = gba_mem_read32(cpu->mem, aligned);
            int rotate = (int)(address & 3) * 8;
            if (rotate)
                data = (data >> rotate) | (data << (32 - rotate));
        }
        cpu->regs[rd_idx] = data;

        if (rd_idx == REG_PC) {
            if (data & 1) {
                cpu->cpsr |= CPSR_T;
                cpu->regs[REG_PC] = data & ~1u;
            } else {
                cpu->regs[REG_PC] = data & ~3u;
            }
            cpu->branched = 1;
        }
    } else {
        uint32_t data = cpu->regs[rd_idx];
        if (byte_transfer) {
            gba_mem_write8(cpu->mem, address, (uint8_t)(data & 0xFF));
        } else {
            gba_mem_write32(cpu->mem, address & ~3u, data);
        }
    }

    if (!pre_index || writeback) {
        if (rn_idx != rd_idx || !load) {
            cpu->regs[rn_idx] = up ? (base + offset) & MASK_32
                                   : (base - offset) & MASK_32;
        }
    }

    return load ? 3 : 2;
}

/* ====================================================================
 * Halfword / Signed Data Transfer (LDRH, STRH, LDRSB, LDRSH)
 *
 * Separate encoding from single data transfer (distinguished by bits[7:4]).
 * Supports unsigned halfword, signed byte (sign-extends to 32-bit), and
 * signed halfword loads. Only halfword stores are available.
 * Offset is either an 8-bit immediate (split across bits[11:8] and [3:0])
 * or a register value.
 * ==================================================================== */

static int do_halfword_transfer(GBACPU *cpu, uint32_t instruction) {
    int pre_index   = (instruction >> 24) & 1;
    int up          = (instruction >> 23) & 1;
    int imm_offset  = (instruction >> 22) & 1;
    int writeback   = (instruction >> 21) & 1;
    int load        = (instruction >> 20) & 1;
    uint32_t rn_idx = (instruction >> 16) & 0xF;
    uint32_t rd_idx = (instruction >> 12) & 0xF;
    uint32_t transfer_type = (instruction >> 5) & 3;

    uint32_t base = cpu->regs[rn_idx];
    uint32_t offset;

    if (imm_offset) {
        offset = (((instruction >> 8) & 0xF) << 4) | (instruction & 0xF);
    } else {
        offset = cpu->regs[instruction & 0xF];
    }

    if (!up)
        offset = (0u - offset) & MASK_32;

    uint32_t address;
    if (pre_index) {
        address = (base + offset) & MASK_32;
    } else {
        address = base;
    }

    if (load) {
        uint32_t data = 0;
        if (transfer_type == 0x1) { /* Unsigned halfword */
            data = gba_mem_read16(cpu->mem, address & ~1u);
        } else if (transfer_type == 0x2) { /* Signed byte */
            data = gba_mem_read8(cpu->mem, address);
            if (data & 0x80) data |= 0xFFFFFF00;
        } else if (transfer_type == 0x3) { /* Signed halfword */
            data = gba_mem_read16(cpu->mem, address & ~1u);
            if (data & 0x8000) data |= 0xFFFF0000;
        }
        cpu->regs[rd_idx] = data & MASK_32;
    } else {
        if (transfer_type == 0x1) { /* Store halfword */
            gba_mem_write16(cpu->mem, address & ~1u,
                            (uint16_t)(cpu->regs[rd_idx] & 0xFFFF));
        }
    }

    if (!pre_index || writeback) {
        if (rn_idx != rd_idx || !load)
            cpu->regs[rn_idx] = (base + offset) & MASK_32;
    }

    return load ? 3 : 2;
}

/* ====================================================================
 * Block Data Transfer (LDM, STM)
 *
 * Transfers multiple registers to/from memory in a single instruction.
 * The register list (bits[15:0]) specifies which registers to transfer.
 * Addressing modes: IB/IA/DB/DA (increment/decrement, before/after).
 *
 * S-bit (bit 22) has two different meanings:
 *   - LDM with PC in list: restores CPSR from SPSR (exception return)
 *   - Otherwise: accesses User-mode registers regardless of current mode
 *     (used by OS for context switching)
 *
 * The implementation normalizes all modes to ascending address order
 * and adjusts pre/post accordingly.
 * ==================================================================== */

static int do_block_transfer(GBACPU *cpu, uint32_t instruction) {
    int pre_index    = (instruction >> 24) & 1;
    int up           = (instruction >> 23) & 1;
    int s_bit        = (instruction >> 22) & 1;
    int writeback    = (instruction >> 21) & 1;
    int load         = (instruction >> 20) & 1;
    uint32_t rn_idx  = (instruction >> 16) & 0xF;
    uint32_t reg_list = instruction & 0xFFFF;

    uint32_t base = cpu->regs[rn_idx];
    uint32_t address = base;

    /* Count set bits */
    int reg_count = 0;
    {
        uint32_t tmp = reg_list;
        while (tmp) { reg_count += tmp & 1; tmp >>= 1; }
    }

    if (!up)
        address = (base - (uint32_t)reg_count * 4) & MASK_32;

    /*
     * For decrement modes, we iterate ascending from the lowest address.
     * The pre/post indexing must be inverted because the original pre/post
     * refers to decrementing (going down), but our loop goes up.
     *   STMDB (down, pre=1) → ascending with post-index (effective_pre=0)
     *   STMDA (down, pre=0) → ascending with pre-index  (effective_pre=1)
     */
    int effective_pre = up ? pre_index : !pre_index;

    /* S-bit with user-mode transfer (not LDM with PC in list) */
    uint32_t original_mode = 0;
    int mode_switched = 0;
    if (s_bit && (!load || !(reg_list & (1 << REG_PC)))) {
        original_mode = cpu->cpsr & 0x1F;
        gba_cpu_switch_mode(cpu, MODE_USR);
        mode_switched = 1;
    }

    for (int i = 0; i < 16; i++) {
        if (reg_list & (1u << i)) {
            if (effective_pre)
                address = (address + 4) & MASK_32;

            if (load) {
                cpu->regs[i] = gba_mem_read32(cpu->mem, address & ~3u);
            } else {
                gba_mem_write32(cpu->mem, address & ~3u, cpu->regs[i]);
            }

            if (!effective_pre)
                address = (address + 4) & MASK_32;
        }
    }

    if (mode_switched)
        gba_cpu_switch_mode(cpu, original_mode);

    /* S-bit with LDM and PC in list: restore CPSR from SPSR */
    if (s_bit && load && (reg_list & (1 << REG_PC))) {
        cpu->branched = 1;
        if ((cpu->cpsr & 0x1F) != MODE_USR) {
            uint32_t mode = cpu->cpsr & 0x1F;
            uint32_t new_cpsr = cpu->spsr[gba_mode_bank(mode)];
            uint32_t new_mode = new_cpsr & 0x1F;
            if (new_mode != mode)
                gba_cpu_switch_mode(cpu, new_mode);
            cpu->cpsr = new_cpsr;
        }
    } else if (load && (reg_list & (1 << REG_PC))) {
        cpu->branched = 1;
    }

    if (writeback) {
        cpu->regs[rn_idx] = up
            ? (base + (uint32_t)reg_count * 4) & MASK_32
            : (base - (uint32_t)reg_count * 4) & MASK_32;
    }

    return load ? reg_count + 2 : reg_count + 1;
}

/* ====================================================================
 * Branch (B / BL)
 *
 * 24-bit signed offset (shifted left 2) relative to PC.
 * BL additionally saves return address in LR (PC-4 due to pipeline).
 * Range: ±32MB from current instruction.
 * ==================================================================== */

static int do_branch(GBACPU *cpu, uint32_t instruction) {
    int link = (instruction >> 24) & 1;
    uint32_t offset_raw = instruction & 0x00FFFFFF;

    if (offset_raw & 0x800000)
        offset_raw |= 0xFF000000;
    offset_raw = (offset_raw << 2) & MASK_32;

    int64_t offset = (offset_raw & 0x80000000)
                   ? (int64_t)offset_raw - 0x100000000LL
                   : (int64_t)offset_raw;

    if (link)
        cpu->regs[REG_LR] = (cpu->regs[REG_PC] - 4) & MASK_32;

    cpu->regs[REG_PC] = (uint32_t)(((int64_t)cpu->regs[REG_PC] + offset) & MASK_32);
    cpu->branched = 1;

    return 3;
}

/* ====================================================================
 * Branch and Exchange (BX)
 *
 * Branches to address in Rn. Bit 0 of the target selects the instruction
 * set: 1=Thumb, 0=ARM. This is the primary mechanism for ARM↔Thumb
 * interworking on ARMv4T.
 * ==================================================================== */

static int do_branch_exchange(GBACPU *cpu, uint32_t instruction) {
    uint32_t rn_idx = instruction & 0xF;
    uint32_t addr = cpu->regs[rn_idx];

    if (addr & 1) {
        cpu->cpsr |= CPSR_T;
        cpu->regs[REG_PC] = addr & ~1u;
    } else {
        cpu->cpsr &= ~CPSR_T;
        cpu->regs[REG_PC] = addr & ~3u;
    }
    cpu->branched = 1;

    return 3;
}

/* ====================================================================
 * Software Interrupt (SWI)
 *
 * The SWI comment field (bits[23:16] in ARM mode) identifies the BIOS
 * function number. If a real BIOS is loaded (vector at 0x08 is non-zero),
 * we enter SVC mode and branch to the vector. Otherwise, we call gba_hle_swi()
 * for high-level emulation of common BIOS functions.
 *
 * Both paths: save CPSR→SPSR_svc, switch to SVC, set LR, disable IRQs.
 * ==================================================================== */

static int do_swi(GBACPU *cpu, uint32_t instruction) {
    uint32_t comment = (instruction >> 16) & 0xFF;
    uint32_t next_pc = (cpu->regs[REG_PC] - 4) & MASK_32;

    /* Check if real BIOS is loaded */
    if (gba_mem_read32(cpu->mem, VECTOR_SWI) != 0) {
        if ((cpu->cpsr & 0x1F) != MODE_SVC)
            cpu->spsr[gba_mode_bank(MODE_SVC)] = cpu->cpsr;
        gba_cpu_switch_mode(cpu, MODE_SVC);
        cpu->regs[REG_LR] = next_pc;
        cpu->cpsr |= CPSR_I;
        cpu->cpsr &= ~CPSR_T;
        cpu->regs[REG_PC] = VECTOR_SWI;
        cpu->branched = 1;
    } else {
        /* HLE BIOS path */
        if ((cpu->cpsr & 0x1F) != MODE_SVC)
            cpu->spsr[gba_mode_bank(MODE_SVC)] = cpu->cpsr;
        gba_cpu_switch_mode(cpu, MODE_SVC);
        cpu->regs[REG_LR] = next_pc;
        cpu->cpsr |= CPSR_I;
        cpu->cpsr &= ~CPSR_T;
        gba_hle_swi(cpu, (int)comment);
        cpu->branched = 1;
    }

    return 3;
}

/* ====================================================================
 * Single Data Swap (SWP / SWPB)
 *
 * Atomic read-modify-write: reads [Rn], writes Rm to [Rn], stores old
 * value in Rd. Used for semaphores/mutexes. On GBA this is purely
 * sequential (no multi-core), but we implement it for correctness.
 * ==================================================================== */

static int do_swap(GBACPU *cpu, uint32_t instruction) {
    int byte_swap    = (instruction >> 22) & 1;
    uint32_t rn_idx  = (instruction >> 16) & 0xF;
    uint32_t rd_idx  = (instruction >> 12) & 0xF;
    uint32_t rm_idx  = instruction & 0xF;

    uint32_t address = cpu->regs[rn_idx];

    if (byte_swap) {
        uint32_t temp = gba_mem_read8(cpu->mem, address);
        gba_mem_write8(cpu->mem, address, (uint8_t)(cpu->regs[rm_idx] & 0xFF));
        cpu->regs[rd_idx] = temp;
    } else {
        uint32_t temp = gba_mem_read32(cpu->mem, address & ~3u);
        gba_mem_write32(cpu->mem, address & ~3u, cpu->regs[rm_idx]);
        cpu->regs[rd_idx] = temp;
    }

    return 4;
}

/* ====================================================================
 * MSR (write CPSR/SPSR)
 *
 * Writes selected fields of CPSR or SPSR. The field_mask (bits[19:16])
 * selects which bytes of the PSR to modify:
 *   bit 3 (f): flags byte [31:24] — N,Z,C,V
 *   bit 2 (s): status byte [23:16] — reserved on ARM7TDMI
 *   bit 1 (x): extension byte [15:8] — reserved on ARM7TDMI
 *   bit 0 (c): control byte [7:0] — I,F,T,mode
 *
 * User mode can only modify the flags byte (bits[31:24]).
 * Writing mode bits triggers a proper mode switch.
 * ==================================================================== */

static int do_msr(GBACPU *cpu, uint32_t instruction) {
    int use_spsr       = (instruction >> 22) & 1;
    int is_immediate   = (instruction >> 25) & 1;
    uint32_t field_mask_bits = (instruction >> 16) & 0xF;

    uint32_t mask = 0;
    if (field_mask_bits & 0x8) mask |= 0xFF000000;
    if (field_mask_bits & 0x4) mask |= 0x00FF0000;
    if (field_mask_bits & 0x2) mask |= 0x0000FF00;
    if (field_mask_bits & 0x1) mask |= 0x000000FF;

    if ((cpu->cpsr & 0x1F) == MODE_USR)
        mask &= 0xFF000000;

    uint32_t value;
    if (is_immediate) {
        uint32_t imm = instruction & 0xFF;
        uint32_t rotate = ((instruction >> 8) & 0xF) * 2;
        if (rotate == 0) {
            value = imm;
        } else {
            int dummy;
            value = shift_ror(imm, (int)rotate, &dummy);
        }
    } else {
        value = cpu->regs[instruction & 0xF];
    }

    if (use_spsr) {
        if ((cpu->cpsr & 0x1F) != MODE_USR) {
            int bank = gba_mode_bank(cpu->cpsr & 0x1F);
            cpu->spsr[bank] = (cpu->spsr[bank] & ~mask) | (value & mask);
        }
    } else {
        uint32_t old_mode = cpu->cpsr & 0x1F;
        uint32_t new_cpsr = (cpu->cpsr & ~mask) | (value & mask);
        uint32_t new_mode = new_cpsr & 0x1F;

        /* If mode bits are changing, properly bank SP/LR */
        if ((mask & 0x1F) && new_mode != old_mode) {
            gba_cpu_switch_mode(cpu, new_mode);
        }
        cpu->cpsr = new_cpsr;
    }

    return 1;
}

/* ====================================================================
 * MRS (read CPSR/SPSR to register)
 *
 * Copies the entire CPSR (or current mode's SPSR) into Rd.
 * Used to save/restore processor state around critical sections.
 * ==================================================================== */

static int do_mrs(GBACPU *cpu, uint32_t instruction) {
    int use_spsr     = (instruction >> 22) & 1;
    uint32_t rd_idx  = (instruction >> 12) & 0xF;

    if (use_spsr) {
        if ((cpu->cpsr & 0x1F) != MODE_USR)
            cpu->regs[rd_idx] = cpu->spsr[gba_mode_bank(cpu->cpsr & 0x1F)];
        else
            cpu->regs[rd_idx] = cpu->cpsr;
    } else {
        cpu->regs[rd_idx] = cpu->cpsr;
    }

    return 1;
}

/* ====================================================================
 * Main ARM instruction decoder
 *
 * Decodes by testing bit patterns from most to least specific.
 * Order matters: some encodings overlap (e.g., multiply vs. data processing
 * both have bits[27:26]=00), so we check distinguishing bits first.
 *
 * The ARM7TDMI doesn't have coprocessor instructions (CDP/MCR/MRC/LDC/STC)
 * — those all trigger undefined instruction exceptions on GBA.
 * ==================================================================== */

int gba_execute_arm(GBACPU *cpu, uint32_t instruction) {
    uint32_t cond = (instruction >> 28) & 0xF;
    if (!check_cond(cpu->cpsr, cond))
        return 1;

    /* BX: 0x012FFF1x */
    if ((instruction & 0x0FFFFFF0) == 0x012FFF10)
        return do_branch_exchange(cpu, instruction);

    /* MRS: read CPSR/SPSR */
    if ((instruction & 0x0FBF0FFF) == 0x010F0000)
        return do_mrs(cpu, instruction);

    /* MSR: write CPSR/SPSR */
    if ((instruction & 0x0FB00000) == 0x03200000 ||
        (instruction & 0x0FB000F0) == 0x01200000)
        return do_msr(cpu, instruction);

    /* SWI */
    if ((instruction & 0x0F000000) == 0x0F000000)
        return do_swi(cpu, instruction);

    /* Branch (B/BL) */
    if ((instruction & 0x0E000000) == 0x0A000000)
        return do_branch(cpu, instruction);

    /* Block Transfer (LDM/STM) */
    if ((instruction & 0x0E000000) == 0x08000000)
        return do_block_transfer(cpu, instruction);

    /* Single Data Transfer (LDR/STR) */
    if ((instruction & 0x0C000000) == 0x04000000)
        return do_single_transfer(cpu, instruction);

    /* Swap (SWP/SWPB) */
    if ((instruction & 0x0FB00FF0) == 0x01000090)
        return do_swap(cpu, instruction);

    /* Multiply (MUL/MLA/UMULL/UMLAL/SMULL/SMLAL) */
    if ((instruction & 0x0F000000) == 0x00000000 &&
        (instruction & 0x000000F0) == 0x00000090)
        return do_multiply(cpu, instruction);

    /* Halfword / Signed Transfer */
    if ((instruction & 0x0E000000) == 0x00000000 &&
        (instruction & 0x00000090) == 0x00000090 &&
        (instruction & 0x00000060) != 0x00000000)
        return do_halfword_transfer(cpu, instruction);

    /* Data Processing */
    if ((instruction & 0x0C000000) == 0x00000000)
        return do_data_processing(cpu, instruction);

    /* Undefined instruction */
    if ((cpu->cpsr & 0x1F) != MODE_UND)
        cpu->spsr[gba_mode_bank(MODE_UND)] = cpu->cpsr;
    gba_cpu_switch_mode(cpu, MODE_UND);
    cpu->regs[REG_LR] = (cpu->regs[REG_PC] - 4) & MASK_32;
    cpu->cpsr |= CPSR_I;
    cpu->cpsr &= ~CPSR_T;
    cpu->regs[REG_PC] = VECTOR_UND;
    cpu->branched = 1;

    return 1;
}
