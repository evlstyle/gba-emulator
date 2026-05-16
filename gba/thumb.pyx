# cython: boundscheck=False, wraparound=False, cdivision=True
"""Thumb (16-bit) instruction decoder/executor for GBA ARM7TDMI emulator.

The Thumb instruction set is a compressed subset of ARM — each 16-bit Thumb
instruction maps to a 32-bit ARM equivalent.  Thumb provides higher code density
at the cost of reduced functionality (only r0-r7 directly accessible for most
instructions, no conditional execution except branches).

The GBA uses Thumb extensively because the 16-bit Game Pak bus means Thumb
code fetches are 1 cycle vs 2 cycles for ARM code (sequential access).

Thumb instructions are organized into 19 "formats" (ARM7TDMI reference manual):
  Format 1:  Move shifted register
  Format 2:  Add/subtract
  Format 3:  Move/compare/add/subtract immediate
  Format 4:  ALU operations (16 opcodes)
  Format 5:  Hi register operations / BX
  ...
  Format 19: Long branch with link (two-instruction sequence)

This module is used by the pure-Cython CPU fallback (cpu.pyx).
"""

cimport cython
from gba.cpu cimport CPU

from gba.constants import (
    MODE_SVC, SP, LR, PC,
    CPSR_I_BIT, CPSR_T_BIT, VECTOR_SWI, MASK_32,
)


cdef inline int _sign_extend(int value, int bits):
    """Sign-extend a value from the specified number of bits to 32 bits."""
    if value & (1 << (bits - 1)):
        value -= 1 << bits
    return value


cdef inline tuple _lsl(unsigned int val, int amount):
    cdef unsigned int carry, result
    val &= 0xFFFFFFFF
    if amount == 0: return val, 0
    if amount < 32:
        carry = (val >> (32 - amount)) & 1
        result = (val << amount) & 0xFFFFFFFF
        return result, carry
    if amount == 32: return 0, val & 1
    return 0, 0

cdef inline tuple _lsr(unsigned int val, int amount):
    cdef unsigned int carry, result
    val &= 0xFFFFFFFF
    if amount == 0: return val, 0
    if amount < 32:
        carry = (val >> (amount - 1)) & 1
        result = val >> amount
        return result, carry
    if amount == 32: return 0, (val >> 31) & 1
    return 0, 0

cdef inline tuple _asr(unsigned int val, int amount):
    cdef unsigned int carry, result
    cdef long long signed_val
    val &= 0xFFFFFFFF
    if amount == 0: return val, 0
    signed_val = <long long>val - 0x100000000 if val & 0x80000000 else <long long>val
    if amount < 32:
        carry = (val >> (amount - 1)) & 1
        result = (<long long>signed_val >> amount) & 0xFFFFFFFF
        return result, carry
    if val & 0x80000000: return 0xFFFFFFFF, 1
    return 0, 0

cdef inline tuple _ror(unsigned int val, int amount):
    cdef unsigned int result, carry
    val &= 0xFFFFFFFF
    if amount == 0: return val, 0
    amount &= 31
    if amount == 0: return val, (val >> 31) & 1
    result = ((val >> amount) | (val << (32 - amount))) & 0xFFFFFFFF
    carry = (result >> 31) & 1
    return result, carry


cdef inline tuple _add_with_carry(unsigned int a, unsigned int b, int carry=0):
    """
    Perform addition with carry and return (result, carry_out, overflow).
    Used by ADD, ADC, CMN instructions.
    Overflow is set when signed result differs from mathematical result
    (both operands same sign, but result has opposite sign).
    """
    cdef unsigned long long result_full
    cdef unsigned int result
    cdef bint carry_out, overflow

    result_full = <unsigned long long>a + <unsigned long long>b + <unsigned long long>carry
    result = <unsigned int>(result_full & MASK_32)
    carry_out = result_full > MASK_32
    # Overflow occurs if both operands have same sign but result has different sign
    overflow = ((a ^ result) & (b ^ result) & 0x80000000) != 0
    return result, carry_out, overflow


cdef inline tuple _sub_with_carry(unsigned int a, unsigned int b, int carry=1):
    """
    Perform subtraction with carry (borrow) and return (result, carry_out, overflow).
    Used by SUB, SBC, CMP, NEG instructions.
    ARM convention: carry=1 means no borrow, carry=0 means borrow occurred.
    Overflow is set when operands have different signs and result sign differs from a.
    """
    cdef long long result_full
    cdef unsigned int result
    cdef bint carry_out, overflow

    result_full = <long long>a - <long long>b - <long long>(1 - carry)
    carry_out = result_full >= 0  # No borrow
    result = <unsigned int>(result_full & MASK_32)
    # Overflow occurs if operands have different signs and result has different sign from a
    overflow = ((a ^ b) & (a ^ result) & 0x80000000) != 0
    return result, carry_out, overflow


cdef int _format1_shifted_register(CPU cpu, unsigned int instruction):
    """Format 1: Move shifted register."""
    cdef unsigned int op, offset5, rs, rd, rs_val, result, cpsr
    cdef int carry_out

    op = (instruction >> 11) & 0x3
    offset5 = (instruction >> 6) & 0x1F
    rs = (instruction >> 3) & 0x7
    rd = instruction & 0x7

    rs_val = cpu.registers[rs]

    if op == 0:  # LSL
        if offset5 == 0:
            result = rs_val
            carry_out = (cpu.cpsr >> 29) & 1
        else:
            result, carry_out = _lsl(rs_val, offset5)
    elif op == 1:  # LSR
        if offset5 == 0:  # LSR #32
            result, carry_out = _lsr(rs_val, 32)
        else:
            result, carry_out = _lsr(rs_val, offset5)
    else:  # op == 2, ASR
        if offset5 == 0:  # ASR #32
            result, carry_out = _asr(rs_val, 32)
        else:
            result, carry_out = _asr(rs_val, offset5)

    cpu.registers[rd] = result & MASK_32
    cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30) | (1 << 29))
    if result & 0x80000000: cpsr |= (1 << 31)
    if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
    if carry_out: cpsr |= (1 << 29)
    cpu.cpsr = cpsr

    return 1


cdef int _format2_add_sub(CPU cpu, unsigned int instruction):
    """Format 2: Add/subtract."""
    cdef unsigned int is_imm, is_sub, rn_or_imm, rs, rd, rs_val, operand2, result, cpsr
    cdef bint carry, overflow

    is_imm = (instruction >> 10) & 1
    is_sub = (instruction >> 9) & 1
    rn_or_imm = (instruction >> 6) & 0x7
    rs = (instruction >> 3) & 0x7
    rd = instruction & 0x7

    rs_val = cpu.registers[rs]
    operand2 = rn_or_imm if is_imm else cpu.registers[rn_or_imm]

    if is_sub:
        result, carry, overflow = _sub_with_carry(rs_val, operand2)
    else:
        result, carry, overflow = _add_with_carry(rs_val, operand2)

    cpu.registers[rd] = result
    cpsr = cpu.cpsr & 0x0FFFFFFF
    if result & 0x80000000: cpsr |= (1 << 31)
    if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
    if carry: cpsr |= (1 << 29)
    if overflow: cpsr |= (1 << 28)
    cpu.cpsr = cpsr

    return 1


cdef int _format3_immediate(CPU cpu, unsigned int instruction):
    """Format 3: Move/compare/add/subtract immediate."""
    cdef unsigned int op, rd, imm8, rd_val, result, cpsr
    cdef bint carry, overflow

    op = (instruction >> 11) & 0x3
    rd = (instruction >> 8) & 0x7
    imm8 = instruction & 0xFF

    if op == 0:  # MOV
        cpu.registers[rd] = imm8
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30))
        if imm8 & 0x80000000: cpsr |= (1 << 31)
        if (imm8 & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        cpu.cpsr = cpsr
    elif op == 1:  # CMP
        rd_val = cpu.registers[rd]
        result, carry, overflow = _sub_with_carry(rd_val, imm8)
        cpsr = cpu.cpsr & 0x0FFFFFFF
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry: cpsr |= (1 << 29)
        if overflow: cpsr |= (1 << 28)
        cpu.cpsr = cpsr
    elif op == 2:  # ADD
        rd_val = cpu.registers[rd]
        result, carry, overflow = _add_with_carry(rd_val, imm8)
        cpu.registers[rd] = result
        cpsr = cpu.cpsr & 0x0FFFFFFF
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry: cpsr |= (1 << 29)
        if overflow: cpsr |= (1 << 28)
        cpu.cpsr = cpsr
    else:  # op == 3, SUB
        rd_val = cpu.registers[rd]
        result, carry, overflow = _sub_with_carry(rd_val, imm8)
        cpu.registers[rd] = result
        cpsr = cpu.cpsr & 0x0FFFFFFF
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry: cpsr |= (1 << 29)
        if overflow: cpsr |= (1 << 28)
        cpu.cpsr = cpsr

    return 1


cdef int _format4_alu(CPU cpu, unsigned int instruction):
    """Format 4: ALU operations."""
    cdef unsigned int op, rs, rd, rs_val, rd_val, result, shift_amount, cpsr
    cdef int carry_in
    cdef bint carry_out, carry, overflow

    op = (instruction >> 6) & 0xF
    rs = (instruction >> 3) & 0x7
    rd = instruction & 0x7

    rs_val = cpu.registers[rs]
    rd_val = cpu.registers[rd]

    if op == 0x0:  # AND
        result = rd_val & rs_val
        cpu.registers[rd] = result & MASK_32
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        cpu.cpsr = cpsr
    elif op == 0x1:  # EOR
        result = rd_val ^ rs_val
        cpu.registers[rd] = result & MASK_32
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        cpu.cpsr = cpsr
    elif op == 0x2:  # LSL
        shift_amount = rs_val & 0xFF
        if shift_amount == 0:
            result = rd_val
            carry_out = (cpu.cpsr >> 29) & 1
        else:
            result, carry_out = _lsl(rd_val, shift_amount)
        cpu.registers[rd] = result & MASK_32
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30) | (1 << 29))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry_out: cpsr |= (1 << 29)
        cpu.cpsr = cpsr
    elif op == 0x3:  # LSR
        shift_amount = rs_val & 0xFF
        if shift_amount == 0:
            result = rd_val
            carry_out = (cpu.cpsr >> 29) & 1
        else:
            result, carry_out = _lsr(rd_val, shift_amount)
        cpu.registers[rd] = result & MASK_32
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30) | (1 << 29))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry_out: cpsr |= (1 << 29)
        cpu.cpsr = cpsr
    elif op == 0x4:  # ASR
        shift_amount = rs_val & 0xFF
        if shift_amount == 0:
            result = rd_val
            carry_out = (cpu.cpsr >> 29) & 1
        else:
            result, carry_out = _asr(rd_val, shift_amount)
        cpu.registers[rd] = result & MASK_32
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30) | (1 << 29))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry_out: cpsr |= (1 << 29)
        cpu.cpsr = cpsr
    elif op == 0x5:  # ADC
        carry_in = 1 if (cpu.cpsr >> 29) & 1 else 0
        result, carry, overflow = _add_with_carry(rd_val, rs_val, carry_in)
        cpu.registers[rd] = result
        cpsr = cpu.cpsr & 0x0FFFFFFF
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry: cpsr |= (1 << 29)
        if overflow: cpsr |= (1 << 28)
        cpu.cpsr = cpsr
    elif op == 0x6:  # SBC
        carry_in = 1 if (cpu.cpsr >> 29) & 1 else 0
        result, carry, overflow = _sub_with_carry(rd_val, rs_val, carry_in)
        cpu.registers[rd] = result
        cpsr = cpu.cpsr & 0x0FFFFFFF
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry: cpsr |= (1 << 29)
        if overflow: cpsr |= (1 << 28)
        cpu.cpsr = cpsr
    elif op == 0x7:  # ROR
        shift_amount = rs_val & 0xFF
        if shift_amount == 0:
            result = rd_val
            carry_out = (cpu.cpsr >> 29) & 1
        else:
            result, carry_out = _ror(rd_val, shift_amount)
        cpu.registers[rd] = result & MASK_32
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30) | (1 << 29))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry_out: cpsr |= (1 << 29)
        cpu.cpsr = cpsr
    elif op == 0x8:  # TST
        result = rd_val & rs_val
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        cpu.cpsr = cpsr
    elif op == 0x9:  # NEG
        result, carry, overflow = _sub_with_carry(0, rs_val)
        cpu.registers[rd] = result
        cpsr = cpu.cpsr & 0x0FFFFFFF
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry: cpsr |= (1 << 29)
        if overflow: cpsr |= (1 << 28)
        cpu.cpsr = cpsr
    elif op == 0xA:  # CMP
        result, carry, overflow = _sub_with_carry(rd_val, rs_val)
        cpsr = cpu.cpsr & 0x0FFFFFFF
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry: cpsr |= (1 << 29)
        if overflow: cpsr |= (1 << 28)
        cpu.cpsr = cpsr
    elif op == 0xB:  # CMN
        result, carry, overflow = _add_with_carry(rd_val, rs_val)
        cpsr = cpu.cpsr & 0x0FFFFFFF
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry: cpsr |= (1 << 29)
        if overflow: cpsr |= (1 << 28)
        cpu.cpsr = cpsr
    elif op == 0xC:  # ORR
        result = rd_val | rs_val
        cpu.registers[rd] = result & MASK_32
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        cpu.cpsr = cpsr
    elif op == 0xD:  # MUL
        result = rd_val * rs_val
        cpu.registers[rd] = result & MASK_32
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        cpu.cpsr = cpsr
    elif op == 0xE:  # BIC
        result = rd_val & ~rs_val
        cpu.registers[rd] = result & MASK_32
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        cpu.cpsr = cpsr
    else:  # op == 0xF, MVN
        result = ~rs_val
        cpu.registers[rd] = result & MASK_32
        cpsr = cpu.cpsr & ~((1 << 31) | (1 << 30))
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        cpu.cpsr = cpsr

    return 1


cdef int _format5_hi_reg_bx(CPU cpu, unsigned int instruction):
    """Format 5: Hi register operations/branch exchange."""
    cdef unsigned int op, h1, h2, rs, rd, rs_val, rd_val, result, target, cpsr
    cdef bint carry, overflow

    op = (instruction >> 8) & 0x3
    h1 = (instruction >> 7) & 1
    h2 = (instruction >> 6) & 1
    rs = ((h2 << 3) | ((instruction >> 3) & 0x7))
    rd = ((h1 << 3) | (instruction & 0x7))

    rs_val = cpu.registers[rs]

    if op == 0:  # ADD (no flags)
        result = (cpu.registers[rd] + rs_val) & MASK_32
        cpu.registers[rd] = result
        if rd == PC:
            cpu.registers[PC] &= ~1  # Clear bit 0
    elif op == 1:  # CMP (update flags)
        rd_val = cpu.registers[rd]
        result, carry, overflow = _sub_with_carry(rd_val, rs_val)
        cpsr = cpu.cpsr & 0x0FFFFFFF
        if result & 0x80000000: cpsr |= (1 << 31)
        if (result & 0xFFFFFFFF) == 0: cpsr |= (1 << 30)
        if carry: cpsr |= (1 << 29)
        if overflow: cpsr |= (1 << 28)
        cpu.cpsr = cpsr
    elif op == 2:  # MOV (no flags)
        cpu.registers[rd] = rs_val & MASK_32
        if rd == PC:
            cpu.registers[PC] &= ~1  # Clear bit 0
    else:  # op == 3, BX
        target = rs_val
        if target & 1:
            # Stay in Thumb mode
            cpu.registers[PC] = (target & ~1) & MASK_32
        else:
            # Switch to ARM mode
            cpu.cpsr &= ~(1 << CPSR_T_BIT)
            cpu.registers[PC] = (target & ~3) & MASK_32

    return 3 if op == 3 else 1


cdef int _format6_pc_relative_load(CPU cpu, unsigned int instruction):
    """Format 6: PC-relative load."""
    cdef unsigned int rd, imm8, pc_val, address

    rd = (instruction >> 8) & 0x7
    imm8 = instruction & 0xFF

    # PC already contains pipeline value (instruction_addr + 4), word-aligned
    pc_val = cpu.registers[PC] & ~2
    address = (pc_val + (imm8 * 4)) & MASK_32

    cpu.registers[rd] = cpu.memory.read_word(address)

    return 3


cdef int _format7_load_store_reg(CPU cpu, unsigned int instruction):
    """Format 7: Load/store with register offset."""
    cdef unsigned int load, byte, ro, rb, rd, address

    load = (instruction >> 11) & 1
    byte = (instruction >> 10) & 1
    ro = (instruction >> 6) & 0x7
    rb = (instruction >> 3) & 0x7
    rd = instruction & 0x7

    address = (cpu.registers[rb] + cpu.registers[ro]) & MASK_32

    if load:
        if byte:  # LDRB
            cpu.registers[rd] = cpu.memory.read_byte(address)
        else:  # LDR
            cpu.registers[rd] = cpu.memory.read_word(address)
    else:
        if byte:  # STRB
            cpu.memory.write_byte(address, cpu.registers[rd] & 0xFF)
        else:  # STR
            cpu.memory.write_word(address, cpu.registers[rd])

    return 3


cdef int _format8_load_store_sign_ext(CPU cpu, unsigned int instruction):
    """Format 8: Load/store sign-extended byte/halfword."""
    cdef unsigned int op, ro, rb, rd, address, value

    op = (instruction >> 10) & 0x3
    ro = (instruction >> 6) & 0x7
    rb = (instruction >> 3) & 0x7
    rd = instruction & 0x7

    address = (cpu.registers[rb] + cpu.registers[ro]) & MASK_32

    if op == 0:  # STRH
        cpu.memory.write_halfword(address, cpu.registers[rd] & 0xFFFF)
    elif op == 1:  # LDSB (load sign-extended byte)
        value = cpu.memory.read_byte(address)
        if value & 0x80:
            value |= 0xFFFFFF00
        cpu.registers[rd] = value & MASK_32
    elif op == 2:  # LDRH
        cpu.registers[rd] = cpu.memory.read_halfword(address)
    else:  # op == 3, LDSH (load sign-extended halfword)
        value = cpu.memory.read_halfword(address)
        if value & 0x8000:
            value |= 0xFFFF0000
        cpu.registers[rd] = value & MASK_32

    return 3


cdef int _format9_load_store_imm(CPU cpu, unsigned int instruction):
    """Format 9: Load/store with immediate offset."""
    cdef unsigned int byte, load, offset5, rb, rd, address

    byte = (instruction >> 12) & 1
    load = (instruction >> 11) & 1
    offset5 = (instruction >> 6) & 0x1F
    rb = (instruction >> 3) & 0x7
    rd = instruction & 0x7

    if byte:
        address = (cpu.registers[rb] + offset5) & MASK_32
    else:
        address = (cpu.registers[rb] + (offset5 * 4)) & MASK_32

    if load:
        if byte:  # LDRB
            cpu.registers[rd] = cpu.memory.read_byte(address)
        else:  # LDR
            cpu.registers[rd] = cpu.memory.read_word(address)
    else:
        if byte:  # STRB
            cpu.memory.write_byte(address, cpu.registers[rd] & 0xFF)
        else:  # STR
            cpu.memory.write_word(address, cpu.registers[rd])

    return 3


cdef int _format10_load_store_halfword(CPU cpu, unsigned int instruction):
    """Format 10: Load/store halfword."""
    cdef unsigned int load, offset5, rb, rd, address

    load = (instruction >> 11) & 1
    offset5 = (instruction >> 6) & 0x1F
    rb = (instruction >> 3) & 0x7
    rd = instruction & 0x7

    address = (cpu.registers[rb] + (offset5 * 2)) & MASK_32

    if load:  # LDRH
        cpu.registers[rd] = cpu.memory.read_halfword(address)
    else:  # STRH
        cpu.memory.write_halfword(address, cpu.registers[rd] & 0xFFFF)

    return 3


cdef int _format11_sp_relative(CPU cpu, unsigned int instruction):
    """Format 11: SP-relative load/store."""
    cdef unsigned int load, rd, imm8, address

    load = (instruction >> 11) & 1
    rd = (instruction >> 8) & 0x7
    imm8 = instruction & 0xFF

    address = (cpu.registers[SP] + (imm8 * 4)) & MASK_32

    if load:  # LDR
        cpu.registers[rd] = cpu.memory.read_word(address)
    else:  # STR
        cpu.memory.write_word(address, cpu.registers[rd])

    return 3


cdef int _format12_load_address(CPU cpu, unsigned int instruction):
    """Format 12: Load address."""
    cdef unsigned int is_sp, rd, imm8, pc_val

    is_sp = (instruction >> 11) & 1
    rd = (instruction >> 8) & 0x7
    imm8 = instruction & 0xFF

    if is_sp:
        cpu.registers[rd] = (cpu.registers[SP] + (imm8 * 4)) & MASK_32
    else:
        pc_val = cpu.registers[PC] & ~2  # Word-aligned pipeline PC
        cpu.registers[rd] = (pc_val + (imm8 * 4)) & MASK_32

    return 1


cdef int _format13_add_offset_sp(CPU cpu, unsigned int instruction):
    """Format 13: Add offset to stack pointer."""
    cdef unsigned int sign, imm7, offset

    sign = (instruction >> 7) & 1
    imm7 = instruction & 0x7F
    offset = imm7 * 4

    if sign:
        cpu.registers[SP] = (cpu.registers[SP] - offset) & MASK_32
    else:
        cpu.registers[SP] = (cpu.registers[SP] + offset) & MASK_32

    return 1


cdef int _format14_push_pop(CPU cpu, unsigned int instruction):
    """Format 14: Push/pop registers."""
    cdef unsigned int load, pc_lr, rlist, address, count, temp_addr, i

    load = (instruction >> 11) & 1
    pc_lr = (instruction >> 8) & 1
    rlist = instruction & 0xFF

    if load:  # POP
        address = cpu.registers[SP]
        for i in range(8):
            if rlist & (1 << i):
                cpu.registers[i] = cpu.memory.read_word(address)
                address = (address + 4) & MASK_32
        if pc_lr:
            cpu.registers[PC] = cpu.memory.read_word(address) & ~1
            address = (address + 4) & MASK_32
        cpu.registers[SP] = address
    else:  # PUSH
        count = bin(rlist).count('1') + (1 if pc_lr else 0)
        address = (cpu.registers[SP] - (count * 4)) & MASK_32
        cpu.registers[SP] = address

        temp_addr = address
        for i in range(8):
            if rlist & (1 << i):
                cpu.memory.write_word(temp_addr, cpu.registers[i])
                temp_addr = (temp_addr + 4) & MASK_32
        if pc_lr:
            cpu.memory.write_word(temp_addr, cpu.registers[LR])

    return 4


cdef int _format15_multiple_load_store(CPU cpu, unsigned int instruction):
    """Format 15: Multiple load/store."""
    cdef unsigned int load, rb, rlist, address, i

    load = (instruction >> 11) & 1
    rb = (instruction >> 8) & 0x7
    rlist = instruction & 0xFF

    address = cpu.registers[rb]

    if load:  # LDMIA
        for i in range(8):
            if rlist & (1 << i):
                cpu.registers[i] = cpu.memory.read_word(address)
                address = (address + 4) & MASK_32
    else:  # STMIA
        for i in range(8):
            if rlist & (1 << i):
                cpu.memory.write_word(address, cpu.registers[i])
                address = (address + 4) & MASK_32

    # Writeback
    cpu.registers[rb] = address

    return 3


cdef int _format16_conditional_branch(CPU cpu, unsigned int instruction):
    """Format 16: Conditional branch."""
    cdef unsigned int cond, offset8
    cdef int offset

    cond = (instruction >> 8) & 0xF
    offset8 = instruction & 0xFF

    if cpu.check_condition(cond):
        offset = _sign_extend(offset8, 8) << 1
        cpu.registers[PC] = (cpu.registers[PC] + offset) & MASK_32
        return 3

    return 1


cdef int _format17_swi(CPU cpu, unsigned int instruction):
    """Format 17: Software interrupt."""
    cdef unsigned int comment, next_pc

    comment = instruction & 0xFF  # Thumb SWI number is bits 0-7

    # Check if real BIOS is loaded (non-zero data at vector)
    if cpu.memory.read32(VECTOR_SWI) != 0:
        # Real BIOS path
        cpu.spsr[MODE_SVC] = cpu.cpsr
        next_pc = (cpu.registers[PC] - 2) & MASK_32
        cpu.switch_mode(MODE_SVC)
        cpu.registers[LR] = next_pc
        cpu.cpsr |= (1 << CPSR_I_BIT)
        cpu.cpsr &= ~(1 << CPSR_T_BIT)
        cpu.registers[PC] = VECTOR_SWI
    else:
        # HLE BIOS — handle in Python
        from gba.bios import handle_swi
        cpu.spsr[MODE_SVC] = cpu.cpsr
        next_pc = (cpu.registers[PC] - 2) & MASK_32
        cpu.switch_mode(MODE_SVC)
        cpu.registers[LR] = next_pc
        cpu.cpsr |= (1 << CPSR_I_BIT)
        cpu.cpsr &= ~(1 << CPSR_T_BIT)
        handle_swi(cpu, comment)

    return 3


cdef int _format18_unconditional_branch(CPU cpu, unsigned int instruction):
    """Format 18: Unconditional branch."""
    cdef unsigned int offset11
    cdef int offset

    offset11 = instruction & 0x7FF
    offset = _sign_extend(offset11, 11) << 1
    cpu.registers[PC] = (cpu.registers[PC] + offset) & MASK_32

    return 3


cdef int _format19_long_branch(CPU cpu, unsigned int instruction):
    """Format 19: Long branch with link."""
    cdef unsigned int h, offset11, temp
    cdef int offset

    h = (instruction >> 11) & 1
    offset11 = instruction & 0x7FF

    if h == 0:  # First instruction
        offset = _sign_extend(offset11, 11) << 12
        cpu.registers[LR] = (cpu.registers[PC] + offset) & MASK_32
    else:  # Second instruction
        offset = offset11 << 1
        temp = (cpu.registers[LR] + offset) & MASK_32
        # LR = (address of next instruction) | 1 = (PC - 2) | 1
        cpu.registers[LR] = ((cpu.registers[PC] - 2) | 1) & MASK_32
        cpu.registers[PC] = temp

    return 3


def execute_thumb(CPU cpu, unsigned int instruction):
    """
    Decode and execute a 16-bit Thumb instruction.

    The decoder checks from most specific bit patterns to least specific to
    avoid ambiguity.  This mirrors the hardware's priority encoder behavior.

    Args:
        cpu: The CPU instance
        instruction: The 16-bit Thumb instruction

    Returns:
        Number of cycles consumed
    """
    cdef unsigned int cond

    # Decode from most specific to least specific

    # Format 17: SWI (11011111 xxxxxxxx)
    if (instruction & 0xFF00) == 0xDF00:
        return _format17_swi(cpu, instruction)

    # Format 14: PUSH/POP (1011x10x xxxxxxxx)
    if (instruction & 0xF600) == 0xB400:
        return _format14_push_pop(cpu, instruction)

    # Format 13: Add offset to SP (10110000 xxxxxxxx)
    if (instruction & 0xFF00) == 0xB000:
        return _format13_add_offset_sp(cpu, instruction)

    # Format 19: Long branch with link (1111xxxx xxxxxxxx)
    if (instruction & 0xF000) == 0xF000:
        return _format19_long_branch(cpu, instruction)

    # Format 18: Unconditional branch (11100xxx xxxxxxxx)
    if (instruction & 0xF800) == 0xE000:
        return _format18_unconditional_branch(cpu, instruction)

    # Format 16: Conditional branch (1101xxxx xxxxxxxx, but not 1110 or 1111)
    if (instruction & 0xF000) == 0xD000:
        cond = (instruction >> 8) & 0xF
        if cond != 0xE and cond != 0xF:
            return _format16_conditional_branch(cpu, instruction)

    # Format 15: Multiple load/store (1100xxxx xxxxxxxx)
    if (instruction & 0xF000) == 0xC000:
        return _format15_multiple_load_store(cpu, instruction)

    # Format 11: SP-relative load/store (1001xxxx xxxxxxxx)
    if (instruction & 0xF000) == 0x9000:
        return _format11_sp_relative(cpu, instruction)

    # Format 10: Load/store halfword (1000xxxx xxxxxxxx)
    if (instruction & 0xF000) == 0x8000:
        return _format10_load_store_halfword(cpu, instruction)

    # Format 9: Load/store with immediate offset (011xxxxx xxxxxxxx)
    if (instruction & 0xE000) == 0x6000:
        return _format9_load_store_imm(cpu, instruction)

    # Format 8: Load/store sign-extended (0101xx1x xxxxxxxx)
    if (instruction & 0xF200) == 0x5200:
        return _format8_load_store_sign_ext(cpu, instruction)

    # Format 7: Load/store with register offset (0101xx0x xxxxxxxx)
    if (instruction & 0xF200) == 0x5000:
        return _format7_load_store_reg(cpu, instruction)

    # Format 6: PC-relative load (01001xxx xxxxxxxx)
    if (instruction & 0xF800) == 0x4800:
        return _format6_pc_relative_load(cpu, instruction)

    # Format 5: Hi register operations/BX (010001xx xxxxxxxx)
    if (instruction & 0xFC00) == 0x4400:
        return _format5_hi_reg_bx(cpu, instruction)

    # Format 4: ALU operations (010000xx xxxxxxxx)
    if (instruction & 0xFC00) == 0x4000:
        return _format4_alu(cpu, instruction)

    # Format 12: Load address (1010xxxx xxxxxxxx)
    if (instruction & 0xF000) == 0xA000:
        return _format12_load_address(cpu, instruction)

    # Format 3: Move/compare/add/subtract immediate (001xxxxx xxxxxxxx)
    if (instruction & 0xE000) == 0x2000:
        return _format3_immediate(cpu, instruction)

    # Format 2: Add/subtract (00011xxx xxxxxxxx)
    if (instruction & 0xF800) == 0x1800:
        return _format2_add_sub(cpu, instruction)

    # Format 1: Move shifted register (000xxxxx xxxxxxxx, but not 00011)
    if (instruction & 0xE000) == 0x0000:
        if (instruction & 0x1800) != 0x1800:
            return _format1_shifted_register(cpu, instruction)

    # Unknown instruction
    raise ValueError(f"Unknown Thumb instruction: 0x{instruction:04X}")
