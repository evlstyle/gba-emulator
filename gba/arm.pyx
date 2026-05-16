# cython: boundscheck=False, wraparound=False, cdivision=True
"""ARM (32-bit) instruction decoder/executor for GBA ARM7TDMI emulator."""

cimport cython

from gba.constants import (
    MODE_USR, MODE_FIQ, MODE_IRQ, MODE_SVC, MODE_ABT, MODE_UND, MODE_SYS,
    SP, LR, PC, CPSR_N_BIT, CPSR_Z_BIT, CPSR_C_BIT, CPSR_V_BIT,
    CPSR_I_BIT, CPSR_T_BIT, VECTOR_SWI, VECTOR_UND, MASK_32,
)


cdef inline unsigned int _sign_extend(unsigned int value, int bits):
    """Sign-extend a value from the specified bit width to 32 bits."""
    cdef unsigned int sign_bit
    sign_bit = 1 << (bits - 1)
    if value & sign_bit:
        return value | (~((1 << bits) - 1) & MASK_32)
    return value


cdef tuple _decode_operand2(object cpu, unsigned int instruction):
    """
    Decode operand2 for data processing instructions.
    Returns (value, shifter_carry_out).
    """
    cdef unsigned int is_immediate, imm, rotate, rm, shift_type, shift_amount
    cdef unsigned int is_register_shift, rs, value, result, carry

    is_immediate = (instruction >> 25) & 1

    if is_immediate:
        imm = instruction & 0xFF
        rotate = ((instruction >> 8) & 0xF) * 2
        if rotate == 0:
            return imm, cpu.c
        else:
            result, carry = cpu.rotate_right(imm, rotate)
            return result, carry
    else:
        rm = instruction & 0xF
        shift_type = (instruction >> 5) & 3
        is_register_shift = (instruction >> 4) & 1

        if is_register_shift:
            rs = (instruction >> 8) & 0xF
            shift_amount = cpu.registers[rs] & 0xFF
        else:
            shift_amount = (instruction >> 7) & 0x1F

        value = cpu.registers[rm]

        if shift_type == 0:  # LSL
            result, carry = cpu.logical_shift_left(value, shift_amount)
        elif shift_type == 1:  # LSR
            result, carry = cpu.logical_shift_right(value, shift_amount)
        elif shift_type == 2:  # ASR
            result, carry = cpu.arithmetic_shift_right(value, shift_amount)
        else:  # ROR
            result, carry = cpu.rotate_right(value, shift_amount)

        return result, carry


cdef int _do_data_processing(object cpu, unsigned int instruction):
    """Execute data processing instruction. Returns cycles."""
    cdef unsigned int opcode, s_bit, rn_idx, rd_idx
    cdef unsigned int rn, op2, shifter_carry, result
    cdef int carry_out, overflow_out
    cdef int write_result
    cdef unsigned int c_val

    opcode = (instruction >> 21) & 0xF
    s_bit = (instruction >> 20) & 1
    rn_idx = (instruction >> 16) & 0xF
    rd_idx = (instruction >> 12) & 0xF

    rn = cpu.registers[rn_idx]
    op2, shifter_carry = _decode_operand2(cpu, instruction)

    result = 0
    carry_out = cpu.c
    overflow_out = cpu.v
    write_result = 1

    if opcode == 0x0:  # AND
        result = rn & op2
        carry_out = shifter_carry
    elif opcode == 0x1:  # EOR
        result = rn ^ op2
        carry_out = shifter_carry
    elif opcode == 0x2:  # SUB
        result = (rn - op2) & MASK_32
        carry_out = rn >= op2
        overflow_out = ((rn ^ op2) & (rn ^ result) & 0x80000000) != 0
    elif opcode == 0x3:  # RSB
        result = (op2 - rn) & MASK_32
        carry_out = op2 >= rn
        overflow_out = ((op2 ^ rn) & (op2 ^ result) & 0x80000000) != 0
    elif opcode == 0x4:  # ADD
        result = (rn + op2) & MASK_32
        carry_out = (rn + op2) > MASK_32
        overflow_out = (~(rn ^ op2) & (rn ^ result) & 0x80000000) != 0
    elif opcode == 0x5:  # ADC
        c_val = 1 if cpu.c else 0
        result = (rn + op2 + c_val) & MASK_32
        carry_out = (rn + op2 + c_val) > MASK_32
        overflow_out = (~(rn ^ op2) & (rn ^ result) & 0x80000000) != 0
    elif opcode == 0x6:  # SBC
        c_val = 0 if cpu.c else 1
        result = (rn - op2 - c_val) & MASK_32
        carry_out = (<long long>rn - <long long>op2 - <long long>c_val) >= 0
        overflow_out = ((rn ^ op2) & (rn ^ result) & 0x80000000) != 0
    elif opcode == 0x7:  # RSC
        c_val = 0 if cpu.c else 1
        result = (op2 - rn - c_val) & MASK_32
        carry_out = (<long long>op2 - <long long>rn - <long long>c_val) >= 0
        overflow_out = ((op2 ^ rn) & (op2 ^ result) & 0x80000000) != 0
    elif opcode == 0x8:  # TST
        result = rn & op2
        carry_out = shifter_carry
        write_result = 0
    elif opcode == 0x9:  # TEQ
        result = rn ^ op2
        carry_out = shifter_carry
        write_result = 0
    elif opcode == 0xA:  # CMP
        result = (rn - op2) & MASK_32
        carry_out = rn >= op2
        overflow_out = ((rn ^ op2) & (rn ^ result) & 0x80000000) != 0
        write_result = 0
    elif opcode == 0xB:  # CMN
        result = (rn + op2) & MASK_32
        carry_out = (rn + op2) > MASK_32
        overflow_out = (~(rn ^ op2) & (rn ^ result) & 0x80000000) != 0
        write_result = 0
    elif opcode == 0xC:  # ORR
        result = rn | op2
        carry_out = shifter_carry
    elif opcode == 0xD:  # MOV
        result = op2
        carry_out = shifter_carry
    elif opcode == 0xE:  # BIC
        result = rn & (~op2 & MASK_32)
        carry_out = shifter_carry
    elif opcode == 0xF:  # MVN
        result = (~op2) & MASK_32
        carry_out = shifter_carry

    if write_result:
        cpu.registers[rd_idx] = result & MASK_32

    if s_bit:
        if rd_idx == PC:
            if cpu.mode != MODE_USR:
                cpu.cpsr = cpu.spsr[cpu.mode]
        else:
            cpu.set_nz(result)
            cpu.c = carry_out
            cpu.v = overflow_out

    if write_result and rd_idx == PC:
        return 3

    return 1


cdef int _do_multiply(object cpu, unsigned int instruction):
    """Execute multiply instruction. Returns cycles."""
    cdef unsigned int variant, s_bit, rd_idx, rn_idx, rs_idx, rm_idx
    cdef unsigned int rm, rs, rn, result
    cdef long long result_64, acc
    cdef long long rm_signed, rs_signed

    variant = (instruction >> 21) & 0x7
    s_bit = (instruction >> 20) & 1
    rd_idx = (instruction >> 16) & 0xF
    rn_idx = (instruction >> 12) & 0xF
    rs_idx = (instruction >> 8) & 0xF
    rm_idx = instruction & 0xF

    rm = cpu.registers[rm_idx]
    rs = cpu.registers[rs_idx]

    if variant == 0x0:  # MUL
        result = (rm * rs) & MASK_32
        cpu.registers[rd_idx] = result
        if s_bit:
            cpu.set_nz(result)
        return 2
    elif variant == 0x1:  # MLA
        rn = cpu.registers[rn_idx]
        result = (rm * rs + rn) & MASK_32
        cpu.registers[rd_idx] = result
        if s_bit:
            cpu.set_nz(result)
        return 3
    elif variant == 0x4:  # UMULL
        result_64 = <long long>rm * <long long>rs
        cpu.registers[rn_idx] = result_64 & MASK_32  # RdLo
        cpu.registers[rd_idx] = (result_64 >> 32) & MASK_32  # RdHi
        if s_bit:
            cpu.set_nz(cpu.registers[rd_idx])
        return 3
    elif variant == 0x5:  # UMLAL
        result_64 = <long long>rm * <long long>rs
        acc = (<long long>cpu.registers[rd_idx] << 32) | <long long>cpu.registers[rn_idx]
        result_64 = (result_64 + acc) & 0xFFFFFFFFFFFFFFFF
        cpu.registers[rn_idx] = result_64 & MASK_32  # RdLo
        cpu.registers[rd_idx] = (result_64 >> 32) & MASK_32  # RdHi
        if s_bit:
            cpu.set_nz(cpu.registers[rd_idx])
        return 4
    elif variant == 0x6:  # SMULL
        rm_signed = <long long>_sign_extend(rm, 32) if rm & 0x80000000 else <long long>rm
        rs_signed = <long long>_sign_extend(rs, 32) if rs & 0x80000000 else <long long>rs
        result_64 = rm_signed * rs_signed
        cpu.registers[rn_idx] = result_64 & MASK_32  # RdLo
        cpu.registers[rd_idx] = (result_64 >> 32) & MASK_32  # RdHi
        if s_bit:
            cpu.set_nz(cpu.registers[rd_idx])
        return 3
    elif variant == 0x7:  # SMLAL
        rm_signed = <long long>_sign_extend(rm, 32) if rm & 0x80000000 else <long long>rm
        rs_signed = <long long>_sign_extend(rs, 32) if rs & 0x80000000 else <long long>rs
        result_64 = rm_signed * rs_signed
        acc = (<long long>cpu.registers[rd_idx] << 32) | <long long>cpu.registers[rn_idx]
        if acc & 0x8000000000000000:
            acc = acc - 0x10000000000000000
        result_64 = (result_64 + acc) & 0xFFFFFFFFFFFFFFFF
        cpu.registers[rn_idx] = result_64 & MASK_32  # RdLo
        cpu.registers[rd_idx] = (result_64 >> 32) & MASK_32  # RdHi
        if s_bit:
            cpu.set_nz(cpu.registers[rd_idx])
        return 4

    return 1


cdef int _do_single_transfer(object cpu, unsigned int instruction):
    """Execute single data transfer (LDR/STR). Returns cycles."""
    cdef unsigned int is_reg_offset, pre_index, up, byte_transfer, writeback, load
    cdef unsigned int rn_idx, rd_idx, rm, shift_type, shift_amount, value
    cdef unsigned int base, offset, address, data

    is_reg_offset = (instruction >> 25) & 1
    pre_index = (instruction >> 24) & 1
    up = (instruction >> 23) & 1
    byte_transfer = (instruction >> 22) & 1
    writeback = (instruction >> 21) & 1
    load = (instruction >> 20) & 1
    rn_idx = (instruction >> 16) & 0xF
    rd_idx = (instruction >> 12) & 0xF

    base = cpu.registers[rn_idx]

    if is_reg_offset:
        rm = instruction & 0xF
        shift_type = (instruction >> 5) & 3
        shift_amount = (instruction >> 7) & 0x1F
        value = cpu.registers[rm]

        if shift_type == 0:  # LSL
            offset, _ = cpu.logical_shift_left(value, shift_amount)
        elif shift_type == 1:  # LSR
            offset, _ = cpu.logical_shift_right(value, shift_amount)
        elif shift_type == 2:  # ASR
            offset, _ = cpu.arithmetic_shift_right(value, shift_amount)
        else:  # ROR
            offset, _ = cpu.rotate_right(value, shift_amount)
    else:
        offset = instruction & 0xFFF

    if pre_index:
        if up:
            address = (base + offset) & MASK_32
        else:
            address = (base - offset) & MASK_32
    else:
        address = base

    if load:
        if byte_transfer:
            data = cpu.memory.read_byte(address)
        else:
            data = cpu.memory.read_word(address & ~3)
        cpu.registers[rd_idx] = data

        if rd_idx == PC:
            if data & 1:
                cpu.cpsr |= (1 << CPSR_T_BIT)
                cpu.registers[PC] = data & ~1
            else:
                cpu.registers[PC] = data & ~3
    else:
        data = cpu.registers[rd_idx]
        if byte_transfer:
            cpu.memory.write_byte(address, data & 0xFF)
        else:
            cpu.memory.write_word(address & ~3, data)

    if (not pre_index) or writeback:
        if rn_idx != rd_idx or not load:
            if up:
                cpu.registers[rn_idx] = (base + offset) & MASK_32
            else:
                cpu.registers[rn_idx] = (base - offset) & MASK_32

    return 3 if load else 2


cdef int _do_halfword_transfer(object cpu, unsigned int instruction):
    """Execute halfword/signed data transfer. Returns cycles."""
    cdef unsigned int pre_index, up, imm_offset, writeback, load
    cdef unsigned int rn_idx, rd_idx, transfer_type, rm
    cdef unsigned int base, offset, address, data

    pre_index = (instruction >> 24) & 1
    up = (instruction >> 23) & 1
    imm_offset = (instruction >> 22) & 1
    writeback = (instruction >> 21) & 1
    load = (instruction >> 20) & 1
    rn_idx = (instruction >> 16) & 0xF
    rd_idx = (instruction >> 12) & 0xF
    transfer_type = (instruction >> 5) & 3

    base = cpu.registers[rn_idx]

    if imm_offset:
        offset = ((instruction >> 8) & 0xF) << 4 | (instruction & 0xF)
    else:
        rm = instruction & 0xF
        offset = cpu.registers[rm]

    if not up:
        offset = (<unsigned int>0 - offset) & MASK_32

    if pre_index:
        address = (base + offset) & MASK_32
    else:
        address = base

    if load:
        if transfer_type == 0x1:  # Unsigned halfword
            data = cpu.memory.read_halfword(address & ~1)
        elif transfer_type == 0x2:  # Signed byte
            data = cpu.memory.read_byte(address)
            if data & 0x80:
                data = data | 0xFFFFFF00
        elif transfer_type == 0x3:  # Signed halfword
            data = cpu.memory.read_halfword(address & ~1)
            if data & 0x8000:
                data = data | 0xFFFF0000
        else:
            data = 0
        cpu.registers[rd_idx] = data & MASK_32
    else:
        if transfer_type == 0x1:  # Store halfword
            data = cpu.registers[rd_idx]
            cpu.memory.write_halfword(address & ~1, data & 0xFFFF)

    if (not pre_index) or writeback:
        if rn_idx != rd_idx or not load:
            cpu.registers[rn_idx] = (base + offset) & MASK_32

    return 3 if load else 2


cdef int _do_block_transfer(object cpu, unsigned int instruction):
    """Execute block data transfer (LDM/STM). Returns cycles."""
    cdef unsigned int pre_index, up, s_bit, writeback, load
    cdef unsigned int rn_idx, reg_list, base, address, data
    cdef int reg_count, i
    cdef object original_mode

    pre_index = (instruction >> 24) & 1
    up = (instruction >> 23) & 1
    s_bit = (instruction >> 22) & 1
    writeback = (instruction >> 21) & 1
    load = (instruction >> 20) & 1
    rn_idx = (instruction >> 16) & 0xF
    reg_list = instruction & 0xFFFF

    base = cpu.registers[rn_idx]
    address = base

    reg_count = bin(reg_list).count('1')

    if not up:
        address = (base - reg_count * 4) & MASK_32

    original_mode = None
    if s_bit and (not load or not (reg_list & (1 << PC))):
        original_mode = cpu.mode
        cpu.switch_mode(MODE_USR)

    for i in range(16):
        if reg_list & (1 << i):
            if pre_index:
                address = (address + 4) & MASK_32

            if load:
                data = cpu.memory.read_word(address & ~3)
                cpu.registers[i] = data
            else:
                cpu.memory.write_word(address & ~3, cpu.registers[i])

            if not pre_index:
                address = (address + 4) & MASK_32

    if original_mode is not None:
        cpu.switch_mode(original_mode)

    if s_bit and load and (reg_list & (1 << PC)):
        if cpu.mode != MODE_USR:
            cpu.cpsr = cpu.spsr[cpu.mode]

    if writeback:
        if up:
            cpu.registers[rn_idx] = (base + reg_count * 4) & MASK_32
        else:
            cpu.registers[rn_idx] = (base - reg_count * 4) & MASK_32

    return reg_count + 2 if load else reg_count + 1


cdef int _do_branch(object cpu, unsigned int instruction):
    """Execute branch (B/BL). Returns cycles."""
    cdef unsigned int link
    cdef unsigned int offset_raw
    cdef long long offset

    link = (instruction >> 24) & 1
    offset_raw = instruction & 0xFFFFFF

    if offset_raw & 0x800000:
        offset_raw = offset_raw | 0xFF000000
    offset_raw = (offset_raw << 2) & MASK_32
    if offset_raw & 0x80000000:
        offset = <long long>offset_raw - 0x100000000
    else:
        offset = <long long>offset_raw

    if link:
        # LR = address of next instruction = instruction_addr + 4 = PC - 4
        cpu.registers[LR] = (cpu.registers[PC] - 4) & MASK_32

    # Target = PC + offset (PC is already instruction_addr + 8)
    cpu.registers[PC] = (<long long>cpu.registers[PC] + offset) & MASK_32

    return 3


cdef int _do_branch_exchange(object cpu, unsigned int instruction):
    """Execute branch and exchange (BX). Returns cycles."""
    cdef unsigned int rn, addr
    rn = instruction & 0xF
    addr = cpu.registers[rn]

    if addr & 1:
        cpu.cpsr |= (1 << CPSR_T_BIT)
        cpu.registers[PC] = addr & ~1
    else:
        cpu.cpsr &= ~(1 << CPSR_T_BIT)
        cpu.registers[PC] = addr & ~3

    return 3


cdef int _do_swi(object cpu, unsigned int instruction):
    """Execute software interrupt (SWI). Uses HLE BIOS if no BIOS loaded."""
    cdef unsigned int comment, next_pc
    comment = (instruction >> 16) & 0xFF  # ARM SWI number is bits 23-16

    # Check if real BIOS is loaded (non-zero data at vector)
    if cpu.memory.read32(VECTOR_SWI) != 0:
        # Real BIOS path
        if cpu.mode != MODE_SVC:
            cpu.spsr[MODE_SVC] = cpu.cpsr
        next_pc = (cpu.registers[PC] - 4) & MASK_32
        cpu.switch_mode(MODE_SVC)
        cpu.registers[LR] = next_pc
        cpu.cpsr |= (1 << CPSR_I_BIT)
        cpu.cpsr &= ~(1 << CPSR_T_BIT)
        cpu.registers[PC] = VECTOR_SWI
    else:
        # HLE BIOS — handle in Python
        from gba.bios import handle_swi
        # SWI enters SVC mode with saved state
        if cpu.mode != MODE_SVC:
            cpu.spsr[MODE_SVC] = cpu.cpsr
        next_pc = (cpu.registers[PC] - 4) & MASK_32
        cpu.switch_mode(MODE_SVC)
        cpu.registers[LR] = next_pc
        cpu.cpsr |= (1 << CPSR_I_BIT)
        cpu.cpsr &= ~(1 << CPSR_T_BIT)
        handle_swi(cpu, comment)

    return 3


cdef int _do_swap(object cpu, unsigned int instruction):
    """Execute single data swap (SWP/SWPB). Returns cycles."""
    cdef unsigned int byte_swap, rn_idx, rd_idx, rm_idx
    cdef unsigned int address, temp

    byte_swap = (instruction >> 22) & 1
    rn_idx = (instruction >> 16) & 0xF
    rd_idx = (instruction >> 12) & 0xF
    rm_idx = instruction & 0xF

    address = cpu.registers[rn_idx]

    if byte_swap:
        temp = cpu.memory.read_byte(address)
        cpu.memory.write_byte(address, cpu.registers[rm_idx] & 0xFF)
        cpu.registers[rd_idx] = temp
    else:
        temp = cpu.memory.read_word(address & ~3)
        cpu.memory.write_word(address & ~3, cpu.registers[rm_idx])
        cpu.registers[rd_idx] = temp

    return 4


cdef int _do_msr(object cpu, unsigned int instruction):
    """Execute MSR (write to CPSR/SPSR). Returns cycles."""
    cdef unsigned int use_spsr, is_immediate, field_mask_bits
    cdef unsigned int mask, imm, rotate, value, rm, old_val

    use_spsr = (instruction >> 22) & 1
    is_immediate = (instruction >> 25) & 1
    field_mask_bits = (instruction >> 16) & 0xF

    mask = 0
    if field_mask_bits & 0x8:  # Flags field
        mask |= 0xFF000000
    if field_mask_bits & 0x4:  # Status field
        mask |= 0x00FF0000
    if field_mask_bits & 0x2:  # Extension field
        mask |= 0x0000FF00
    if field_mask_bits & 0x1:  # Control field
        mask |= 0x000000FF

    if cpu.mode == MODE_USR:
        mask &= 0xFF000000

    if is_immediate:
        imm = instruction & 0xFF
        rotate = ((instruction >> 8) & 0xF) * 2
        if rotate == 0:
            value = imm
        else:
            value, _ = cpu.rotate_right(imm, rotate)
    else:
        rm = instruction & 0xF
        value = cpu.registers[rm]

    if use_spsr:
        if cpu.mode != MODE_USR:
            old_val = cpu.spsr[cpu.mode]
            cpu.spsr[cpu.mode] = (old_val & ~mask) | (value & mask)
    else:
        old_val = cpu.cpsr
        cpu.cpsr = (old_val & ~mask) | (value & mask)

    return 1


cdef int _do_mrs(object cpu, unsigned int instruction):
    """Execute MRS (read CPSR/SPSR to register). Returns cycles."""
    cdef unsigned int use_spsr, rd_idx

    use_spsr = (instruction >> 22) & 1
    rd_idx = (instruction >> 12) & 0xF

    if use_spsr:
        if cpu.mode != MODE_USR:
            cpu.registers[rd_idx] = cpu.spsr[cpu.mode]
        else:
            cpu.registers[rd_idx] = cpu.cpsr
    else:
        cpu.registers[rd_idx] = cpu.cpsr

    return 1


def execute_arm(object cpu, unsigned int instruction):
    """
    Decode and execute a 32-bit ARM instruction.

    Args:
        cpu: The CPU object
        instruction: 32-bit ARM instruction

    Returns:
        Number of cycles consumed
    """
    cdef unsigned int cond

    cond = (instruction >> 28) & 0xF
    if not cpu.check_condition(cond):
        return 1

    # Check for BX (0x012FFF1x)
    if (instruction & 0x0FFFFFF0) == 0x012FFF10:
        return _do_branch_exchange(cpu, instruction)

    # Check for MRS (read CPSR/SPSR)
    if (instruction & 0x0FBF0FFF) == 0x010F0000:
        return _do_mrs(cpu, instruction)

    # Check for MSR (write to CPSR/SPSR)
    if ((instruction & 0x0FB00000) == 0x03200000 or
        (instruction & 0x0FB000F0) == 0x01200000):
        return _do_msr(cpu, instruction)

    # Check for SWI
    if (instruction & 0x0F000000) == 0x0F000000:
        return _do_swi(cpu, instruction)

    # Check for Branch
    if (instruction & 0x0E000000) == 0x0A000000:
        return _do_branch(cpu, instruction)

    # Check for Block Transfer
    if (instruction & 0x0E000000) == 0x08000000:
        return _do_block_transfer(cpu, instruction)

    # Check for Single Data Transfer
    if (instruction & 0x0C000000) == 0x04000000:
        return _do_single_transfer(cpu, instruction)

    # Check for Swap
    if (instruction & 0x0FB00FF0) == 0x01000090:
        return _do_swap(cpu, instruction)

    # Check for Multiply
    if ((instruction & 0x0F000000) == 0x00000000 and
        (instruction & 0x000000F0) == 0x00000090):
        return _do_multiply(cpu, instruction)

    # Check for Halfword Transfer
    if ((instruction & 0x0E000000) == 0x00000000 and
        (instruction & 0x00000090) == 0x00000090 and
        (instruction & 0x00000060) != 0x00000000):
        return _do_halfword_transfer(cpu, instruction)

    # Data Processing
    if (instruction & 0x0C000000) == 0x00000000:
        return _do_data_processing(cpu, instruction)

    # Undefined instruction
    if cpu.mode != MODE_UND:
        cpu.spsr[MODE_UND] = cpu.cpsr
    cpu.switch_mode(MODE_UND)
    cpu.registers[LR] = (cpu.registers[PC] - 4) & MASK_32
    cpu.cpsr |= (1 << CPSR_I_BIT)
    cpu.cpsr &= ~(1 << CPSR_T_BIT)
    cpu.registers[PC] = VECTOR_UND

    return 1
