# cython: boundscheck=False, wraparound=False, cdivision=True
"""High-Level Emulation of GBA BIOS SWI calls.

Instead of requiring a real BIOS dump, this module implements the most common
BIOS functions in Cython. The CPU's SWI handler calls into here.

The GBA BIOS provides ~40 system calls accessible via the SWI instruction.
Games use these for math (Div, Sqrt, ArcTan2), memory operations (CpuSet,
CpuFastSet), decompression (LZ77, Huffman, RLE), affine calculations
(ObjAffineSet, BgAffineSet), and system control (SoftReset, Halt, IntrWait).

SWI calling convention:
  - Parameters passed in r0-r3
  - Results returned in r0-r3
  - The SWI number is in the instruction's immediate field:
    ARM:   SWI #0xXX0000  → comment = bits 23-16
    Thumb: SWI #0xXX      → comment = bits 7-0

Reference: https://problemkaputt.de/gbatek.htm#biosfunctions
"""

cimport cython


def handle_swi(object cpu, int comment):
    """Dispatch a BIOS SWI call based on the comment field.

    *comment* is the SWI number (bits 0-7 of the Thumb SWI instruction,
    or bits 16-23 of the ARM SWI instruction).

    Called while CPU is already in SVC mode with LR_svc = return address
    and SPSR_svc = caller's CPSR.
    """
    handler = _SWI_TABLE.get(comment)
    if handler is not None:
        handler(cpu)
    else:
        # Unknown SWI — just return
        pass

    # Return from SWI (emulates MOVS PC, LR):
    #  1. Save LR_svc (the SWI return address) before switching banks
    #  2. Restore CPSR from SPSR (switches back to caller's mode + banks)
    #  3. Set PC to the saved return address
    from gba.constants import MODE_SVC
    cdef unsigned int return_addr, saved_cpsr, target_mode

    return_addr = cpu.registers[14]  # LR_svc
    saved_cpsr = cpu.spsr.get(MODE_SVC, cpu.cpsr)
    target_mode = saved_cpsr & 0x1F
    cpu.switch_mode(target_mode)
    cpu.cpsr = saved_cpsr
    cpu.registers[15] = return_addr


# ---------------------------------------------------------------------------
# SWI #0x00 — SoftReset
# ---------------------------------------------------------------------------
cdef void _swi_soft_reset(object cpu):
    """Reset the CPU and jump to ROM start."""
    from gba.constants import ROM_START, MODE_SYS, CPSR_I_BIT
    cdef int i

    for i in range(13):
        cpu.registers[i] = 0
    cpu.registers[13] = 0x03007F00  # SP
    cpu.registers[14] = 0
    cpu.registers[15] = ROM_START
    cpu.cpsr = MODE_SYS | (1 << CPSR_I_BIT)


# ---------------------------------------------------------------------------
# SWI #0x01 — RegisterRamReset
# ---------------------------------------------------------------------------
cdef void _swi_register_ram_reset(object cpu):
    """Clear I/O registers and RAM based on flags in r0."""
    cdef unsigned int flags
    cdef int i

    flags = cpu.registers[0]
    mem = cpu.memory

    if flags & 0x01:  # Clear 256KB EWRAM
        for i in range(0x40000):
            mem.ewram[i] = 0
    if flags & 0x02:  # Clear 32KB IWRAM (except last 0x200)
        for i in range(0x7E00):
            mem.iwram[i] = 0
    if flags & 0x04:  # Clear palette
        for i in range(0x400):
            mem.palette[i] = 0
    if flags & 0x08:  # Clear VRAM
        for i in range(len(mem.vram)):
            mem.vram[i] = 0
    if flags & 0x10:  # Clear OAM
        for i in range(0x400):
            mem.oam[i] = 0
    if flags & 0x20:  # Reset SIO
        pass
    if flags & 0x40:  # Reset sound
        pass
    if flags & 0x80:  # Reset other I/O
        pass


# ---------------------------------------------------------------------------
# SWI #0x02 — Halt
# ---------------------------------------------------------------------------
cdef void _swi_halt(object cpu):
    """Halt CPU until next interrupt."""
    cpu.halted = True


# ---------------------------------------------------------------------------
# SWI #0x04 — IntrWait
# ---------------------------------------------------------------------------
cdef void _swi_intr_wait(object cpu):
    """Wait for specific interrupt(s). r0=discard old flags, r1=interrupt mask."""
    cdef unsigned int mask, ie

    mask = cpu.registers[1]
    # Enable requested interrupts
    io = cpu.io if hasattr(cpu, 'io') and cpu.io else None
    if io is not None:
        ie = io.read16(0x200)
        io.write16(0x200, ie | mask)
        io.write16(0x208, 1)  # IME = 1
    cpu.halted = True


# ---------------------------------------------------------------------------
# SWI #0x05 — VBlankIntrWait
# ---------------------------------------------------------------------------
cdef void _swi_vblank_intr_wait(object cpu):
    """Wait for VBlank interrupt."""
    from gba.constants import IRQ_VBLANK
    cdef unsigned int ie

    io = cpu.io if hasattr(cpu, 'io') and cpu.io else None
    if io is not None:
        ie = io.read16(0x200)
        io.write16(0x200, ie | IRQ_VBLANK)  # Enable VBlank in IE
        io.write16(0x208, 1)  # IME = 1
    cpu.halted = True


# ---------------------------------------------------------------------------
# SWI #0x06 — Div
# ---------------------------------------------------------------------------
cdef void _swi_div(object cpu):
    """Signed division: r0 = r0 / r1, r1 = r0 % r1, r3 = abs(r0/r1)."""
    import ctypes
    cdef int num, den, quot, rem

    num = ctypes.c_int32(cpu.registers[0]).value
    den = ctypes.c_int32(cpu.registers[1]).value
    if den == 0:
        return  # Division by zero — undefined behavior
    quot = int(num / den)  # Truncate toward zero
    rem = num - quot * den
    cpu.registers[0] = quot & 0xFFFFFFFF
    cpu.registers[1] = rem & 0xFFFFFFFF
    cpu.registers[3] = abs(quot) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# SWI #0x07 — DivArm (same as Div but r0/r1 swapped)
# ---------------------------------------------------------------------------
cdef void _swi_div_arm(object cpu):
    """Same as Div but numerator in r1, denominator in r0."""
    cpu.registers[0], cpu.registers[1] = cpu.registers[1], cpu.registers[0]
    _swi_div(cpu)


# ---------------------------------------------------------------------------
# SWI #0x08 — Sqrt
# ---------------------------------------------------------------------------
cdef void _swi_sqrt(object cpu):
    """r0 = sqrt(r0)."""
    import math
    cpu.registers[0] = int(math.isqrt(cpu.registers[0])) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# SWI #0x09 — ArcTan
# ---------------------------------------------------------------------------
cdef void _swi_arctan(object cpu):
    """r0 = arctan(r0). Input/output in fixed point."""
    import math
    import ctypes
    cdef int val, result
    cdef double angle

    val = ctypes.c_int16(cpu.registers[0] & 0xFFFF).value
    angle = math.atan(val / 16384.0)
    result = int(angle * (16384.0 / (math.pi / 2)))
    cpu.registers[0] = result & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# SWI #0x0A — ArcTan2
# ---------------------------------------------------------------------------
cdef void _swi_arctan2(object cpu):
    """r0 = arctan2(r0, r1). Used for angle calculation."""
    import math
    import ctypes
    cdef int x, y, result
    cdef double angle

    x = ctypes.c_int16(cpu.registers[0] & 0xFFFF).value
    y = ctypes.c_int16(cpu.registers[1] & 0xFFFF).value
    if x == 0 and y == 0:
        cpu.registers[0] = 0
        return
    angle = math.atan2(y, x)
    # Convert to GBA fixed-point (0-0xFFFF for full circle)
    result = int(angle * (0x8000 / math.pi)) & 0xFFFF
    cpu.registers[0] = result


# ---------------------------------------------------------------------------
# SWI #0x0B — CpuSet
# ---------------------------------------------------------------------------
cdef void _swi_cpu_set(object cpu):
    """Copy or fill memory.

    r0 = source, r1 = dest, r2 = length/mode.
    Bit 24 of r2: 0 = copy, 1 = fill.
    Bit 26 of r2: 0 = 16-bit, 1 = 32-bit.
    Bits 0-20: word count.
    """
    cdef unsigned int src, dst, ctrl, count, val, i
    cdef bint is_fill, is_32bit

    src = cpu.registers[0]
    dst = cpu.registers[1]
    ctrl = cpu.registers[2]
    count = ctrl & 0x1FFFFF
    is_fill = (ctrl & (1 << 24)) != 0
    is_32bit = (ctrl & (1 << 26)) != 0
    mem = cpu.memory

    if is_32bit:
        if is_fill:
            val = mem.read32(src)
            for i in range(count):
                mem.write32(dst + i * 4, val)
        else:
            for i in range(count):
                val = mem.read32(src + i * 4)
                mem.write32(dst + i * 4, val)
    else:
        if is_fill:
            val = mem.read16(src)
            for i in range(count):
                mem.write16(dst + i * 2, val)
        else:
            for i in range(count):
                val = mem.read16(src + i * 2)
                mem.write16(dst + i * 2, val)


# ---------------------------------------------------------------------------
# SWI #0x0C — CpuFastSet
# ---------------------------------------------------------------------------
cdef void _swi_cpu_fast_set(object cpu):
    """Fast copy or fill memory (32-bit, 8-word aligned blocks).

    r0 = source, r1 = dest, r2 = length/mode.
    Bit 24 of r2: 0 = copy, 1 = fill.
    Bits 0-20: word count (should be multiple of 8).
    """
    cdef unsigned int src, dst, ctrl, count, val, i
    cdef bint is_fill

    src = cpu.registers[0]
    dst = cpu.registers[1]
    ctrl = cpu.registers[2]
    count = ctrl & 0x1FFFFF
    is_fill = (ctrl & (1 << 24)) != 0
    mem = cpu.memory

    # Round up to multiple of 8
    count = (count + 7) & ~7

    if is_fill:
        val = mem.read32(src)
        for i in range(count):
            mem.write32(dst + i * 4, val)
    else:
        for i in range(count):
            val = mem.read32(src + i * 4)
            mem.write32(dst + i * 4, val)


# ---------------------------------------------------------------------------
# SWI #0x0E — BgAffineSet
# ---------------------------------------------------------------------------
cdef void _swi_bg_affine_set(object cpu):
    """Calculate BG affine parameters. Simplified stub."""
    pass


# ---------------------------------------------------------------------------
# SWI #0x0F — ObjAffineSet
# ---------------------------------------------------------------------------
cdef void _swi_obj_affine_set(object cpu):
    """Calculate OBJ affine parameters.

    r0 = source (array of {s16 sx, s16 sy, u16 angle} entries)
    r1 = dest (pa/pb/pc/pd output)
    r2 = number of calculations
    r3 = offset between dest entries (2 for BG, 8 for OBJ)
    """
    import math
    import ctypes
    cdef unsigned int src, dst, num, offset, i, sx_raw, sy_raw, angle_raw
    cdef unsigned int pa, pb, pc, pd, base
    cdef double sx, sy, angle_d, cos_a, sin_a

    mem = cpu.memory
    src = cpu.registers[0]
    dst = cpu.registers[1]
    num = cpu.registers[2]
    offset = cpu.registers[3]

    for i in range(num):
        sx_raw = mem.read16(src + i * 8)
        sy_raw = mem.read16(src + i * 8 + 2)
        angle_raw = mem.read16(src + i * 8 + 4)

        sx = ctypes.c_int16(sx_raw).value / 256.0
        sy = ctypes.c_int16(sy_raw).value / 256.0
        angle_d = angle_raw / 65536.0 * 2 * math.pi

        cos_a = math.cos(angle_d)
        sin_a = math.sin(angle_d)

        pa = int(cos_a * sx * 256) & 0xFFFF
        pb = int(-sin_a * sx * 256) & 0xFFFF
        pc = int(sin_a * sy * 256) & 0xFFFF
        pd = int(cos_a * sy * 256) & 0xFFFF

        base = dst + i * offset
        mem.write16(base, pa)
        mem.write16(base + offset if offset > 2 else base + 2, pb)
        mem.write16(base + offset * 2 if offset > 2 else base + 4, pc)
        mem.write16(base + offset * 3 if offset > 2 else base + 6, pd)


# ---------------------------------------------------------------------------
# SWI #0x10 — BitUnPack
# ---------------------------------------------------------------------------
cdef void _swi_bit_unpack(object cpu):
    """Bit-level decompression. Stub — many ROMs don't use this."""
    pass


# ---------------------------------------------------------------------------
# SWI #0x11 — LZ77UnCompWram (8-bit writes)
# ---------------------------------------------------------------------------
cdef void _swi_lz77_uncomp_wram(object cpu):
    """LZ77 decompression to WRAM (8-bit writes)."""
    _lz77_decompress(cpu, use_16bit=False)


# ---------------------------------------------------------------------------
# SWI #0x12 — LZ77UnCompVram (16-bit writes)
# ---------------------------------------------------------------------------
cdef void _swi_lz77_uncomp_vram(object cpu):
    """LZ77 decompression to VRAM (16-bit writes)."""
    _lz77_decompress(cpu, use_16bit=True)


cdef void _lz77_decompress(object cpu, bint use_16bit):
    """Shared LZ77 decompression logic.

    LZ77 format (GBATEK "BIOS Decompression Functions"):
      Header (4 bytes): type/size — bits 4-7 = type (1=LZ77), bits 8-31 = decompressed size
      Data stream: flag bytes followed by 8 blocks each.
        Flag bit = 0: copy 1 literal byte
        Flag bit = 1: compressed reference (2 bytes) — length(4b) + offset(12b)
          length = upper nibble + 3 (range 3-18)
          offset = lower nibble:byte2 + 1 (backward reference distance)

    use_16bit: VRAM requires 16-bit writes (WRAM can use 8-bit)
    """
    cdef unsigned int src, dst, header, decompressed_size
    cdef unsigned int flags, b1, b2, length, offset_val, val
    cdef int bit
    cdef unsigned char byte_val

    mem = cpu.memory
    src = cpu.registers[0]
    dst = cpu.registers[1]

    header = mem.read32(src)
    decompressed_size = header >> 8
    src += 4

    buf = bytearray()
    while len(buf) < decompressed_size:
        flags = mem.read8(src)
        src += 1
        for bit in range(8):
            if len(buf) >= decompressed_size:
                break
            if flags & (0x80 >> bit):
                # Compressed block
                b1 = mem.read8(src)
                b2 = mem.read8(src + 1)
                src += 2
                length = ((b1 >> 4) & 0xF) + 3
                offset_val = ((b1 & 0xF) << 8) | b2
                offset_val += 1
                for _ in range(length):
                    if len(buf) >= decompressed_size:
                        break
                    byte_val = buf[-offset_val] if offset_val <= len(buf) else 0
                    buf.append(byte_val)
            else:
                # Uncompressed byte
                buf.append(mem.read8(src))
                src += 1

    # Write decompressed data
    if use_16bit:
        for i in range(0, len(buf) - 1, 2):
            val = buf[i] | (buf[i + 1] << 8)
            mem.write16(dst + i, val)
    else:
        for i, byte_val in enumerate(buf):
            mem.write8(dst + i, byte_val)


# ---------------------------------------------------------------------------
# SWI Table
# ---------------------------------------------------------------------------
_SWI_TABLE = {
    0x00: _swi_soft_reset,
    0x01: _swi_register_ram_reset,
    0x02: _swi_halt,
    0x04: _swi_intr_wait,
    0x05: _swi_vblank_intr_wait,
    0x06: _swi_div,
    0x07: _swi_div_arm,
    0x08: _swi_sqrt,
    0x09: _swi_arctan,
    0x0A: _swi_arctan2,
    0x0B: _swi_cpu_set,
    0x0C: _swi_cpu_fast_set,
    0x0E: _swi_bg_affine_set,
    0x0F: _swi_obj_affine_set,
    0x11: _swi_lz77_uncomp_wram,
    0x12: _swi_lz77_uncomp_vram,
}
