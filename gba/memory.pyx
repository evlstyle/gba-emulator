# cython: boundscheck=False, wraparound=False, cdivision=True
"""GBA memory bus — routes reads/writes to the correct memory region."""

cimport cython

from .constants import (
    BIOS_SIZE,
    EWRAM_SIZE,
    IO_SIZE,
    IWRAM_SIZE,
    OAM_SIZE,
    PALETTE_SIZE,
    SRAM_SIZE,
    VRAM_SIZE,
)


cdef class Memory:
    """Address-space router for the GBA's memory map."""

    cdef public bytearray bios, ewram, iwram, palette, vram, oam, sram, rom
    cdef public object io

    def __init__(self):
        self.bios = bytearray(BIOS_SIZE)
        self.ewram = bytearray(EWRAM_SIZE)
        self.iwram = bytearray(IWRAM_SIZE)
        self.palette = bytearray(PALETTE_SIZE)
        self.vram = bytearray(VRAM_SIZE)
        self.oam = bytearray(OAM_SIZE)
        self.sram = bytearray(SRAM_SIZE)
        self.rom = bytearray()
        self.io = None

    def load_rom(self, data):
        self.rom = bytearray(data)

    def load_bios(self, data):
        self.bios[:len(data)] = data

    cdef tuple _region(self, unsigned int addr):
        cdef unsigned int page, offset, rom_len
        page = (addr >> 24) & 0xFF
        if page == 0x00:
            return self.bios, addr & (BIOS_SIZE - 1)
        if page == 0x02:
            return self.ewram, addr & (EWRAM_SIZE - 1)
        if page == 0x03:
            return self.iwram, addr & (IWRAM_SIZE - 1)
        if page == 0x04:
            return None, addr & (IO_SIZE - 1)
        if page == 0x05:
            return self.palette, addr & (PALETTE_SIZE - 1)
        if page == 0x06:
            offset = addr & 0x1FFFF
            if offset >= VRAM_SIZE:
                offset -= 0x8000
            return self.vram, offset
        if page == 0x07:
            return self.oam, addr & (OAM_SIZE - 1)
        if 0x08 <= page <= 0x0D:
            rom_len = <unsigned int>len(self.rom)
            if rom_len == 0:
                return None, -1
            return self.rom, (addr & 0x01FFFFFF) % rom_len
        if page == 0x0E or page == 0x0F:
            return self.sram, addr & (SRAM_SIZE - 1)
        return None, -1

    cpdef unsigned int read8(self, unsigned int addr):
        cdef unsigned int page, offset
        page = (addr >> 24) & 0xFF
        if page == 0x04 and self.io is not None:
            return self.io.read8(addr & (IO_SIZE - 1))
        region, offset = self._region(addr)
        if region is None or offset < 0:
            return 0
        return region[offset]

    cpdef unsigned int read16(self, unsigned int addr):
        cdef unsigned int page, offset
        addr &= ~1
        page = (addr >> 24) & 0xFF
        if page == 0x04 and self.io is not None:
            return self.io.read16(addr & (IO_SIZE - 1))
        region, offset = self._region(addr)
        if region is None or offset < 0:
            return 0
        return region[offset] | (region[offset + 1] << 8)

    cpdef unsigned int read32(self, unsigned int addr):
        cdef unsigned int page, offset
        addr &= ~3
        page = (addr >> 24) & 0xFF
        if page == 0x04 and self.io is not None:
            return self.io.read32(addr & (IO_SIZE - 1))
        region, offset = self._region(addr)
        if region is None or offset < 0:
            return 0
        return (region[offset]
                | (region[offset + 1] << 8)
                | (region[offset + 2] << 16)
                | (region[offset + 3] << 24))

    cpdef write8(self, unsigned int addr, unsigned int val):
        cdef unsigned int page, offset
        val &= 0xFF
        page = (addr >> 24) & 0xFF
        if page == 0x04 and self.io is not None:
            self.io.write8(addr & (IO_SIZE - 1), val)
            return
        region, offset = self._region(addr)
        if region is None or offset < 0:
            return
        if 0x08 <= page <= 0x0D:
            return
        region[offset] = val

    cpdef write16(self, unsigned int addr, unsigned int val):
        cdef unsigned int page, offset
        addr &= ~1
        val &= 0xFFFF
        page = (addr >> 24) & 0xFF
        if page == 0x04 and self.io is not None:
            self.io.write16(addr & (IO_SIZE - 1), val)
            return
        region, offset = self._region(addr)
        if region is None or offset < 0:
            return
        if 0x08 <= page <= 0x0D:
            return
        region[offset] = val & 0xFF
        region[offset + 1] = (val >> 8) & 0xFF

    cpdef write32(self, unsigned int addr, unsigned int val):
        cdef unsigned int page, offset
        addr &= ~3
        val &= 0xFFFFFFFF
        page = (addr >> 24) & 0xFF
        if page == 0x04 and self.io is not None:
            self.io.write32(addr & (IO_SIZE - 1), val)
            return
        region, offset = self._region(addr)
        if region is None or offset < 0:
            return
        if 0x08 <= page <= 0x0D:
            return
        region[offset] = val & 0xFF
        region[offset + 1] = (val >> 8) & 0xFF
        region[offset + 2] = (val >> 16) & 0xFF
        region[offset + 3] = (val >> 24) & 0xFF

    cpdef unsigned int read_byte(self, unsigned int addr):
        return self.read8(addr)

    cpdef unsigned int read_halfword(self, unsigned int addr):
        return self.read16(addr)

    cpdef unsigned int read_word(self, unsigned int addr):
        return self.read32(addr)

    cpdef write_byte(self, unsigned int addr, unsigned int val):
        self.write8(addr, val)

    cpdef write_halfword(self, unsigned int addr, unsigned int val):
        self.write16(addr, val)

    cpdef write_word(self, unsigned int addr, unsigned int val):
        self.write32(addr, val)
