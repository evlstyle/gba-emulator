from gba.io_registers cimport IoRegisters

cdef class Memory:
    cdef public bytearray bios, ewram, iwram, palette, vram, oam, sram, rom
    cdef public IoRegisters io

    cdef tuple _region(self, unsigned int addr)
    cpdef unsigned int read8(self, unsigned int addr)
    cpdef unsigned int read16(self, unsigned int addr)
    cpdef unsigned int read32(self, unsigned int addr)
    cpdef write8(self, unsigned int addr, unsigned int val)
    cpdef write16(self, unsigned int addr, unsigned int val)
    cpdef write32(self, unsigned int addr, unsigned int val)
    cpdef unsigned int read_byte(self, unsigned int addr)
    cpdef unsigned int read_halfword(self, unsigned int addr)
    cpdef unsigned int read_word(self, unsigned int addr)
    cpdef write_byte(self, unsigned int addr, unsigned int val)
    cpdef write_halfword(self, unsigned int addr, unsigned int val)
    cpdef write_word(self, unsigned int addr, unsigned int val)
