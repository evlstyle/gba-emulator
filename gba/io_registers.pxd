cdef class IoRegisters:
    cdef public bytearray data
    cdef public object dma
    cdef public object timers
    cdef public bint halted

    cdef unsigned int _read_raw16(self, unsigned int offset)
    cdef _write_raw16(self, unsigned int offset, unsigned int val)
    cdef _write_raw32(self, unsigned int offset, unsigned int val)
    cpdef request_interrupt(self, unsigned int flag)
    cpdef unsigned int read8(self, unsigned int offset)
    cpdef unsigned int read16(self, unsigned int offset)
    cpdef unsigned int read32(self, unsigned int offset)
    cpdef write8(self, unsigned int offset, unsigned int val)
    cpdef write16(self, unsigned int offset, unsigned int val)
    cpdef write32(self, unsigned int offset, unsigned int val)
    cpdef unsigned int read_byte(self, unsigned int offset)
    cpdef unsigned int read_halfword(self, unsigned int offset)
    cpdef unsigned int read_word(self, unsigned int offset)
    cpdef write_byte(self, unsigned int offset, unsigned int val)
    cpdef write_halfword(self, unsigned int offset, unsigned int val)
    cpdef write_word(self, unsigned int offset, unsigned int val)
