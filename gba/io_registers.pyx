# cython: boundscheck=False, wraparound=False, cdivision=True
"""GBA I/O register layer — intercepts reads/writes to 0x04000000-0x040003FF."""

cimport cython

from .constants import (
    DMA0CNT_H, DMA0SAD, DISPCNT, DISPSTAT, HALTCNT, IE, IME,
    IO_BASE, IO_SIZE, KEYINPUT, TM0CNT_H, TM0CNT_L, VCOUNT,
)
# IF is a Cython keyword — import via getattr
import gba.constants as _c
IF_REG = getattr(_c, 'IF')
del _c

_OFF_DISPCNT = DISPCNT - IO_BASE
_OFF_DISPSTAT = DISPSTAT - IO_BASE
_OFF_VCOUNT = VCOUNT - IO_BASE
_OFF_KEYINPUT = KEYINPUT - IO_BASE
_OFF_IME = IME - IO_BASE
_OFF_IE = IE - IO_BASE
_OFF_IF = IF_REG - IO_BASE
_OFF_HALTCNT = HALTCNT - IO_BASE
_OFF_DMA0SAD = DMA0SAD - IO_BASE
_OFF_DMA_END = DMA0CNT_H - IO_BASE + 2
_DMA_BLOCK_SIZE = 12
_OFF_TM0CNT_L = TM0CNT_L - IO_BASE
_OFF_TM0CNT_H = TM0CNT_H - IO_BASE


cdef class IoRegisters:

    cdef public bytearray data
    cdef public object dma
    cdef public object timers
    cdef public bint halted

    def __init__(self):
        self.data = bytearray(IO_SIZE)
        self.dma = None
        self.timers = None
        self.halted = False
        self._write_raw16(_OFF_KEYINPUT, 0x03FF)

    cdef unsigned int _read_raw16(self, unsigned int offset):
        return self.data[offset] | (self.data[offset + 1] << 8)

    cdef _write_raw16(self, unsigned int offset, unsigned int val):
        val &= 0xFFFF
        self.data[offset] = val & 0xFF
        self.data[offset + 1] = (val >> 8) & 0xFF

    cdef _write_raw32(self, unsigned int offset, unsigned int val):
        val &= 0xFFFFFFFF
        self.data[offset] = val & 0xFF
        self.data[offset + 1] = (val >> 8) & 0xFF
        self.data[offset + 2] = (val >> 16) & 0xFF
        self.data[offset + 3] = (val >> 24) & 0xFF

    @property
    def dispcnt(self):
        return self._read_raw16(_OFF_DISPCNT)
    @dispcnt.setter
    def dispcnt(self, val):
        self._write_raw16(_OFF_DISPCNT, val)

    @property
    def dispstat(self):
        return self._read_raw16(_OFF_DISPSTAT)
    @dispstat.setter
    def dispstat(self, val):
        self._write_raw16(_OFF_DISPSTAT, val)

    @property
    def vcount(self):
        return self._read_raw16(_OFF_VCOUNT)
    @vcount.setter
    def vcount(self, val):
        self._write_raw16(_OFF_VCOUNT, val)

    @property
    def keyinput(self):
        return self._read_raw16(_OFF_KEYINPUT)
    @keyinput.setter
    def keyinput(self, val):
        self._write_raw16(_OFF_KEYINPUT, val)

    @property
    def ime(self):
        return self._read_raw16(_OFF_IME)
    @ime.setter
    def ime(self, val):
        self._write_raw16(_OFF_IME, val)

    @property
    def ie(self):
        return self._read_raw16(_OFF_IE)
    @ie.setter
    def ie(self, val):
        self._write_raw16(_OFF_IE, val)

    @property
    def if_(self):
        return self._read_raw16(_OFF_IF)
    @if_.setter
    def if_(self, val):
        self._write_raw16(_OFF_IF, val)

    cpdef request_interrupt(self, unsigned int flag):
        cdef unsigned int current
        current = self._read_raw16(_OFF_IF)
        self._write_raw16(_OFF_IF, current | flag)

    cpdef unsigned int read8(self, unsigned int offset):
        if offset >= IO_SIZE:
            return 0
        return self.data[offset]

    cpdef unsigned int read16(self, unsigned int offset):
        offset &= ~1
        if offset + 2 > IO_SIZE:
            return 0
        return self.data[offset] | (self.data[offset + 1] << 8)

    cpdef unsigned int read32(self, unsigned int offset):
        offset &= ~3
        if offset + 4 > IO_SIZE:
            return 0
        return (self.data[offset]
                | (self.data[offset + 1] << 8)
                | (self.data[offset + 2] << 16)
                | (self.data[offset + 3] << 24))

    cpdef write8(self, unsigned int offset, unsigned int val):
        if offset >= IO_SIZE:
            return
        val &= 0xFF
        if offset == _OFF_HALTCNT:
            self.data[offset] = val
            self.halted = True
            return
        self.data[offset] = val

    cpdef write16(self, unsigned int offset, unsigned int val):
        cdef unsigned int current, channel_byte, channel, reg_offset, diff, timer_id, old
        offset &= ~1
        if offset + 2 > IO_SIZE:
            return
        val &= 0xFFFF
        if offset == _OFF_IF:
            current = self._read_raw16(_OFF_IF)
            self._write_raw16(_OFF_IF, current & ~val)
            return
        if _OFF_DMA0SAD <= offset < _OFF_DMA_END and self.dma is not None:
            channel_byte = offset - _OFF_DMA0SAD
            channel = channel_byte // _DMA_BLOCK_SIZE
            reg_offset = channel_byte % _DMA_BLOCK_SIZE
            if reg_offset == 10:
                old = self._read_raw16(offset)
                self._write_raw16(offset, val)
                self.dma.write_control(channel, val, old)
                return
        if _OFF_TM0CNT_H <= offset <= _OFF_TM0CNT_H + 12 and self.timers is not None:
            diff = offset - _OFF_TM0CNT_H
            if diff % 4 == 0:
                timer_id = diff // 4
                old = self._read_raw16(offset)
                self._write_raw16(offset, val)
                self.timers.write_control(timer_id, val, old)
                return
        if _OFF_TM0CNT_L <= offset <= _OFF_TM0CNT_L + 12 and self.timers is not None:
            diff = offset - _OFF_TM0CNT_L
            if diff % 4 == 0:
                timer_id = diff // 4
                self._write_raw16(offset, val)
                self.timers.write_reload(timer_id, val)
                return
        self._write_raw16(offset, val)

    cpdef write32(self, unsigned int offset, unsigned int val):
        offset &= ~3
        if offset + 4 > IO_SIZE:
            return
        self.write16(offset, val & 0xFFFF)
        self.write16(offset + 2, (val >> 16) & 0xFFFF)

    cpdef unsigned int read_byte(self, unsigned int offset):
        return self.read8(offset)

    cpdef unsigned int read_halfword(self, unsigned int offset):
        return self.read16(offset)

    cpdef unsigned int read_word(self, unsigned int offset):
        return self.read32(offset)

    cpdef write_byte(self, unsigned int offset, unsigned int val):
        self.write8(offset, val)

    cpdef write_halfword(self, unsigned int offset, unsigned int val):
        self.write16(offset, val)

    cpdef write_word(self, unsigned int offset, unsigned int val):
        self.write32(offset, val)
