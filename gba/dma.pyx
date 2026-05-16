# cython: boundscheck=False, wraparound=False, cdivision=True
"""GBA DMA controller — 4 channels with configurable transfer modes."""

cimport cython

from .constants import (
    IRQ_DMA0,
)

_TIMING_IMMEDIATE = 0
_TIMING_VBLANK = 1
_TIMING_HBLANK = 2
_TIMING_SPECIAL = 3

_TRIGGER_MAP = {
    'immediate': _TIMING_IMMEDIATE,
    'vblank': _TIMING_VBLANK,
    'hblank': _TIMING_HBLANK,
    'special': _TIMING_SPECIAL,
}

_IRQ_FLAGS = [IRQ_DMA0, IRQ_DMA0 << 1, IRQ_DMA0 << 2, IRQ_DMA0 << 3]

# Max word counts per channel (channels 0-2: 14-bit, channel 3: 16-bit)
_MAX_COUNTS = [0x4000, 0x4000, 0x4000, 0x10000]


cdef class _DMAChannel:
    cdef public unsigned int sad, dad, count, control
    cdef public unsigned int internal_sad, internal_dad, internal_count
    cdef public bint enabled

    def __init__(self):
        self.sad = 0
        self.dad = 0
        self.count = 0
        self.control = 0
        # Latched (internal) values used during transfers
        self.internal_sad = 0
        self.internal_dad = 0
        self.internal_count = 0
        self.enabled = False


cdef class DMA:
    """Four-channel DMA controller."""
    cdef public list channels
    cdef public object memory
    cdef public object io

    def __init__(self):
        self.channels = [_DMAChannel() for _ in range(4)]
        self.memory = None
        self.io = None

    # -- Control register write ------------------------------------------------

    cpdef write_control(self, int channel, unsigned int value, unsigned int old_value):
        """Called when a DMA channel's CNT_H is written."""
        cdef unsigned int old_enable, new_enable
        cdef unsigned int base_offset

        ch = self.channels[channel]
        ch.control = value
        old_enable = (old_value >> 15) & 1
        new_enable = (value >> 15) & 1

        if new_enable and not old_enable:
            # 0→1 transition: read SAD/DAD/CNT_L from IO registers
            base_offset = 0x0B0 + channel * 12
            if self.memory is not None:
                ch.sad = self.memory.read32(0x04000000 + base_offset)
                ch.dad = self.memory.read32(0x04000000 + base_offset + 4)
                ch.count = self.memory.read16(0x04000000 + base_offset + 8)

            # Latch registers
            ch.internal_sad = ch.sad
            ch.internal_dad = ch.dad
            ch.internal_count = ch.count if ch.count != 0 else _MAX_COUNTS[channel]
            ch.enabled = True
            # If start timing is immediate, run now
            if self._start_timing(channel) == _TIMING_IMMEDIATE:
                self._run_channel(channel)
        elif not new_enable:
            ch.enabled = False

    # -- Trigger interface -----------------------------------------------------

    cpdef check_and_run(self, str trigger):
        """Run any enabled channels whose start timing matches *trigger*."""
        cdef int ch_idx, timing_val

        timing = _TRIGGER_MAP.get(trigger)
        if timing is None:
            return
        timing_val = timing
        for ch_idx in range(4):
            ch = self.channels[ch_idx]
            if ch.enabled and self._start_timing(ch_idx) == timing_val:
                self._run_channel(ch_idx)

    # -- Helpers ---------------------------------------------------------------

    cdef int _start_timing(self, int channel):
        return (self.channels[channel].control >> 12) & 3

    cdef int _addr_step(self, int mode, int unit_size):
        """Return address delta for a single transfer unit."""
        if mode == 0 or mode == 3:  # increment (3 = increment/reload for dest)
            return unit_size
        if mode == 1:
            return -unit_size
        return 0  # fixed

    cdef void _run_channel(self, int channel):
        cdef unsigned int ctrl, unit_size, dest_mode, src_mode
        cdef unsigned int src, dst, count, val
        cdef int src_step, dst_step
        cdef bint word32, repeat, irq, is_sound_fifo
        cdef unsigned int cnt_h_offset

        if self.memory is None:
            return

        ch = self.channels[channel]
        ctrl = ch.control
        word32 = (ctrl & (1 << 10)) != 0
        unit_size = 4 if word32 else 2

        dest_mode = (ctrl >> 5) & 3
        src_mode = (ctrl >> 7) & 3
        repeat = (ctrl & (1 << 9)) != 0
        irq = (ctrl & (1 << 14)) != 0

        src = ch.internal_sad
        dst = ch.internal_dad
        count = ch.internal_count

        # Sound FIFO DMA: channels 1/2 with special timing to FIFO addresses
        # Hardware forces 32-bit transfers, count=4, destination fixed
        is_sound_fifo = (
            (channel == 1 or channel == 2) and
            ((ctrl >> 12) & 3) == 3 and
            (dst == 0x040000A0 or dst == 0x040000A4)
        )
        if is_sound_fifo:
            word32 = True
            unit_size = 4
            count = 4
            dest_mode = 2  # fixed

        src_step = self._addr_step(src_mode, unit_size)
        dst_step = self._addr_step(dest_mode, unit_size)

        mem = self.memory
        for _ in range(count):
            if word32:
                val = mem.read32(src)
                mem.write32(dst, val)
            else:
                val = mem.read16(src)
                mem.write16(dst, val)
            src += src_step
            dst += dst_step

        # Update latched addresses
        ch.internal_sad = src
        ch.internal_dad = dst

        if repeat:
            # Reload count; reload dest if dest mode == 3 (increment/reload)
            ch.internal_count = ch.count if ch.count != 0 else _MAX_COUNTS[channel]
            if dest_mode == 3:
                ch.internal_dad = ch.dad
        else:
            ch.enabled = False
            ch.control &= ~(1 << 15)
            # Clear enable bit in IO memory so next write detects 0→1 transition
            if self.memory is not None:
                cnt_h_offset = 0x0B0 + channel * 12 + 10
                self.memory.io_write_raw16(cnt_h_offset,
                                           ch.control & 0xFFFF)

        if irq and self.io is not None:
            self.io.request_interrupt(_IRQ_FLAGS[channel])
