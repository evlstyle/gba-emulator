"""GBA DMA controller — 4 channels with configurable transfer modes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .constants import (
    IRQ_DMA0,
)

if TYPE_CHECKING:
    from .io_registers import IoRegisters
    from .memory import Memory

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


class _DMAChannel:
    __slots__ = (
        'sad', 'dad', 'count', 'control',
        'internal_sad', 'internal_dad', 'internal_count',
        'enabled',
    )

    def __init__(self) -> None:
        self.sad: int = 0
        self.dad: int = 0
        self.count: int = 0
        self.control: int = 0
        # Latched (internal) values used during transfers
        self.internal_sad: int = 0
        self.internal_dad: int = 0
        self.internal_count: int = 0
        self.enabled: bool = False


class DMA:
    """Four-channel DMA controller."""

    def __init__(self) -> None:
        self.channels = [_DMAChannel() for _ in range(4)]
        self.memory: Memory | None = None
        self.io: IoRegisters | None = None

    # -- Control register write ------------------------------------------------

    def write_control(self, channel: int, value: int, old_value: int) -> None:
        """Called when a DMA channel's CNT_H is written."""
        ch = self.channels[channel]
        ch.control = value
        old_enable = (old_value >> 15) & 1
        new_enable = (value >> 15) & 1

        if new_enable and not old_enable:
            # 0→1 transition: latch registers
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

    def check_and_run(self, trigger: str) -> None:
        """Run any enabled channels whose start timing matches *trigger*."""
        timing = _TRIGGER_MAP.get(trigger)
        if timing is None:
            return
        for ch_idx in range(4):
            ch = self.channels[ch_idx]
            if ch.enabled and self._start_timing(ch_idx) == timing:
                self._run_channel(ch_idx)

    # -- Helpers ---------------------------------------------------------------

    def _start_timing(self, channel: int) -> int:
        return (self.channels[channel].control >> 12) & 3

    @staticmethod
    def _addr_step(mode: int, unit_size: int) -> int:
        """Return address delta for a single transfer unit."""
        if mode == 0 or mode == 3:  # increment (3 = increment/reload for dest)
            return unit_size
        if mode == 1:
            return -unit_size
        return 0  # fixed

    def _run_channel(self, channel: int) -> None:
        if self.memory is None:
            return

        ch = self.channels[channel]
        ctrl = ch.control
        word32 = bool(ctrl & (1 << 10))
        unit_size = 4 if word32 else 2

        dest_mode = (ctrl >> 5) & 3
        src_mode = (ctrl >> 7) & 3
        repeat = bool(ctrl & (1 << 9))
        irq = bool(ctrl & (1 << 14))

        src = ch.internal_sad
        dst = ch.internal_dad
        count = ch.internal_count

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

        if irq and self.io is not None:
            self.io.request_interrupt(_IRQ_FLAGS[channel])
