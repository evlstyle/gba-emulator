"""GBA I/O register layer — intercepts reads/writes to 0x04000000-0x040003FF."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .constants import (
    DMA0CNT_H,
    DMA0SAD,
    DISPCNT,
    DISPSTAT,
    HALTCNT,
    IE,
    IF,
    IME,
    IO_BASE,
    IO_SIZE,
    KEYINPUT,
    TM0CNT_H,
    TM0CNT_L,
    VCOUNT,
)

if TYPE_CHECKING:
    from .dma import DMA
    from .timers import Timers


# Offsets relative to IO_BASE
_OFF_DISPCNT = DISPCNT - IO_BASE
_OFF_DISPSTAT = DISPSTAT - IO_BASE
_OFF_VCOUNT = VCOUNT - IO_BASE
_OFF_KEYINPUT = KEYINPUT - IO_BASE
_OFF_IME = IME - IO_BASE
_OFF_IE = IE - IO_BASE
_OFF_IF = IF - IO_BASE
_OFF_HALTCNT = HALTCNT - IO_BASE

_OFF_DMA0SAD = DMA0SAD - IO_BASE     # 0xB0
_OFF_DMA_END = DMA0CNT_H - IO_BASE + 2  # past last DMA byte (0xE0)
_DMA_BLOCK_SIZE = 12  # bytes per DMA channel (SAD 4 + DAD 4 + CNT_L 2 + CNT_H 2)

_OFF_TM0CNT_L = TM0CNT_L - IO_BASE  # 0x100
_OFF_TM0CNT_H = TM0CNT_H - IO_BASE  # 0x102


class IoRegisters:
    """Manages the 1 KB I/O register space."""

    def __init__(self) -> None:
        self.data = bytearray(IO_SIZE)
        self.dma: DMA | None = None
        self.timers: Timers | None = None
        self.halted: bool = False

        # Default KEYINPUT to all-released (all bits high)
        self._write_raw16(_OFF_KEYINPUT, 0x03FF)

    # -- Raw helpers (bypass side-effects) ------------------------------------

    def _read_raw16(self, offset: int) -> int:
        return int.from_bytes(self.data[offset:offset + 2], byteorder='little')

    def _write_raw16(self, offset: int, val: int) -> None:
        self.data[offset:offset + 2] = (val & 0xFFFF).to_bytes(2, byteorder='little')

    def _write_raw32(self, offset: int, val: int) -> None:
        self.data[offset:offset + 4] = (val & 0xFFFFFFFF).to_bytes(4, byteorder='little')

    # -- Public properties for common registers --------------------------------

    @property
    def dispcnt(self) -> int:
        return self._read_raw16(_OFF_DISPCNT)

    @dispcnt.setter
    def dispcnt(self, val: int) -> None:
        self._write_raw16(_OFF_DISPCNT, val)

    @property
    def dispstat(self) -> int:
        return self._read_raw16(_OFF_DISPSTAT)

    @dispstat.setter
    def dispstat(self, val: int) -> None:
        self._write_raw16(_OFF_DISPSTAT, val)

    @property
    def vcount(self) -> int:
        return self._read_raw16(_OFF_VCOUNT)

    @vcount.setter
    def vcount(self, val: int) -> None:
        self._write_raw16(_OFF_VCOUNT, val)

    @property
    def keyinput(self) -> int:
        return self._read_raw16(_OFF_KEYINPUT)

    @keyinput.setter
    def keyinput(self, val: int) -> None:
        self._write_raw16(_OFF_KEYINPUT, val)

    @property
    def ime(self) -> int:
        return self._read_raw16(_OFF_IME)

    @ime.setter
    def ime(self, val: int) -> None:
        self._write_raw16(_OFF_IME, val)

    @property
    def ie(self) -> int:
        return self._read_raw16(_OFF_IE)

    @ie.setter
    def ie(self, val: int) -> None:
        self._write_raw16(_OFF_IE, val)

    @property
    def if_(self) -> int:
        return self._read_raw16(_OFF_IF)

    @if_.setter
    def if_(self, val: int) -> None:
        self._write_raw16(_OFF_IF, val)

    # -- Interrupt request helper ----------------------------------------------

    def request_interrupt(self, flag: int) -> None:
        """Set the given IRQ bit(s) in IF."""
        self.if_ = self.if_ | flag

    # -- Read interface --------------------------------------------------------

    def read8(self, offset: int) -> int:
        if offset >= IO_SIZE:
            return 0
        return self.data[offset]

    def read16(self, offset: int) -> int:
        offset &= ~1
        if offset + 2 > IO_SIZE:
            return 0
        return int.from_bytes(self.data[offset:offset + 2], byteorder='little')

    def read32(self, offset: int) -> int:
        offset &= ~3
        if offset + 4 > IO_SIZE:
            return 0
        return int.from_bytes(self.data[offset:offset + 4], byteorder='little')

    # -- Write interface (with side-effects) -----------------------------------

    def write8(self, offset: int, val: int) -> None:
        if offset >= IO_SIZE:
            return
        val &= 0xFF

        # HALTCNT is byte-accessible
        if offset == _OFF_HALTCNT:
            self.data[offset] = val
            self.halted = True
            return

        self.data[offset] = val

    def write16(self, offset: int, val: int) -> None:
        offset &= ~1
        if offset + 2 > IO_SIZE:
            return
        val &= 0xFFFF

        # IF: writing 1-bits *clears* them (acknowledge)
        if offset == _OFF_IF:
            current = self._read_raw16(_OFF_IF)
            self._write_raw16(_OFF_IF, current & ~val)
            return

        # DMA control high registers
        if _OFF_DMA0SAD <= offset < _OFF_DMA_END and self.dma is not None:
            channel_byte = offset - _OFF_DMA0SAD
            channel = channel_byte // _DMA_BLOCK_SIZE
            reg_offset = channel_byte % _DMA_BLOCK_SIZE
            # CNT_H is at byte 10 within the 12-byte block
            if reg_offset == 10:
                old = self._read_raw16(offset)
                self._write_raw16(offset, val)
                self.dma.write_control(channel, val, old)
                return

        # Timer control high registers (offsets 0x102, 0x106, 0x10A, 0x10E)
        if _OFF_TM0CNT_H <= offset <= _OFF_TM0CNT_H + 12 and self.timers is not None:
            diff = offset - _OFF_TM0CNT_H
            if diff % 4 == 0:
                timer_id = diff // 4
                old = self._read_raw16(offset)
                self._write_raw16(offset, val)
                self.timers.write_control(timer_id, val, old)
                return

        # Timer reload registers (CNT_L)
        if _OFF_TM0CNT_L <= offset <= _OFF_TM0CNT_L + 12 and self.timers is not None:
            diff = offset - _OFF_TM0CNT_L
            if diff % 4 == 0:
                timer_id = diff // 4
                self._write_raw16(offset, val)
                self.timers.write_reload(timer_id, val)
                return

        self._write_raw16(offset, val)

    def write32(self, offset: int, val: int) -> None:
        offset &= ~3
        if offset + 4 > IO_SIZE:
            return
        # Split into two 16-bit writes to reuse side-effect logic
        self.write16(offset, val & 0xFFFF)
        self.write16(offset + 2, (val >> 16) & 0xFFFF)

    # Aliases used by CPU for interrupt checks
    read_byte = read8
    read_halfword = read16
    read_word = read32
    write_byte = write8
    write_halfword = write16
    write_word = write32
