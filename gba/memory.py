"""GBA memory bus — routes reads/writes to the correct memory region."""

from __future__ import annotations

from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from .io_registers import IoRegisters


class Memory:
    """Address-space router for the GBA's memory map."""

    def __init__(self) -> None:
        self.bios = bytearray(BIOS_SIZE)
        self.ewram = bytearray(EWRAM_SIZE)
        self.iwram = bytearray(IWRAM_SIZE)
        self.palette = bytearray(PALETTE_SIZE)
        self.vram = bytearray(VRAM_SIZE)
        self.oam = bytearray(OAM_SIZE)
        self.sram = bytearray(SRAM_SIZE)
        self.rom = bytearray()
        self.io: IoRegisters | None = None

    # -- ROM / BIOS loading ---------------------------------------------------

    def load_rom(self, data: bytes) -> None:
        self.rom = bytearray(data)

    def load_bios(self, data: bytes) -> None:
        self.bios[:len(data)] = data

    # -- Region routing -------------------------------------------------------

    def _region(self, addr: int) -> tuple[bytearray | None, int]:
        """Return (backing store, offset) for *addr*.

        For the I/O region the caller must use the io object directly.
        Returns (None, offset) for I/O so the caller can detect it.
        """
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
            # VRAM is 96 KB; addresses 0x10000-0x17FFF mirror 0x08000-0x0FFFF
            if offset >= VRAM_SIZE:
                offset -= 0x8000
            return self.vram, offset
        if page == 0x07:
            return self.oam, addr & (OAM_SIZE - 1)
        if 0x08 <= page <= 0x0D:
            rom_len = len(self.rom)
            if rom_len == 0:
                return None, -1  # no ROM loaded
            return self.rom, (addr & 0x01FFFFFF) % rom_len
        if page == 0x0E or page == 0x0F:
            return self.sram, addr & (SRAM_SIZE - 1)
        return None, -1  # unmapped

    # -- Reads ----------------------------------------------------------------

    def read8(self, addr: int) -> int:
        page = (addr >> 24) & 0xFF
        if page == 0x04 and self.io is not None:
            return self.io.read8(addr & (IO_SIZE - 1))
        region, offset = self._region(addr)
        if region is None or offset < 0:
            return 0
        return region[offset]

    def read16(self, addr: int) -> int:
        addr &= ~1  # force half-word alignment
        page = (addr >> 24) & 0xFF
        if page == 0x04 and self.io is not None:
            return self.io.read16(addr & (IO_SIZE - 1))
        region, offset = self._region(addr)
        if region is None or offset < 0:
            return 0
        return int.from_bytes(region[offset:offset + 2], byteorder='little')

    def read32(self, addr: int) -> int:
        addr &= ~3  # force word alignment
        page = (addr >> 24) & 0xFF
        if page == 0x04 and self.io is not None:
            return self.io.read32(addr & (IO_SIZE - 1))
        region, offset = self._region(addr)
        if region is None or offset < 0:
            return 0
        return int.from_bytes(region[offset:offset + 4], byteorder='little')

    # -- Writes ---------------------------------------------------------------

    def write8(self, addr: int, val: int) -> None:
        val &= 0xFF
        page = (addr >> 24) & 0xFF
        if page == 0x04 and self.io is not None:
            self.io.write8(addr & (IO_SIZE - 1), val)
            return
        region, offset = self._region(addr)
        if region is None or offset < 0:
            return
        # ROM is read-only
        if 0x08 <= page <= 0x0D:
            return
        region[offset] = val

    def write16(self, addr: int, val: int) -> None:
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
        region[offset:offset + 2] = val.to_bytes(2, byteorder='little')

    def write32(self, addr: int, val: int) -> None:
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
        region[offset:offset + 4] = val.to_bytes(4, byteorder='little')

    # Aliases used by CPU/ARM/Thumb decoders
    read_byte = read8
    read_halfword = read16
    read_word = read32
    write_byte = write8
    write_halfword = write16
    write_word = write32
