"""Main emulator orchestration.

Creates every hardware component, wires them together, and drives the
per-frame tick loop:  CPU → Timers → PPU → Input → Interrupts.
"""

from gba.core_wrapper import CMemory, CCPU
from gba.ppu import PPU
from gba.dma import DMA
from gba.timers import Timers
from gba.input import Input
from gba.apu import APU

# Offset of KEYINPUT inside the I/O register block
_KEYINPUT_OFFSET: int = 0x130


class Emulator:
    """Top-level emulator that owns and connects all GBA sub-systems."""

    def __init__(self) -> None:
        # C-backed memory and CPU
        self.memory = CMemory()
        self.cpu = CCPU(self.memory)

        # Cython peripherals
        self.ppu = PPU(self.memory)
        self.dma = DMA()
        self.timers = Timers()
        self.input = Input()
        self.apu = APU()

        # Wire DMA/Timers into CMemory's IO callback
        self.memory.dma = self.dma
        self.memory.timers = self.timers
        self.memory.apu = self.apu

        # DMA needs memory access for transfers and IO for IRQs
        self.dma.memory = self.memory
        self.dma.io = self.memory  # CMemory has request_interrupt()
        self.ppu.dma = self.dma
        self.timers.io = self.memory  # CMemory has request_interrupt()
        self.timers.apu = self.apu

        # APU needs memory for reading sound control registers
        self.apu.memory = self.memory
        self.apu.dma = self.dma

        # Frame skip: 0 = no skip, N = render every Nth frame
        self.frame_skip = 0
        self._frame_count = 0

    # ------------------------------------------------------------------
    # ROM / BIOS loading
    # ------------------------------------------------------------------

    def load_rom(self, rom_path: str) -> None:
        """Read a .gba ROM file and install it into the memory map."""
        with open(rom_path, "rb") as f:
            rom_data = f.read()
        self.memory.load_rom(rom_data)

    def load_bios(self, bios_path: str) -> None:
        """Load a GBA BIOS image."""
        with open(bios_path, "rb") as f:
            bios_data = f.read()
        self.memory.load_bios(bios_data)
        # Boot from BIOS reset vector instead of ROM
        self.cpu.pc = 0x00000000
        self.cpu.cpsr = 0x13 | (1 << 7) | (1 << 6)  # MODE_SVC | I | F

    # ------------------------------------------------------------------
    # Frame loop
    # ------------------------------------------------------------------

    def run_frame(self) -> bool:
        """Execute one full frame of emulation (~280896 cycles).

        Returns True once the PPU signals that a frame has been completed.
        """
        cpu = self.cpu
        timers = self.timers
        ppu = self.ppu
        input_dev = self.input
        memory = self.memory
        apu = self.apu

        # Write input once per frame (rarely changes mid-frame)
        memory.write16(0x04000130, input_dev.keyinput)

        # Run in per-scanline batches: 1232 cycles each, 228 scanlines/frame
        # This reduces Python loop overhead from ~280K to ~228 iterations.
        cdef_scanline_cycles = 1232
        while True:
            # Batch CPU execution for one scanline
            cycles = cpu.run(cdef_scanline_cycles)

            # Tick timers, APU, and PPU for the batch
            timers.tick(cycles)
            apu.tick(cycles)
            if ppu.tick(cycles):
                break  # frame complete

        self._frame_count += 1
        return True

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def get_framebuffer(self) -> bytearray:
        """Return the current 240×160 RGB framebuffer for rendering."""
        return self.ppu.framebuffer
