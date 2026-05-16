"""Main emulator orchestration.

Creates every hardware component, wires them together, and drives the
per-frame tick loop:  CPU → Timers → PPU → Input → Interrupts.

Component wiring rationale:
    • CMemory needs DMA, Timers, and APU so that I/O register writes
      (e.g. writing DMA control or timer reload) can trigger side effects
      immediately.
    • DMA needs Memory for source/dest transfers and the IO interface
      (CMemory.request_interrupt) to fire DMA-complete IRQs.
    • PPU needs DMA to trigger HBlank/VBlank DMA transfers at the right time.
    • Timers need the IO interface for overflow IRQs, and APU for Direct Sound
      sample clocking (timer overflow triggers DMA audio refill).
    • APU needs Memory for reading SOUNDCNT registers, and DMA to request FIFO
      refills when its sample buffers run low.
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
        # --- Core components (C-backed for performance) ---
        # CMemory implements the full GBA memory map with region-based dispatch.
        # CCPU is an ARM7TDMI interpreter that operates on CMemory directly.
        self.memory = CMemory()
        self.cpu = CCPU(self.memory)

        # --- Peripheral components (Cython for speed, Python-accessible) ---
        self.ppu = PPU(self.memory)
        self.dma = DMA()
        self.timers = Timers()
        self.input = Input()
        self.apu = APU()

        # --- Cross-component wiring ---
        # CMemory dispatches I/O writes to peripherals that need instant
        # notification (e.g. enabling a DMA channel, reloading a timer).
        self.memory.dma = self.dma
        self.memory.timers = self.timers
        self.memory.apu = self.apu

        # DMA reads/writes memory for block transfers; uses IO interface to
        # fire DMA-complete interrupts.
        self.dma.memory = self.memory
        self.dma.io = self.memory  # CMemory exposes request_interrupt()

        # PPU triggers HBlank/VBlank DMA at appropriate scanline boundaries.
        self.ppu.dma = self.dma

        # Timers raise overflow IRQs through the IO interface and clock the
        # APU's Direct Sound FIFO (timer 0/1 overflow = next sample).
        self.timers.io = self.memory
        self.timers.apu = self.apu

        # APU reads SOUNDCNT registers from memory and requests DMA refills
        # when its FIFO buffers drain below threshold.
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

        Strategy: instead of ticking cycle-by-cycle (which would be ~280K
        Python-level iterations), we batch execution in scanline-sized chunks
        of 1232 cycles (960 HDraw + 272 HBlank). This gives 228 iterations
        per frame — a >1000× reduction in loop overhead while still being
        granular enough for accurate HBlank timing.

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
