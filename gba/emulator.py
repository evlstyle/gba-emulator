"""Main emulator orchestration.

Creates every hardware component, wires them together, and drives the
per-frame tick loop:  CPU → Timers → PPU → Input → Interrupts.
"""

from gba.memory import Memory
from gba.cpu import CPU
from gba.ppu import PPU
from gba.io_registers import IoRegisters
from gba.dma import DMA
from gba.timers import Timers
from gba.input import Input

# Offset of KEYINPUT inside the I/O register block
_KEYINPUT_OFFSET: int = 0x130


class Emulator:
    """Top-level emulator that owns and connects all GBA sub-systems."""

    def __init__(self) -> None:
        # Instantiate every component
        self.memory = Memory()
        self.io = IoRegisters()
        self.cpu = CPU(self.memory)
        self.ppu = PPU(self.memory, self.io)
        self.dma = DMA()
        self.timers = Timers()
        self.input = Input()

        # Cross-wire references so components can talk to each other
        self.memory.io = self.io
        self.io.dma = self.dma
        self.io.timers = self.timers
        self.dma.memory = self.memory
        self.dma.io = self.io
        self.ppu.dma = self.dma
        self.timers.io = self.io
        self.cpu.io = self.io

    # ------------------------------------------------------------------
    # ROM / BIOS loading
    # ------------------------------------------------------------------

    def load_rom(self, rom_path: str) -> None:
        """Read a .gba ROM file and install it into the memory map."""
        with open(rom_path, "rb") as f:
            rom_data = f.read()
        self.memory.load_rom(rom_data)

    def load_bios(self, bios_path: str) -> None:
        """Load a GBA BIOS image. Must be called before load_rom or run_frame.

        When a BIOS is present the CPU boots from address 0x00000000
        (the BIOS entry point) instead of jumping straight to the ROM.
        """
        with open(bios_path, "rb") as f:
            bios_data = f.read()
        self.memory.load_bios(bios_data)
        # Boot from BIOS reset vector instead of ROM
        from gba.constants import MODE_SVC, CPSR_I_BIT, CPSR_F_BIT
        self.cpu.registers[15] = 0x00000000
        self.cpu.cpsr = MODE_SVC | (1 << CPSR_I_BIT) | (1 << CPSR_F_BIT)

    # ------------------------------------------------------------------
    # Frame loop
    # ------------------------------------------------------------------

    def run_frame(self) -> bool:
        """Execute one full frame of emulation (~280896 cycles).

        Returns True once the PPU signals that a frame has been completed.
        """
        frame_complete = False

        while not frame_complete:
            # --- CPU ---
            if not self.cpu.halted:
                cycles = self.cpu.step()
            else:
                # CPU is halted (SWI 0x02 / HALT); tick forward minimally
                cycles = 1

            # --- Timers ---
            self.timers.tick(cycles)

            # --- PPU (scanline-based) ---
            frame_complete = self.ppu.tick(cycles)

            # --- Input register ---
            self.io.write16(_KEYINPUT_OFFSET, self.input.keyinput)

            # --- Interrupts ---
            self.cpu.check_interrupts()

        return True

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def get_framebuffer(self) -> bytearray:
        """Return the current 240×160 RGB framebuffer for rendering."""
        return self.ppu.framebuffer
