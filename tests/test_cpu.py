"""Basic tests for CPU and Memory modules."""

import pytest
from gba.memory import Memory
from gba.cpu import CPU
from gba.io_registers import IoRegisters


class TestCPU:
    def setup_method(self) -> None:
        self.memory = Memory()
        self.io = IoRegisters()
        self.memory.io = self.io
        self.cpu = CPU(self.memory)
        self.cpu.io = self.io

    def test_initial_state(self) -> None:
        """CPU starts in ARM mode with PC at ROM region."""
        assert self.cpu.registers[15] >= 0x08000000  # PC in ROM
        assert (self.cpu.cpsr & 0x20) == 0            # ARM mode (T bit clear)

    def test_condition_codes(self) -> None:
        """EQ is true when Z flag is set; NE is false."""
        self.cpu.cpsr |= 1 << 30  # Set Z flag
        assert self.cpu.check_condition(0x0) is True   # EQ
        assert self.cpu.check_condition(0x1) is False   # NE

    def test_register_access(self) -> None:
        """General-purpose registers are readable and writable."""
        self.cpu.registers[0] = 42
        assert self.cpu.registers[0] == 42

    def test_flag_setting(self) -> None:
        """set_nz sets N and Z flags correctly."""
        self.cpu.set_nz(0)
        assert self.cpu.z is True
        assert self.cpu.n is False

        self.cpu.set_nz(0x80000000)
        assert self.cpu.z is False
        assert self.cpu.n is True


class TestMemory:
    def setup_method(self) -> None:
        self.memory = Memory()
        self.io = IoRegisters()
        self.memory.io = self.io

    def test_ewram_readwrite(self) -> None:
        """External Work RAM (256 KiB at 0x02000000)."""
        self.memory.write8(0x02000000, 0x42)
        assert self.memory.read8(0x02000000) == 0x42

    def test_iwram_readwrite(self) -> None:
        """Internal Work RAM (32 KiB at 0x03000000)."""
        self.memory.write16(0x03000000, 0x1234)
        assert self.memory.read16(0x03000000) == 0x1234

    def test_vram_readwrite(self) -> None:
        """Video RAM (96 KiB at 0x06000000)."""
        self.memory.write32(0x06000000, 0xDEADBEEF)
        assert self.memory.read32(0x06000000) == 0xDEADBEEF

    def test_rom_load(self) -> None:
        """ROM data appears at 0x08000000 after load_rom."""
        rom_data = bytes([0x00, 0x01, 0x02, 0x03])
        self.memory.load_rom(rom_data)
        assert self.memory.read8(0x08000000) == 0x00
        assert self.memory.read8(0x08000001) == 0x01
