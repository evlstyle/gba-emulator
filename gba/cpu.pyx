# cython: boundscheck=False, wraparound=False, cdivision=True
"""ARM7TDMI CPU core for the GBA emulator."""

cimport cython

from gba.arm import execute_arm
from gba.thumb import execute_thumb
from gba.constants import (
    MODE_USR, MODE_FIQ, MODE_IRQ, MODE_SVC, MODE_ABT, MODE_UND, MODE_SYS,
    SP, LR, PC,
    CPSR_N_BIT, CPSR_Z_BIT, CPSR_C_BIT, CPSR_V_BIT,
    CPSR_I_BIT, CPSR_F_BIT, CPSR_T_BIT,
    VECTOR_IRQ, VECTOR_SWI,
    DEFAULT_SP, ROM_START, MASK_32,
    REG_IE, REG_IF, REG_IME,
)


# Modes that have banked r13/r14
_BANKED_MODES = (MODE_FIQ, MODE_IRQ, MODE_SVC, MODE_ABT, MODE_UND)

# Modes that have banked r8-r12 (only FIQ)
_FIQ_BANKED = (MODE_FIQ,)


# ─── Module-level cdef shift operations ─────────────────────────────────

cdef inline tuple logical_shift_left(unsigned int val, int amount):
    """Logical shift left. Returns (result, carry_out)."""
    cdef unsigned int carry, result
    val &= MASK_32
    if amount == 0:
        return val, 0
    if amount < 32:
        carry = (val >> (32 - amount)) & 1
        result = (val << amount) & MASK_32
        return result, carry
    if amount == 32:
        return 0, val & 1
    return 0, 0


cdef inline tuple logical_shift_right(unsigned int val, int amount):
    """Logical shift right. Returns (result, carry_out)."""
    cdef unsigned int carry, result
    val &= MASK_32
    if amount == 0:
        return val, 0
    if amount < 32:
        carry = (val >> (amount - 1)) & 1
        result = val >> amount
        return result, carry
    if amount == 32:
        return 0, (val >> 31) & 1
    return 0, 0


cdef inline tuple arithmetic_shift_right(unsigned int val, int amount):
    """Arithmetic shift right. Returns (result, carry_out)."""
    cdef unsigned int carry, result
    cdef long long signed_val
    val &= MASK_32
    if amount == 0:
        return val, 0
    if val & 0x80000000:
        signed_val = <long long>val - 0x100000000
    else:
        signed_val = <long long>val
    if amount < 32:
        carry = (val >> (amount - 1)) & 1
        result = (<long long>signed_val >> amount) & MASK_32
        return result, carry
    if val & 0x80000000:
        return MASK_32, 1
    return 0, 0


cdef inline tuple rotate_right(unsigned int val, int amount):
    """Rotate right. Returns (result, carry_out)."""
    cdef unsigned int result, carry
    val &= MASK_32
    if amount == 0:
        return val, 0
    amount &= 31
    if amount == 0:
        return val, (val >> 31) & 1
    result = ((val >> amount) | (val << (32 - amount))) & MASK_32
    carry = (result >> 31) & 1
    return result, carry


cdef class CPU:
    """ARM7TDMI processor emulation."""

    cdef public object memory
    cdef public list registers
    cdef public unsigned int cpsr
    cdef public dict spsr
    cdef public dict banked_sp
    cdef public dict banked_lr
    cdef public list banked_fiq_r8_r12
    cdef public list banked_usr_r8_r12
    cdef public bint halted
    cdef public object io
    cdef public int cycles

    def __init__(self, object memory):
        self.memory = memory

        # 16 general-purpose registers r0-r15
        self.registers = [0] * 16

        # Current Program Status Register
        self.cpsr = MODE_SYS | (1 << CPSR_I_BIT)  # System mode, IRQs disabled

        # Saved Program Status Registers (one per privileged mode)
        self.spsr = {
            MODE_FIQ: 0,
            MODE_IRQ: 0,
            MODE_SVC: 0,
            MODE_ABT: 0,
            MODE_UND: 0,
        }

        # Banked r13 (SP) and r14 (LR) for each mode
        # USR and SYS share the same bank (keyed by MODE_USR)
        self.banked_sp = {m: 0 for m in _BANKED_MODES}
        self.banked_lr = {m: 0 for m in _BANKED_MODES}
        self.banked_sp[MODE_USR] = 0
        self.banked_lr[MODE_USR] = 0

        # Banked r8-r12 for FIQ (and the corresponding "non-FIQ" copies)
        self.banked_fiq_r8_r12 = [0] * 5   # FIQ's r8-r12
        self.banked_usr_r8_r12 = [0] * 5   # non-FIQ r8-r12

        # Default SP and PC
        self.registers[SP] = DEFAULT_SP
        self.registers[PC] = ROM_START

        # Initialize the USR/SYS bank with default SP
        self.banked_sp[MODE_USR] = DEFAULT_SP

        # Halted state (set by HALT, cleared by interrupt)
        self.halted = False

        # Optional reference to I/O registers for IME/IE/IF
        self.io = None

        # Cycle counter
        self.cycles = 0

    # ─── CPSR flag properties ────────────────────────────────────────────

    @property
    def n(self):
        return bool(self.cpsr & (1 << CPSR_N_BIT))

    @n.setter
    def n(self, value):
        if value:
            self.cpsr |= 1 << CPSR_N_BIT
        else:
            self.cpsr &= ~(1 << CPSR_N_BIT)

    @property
    def z(self):
        return bool(self.cpsr & (1 << CPSR_Z_BIT))

    @z.setter
    def z(self, value):
        if value:
            self.cpsr |= 1 << CPSR_Z_BIT
        else:
            self.cpsr &= ~(1 << CPSR_Z_BIT)

    @property
    def c(self):
        return bool(self.cpsr & (1 << CPSR_C_BIT))

    @c.setter
    def c(self, value):
        if value:
            self.cpsr |= 1 << CPSR_C_BIT
        else:
            self.cpsr &= ~(1 << CPSR_C_BIT)

    @property
    def v(self):
        return bool(self.cpsr & (1 << CPSR_V_BIT))

    @v.setter
    def v(self, value):
        if value:
            self.cpsr |= 1 << CPSR_V_BIT
        else:
            self.cpsr &= ~(1 << CPSR_V_BIT)

    @property
    def thumb(self):
        return bool(self.cpsr & (1 << CPSR_T_BIT))

    @property
    def irq_disabled(self):
        return bool(self.cpsr & (1 << CPSR_I_BIT))

    @property
    def fiq_disabled(self):
        return bool(self.cpsr & (1 << CPSR_F_BIT))

    @property
    def mode(self):
        return self.cpsr & 0x1F

    # ─── Flag helpers ────────────────────────────────────────────────────

    cpdef set_nz(self, value):
        """Set N and Z flags based on a 32-bit result value."""
        cdef unsigned int v
        v = <unsigned int>(value & MASK_32)
        self.n = bool(v & 0x80000000)
        self.z = v == 0

    # ─── Condition evaluation ────────────────────────────────────────────

    cpdef check_condition(self, unsigned int cond):
        """Evaluate an ARM condition code (bits 31-28 of an ARM instruction).

        Returns True if the condition passes.
        """
        if cond == 0x0:   # EQ — Z set
            return self.z
        if cond == 0x1:   # NE — Z clear
            return not self.z
        if cond == 0x2:   # CS/HS — C set
            return self.c
        if cond == 0x3:   # CC/LO — C clear
            return not self.c
        if cond == 0x4:   # MI — N set
            return self.n
        if cond == 0x5:   # PL — N clear
            return not self.n
        if cond == 0x6:   # VS — V set
            return self.v
        if cond == 0x7:   # VC — V clear
            return not self.v
        if cond == 0x8:   # HI — C set and Z clear
            return self.c and not self.z
        if cond == 0x9:   # LS — C clear or Z set
            return not self.c or self.z
        if cond == 0xA:   # GE — N == V
            return self.n == self.v
        if cond == 0xB:   # LT — N != V
            return self.n != self.v
        if cond == 0xC:   # GT — Z clear and N == V
            return not self.z and (self.n == self.v)
        if cond == 0xD:   # LE — Z set or N != V
            return self.z or (self.n != self.v)
        if cond == 0xE:   # AL — always
            return True
        # 0xF — NV / unconditional in ARMv5+, treat as always for ARMv4
        return True

    # ─── Mode switching ──────────────────────────────────────────────────

    cpdef switch_mode(self, new_mode):
        """Bank current registers and load the new mode's banked registers."""
        cdef int old_mode, i
        old_mode = self.mode
        if old_mode == new_mode:
            # Just update CPSR mode bits (no banking needed)
            self.cpsr = (self.cpsr & ~0x1F) | new_mode
            return

        # Save current SP/LR to old mode's bank if it has one
        if old_mode in _BANKED_MODES or old_mode == MODE_USR or old_mode == MODE_SYS:
            self._save_banked(old_mode)

        # Save/restore FIQ r8-r12 if switching to/from FIQ
        if old_mode == MODE_FIQ and new_mode != MODE_FIQ:
            # Leaving FIQ: save FIQ r8-r12, restore normal r8-r12
            for i in range(5):
                self.banked_fiq_r8_r12[i] = self.registers[8 + i]
                self.registers[8 + i] = self.banked_usr_r8_r12[i]
        elif old_mode != MODE_FIQ and new_mode == MODE_FIQ:
            # Entering FIQ: save normal r8-r12, load FIQ r8-r12
            for i in range(5):
                self.banked_usr_r8_r12[i] = self.registers[8 + i]
                self.registers[8 + i] = self.banked_fiq_r8_r12[i]

        # Update CPSR mode bits
        self.cpsr = (self.cpsr & ~0x1F) | new_mode

        # Load new mode's banked SP/LR
        if new_mode in _BANKED_MODES or new_mode == MODE_USR or new_mode == MODE_SYS:
            self._load_banked(new_mode)

    cdef _save_banked(self, mode):
        """Save current SP/LR into the bank for the given mode."""
        cdef int key
        key = self._bank_key(mode)
        if key in self.banked_sp:
            self.banked_sp[key] = self.registers[SP]
            self.banked_lr[key] = self.registers[LR]

    cdef _load_banked(self, mode):
        """Load SP/LR from the bank for the given mode."""
        cdef int key
        key = self._bank_key(mode)
        if key in self.banked_sp:
            self.registers[SP] = self.banked_sp[key]
            self.registers[LR] = self.banked_lr[key]

    @staticmethod
    def _bank_key(int mode):
        """USR and SYS share the same SP/LR bank."""
        if mode == MODE_SYS:
            return MODE_USR
        return mode

    # ─── Shift operation wrappers (delegate to module-level cdef) ────────

    @staticmethod
    def logical_shift_left(unsigned int val, int amount):
        return logical_shift_left(val, amount)

    @staticmethod
    def logical_shift_right(unsigned int val, int amount):
        return logical_shift_right(val, amount)

    @staticmethod
    def arithmetic_shift_right(unsigned int val, int amount):
        return arithmetic_shift_right(val, amount)

    @staticmethod
    def rotate_right(unsigned int val, int amount):
        return rotate_right(val, amount)

    # ─── Interrupt handling ──────────────────────────────────────────────

    cpdef check_interrupts(self):
        """Check and raise IRQ if conditions are met."""
        cdef unsigned int ime, ie, if_
        if self.irq_disabled:
            return
        if self.io is None:
            return
        ime = self.io.read_halfword(0x208)  # IME (relative I/O offset)
        if not (ime & 1):
            return
        ie = self.io.read_halfword(0x200)
        if_ = self.io.read_halfword(0x202)
        if ie & if_:
            self.raise_irq()

    cpdef raise_irq(self):
        """Raise an IRQ exception."""
        cdef unsigned int lr_val, ie, if_, fired, old_bios_if
        cdef unsigned int bios_if_addr
        # Save CPSR to SPSR_irq
        self.spsr[MODE_IRQ] = self.cpsr

        # LR_irq = address of next instruction + 4
        lr_val = (self.registers[PC] + 4) & MASK_32

        # Un-halt first (before any mode switching)
        self.halted = False

        # Check if there's real BIOS code at the IRQ vector
        if self.memory.read32(VECTOR_IRQ) != 0:
            # Real BIOS — jump to IRQ vector
            self.switch_mode(MODE_IRQ)
            self.registers[LR] = lr_val
            self.cpsr |= 1 << CPSR_I_BIT
            self.cpsr &= ~(1 << CPSR_T_BIT)
            self.registers[PC] = VECTOR_IRQ
        else:
            # HLE IRQ: emulate what the BIOS IRQ handler does
            if self.io is not None:
                ie = self.io.read16(0x200)
                if_ = self.io.read16(0x202)
                fired = ie & if_
                # Acknowledge fired interrupts (write 1s to IF to clear)
                self.io.write16(0x202, fired)
                # Also set the BIOS IRQ flags at 0x03FFFFF8 (used by IntrWait)
                bios_if_addr = 0x03FFFFF8
                old_bios_if = self.memory.read16(bios_if_addr)
                self.memory.write16(bios_if_addr, old_bios_if | fired)
            # Don't change mode/PC — just acknowledge and continue

    # ─── Main step ───────────────────────────────────────────────────────

    cpdef step(self):
        """Fetch, decode, and execute one instruction. Returns cycles consumed."""
        cdef unsigned int pc, instruction
        cdef int cycles

        if self.halted:
            return 1

        self.check_interrupts()

        if self.thumb:
            # Thumb mode: fetch 16-bit instruction
            pc = self.registers[PC]
            instruction = self.memory.read_halfword(pc)

            # Set pipeline PC: in Thumb, reading PC gives instruction_addr + 4
            self.registers[PC] = (pc + 4) & MASK_32

            cycles = execute_thumb(self, instruction)

            # If PC was not modified by the instruction (still at pipeline value),
            # advance to next instruction
            if self.registers[PC] == ((pc + 4) & MASK_32):
                self.registers[PC] = (pc + 2) & MASK_32
        else:
            # ARM mode: fetch 32-bit instruction
            pc = self.registers[PC]
            instruction = self.memory.read_word(pc)

            # Set pipeline PC: in ARM, reading PC gives instruction_addr + 8
            self.registers[PC] = (pc + 8) & MASK_32

            cycles = execute_arm(self, instruction)

            # If PC was not modified, advance to next instruction
            if self.registers[PC] == ((pc + 8) & MASK_32):
                self.registers[PC] = (pc + 4) & MASK_32

        self.cycles += cycles
        return cycles
