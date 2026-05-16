"""GBA hardware constants."""

# =============================================================================
# CPU Modes
# =============================================================================
MODE_USER: int = 0x10
MODE_USR: int = 0x10  # alias
MODE_FIQ: int = 0x11
MODE_IRQ: int = 0x12
MODE_SVC: int = 0x13
MODE_ABT: int = 0x17
MODE_UND: int = 0x1B
MODE_SYS: int = 0x1F

# Register aliases
SP: int = 13
LR: int = 14
PC: int = 15

# CPSR bit positions
CPSR_N_BIT: int = 31
CPSR_Z_BIT: int = 30
CPSR_C_BIT: int = 29
CPSR_V_BIT: int = 28
CPSR_I_BIT: int = 7
CPSR_F_BIT: int = 6
CPSR_T_BIT: int = 5

# Exception vectors
VECTOR_RESET: int = 0x00
VECTOR_UND: int = 0x04
VECTOR_SWI: int = 0x08
VECTOR_PABT: int = 0x0C
VECTOR_DABT: int = 0x10
VECTOR_IRQ: int = 0x18
VECTOR_FIQ: int = 0x1C

# Default stack pointer
DEFAULT_SP: int = 0x03007F00

# 32-bit mask
MASK_32: int = 0xFFFFFFFF

# =============================================================================
# Memory region base addresses
# =============================================================================
BIOS_BASE: int = 0x00000000
EWRAM_BASE: int = 0x02000000
IWRAM_BASE: int = 0x03000000
IO_BASE: int = 0x04000000
PALETTE_BASE: int = 0x05000000
VRAM_BASE: int = 0x06000000
OAM_BASE: int = 0x07000000
ROM_BASE: int = 0x08000000
ROM_START: int = 0x08000000  # alias
ROM_MIRROR1_BASE: int = 0x0A000000
ROM_MIRROR2_BASE: int = 0x0C000000
SRAM_BASE: int = 0x0E000000

# Memory region sizes (bytes)
BIOS_SIZE: int = 0x4000        # 16 KB
EWRAM_SIZE: int = 0x40000      # 256 KB
IWRAM_SIZE: int = 0x8000       # 32 KB
IO_SIZE: int = 0x400           # 1 KB
PALETTE_SIZE: int = 0x400      # 1 KB
VRAM_SIZE: int = 0x18000       # 96 KB
OAM_SIZE: int = 0x400          # 1 KB
ROM_MAX_SIZE: int = 0x2000000  # 32 MB
SRAM_SIZE: int = 0x10000       # 64 KB

# =============================================================================
# Display constants
# =============================================================================
SCREEN_WIDTH: int = 240
SCREEN_HEIGHT: int = 160
CYCLES_PER_PIXEL: int = 4
H_DRAW_CYCLES: int = 960       # 240 * 4
H_BLANK_CYCLES: int = 272
SCANLINE_CYCLES: int = 1232    # 960 + 272
V_DRAW_LINES: int = 160
VISIBLE_LINES: int = 160       # alias
V_BLANK_LINES: int = 68
VBLANK_LINES: int = 68         # alias
TOTAL_LINES: int = 228
FRAME_CYCLES: int = 280896     # 1232 * 228

# =============================================================================
# I/O register addresses
# =============================================================================
DISPCNT: int = 0x04000000
REG_DISPCNT: int = 0x04000000  # alias
DISPSTAT: int = 0x04000004
REG_DISPSTAT: int = 0x04000004
VCOUNT: int = 0x04000006
REG_VCOUNT: int = 0x04000006

BG0CNT: int = 0x04000008
BG1CNT: int = 0x0400000A
BG2CNT: int = 0x0400000C
BG3CNT: int = 0x0400000E
REG_BG0CNT: int = 0x04000008
REG_BG1CNT: int = 0x0400000A
REG_BG2CNT: int = 0x0400000C
REG_BG3CNT: int = 0x0400000E

BG0HOFS: int = 0x04000010
BG0VOFS: int = 0x04000012
BG1HOFS: int = 0x04000014
BG1VOFS: int = 0x04000016
BG2HOFS: int = 0x04000018
BG2VOFS: int = 0x0400001A
BG3HOFS: int = 0x0400001C
BG3VOFS: int = 0x0400001E
REG_BG0HOFS: int = 0x04000010
REG_BG0VOFS: int = 0x04000012
REG_BG1HOFS: int = 0x04000014
REG_BG1VOFS: int = 0x04000016
REG_BG2HOFS: int = 0x04000018
REG_BG2VOFS: int = 0x0400001A
REG_BG3HOFS: int = 0x0400001C
REG_BG3VOFS: int = 0x0400001E

# BG2/3 affine parameters
REG_BG2PA: int = 0x04000020
REG_BG2PB: int = 0x04000022
REG_BG2PC: int = 0x04000024
REG_BG2PD: int = 0x04000026
REG_BG2X: int = 0x04000028  # 32-bit
REG_BG2Y: int = 0x0400002C  # 32-bit
REG_BG3PA: int = 0x04000030
REG_BG3PB: int = 0x04000032
REG_BG3PC: int = 0x04000034
REG_BG3PD: int = 0x04000036
REG_BG3X: int = 0x04000038  # 32-bit
REG_BG3Y: int = 0x0400003C  # 32-bit

# DMA registers
DMA0SAD: int = 0x040000B0
DMA0DAD: int = 0x040000B4
DMA0CNT_L: int = 0x040000B8
DMA0CNT_H: int = 0x040000BA
DMA1SAD: int = 0x040000BC
DMA1DAD: int = 0x040000C0
DMA1CNT_L: int = 0x040000C4
DMA1CNT_H: int = 0x040000C6
DMA2SAD: int = 0x040000C8
DMA2DAD: int = 0x040000CC
DMA2CNT_L: int = 0x040000D0
DMA2CNT_H: int = 0x040000D2
DMA3SAD: int = 0x040000D4
DMA3DAD: int = 0x040000D8
DMA3CNT_L: int = 0x040000DC
DMA3CNT_H: int = 0x040000DE

# Timer registers
TM0CNT_L: int = 0x04000100
TM0CNT_H: int = 0x04000102
TM1CNT_L: int = 0x04000104
TM1CNT_H: int = 0x04000106
TM2CNT_L: int = 0x04000108
TM2CNT_H: int = 0x0400010A
TM3CNT_L: int = 0x0400010C
TM3CNT_H: int = 0x0400010E

KEYINPUT: int = 0x04000130
IE: int = 0x04000200
REG_IE: int = 0x04000200
IF: int = 0x04000202
REG_IF: int = 0x04000202
IME: int = 0x04000208
REG_IME: int = 0x04000208
HALTCNT: int = 0x04000301

# =============================================================================
# Interrupt flags
# =============================================================================
IRQ_VBLANK: int = 0x0001
IRQ_HBLANK: int = 0x0002
IRQ_VCOUNT: int = 0x0004
IRQ_TIMER0: int = 0x0008
IRQ_TIMER1: int = 0x0010
IRQ_TIMER2: int = 0x0020
IRQ_TIMER3: int = 0x0040
IRQ_DMA0: int = 0x0080
IRQ_DMA1: int = 0x0100
IRQ_DMA2: int = 0x0200
IRQ_DMA3: int = 0x0400

# DISPSTAT bits
DISPSTAT_VBLANK_FLAG: int = 0x0001
DISPSTAT_HBLANK_FLAG: int = 0x0002
DISPSTAT_VCOUNTER_FLAG: int = 0x0004
DISPSTAT_VBLANK_IRQ: int = 0x0008
DISPSTAT_HBLANK_IRQ: int = 0x0010
DISPSTAT_VCOUNTER_IRQ: int = 0x0020

# DMA trigger constants
DMA_TRIGGER_HBLANK: int = 2
DMA_TRIGGER_VBLANK: int = 1

# =============================================================================
# Timer prescaler values
# =============================================================================
TIMER_PRESCALERS: list[int] = [1, 64, 256, 1024]
