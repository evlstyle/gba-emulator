/*
 * memory.c — GBA memory bus implementation
 *
 * Routes reads/writes to the correct memory region based on address.
 * Translates the Cython gba/memory.pyx to pure C.
 */

#include "gba_core.h"
#include <stdio.h>

/* ====================================================================
 * Internal helpers
 * ==================================================================== */

/* Resolve a memory region pointer and masked offset for the given address.
 * Returns a pointer to the start of the region, or NULL for unmapped/IO.
 * Sets *out_offset to the byte offset within the region.
 * Sets *out_offset to (uint32_t)-1 for completely unmapped addresses. */
static uint8_t *resolve_region(GBAMemory *mem, uint32_t addr, uint32_t *out_offset) {
    uint32_t page = (addr >> 24) & 0xFF;
    uint32_t offset;

    switch (page) {
    case 0x00:
        *out_offset = addr & (BIOS_SIZE - 1);
        return mem->bios;
    case 0x02:
        *out_offset = addr & (EWRAM_SIZE - 1);
        return mem->ewram;
    case 0x03:
        *out_offset = addr & (IWRAM_SIZE - 1);
        return mem->iwram;
    case 0x04:
        /* IO is handled separately by callers */
        *out_offset = addr & (IO_SIZE - 1);
        return NULL;
    case 0x05:
        *out_offset = addr & (PALETTE_SIZE - 1);
        return mem->palette;
    case 0x06:
        offset = addr & 0x1FFFF;
        if (offset >= VRAM_SIZE)
            offset -= 0x8000;
        *out_offset = offset;
        return mem->vram;
    case 0x07:
        *out_offset = addr & (OAM_SIZE - 1);
        return mem->oam;
    case 0x08: case 0x09: case 0x0A: case 0x0B:
    case 0x0C: case 0x0D:
        if (mem->rom == NULL || mem->rom_size == 0) {
            *out_offset = (uint32_t)-1;
            return NULL;
        }
        *out_offset = (addr & 0x01FFFFFF) % mem->rom_size;
        return mem->rom;
    case 0x0E: case 0x0F:
        *out_offset = addr & (SRAM_SIZE - 1);
        return mem->sram;
    default:
        *out_offset = (uint32_t)-1;
        return NULL;
    }
}

/* Check if the address page is IO (0x04) */
static inline int is_io_page(uint32_t addr) {
    return ((addr >> 24) & 0xFF) == 0x04;
}

/* Check if the address page is ROM (0x08-0x0D) */
static inline int is_rom_page(uint32_t addr) {
    uint32_t page = (addr >> 24) & 0xFF;
    return page >= 0x08 && page <= 0x0D;
}

/* IO write16 with side-effect handling */
static void io_do_write16(GBAMemory *mem, uint32_t off, uint16_t val) {
    uint16_t old_val;
    off &= ~1u;

    /* IF register: write-to-clear */
    if (off == IO_IF) {
        uint16_t current = io_read16(mem, IO_IF);
        io_write16_raw(mem, IO_IF, current & ~val);
        return;
    }

    /* DMA registers: 0x0B0 to 0x0E0 (4 channels, 12 bytes each) */
    if (off >= 0x0B0 && off < 0x0E0) {
        old_val = io_read16(mem, off);
        io_write16_raw(mem, off, val);
        if (mem->io_write_cb) {
            mem->io_write_cb(off, val, old_val, 16, mem->io_write_ctx);
        }
        return;
    }

    /* Timer registers: 0x100-0x10F */
    if (off >= 0x100 && off < 0x110) {
        old_val = io_read16(mem, off);
        io_write16_raw(mem, off, val);
        if (mem->io_write_cb) {
            mem->io_write_cb(off, val, old_val, 16, mem->io_write_ctx);
        }
        return;
    }

    /* Sound FIFO registers: 0x0A0-0x0A3 (FIFO_A), 0x0A4-0x0A7 (FIFO_B) */
    if (off >= 0x0A0 && off < 0x0A8) {
        /* Don't write to IO memory — FIFOs are write-only push buffers */
        if (mem->io_write_cb) {
            mem->io_write_cb(off, val, 0, 16, mem->io_write_ctx);
        }
        return;
    }

    /* SOUNDCNT_H (0x082): notify callback for FIFO reset bits */
    if (off == 0x082) {
        old_val = io_read16(mem, off);
        io_write16_raw(mem, off, val & 0x770F);  /* mask out reset bits (11,15) */
        if (mem->io_write_cb) {
            mem->io_write_cb(off, val, old_val, 16, mem->io_write_ctx);
        }
        return;
    }

    /* Default: just write */
    io_write16_raw(mem, off, val);
}

/* IO write8 with side-effect handling */
static void io_do_write8(GBAMemory *mem, uint32_t off, uint8_t val) {
    /* HALTCNT */
    if (off == IO_HALTCNT) {
        mem->io[off] = val;
        if (mem->cpu) {
            mem->cpu->halted = 1;
        }
        return;
    }

    /* For 8-bit writes to DMA/timer regions, still write and notify */
    if ((off >= 0x0B0 && off < 0x0E0) || (off >= 0x100 && off < 0x110)) {
        uint8_t old_val = mem->io[off];
        mem->io[off] = val;
        if (mem->io_write_cb) {
            mem->io_write_cb(off, val, old_val, 8, mem->io_write_ctx);
        }
        return;
    }

    /* IF register byte writes: write-to-clear the relevant byte */
    if (off == IO_IF || off == IO_IF + 1) {
        uint16_t current = io_read16(mem, IO_IF);
        if (off == IO_IF) {
            current &= ~((uint16_t)val);
        } else {
            current &= ~((uint16_t)val << 8);
        }
        io_write16_raw(mem, IO_IF, current);
        return;
    }

    mem->io[off] = val;
}

/* IO write32 with side-effect handling — split into two 16-bit writes */
static void io_do_write32(GBAMemory *mem, uint32_t off, uint32_t val) {
    off &= ~3u;
    io_do_write16(mem, off, (uint16_t)(val & 0xFFFF));
    io_do_write16(mem, off + 2, (uint16_t)((val >> 16) & 0xFFFF));
}

/* ====================================================================
 * Public API
 * ==================================================================== */

void gba_mem_init(GBAMemory *mem) {
    memset(mem->bios, 0, BIOS_SIZE);
    memset(mem->ewram, 0, EWRAM_SIZE);
    memset(mem->iwram, 0, IWRAM_SIZE);
    memset(mem->io, 0, IO_SIZE);
    memset(mem->palette, 0, PALETTE_SIZE);
    memset(mem->vram, 0, VRAM_SIZE);
    memset(mem->oam, 0, OAM_SIZE);
    memset(mem->sram, 0xFF, SRAM_SIZE); /* Flash: erased state = 0xFF */
    mem->rom = NULL;
    mem->rom_size = 0;
    mem->io_write_cb = NULL;
    mem->io_write_ctx = NULL;
    mem->cpu = NULL;

    /* Flash emulation: Sanyo LE26FV10N1TS-28 (used by many games including Sonic) */
    mem->flash_mode = 0;
    mem->flash_cmd_step = 0;
    mem->flash_bank = 0;
    mem->flash_mfr = 0x62;  /* Sanyo */
    mem->flash_dev = 0x13;  /* 64KB */

    /* KEYINPUT (0x04000130): active-low, all buttons released = 0x03FF */
    mem->io[0x130] = 0xFF;
    mem->io[0x131] = 0x03;
}

void gba_mem_free(GBAMemory *mem) {
    if (mem->rom) {
        free(mem->rom);
        mem->rom = NULL;
        mem->rom_size = 0;
    }
}

void gba_mem_load_rom(GBAMemory *mem, const uint8_t *data, uint32_t size) {
    if (mem->rom) {
        free(mem->rom);
    }
    mem->rom = (uint8_t *)malloc(size);
    if (mem->rom) {
        memcpy(mem->rom, data, size);
        mem->rom_size = size;
    } else {
        mem->rom_size = 0;
    }
}

void gba_mem_load_bios(GBAMemory *mem, const uint8_t *data, uint32_t size) {
    uint32_t copy_size = size < BIOS_SIZE ? size : BIOS_SIZE;
    memcpy(mem->bios, data, copy_size);
}

/* ---- Reads ---- */

/* Flash read handler for 0x0E region */
static uint8_t flash_read8(GBAMemory *mem, uint32_t addr) {
    uint32_t offset = addr & 0xFFFF;
    if (mem->flash_mode == 1) {
        /* ID mode: return manufacturer/device ID */
        if (offset == 0) return mem->flash_mfr;
        if (offset == 1) return mem->flash_dev;
        return 0;
    }
    return mem->sram[(mem->flash_bank * 0x10000 + offset) & (SRAM_SIZE - 1)];
}

uint8_t gba_mem_read8(GBAMemory *mem, uint32_t addr) {
    uint32_t offset;
    uint32_t page = (addr >> 24) & 0xFF;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        return mem->io[offset];
    }

    /* Flash/SRAM region */
    if (page == 0x0E || page == 0x0F) {
        return flash_read8(mem, addr);
    }

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return 0;
    return region[offset];
}

uint16_t gba_mem_read16(GBAMemory *mem, uint32_t addr) {
    uint32_t offset;
    addr &= ~1u;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        return io_read16(mem, offset);
    }

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return 0;
    return (uint16_t)(region[offset] | (region[offset + 1] << 8));
}

uint32_t gba_mem_read32(GBAMemory *mem, uint32_t addr) {
    uint32_t offset;
    addr &= ~3u;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        return io_read32(mem, offset);
    }

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return 0;
    return (uint32_t)(region[offset]
         | (region[offset + 1] << 8)
         | (region[offset + 2] << 16)
         | (region[offset + 3] << 24));
}

/* ---- Writes ---- */

/* Flash write handler for 0x0E region */
static void flash_write8(GBAMemory *mem, uint32_t addr, uint8_t val) {
    uint32_t offset = addr & 0xFFFF;

    /* Single byte write mode */
    if (mem->flash_mode == 3) {
        mem->sram[(mem->flash_bank * 0x10000 + offset) & (SRAM_SIZE - 1)] = val;
        mem->flash_mode = 0;
        mem->flash_cmd_step = 0;
        return;
    }

    /* Bank switch mode */
    if (mem->flash_mode == 4 && offset == 0x0000) {
        mem->flash_bank = val & 1;
        mem->flash_mode = 0;
        mem->flash_cmd_step = 0;
        return;
    }

    /* Command sequence detection */
    if (offset == 0x5555 && mem->flash_cmd_step == 0 && val == 0xAA) {
        mem->flash_cmd_step = 1;
        return;
    }
    if (offset == 0x2AAA && mem->flash_cmd_step == 1 && val == 0x55) {
        mem->flash_cmd_step = 2;
        return;
    }
    if (offset == 0x5555 && mem->flash_cmd_step == 2) {
        /* Execute command */
        switch (val) {
        case 0x90: /* Enter ID mode */
            mem->flash_mode = 1;
            break;
        case 0xF0: /* Exit ID mode / reset */
            mem->flash_mode = 0;
            break;
        case 0x80: /* Erase prepare */
            mem->flash_mode = 2;
            break;
        case 0x10: /* Erase entire chip (after 0x80 prepare) */
            if (mem->flash_mode == 2) {
                memset(mem->sram, 0xFF, SRAM_SIZE);
                mem->flash_mode = 0;
            }
            break;
        case 0xA0: /* Write single byte */
            mem->flash_mode = 3;
            break;
        case 0xB0: /* Bank switch (128KB flash) */
            mem->flash_mode = 4;
            break;
        default:
            mem->flash_mode = 0;
            break;
        }
        mem->flash_cmd_step = 0;
        return;
    }

    /* Sector erase (4KB sectors, command sent to sector base after erase prepare) */
    if (mem->flash_mode == 2 && mem->flash_cmd_step == 2 && val == 0x30) {
        uint32_t sector_base = (mem->flash_bank * 0x10000 + (offset & 0xF000)) & (SRAM_SIZE - 1);
        memset(&mem->sram[sector_base], 0xFF, 0x1000);
        mem->flash_mode = 0;
        mem->flash_cmd_step = 0;
        return;
    }

    /* Direct 0xF0 reset (can be sent without command sequence) */
    if (val == 0xF0) {
        mem->flash_mode = 0;
        mem->flash_cmd_step = 0;
        return;
    }

    mem->flash_cmd_step = 0;
}

void gba_mem_write8(GBAMemory *mem, uint32_t addr, uint8_t val) {
    uint32_t offset;
    uint32_t page = (addr >> 24) & 0xFF;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        io_do_write8(mem, offset, val);
        return;
    }

    if (is_rom_page(addr))
        return;

    /* Flash/SRAM region */
    if (page == 0x0E || page == 0x0F) {
        flash_write8(mem, addr, val);
        return;
    }

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return;
    region[offset] = val;
}

void gba_mem_write16(GBAMemory *mem, uint32_t addr, uint16_t val) {
    uint32_t offset;
    addr &= ~1u;
    val &= 0xFFFF;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        io_do_write16(mem, offset, val);
        return;
    }

    if (is_rom_page(addr))
        return;

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return;
    region[offset] = val & 0xFF;
    region[offset + 1] = (val >> 8) & 0xFF;
}

void gba_mem_write32(GBAMemory *mem, uint32_t addr, uint32_t val) {
    uint32_t offset;
    addr &= ~3u;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        io_do_write32(mem, offset, val);
        return;
    }

    if (is_rom_page(addr))
        return;

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return;
    region[offset] = val & 0xFF;
    region[offset + 1] = (val >> 8) & 0xFF;
    region[offset + 2] = (val >> 16) & 0xFF;
    region[offset + 3] = (val >> 24) & 0xFF;
}
