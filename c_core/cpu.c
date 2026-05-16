/*
 * cpu.c — GBA ARM7TDMI CPU core
 *
 * Implements CPU initialization, mode switching, interrupt handling,
 * and the main step/run loop. Translates logic from gba/cpu.pyx.
 */

#include "gba_core.h"

/* ====================================================================
 * Initialization
 * ==================================================================== */

void gba_cpu_init(GBACPU *cpu, GBAMemory *mem) {
    memset(cpu->regs, 0, sizeof(cpu->regs));
    cpu->cpsr = MODE_SYS | CPSR_I;
    memset(cpu->spsr, 0, sizeof(cpu->spsr));
    memset(cpu->banked_sp, 0, sizeof(cpu->banked_sp));
    memset(cpu->banked_lr, 0, sizeof(cpu->banked_lr));
    memset(cpu->fiq_regs, 0, sizeof(cpu->fiq_regs));
    memset(cpu->usr_regs, 0, sizeof(cpu->usr_regs));

    cpu->regs[REG_SP] = DEFAULT_SP;
    cpu->regs[REG_PC] = ROM_START;
    cpu->banked_sp[0] = DEFAULT_SP; /* USR/SYS bank */

    cpu->halted = 0;
    cpu->cycles = 0;
    cpu->mem = mem;
}

/* ====================================================================
 * Mode switching
 * ==================================================================== */

void gba_cpu_switch_mode(GBACPU *cpu, uint32_t new_mode) {
    uint32_t old_mode = cpu->cpsr & 0x1F;
    int old_bank, new_bank, i;

    if (old_mode == new_mode) {
        cpu->cpsr = (cpu->cpsr & ~0x1F) | new_mode;
        return;
    }

    /* Save current SP/LR to old mode's bank */
    old_bank = gba_mode_bank(old_mode);
    cpu->banked_sp[old_bank] = cpu->regs[REG_SP];
    cpu->banked_lr[old_bank] = cpu->regs[REG_LR];

    /* Handle FIQ r8-r12 banking */
    if (old_mode == MODE_FIQ && new_mode != MODE_FIQ) {
        /* Leaving FIQ: save FIQ r8-r12, restore normal r8-r12 */
        for (i = 0; i < 5; i++) {
            cpu->fiq_regs[i] = cpu->regs[8 + i];
            cpu->regs[8 + i] = cpu->usr_regs[i];
        }
    } else if (old_mode != MODE_FIQ && new_mode == MODE_FIQ) {
        /* Entering FIQ: save normal r8-r12, load FIQ r8-r12 */
        for (i = 0; i < 5; i++) {
            cpu->usr_regs[i] = cpu->regs[8 + i];
            cpu->regs[8 + i] = cpu->fiq_regs[i];
        }
    }

    /* Update CPSR mode bits */
    cpu->cpsr = (cpu->cpsr & ~0x1F) | new_mode;

    /* Load new mode's banked SP/LR */
    new_bank = gba_mode_bank(new_mode);
    cpu->regs[REG_SP] = cpu->banked_sp[new_bank];
    cpu->regs[REG_LR] = cpu->banked_lr[new_bank];
}

/* ====================================================================
 * Interrupt handling
 * ==================================================================== */

void gba_cpu_check_interrupts(GBACPU *cpu) {
    uint16_t ime, ie, if_;

    if (cpu->cpsr & CPSR_I)
        return;

    ime = io_read16(cpu->mem, IO_IME);
    if (!(ime & 1))
        return;

    ie  = io_read16(cpu->mem, IO_IE);
    if_ = io_read16(cpu->mem, IO_IF);

    if (ie & if_)
        gba_cpu_raise_irq(cpu);
}

void gba_cpu_raise_irq(GBACPU *cpu) {
    uint32_t lr_val;
    uint16_t ie, if_, fired;
    uint32_t bios_if_addr, old_bios_if;

    /* Save CPSR to SPSR_irq */
    cpu->spsr[gba_mode_bank(MODE_IRQ)] = cpu->cpsr;

    /* LR_irq = PC + 4 */
    lr_val = (cpu->regs[REG_PC] + 4) & MASK_32;

    /* Un-halt */
    cpu->halted = 0;

    /* Check if there's real BIOS code at the IRQ vector */
    if (gba_mem_read32(cpu->mem, VECTOR_IRQ) != 0) {
        /* Real BIOS — jump to IRQ vector */
        gba_cpu_switch_mode(cpu, MODE_IRQ);
        cpu->regs[REG_LR] = lr_val;
        cpu->cpsr |= CPSR_I;
        cpu->cpsr &= ~CPSR_T;
        cpu->regs[REG_PC] = VECTOR_IRQ;
    } else {
        /* HLE IRQ: emulate what the BIOS IRQ handler does */
        ie  = io_read16(cpu->mem, IO_IE);
        if_ = io_read16(cpu->mem, IO_IF);
        fired = ie & if_;

        /* Acknowledge fired interrupts */
        io_write16_raw(cpu->mem, IO_IF, if_ & ~fired);

        /* Set BIOS IRQ flags at 0x03FFFFF8 (used by IntrWait) */
        bios_if_addr = 0x03FFFFF8;
        old_bios_if = gba_mem_read16(cpu->mem, bios_if_addr);
        gba_mem_write16(cpu->mem, bios_if_addr, (uint16_t)(old_bios_if | fired));
    }
}

/* ====================================================================
 * Main step / run loop
 * ==================================================================== */

int gba_cpu_step(GBACPU *cpu) {
    uint32_t pc, instruction, pipeline_pc;
    int cycles;

    /* Always check interrupts — they can un-halt the CPU */
    gba_cpu_check_interrupts(cpu);

    if (cpu->halted)
        return 1;

    if (cpu->cpsr & CPSR_T) {
        /* Thumb mode */
        pc = cpu->regs[REG_PC];
        instruction = gba_mem_read16(cpu->mem, pc);

        /* Set pipeline: PC points 2 instructions ahead */
        pipeline_pc = (pc + 4) & MASK_32;
        cpu->regs[REG_PC] = pipeline_pc;

        cycles = gba_execute_thumb(cpu, (uint16_t)instruction);

        /* If PC unchanged (no branch), advance to next instruction */
        if (cpu->regs[REG_PC] == pipeline_pc)
            cpu->regs[REG_PC] = (pc + 2) & MASK_32;
    } else {
        /* ARM mode */
        pc = cpu->regs[REG_PC];
        instruction = gba_mem_read32(cpu->mem, pc);

        /* Set pipeline: PC points 2 instructions ahead */
        pipeline_pc = (pc + 8) & MASK_32;
        cpu->regs[REG_PC] = pipeline_pc;

        cycles = gba_execute_arm(cpu, instruction);

        /* If PC unchanged (no branch), advance to next instruction */
        if (cpu->regs[REG_PC] == pipeline_pc)
            cpu->regs[REG_PC] = (pc + 4) & MASK_32;
    }

    cpu->cycles += cycles;
    return cycles;
}

int gba_cpu_run(GBACPU *cpu, int target_cycles) {
    int total = 0;
    while (total < target_cycles) {
        total += gba_cpu_step(cpu);
    }
    return total;
}
