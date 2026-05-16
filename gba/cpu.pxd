cdef class CPU:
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

    cpdef set_nz(self, value)
    cpdef bint check_condition(self, unsigned int cond)
    cpdef switch_mode(self, new_mode)
    cdef _save_banked(self, mode)
    cdef _load_banked(self, mode)
    cpdef check_interrupts(self)
    cpdef raise_irq(self)
    cpdef step(self)
