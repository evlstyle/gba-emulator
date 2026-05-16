# cython: boundscheck=False, wraparound=False, cdivision=True
"""GBA Audio Processing Unit — Direct Sound (FIFO A/B) and PSG stubs.

The GBA generates audio from two subsystems:
  1. Direct Sound: Two 8-bit signed PCM channels fed by 32-byte FIFOs
  2. PSG: Four legacy channels inherited from GBC (not yet implemented)

Output is generated at 32768 Hz (GBA clock / 512) and streamed to the host.

FIFO playback flow (see GBATEK "GBA Sound DMA"):
  1. Game writes 4 PCM samples (32 bits) to FIFO register (0x040000A0/A4)
  2. Timer 0 or 1 overflows at the desired sample rate (e.g. ~16384 Hz)
  3. On overflow, one byte is consumed from the FIFO → becomes current_sample
  4. When FIFO level drops to ≤16 bytes, DMA refill is triggered automatically
  5. Mixer runs at 32768 Hz, producing stereo int16 output from current_sample

The IIR low-pass filter smooths the harsh 8-bit PCM steps:
  y[n] = y[n-1] + α * (x[n] - y[n-1])
This is a single-pole exponential moving average with cutoff ≈ α * fs / (2π).
At α=0.4, fs=32768 Hz, the -3dB point is roughly 2 kHz — enough to remove
the worst of the quantization staircase while preserving musical detail.
"""

cimport cython

# GBA master clock = 16,777,216 Hz (2^24)
# Output sample rate = 32768 Hz (2^15)
# Cycles per output sample = 512 (2^9)
DEF CYCLES_PER_SAMPLE = 512
DEF SAMPLE_RATE = 32768
DEF FIFO_CAPACITY = 32  # Each FIFO holds 32 bytes (per GBATEK)

# Maximum samples per frame: 280896 cycles/frame / 512 cycles/sample ≈ 549
DEF MAX_FRAME_SAMPLES = 600


cdef class APU:
    """GBA audio mixer: Direct Sound FIFOs + sample output buffer."""

    # FIFO ring buffers (32 bytes each)
    cdef unsigned char fifo_a[FIFO_CAPACITY]
    cdef unsigned char fifo_b[FIFO_CAPACITY]
    cdef int fifo_a_read, fifo_a_write, fifo_a_size
    cdef int fifo_b_read, fifo_b_write, fifo_b_size

    # Track whether FIFOs have ever been written to (prevents spurious DMA)
    cdef bint fifo_a_active
    cdef bint fifo_b_active

    # Current FIFO output samples (8-bit signed, held until next timer tick)
    cdef int current_sample_a
    cdef int current_sample_b

    # Cycle accumulator for output sample generation
    cdef int cycle_counter

    # Output sample buffer (stereo int16: L, R, L, R, ...)
    cdef short sample_buffer[MAX_FRAME_SAMPLES * 2]
    cdef int sample_count

    # Low-pass filter state (simple single-pole IIR)
    cdef double lpf_left, lpf_right

    # References to other subsystems
    cdef public object memory   # CMemory — for reading SOUNDCNT registers
    cdef public object dma      # DMA controller — for FIFO refill requests

    # Master enable
    cdef public bint enabled

    def __init__(self):
        self.fifo_a_read = 0
        self.fifo_a_write = 0
        self.fifo_a_size = 0
        self.fifo_a_active = False
        self.fifo_b_read = 0
        self.fifo_b_write = 0
        self.fifo_b_size = 0
        self.fifo_b_active = False
        self.current_sample_a = 0
        self.current_sample_b = 0
        self.cycle_counter = 0
        self.sample_count = 0
        self.lpf_left = 0.0
        self.lpf_right = 0.0
        self.memory = None
        self.dma = None
        self.enabled = True

    # ------------------------------------------------------------------
    # FIFO write interface (called when game writes to 0x040000A0/A4)
    # ------------------------------------------------------------------

    cpdef write_fifo_a(self, unsigned int value32):
        """Push 4 bytes into FIFO A (from a 32-bit write to 0x040000A0)."""
        cdef int i
        cdef unsigned char byte
        self.fifo_a_active = True
        for i in range(4):
            if self.fifo_a_size < FIFO_CAPACITY:
                byte = (value32 >> (i * 8)) & 0xFF
                self.fifo_a[self.fifo_a_write] = byte
                self.fifo_a_write = (self.fifo_a_write + 1) % FIFO_CAPACITY
                self.fifo_a_size += 1

    cpdef write_fifo_b(self, unsigned int value32):
        """Push 4 bytes into FIFO B (from a 32-bit write to 0x040000A4)."""
        cdef int i
        cdef unsigned char byte
        self.fifo_b_active = True
        for i in range(4):
            if self.fifo_b_size < FIFO_CAPACITY:
                byte = (value32 >> (i * 8)) & 0xFF
                self.fifo_b[self.fifo_b_write] = byte
                self.fifo_b_write = (self.fifo_b_write + 1) % FIFO_CAPACITY
                self.fifo_b_size += 1

    cpdef reset_fifo_a(self):
        """Clear FIFO A (triggered by SOUNDCNT_H bit 11)."""
        self.fifo_a_read = 0
        self.fifo_a_write = 0
        self.fifo_a_size = 0
        self.current_sample_a = 0

    cpdef reset_fifo_b(self):
        """Clear FIFO B (triggered by SOUNDCNT_H bit 15)."""
        self.fifo_b_read = 0
        self.fifo_b_write = 0
        self.fifo_b_size = 0
        self.current_sample_b = 0

    # ------------------------------------------------------------------
    # Timer overflow → consume FIFO sample
    # ------------------------------------------------------------------

    cpdef on_timer_overflow(self, int timer_id, int overflows):
        """Called when Timer 0 or 1 overflows.

        SOUNDCNT_H bit 10 selects FIFO A's timer (0 or 1).
        SOUNDCNT_H bit 14 selects FIFO B's timer (0 or 1).
        Each overflow consumes one byte from the FIFO.  The consumed byte
        becomes the "current sample" held until the next overflow — this is
        how the sample rate is determined by the timer frequency.
        """
        cdef unsigned int soundcnt_h
        cdef int fifo_a_timer, fifo_b_timer, i

        if self.memory is None:
            return

        # Only process if sound master is enabled (SOUNDCNT_X bit 7)
        if not (self.memory.read16(0x04000084) & 0x80):
            return

        soundcnt_h = self.memory.read16(0x04000082)
        fifo_a_timer = 1 if (soundcnt_h & (1 << 10)) else 0
        fifo_b_timer = 1 if (soundcnt_h & (1 << 14)) else 0

        for i in range(overflows):
            if timer_id == fifo_a_timer:
                self._consume_fifo_a()
            if timer_id == fifo_b_timer:
                self._consume_fifo_b()

    cdef void _consume_fifo_a(self):
        """Pop one byte from FIFO A and interpret as signed 8-bit PCM.

        Raw byte 0-127 is positive, 128-255 is negative (two's complement).
        When the FIFO drops to ≤16 bytes, we request a DMA refill — the DMA
        controller will do a 'special' timing transfer to replenish the FIFO.
        """
        cdef unsigned char raw_byte
        if self.fifo_a_size > 0:
            raw_byte = self.fifo_a[self.fifo_a_read]
            self.fifo_a_read = (self.fifo_a_read + 1) % FIFO_CAPACITY
            self.fifo_a_size -= 1
            if raw_byte >= 128:
                self.current_sample_a = <int>raw_byte - 256
            else:
                self.current_sample_a = <int>raw_byte
        # Request DMA refill when FIFO is running low
        if self.fifo_a_size <= 16 and self.dma is not None:
            self.dma.check_and_run('special')

    cdef void _consume_fifo_b(self):
        """Pop one byte from FIFO B — same logic as _consume_fifo_a."""
        cdef unsigned char raw_byte
        if self.fifo_b_size > 0:
            raw_byte = self.fifo_b[self.fifo_b_read]
            self.fifo_b_read = (self.fifo_b_read + 1) % FIFO_CAPACITY
            self.fifo_b_size -= 1
            if raw_byte >= 128:
                self.current_sample_b = <int>raw_byte - 256
            else:
                self.current_sample_b = <int>raw_byte
        # Request DMA refill when FIFO is running low
        if self.fifo_b_size <= 16 and self.dma is not None:
            self.dma.check_and_run('special')

    # ------------------------------------------------------------------
    # Tick — generate output samples at 32768 Hz
    # ------------------------------------------------------------------

    cpdef tick(self, int cycles):
        """Advance the audio mixer by *cycles* CPU cycles.

        Generates one output sample every 512 cycles (32768 Hz).
        The mixer reads SOUNDCNT_H to determine volume and stereo routing,
        applies the IIR low-pass filter, clamps to int16, and stores in the
        sample buffer for later retrieval by flush_samples().
        """
        cdef unsigned int soundcnt_h, soundcnt_x
        cdef int sample_a, sample_b, left, right, discard
        cdef bint a_left, a_right, b_left, b_right, a_full_vol, b_full_vol
        # Low-pass filter coefficient: smooths harsh 8-bit PCM transitions.
        # This is the α parameter of a single-pole IIR filter:
        #   y[n] = y[n-1] + α * (x[n] - y[n-1])
        # Lower α = more smoothing (heavier low-pass).
        # α ≈ 0.4 gives a -3dB cutoff around 2 kHz at 32768 Hz sample rate,
        # which removes high-frequency quantization noise from 8-bit audio
        # while preserving the musical content.
        cdef double alpha = 0.4

        if not self.enabled or self.memory is None:
            self.cycle_counter += cycles
            discard = self.cycle_counter // CYCLES_PER_SAMPLE
            self.cycle_counter %= CYCLES_PER_SAMPLE
            return

        # Read sound control registers
        soundcnt_h = self.memory.read16(0x04000082)
        soundcnt_x = self.memory.read16(0x04000084)

        # Bit 7 of SOUNDCNT_X: master sound enable
        if not (soundcnt_x & 0x80):
            self.cycle_counter += cycles
            discard = self.cycle_counter // CYCLES_PER_SAMPLE
            self.cycle_counter %= CYCLES_PER_SAMPLE
            return

        # SOUNDCNT_H decode
        a_full_vol = (soundcnt_h & (1 << 2)) != 0   # Bit 2: A volume (0=50%, 1=100%)
        b_full_vol = (soundcnt_h & (1 << 3)) != 0   # Bit 3: B volume
        a_right    = (soundcnt_h & (1 << 8)) != 0    # Bit 8: A → Right
        a_left     = (soundcnt_h & (1 << 9)) != 0    # Bit 9: A → Left
        b_right    = (soundcnt_h & (1 << 12)) != 0   # Bit 12: B → Right
        b_left     = (soundcnt_h & (1 << 13)) != 0   # Bit 13: B → Left

        # Scale FIFO samples: 8-bit signed (-128..127) → ~16-bit range
        # Multiply by 256 for full volume, 128 for half volume
        sample_a = self.current_sample_a * (256 if a_full_vol else 128)
        sample_b = self.current_sample_b * (256 if b_full_vol else 128)

        self.cycle_counter += cycles
        while self.cycle_counter >= CYCLES_PER_SAMPLE:
            self.cycle_counter -= CYCLES_PER_SAMPLE

            if self.sample_count >= MAX_FRAME_SAMPLES:
                break

            # Mix to stereo
            left = 0
            right = 0
            if a_left:
                left += sample_a
            if a_right:
                right += sample_a
            if b_left:
                left += sample_b
            if b_right:
                right += sample_b

            # Apply single-pole IIR low-pass filter to smooth harsh 8-bit steps.
            # State variables lpf_left/lpf_right hold the filter memory (y[n-1]).
            self.lpf_left += alpha * (<double>left - self.lpf_left)
            self.lpf_right += alpha * (<double>right - self.lpf_right)
            left = <int>self.lpf_left
            right = <int>self.lpf_right

            # Clamp to int16 range
            if left > 32767:
                left = 32767
            elif left < -32768:
                left = -32768
            if right > 32767:
                right = 32767
            elif right < -32768:
                right = -32768

            self.sample_buffer[self.sample_count * 2] = <short>left
            self.sample_buffer[self.sample_count * 2 + 1] = <short>right
            self.sample_count += 1

    # ------------------------------------------------------------------
    # Output — flush sample buffer for host audio playback
    # ------------------------------------------------------------------

    cpdef bytes flush_samples(self):
        """Return accumulated samples as bytes (stereo int16 LE) and reset."""
        cdef int count = self.sample_count
        if count == 0:
            return b''
        self.sample_count = 0
        # Return raw bytes: pairs of int16 (left, right)
        cdef bytearray out = bytearray(count * 4)  # 2 channels × 2 bytes
        cdef int i
        cdef short val
        for i in range(count * 2):
            val = self.sample_buffer[i]
            out[i * 2] = <unsigned char>(val & 0xFF)
            out[i * 2 + 1] = <unsigned char>((val >> 8) & 0xFF)
        return bytes(out)

    @property
    def sample_rate(self):
        return SAMPLE_RATE
