// Timing model of the two input banks, the 25 MHz SPI link and the engine, stepped by the traffic-slider page.
// Same rules as simulate() in train/governor_study.py. twin/verify_slider.py checks it against the real RTL.
const HZ = 125e6, TX = 3073 * 40 + 45, CYC = [67838, 106322, 143685, 282620], GAP_BUSY = 1, GAP_IDLE = 2;

// Photo code: bits 0-7 class at exits 1-4, bits 8-9 true class, bits 10-11 confident enough at exits 1 and 2.
const classAt = (code, exit) => code >> 2 * (exit - 1) & 3;
const truth = code => code >> 8 & 3;
const confident = (code, stage) => code >> 10 + stage & 1;

class Chip {
  constructor(mode, photos) { Object.assign(this, {mode, photos, arrivals: [], rx: null, waiting: [], cur: null, t0: 0, stage: 0, t: 0}); }
  arrive(id, t) { this.arrivals.push({id, t}); }
  busyLink() { return this.waiting.length > 0 || this.rx !== null; }
  finishes() {                                  // does the answer leave at this stage?
    const code = this.photos[this.cur.id % this.photos.length], m = this.mode;
    if (this.stage < 2) return m !== 'careful' && confident(code, this.stage) && (m === 'fast' || this.busyLink());
    if (this.stage === 2) return m === 'fast' || (m === 'auto' && this.busyLink());
    return true;
  }
  // Process every event up to cycle `until`. All arrivals up to that cycle must already be queued.
  run(until, onAnswer, onDrop) {
    for (;;) {
      const next = this.arrivals[0];
      const ta = next ? Math.max(this.t, next.t, this.rx ? this.rx.done : 0) : Infinity;
      const tc = this.rx ? this.rx.done : Infinity;
      const te = this.cur ? this.t0 + CYC[this.stage] : Infinity;
      const t = Math.min(ta, tc, te);
      if (t > until) return;
      this.t = t;
      let gap = GAP_IDLE;
      if (t === te) {
        if (this.finishes()) {
          const f = this.cur;
          this.cur = null; gap = GAP_BUSY;
          onAnswer(f, this.stage + 1, t);
        } else this.stage++;
      } else if (t === tc) {
        this.waiting.push(this.rx.frame); this.rx = null;
      } else {
        this.arrivals.shift();
        if (this.waiting.length + (this.cur ? 1 : 0) < 2) this.rx = {frame: next, done: t + TX};
        else onDrop(next, t);
      }
      if (!this.cur && this.waiting.length) { this.cur = this.waiting.shift(); this.t0 = t + gap; this.stage = 0; }
    }
  }
}
if (typeof module !== 'undefined') module.exports = {Chip, classAt, truth, HZ, TX, CYC};
