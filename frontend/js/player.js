/**
 * Multi-track synchronized media player + Web Audio plucked guitar synthesizer.
 */

export class GuitarSynth {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.volume = 0.45;
    this.enabled = true;
  }

  ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.enabled ? this.volume : 0;
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume();
    }
  }

  setVolume(vol, enabled) {
    this.volume = vol;
    this.enabled = enabled;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(enabled ? vol : 0, this.ctx.currentTime, 0.02);
    }
  }

  pluckMidi(midi, velocity = 0.7, durationSec = 0.7, delaySec = 0) {
    if (!this.enabled && delaySec === 0) {
      // Allow manual preview clicks even if synth track muted during playback
    }
    this.ensureContext();
    const now = this.ctx.currentTime + delaySec;
    const freq = 440 * Math.pow(2, (midi - 69) / 12);
    const dur = Math.min(2.2, Math.max(0.22, durationSec));

    // Warm plucked acoustic guitar tone: filtered triangle + sawtooth body
    const osc1 = this.ctx.createOscillator();
    const osc2 = this.ctx.createOscillator();
    const filter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();

    osc1.type = "triangle";
    osc1.frequency.setValueAtTime(freq, now);
    osc2.type = "sawtooth";
    osc2.frequency.setValueAtTime(freq * 1.0015, now);

    filter.type = "lowpass";
    filter.frequency.setValueAtTime(Math.min(5200, freq * 6.5), now);
    filter.frequency.exponentialRampToValueAtTime(Math.max(320, freq * 1.6), now + dur * 0.75);
    filter.Q.value = 1.4;

    const peak = Math.max(0.05, Math.min(0.32, velocity * 0.28));
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + dur);

    const osc2Gain = this.ctx.createGain();
    osc2Gain.gain.value = 0.35;

    osc1.connect(filter);
    osc2.connect(osc2Gain);
    osc2Gain.connect(filter);
    filter.connect(gain);
    gain.connect(this.masterGain);

    osc1.start(now);
    osc2.start(now);
    osc1.stop(now + dur + 0.03);
    osc2.stop(now + dur + 0.03);
  }

  strumChord(frets, tuningMidi, capo = 0) {
    this.ensureContext();
    const prevEnabled = this.enabled;
    if (!prevEnabled && this.masterGain) {
      this.masterGain.gain.setValueAtTime(Math.max(0.35, this.volume), this.ctx.currentTime);
    }
    let idx = 0;
    for (let s = 0; s < 6; s++) {
      const f = frets[s];
      if (f < 0) continue;
      const midi = tuningMidi[s] + capo + f;
      this.pluckMidi(midi, 0.72, 1.2, idx * 0.032);
      idx++;
    }
    if (!prevEnabled && this.masterGain) {
      this.masterGain.gain.setTargetAtTime(0, this.ctx.currentTime + 1.4, 0.05);
    }
  }
}

export class MultiTrackPlayer {
  constructor({ videoEl, onTimeUpdate, onPlayStateChange }) {
    this.videoEl = videoEl;
    this.onTimeUpdate = onTimeUpdate;
    this.onPlayStateChange = onPlayStateChange;

    this.synth = new GuitarSynth();
    this.audios = {}; // key -> HTMLAudioElement
    this.stemState = {
      original: { enabled: false, volume: 0.75 },
      guitar: { enabled: true, volume: 0.95 },
      backing: { enabled: false, volume: 0.0 },
      synth: { enabled: true, volume: 0.45 },
    };

    this.duration = 0;
    this.currentTime = 0;
    this.isPlaying = false;
    this.playbackRate = 1.0;
    this.loopA = null;
    this.loopB = null;
    this.hasVideo = false;

    this.notes = [];
    this._lastNoteTriggerTime = -1;
    this._rafId = null;
    this._masterKey = "original";
  }

  load(result) {
    this.stop();
    this.duration = result.duration || 0;
    this.notes = result.notes || [];
    this.loopA = null;
    this.loopB = null;

    // Clean up old audio elements
    Object.values(this.audios).forEach((a) => {
      a.pause();
      a.src = "";
    });
    this.audios = {};

    const stems = result.stems || {};
    ["original", "guitar", "backing"].forEach((key) => {
      if (stems[key]) {
        const audio = new Audio(stems[key]);
        audio.preload = "auto";
        audio.preservesPitch = true;
        audio.playbackRate = this.playbackRate;
        this.audios[key] = audio;
      }
    });

    this._masterKey = this.audios.original ? "original" : Object.keys(this.audios)[0];

    // Configure sensible default mix
    if (result.mode === "full_mix" && this.audios.guitar) {
      this.stemState.original = { enabled: true, volume: 0.45 };
      this.stemState.guitar = { enabled: true, volume: 0.95 };
      this.stemState.backing = { enabled: false, volume: 0.0 };
    } else {
      this.stemState.original = { enabled: true, volume: 0.85 };
      this.stemState.guitar = { enabled: false, volume: 0.0 };
      this.stemState.backing = { enabled: false, volume: 0.0 };
    }
    this.applyVolumes();

    if (stems.video && this.videoEl) {
      this.hasVideo = true;
      this.videoEl.src = stems.video;
      this.videoEl.muted = true;
      this.videoEl.playbackRate = this.playbackRate;
      this.videoEl.load();
    } else {
      this.hasVideo = false;
      if (this.videoEl) {
        this.videoEl.pause();
        this.videoEl.removeAttribute("src");
      }
    }

    const master = this.audios[this._masterKey];
    if (master) {
      master.onended = () => {
        this.pause();
        this.seek(0);
      };
    }
    this.seek(0);
  }

  updateNotes(notes) {
    this.notes = notes || [];
  }

  applyVolumes() {
    ["original", "guitar", "backing"].forEach((key) => {
      const a = this.audios[key];
      const st = this.stemState[key];
      if (a && st) {
        a.volume = st.enabled ? st.volume : 0;
      }
    });
    this.synth.setVolume(this.stemState.synth.volume, this.stemState.synth.enabled);
  }

  setStem(key, { enabled, volume }) {
    if (!this.stemState[key]) return;
    if (typeof enabled === "boolean") this.stemState[key].enabled = enabled;
    if (typeof volume === "number") this.stemState[key].volume = volume;
    this.applyVolumes();
  }

  setPlaybackRate(rate) {
    this.playbackRate = rate;
    Object.values(this.audios).forEach((a) => {
      a.playbackRate = rate;
    });
    if (this.hasVideo && this.videoEl) {
      this.videoEl.playbackRate = rate;
    }
  }

  async play() {
    const master = this.audios[this._masterKey];
    if (!master) return;
    this.synth.ensureContext();

    const targetTime = this.currentTime;
    Object.values(this.audios).forEach((a) => {
      if (Math.abs(a.currentTime - targetTime) > 0.05) {
        a.currentTime = targetTime;
      }
      a.playbackRate = this.playbackRate;
    });

    this._lastNoteTriggerTime = targetTime - 0.01;
    await Promise.all(
      Object.values(this.audios).map((a) => a.play().catch(() => {}))
    );

    if (this.hasVideo && this.videoEl) {
      this.videoEl.currentTime = targetTime;
      this.videoEl.play().catch(() => {});
    }

    this.isPlaying = true;
    this.onPlayStateChange?.(true);
    this._startLoop();
  }

  pause() {
    Object.values(this.audios).forEach((a) => a.pause());
    if (this.hasVideo && this.videoEl) {
      this.videoEl.pause();
    }
    this.isPlaying = false;
    this.onPlayStateChange?.(false);
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  stop() {
    this.pause();
    this.currentTime = 0;
    this._lastNoteTriggerTime = -1;
  }

  togglePlay() {
    if (this.isPlaying) {
      this.pause();
    } else {
      this.play();
    }
  }

  seek(timeSec) {
    const t = Math.max(0, Math.min(this.duration || 0, timeSec));
    this.currentTime = t;
    this._lastNoteTriggerTime = t - 0.005;
    Object.values(this.audios).forEach((a) => {
      try {
        a.currentTime = t;
      } catch (_) {}
    });
    if (this.hasVideo && this.videoEl) {
      try {
        this.videoEl.currentTime = t;
      } catch (_) {}
    }
    this.onTimeUpdate?.(t);
  }

  _startLoop() {
    if (this._rafId) cancelAnimationFrame(this._rafId);
    const tick = () => {
      if (!this.isPlaying) return;
      const master = this.audios[this._masterKey];
      if (!master) return;

      const t = master.currentTime;
      // Keep secondary stems & video tightly synced
      Object.entries(this.audios).forEach(([k, a]) => {
        if (k !== this._masterKey && Math.abs(a.currentTime - t) > 0.08) {
          a.currentTime = t;
        }
      });
      if (this.hasVideo && this.videoEl && Math.abs(this.videoEl.currentTime - t) > 0.12) {
        this.videoEl.currentTime = t;
      }

      // A-B loop check
      if (this.loopA !== null && this.loopB !== null && this.loopB > this.loopA + 0.2 && t >= this.loopB) {
        this.seek(this.loopA);
        this._rafId = requestAnimationFrame(tick);
        return;
      }

      // Trigger synth notes crossed since last frame
      if (this.stemState.synth.enabled && this.stemState.synth.volume > 0.01) {
        const prevT = this._lastNoteTriggerTime;
        if (t > prevT && t - prevT < 0.25) {
          for (let i = 0; i < this.notes.length; i++) {
            const n = this.notes[i];
            if (n.start > prevT && n.start <= t) {
              this.synth.pluckMidi(n.pitch, n.velocity, (n.end - n.start) / this.playbackRate);
            }
          }
        }
      }

      this._lastNoteTriggerTime = t;
      this.currentTime = t;
      this.onTimeUpdate?.(t);
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }
}
