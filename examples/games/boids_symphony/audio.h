#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

namespace boids {

/// Zero-dependency real-time stereo audio player + lock-free sample tap for L01Q DSP analysis.
/// Plays either a user-supplied audio file (decoded via ffmpeg) or a built-in 128 BPM
/// procedural synthwave track, streaming raw float32le stereo to `paplay` (PulseAudio/PipeWire).
class AudioEngine {
public:
    static constexpr int kSampleRate = 44100;
    static constexpr int kWindowSize = 512;

    ~AudioEngine() { stop(); }

    void start(const std::string& file_path = "") {
        stop();
        running_.store(true, std::memory_order_release);
        file_path_ = file_path;
        thread_ = std::thread([this]() { run_loop(); });
    }

    void stop() {
        running_.store(false, std::memory_order_release);
        if (thread_.joinable()) thread_.join();
    }

    void set_muted(bool m) noexcept { muted_.store(m, std::memory_order_relaxed); }
    bool is_muted() const noexcept { return muted_.load(std::memory_order_relaxed); }

    /// Copy the latest `kWindowSize` mono samples for L01Q 8-band spectrum analysis.
    void copy_window(float* dst) const noexcept {
        const uint32_t w = write_pos_.load(std::memory_order_acquire);
        for (int i = 0; i < kWindowSize; ++i) {
            dst[i] = ring_[(w - static_cast<uint32_t>(kWindowSize) + static_cast<uint32_t>(i)) & (kRingSize - 1)];
        }
    }

private:
    static constexpr uint32_t kRingSize = 4096;
    std::array<float, kRingSize> ring_{};
    std::atomic<uint32_t> write_pos_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> muted_{false};
    std::string file_path_;
    std::thread thread_;

    void push_mono(float s) noexcept {
        const uint32_t w = write_pos_.load(std::memory_order_relaxed);
        ring_[w & (kRingSize - 1)] = s;
        write_pos_.store(w + 1, std::memory_order_release);
    }

    void run_loop() {
        FILE* out = popen("paplay --raw --rate=44100 --format=float32le --channels=2 2>/dev/null", "w");
        FILE* in_dec = nullptr;
        if (!file_path_.empty()) {
            const std::string cmd = "ffmpeg -v quiet -stream_loop -1 -i \"" + file_path_
                                  + "\" -f f32le -ac 2 -ar 44100 - 2>/dev/null";
            in_dec = popen(cmd.c_str(), "r");
        }

        constexpr int kChunk = 512;
        std::array<float, kChunk * 2> stereo{};
        uint64_t sample_idx = 0;
        uint32_t noise_state = 0x12345678u;

        // Musical pentatonic / synthwave chord progression (A minor -> F -> C -> G)
        constexpr float kBassHz[4] = {55.0f, 43.654f, 65.406f, 49.0f};
        constexpr float kArpNotes[4][4] = {
            {220.0f, 261.63f, 329.63f, 440.0f},
            {174.61f, 220.0f, 261.63f, 349.23f},
            {261.63f, 329.63f, 392.0f, 523.25f},
            {196.0f, 246.94f, 293.66f, 392.0f}
        };

        double bass_ph = 0.0, arp_ph = 0.0, pad_ph1 = 0.0, pad_ph2 = 0.0;
        constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
        constexpr double kBpm = 128.0;
        constexpr double kSecPerBeat = 60.0 / kBpm;

        while (running_.load(std::memory_order_acquire)) {
            bool read_ok = false;
            if (in_dec) {
                const std::size_t got = std::fread(stereo.data(), sizeof(float), stereo.size(), in_dec);
                if (got == stereo.size()) read_ok = true;
            }

            if (!read_ok) {
                // Built-in procedural 128 BPM synthwave track with rich sub-bass, mids, and highs!
                for (int i = 0; i < kChunk; ++i) {
                    const double t = static_cast<double>(sample_idx++) / static_cast<double>(kSampleRate);
                    const double beat = t / kSecPerBeat;
                    const int bar = (static_cast<int>(beat) / 4) & 3;
                    const double beat_frac = beat - std::floor(beat);
                    const double step16 = beat * 4.0;
                    const int s16_idx = static_cast<int>(step16) & 15;
                    const double s16_frac = step16 - std::floor(step16);

                    // 1. Punchy 4-on-the-floor Kick (Sub-bass + Bass)
                    const double kick_env = std::exp(-beat_frac * 9.5);
                    const double kick_freq = 44.0 + 140.0 * std::exp(-beat_frac * 32.0);
                    const double kick = std::sin(kTwoPi * kick_freq * beat_frac * kSecPerBeat) * kick_env * 0.55;

                    // 2. Rolling 16th-note Synth Bass
                    const double bass_hz = kBassHz[bar] * ((s16_idx & 3) == 2 ? 2.0 : 1.0);
                    bass_ph += kTwoPi * bass_hz / kSampleRate;
                    if (bass_ph > kTwoPi) bass_ph -= kTwoPi;
                    const double bass_env = std::exp(-s16_frac * 4.5);
                    const double bass = std::tanh(std::sin(bass_ph) * 2.2 + std::sin(bass_ph * 2.0) * 0.7) * bass_env * 0.28;

                    // 3. Sparkling Synth Arpeggio (Mids / Upper-Mids)
                    const double arp_hz = kArpNotes[bar][s16_idx & 3] * ((s16_idx >= 8) ? 2.0 : 1.0);
                    arp_ph += kTwoPi * arp_hz / kSampleRate;
                    if (arp_ph > kTwoPi) arp_ph -= kTwoPi;
                    const double arp_env = std::exp(-s16_frac * 6.0);
                    const double arp = (std::sin(arp_ph) * 0.65 + std::sin(arp_ph * 3.0) * 0.25) * arp_env * 0.22;

                    // 4. Shimmering Detuned Pad
                    const double pad_hz = kArpNotes[bar][0];
                    pad_ph1 += kTwoPi * pad_hz / kSampleRate;
                    pad_ph2 += kTwoPi * (pad_hz * 1.503) / kSampleRate;
                    if (pad_ph1 > kTwoPi) pad_ph1 -= kTwoPi;
                    if (pad_ph2 > kTwoPi) pad_ph2 -= kTwoPi;
                    const double pad = (std::sin(pad_ph1) + std::sin(pad_ph2) * 0.7) * 0.10;

                    // 5. Crisp Snare (beats 1 & 3) + 16th Hi-Hat (Highs / Air)
                    noise_state = noise_state * 1664525u + 1013904223u;
                    const double white = (static_cast<double>(noise_state >> 9) / 4194304.0) - 1.0;
                    const int beat_in_bar = static_cast<int>(beat) & 3;
                    const double snare = ((beat_in_bar == 1 || beat_in_bar == 3) ? std::exp(-beat_frac * 16.0) : 0.0) * white * 0.26;
                    const double hat_amp = (s16_idx & 1) ? 0.14 : 0.07;
                    const double hat = std::exp(-s16_frac * 28.0) * white * hat_amp;

                    const double mix = kick + bass + arp + pad + snare + hat;
                    const float l = static_cast<float>(std::clamp(mix + arp * 0.25, -0.95, 0.95));
                    const float r = static_cast<float>(std::clamp(mix - arp * 0.25, -0.95, 0.95));
                    stereo[static_cast<std::size_t>(i * 2 + 0)] = l;
                    stereo[static_cast<std::size_t>(i * 2 + 1)] = r;
                }
            }

            for (int i = 0; i < kChunk; ++i) {
                push_mono(0.5f * (stereo[static_cast<std::size_t>(i * 2)] + stereo[static_cast<std::size_t>(i * 2 + 1)]));
            }

            if (out) {
                if (muted_.load(std::memory_order_relaxed)) {
                    std::array<float, kChunk * 2> zeros{};
                    std::fwrite(zeros.data(), sizeof(float), zeros.size(), out);
                } else {
                    std::fwrite(stereo.data(), sizeof(float), stereo.size(), out);
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(11));
            }
        }

        if (in_dec) pclose(in_dec);
        if (out) pclose(out);
    }
};

} // namespace boids
