// Copyright (c) 2017 Personal (Binbin Zhang)
// Simplified version for FireRedVAD

#ifndef FRONTEND_FBANK_H_
#define FRONTEND_FBANK_H_

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "frontend/fft.h"

namespace vad {

static const int kS16AbsMax = 1 << 15;

class Fbank {
 public:
  Fbank(int num_bins, int sample_rate, int frame_length, int frame_shift,
        bool use_log = true, bool remove_dc_offset = true,
        bool pre_emphasis = true, float dither = 0.0f)
      : num_bins_(num_bins),
        sample_rate_(sample_rate),
        frame_length_(frame_length),
        frame_shift_(frame_shift),
        use_log_(use_log),
        remove_dc_offset_(remove_dc_offset),
        pre_emphasis_(pre_emphasis),
        dither_(dither),
        pre_emphasis_state_(0.0f) {
    fft_points_ = UpperPowerOfTwo(frame_length_);
    // generate bit reversal table and trigonometric function table
    const int fft_points_4 = fft_points_ / 4;
    bitrev_.resize(fft_points_);
    sintbl_.resize(fft_points_ + fft_points_4);
    make_sintbl(fft_points_, sintbl_.data());
    make_bitrev(fft_points_, bitrev_.data());
    InitMelFilters();
    InitWindow();
    if (fft_points_ >= 8) {
      half_fft_ = fft_points_ / 2;
      const int half_fft_4 = half_fft_ / 4;
      half_bitrev_.resize(half_fft_);
      half_sintbl_.resize(half_fft_ + half_fft_4);
      make_sintbl(half_fft_, half_sintbl_.data());
      make_bitrev(half_fft_, half_bitrev_.data());
      const int tw_n = half_fft_ / 2 + 1;
      rfft_cos_.resize(tw_n);
      rfft_sin_.resize(tw_n);
      for (int k = 0; k < tw_n; ++k) {
        double angle = M_2PI * static_cast<double>(k) /
                       static_cast<double>(fft_points_);
        rfft_cos_[k] = static_cast<float>(cos(angle));
        rfft_sin_[k] = static_cast<float>(sin(angle));
      }
    }
  }

  void InitMelFilters() {
    int num_fft_bins = fft_points_ / 2;
    float fft_bin_width = static_cast<float>(sample_rate_) / fft_points_;
    float mel_low_freq = MelScale(20.0f);  // low_freq = 20
    float mel_high_freq = MelScale(sample_rate_ / 2.0f);
    float mel_freq_delta = (mel_high_freq - mel_low_freq) / (num_bins_ + 1);
    bins_.resize(num_bins_);
    center_freqs_.resize(num_bins_);

    for (int bin = 0; bin < num_bins_; ++bin) {
      float left_mel = mel_low_freq + bin * mel_freq_delta;
      float center_mel = mel_low_freq + (bin + 1) * mel_freq_delta;
      float right_mel = mel_low_freq + (bin + 2) * mel_freq_delta;
      center_freqs_[bin] = InverseMelScale(center_mel);
      std::vector<float> this_bin(num_fft_bins);
      int first_index = -1, last_index = -1;
      for (int i = 0; i < num_fft_bins; ++i) {
        float freq = (fft_bin_width * i);
        float mel = MelScale(freq);
        if (mel > left_mel && mel < right_mel) {
          float weight;
          if (mel <= center_mel)
            weight = (mel - left_mel) / (center_mel - left_mel);
          else
            weight = (right_mel - mel) / (right_mel - center_mel);
          this_bin[i] = weight;
          if (first_index == -1) first_index = i;
          last_index = i;
        }
      }
      if (first_index == -1 || last_index < first_index) {
        fprintf(stderr, "Error: invalid mel filter\n");
        continue;
      }
      bins_[bin].first = first_index;
      int size = last_index + 1 - first_index;
      bins_[bin].second.resize(size);
      for (int i = 0; i < size; ++i) {
        bins_[bin].second[i] = this_bin[first_index + i];
      }
    }
  }

  void InitWindow() {
    window_.resize(frame_length_);
    // povey window
    double a = M_2PI / (frame_length_ - 1);
    for (int i = 0; i < frame_length_; ++i)
      window_[i] = pow(0.5 - 0.5 * cos(a * i), 0.85);
  }

  static inline float InverseMelScale(float mel_freq) {
    return 700.0f * (expf(mel_freq / 1127.0f) - 1.0f);
  }

  static inline float MelScale(float freq) {
    return 1127.0f * logf(1.0f + freq / 700.0f);
  }

  static int UpperPowerOfTwo(int n) {
    return static_cast<int>(pow(2, ceil(log(n) / log(2))));
  }

  // pre emphasis
  void PreEmphasis(float coeff, std::vector<float>* data) const {
    if (coeff == 0.0) return;
    for (int i = data->size() - 1; i > 0; i--)
      (*data)[i] -= coeff * (*data)[i - 1];
    (*data)[0] -= coeff * (*data)[0];
  }

  // Apply window on data in place
  void ApplyWindow(std::vector<float>* data) const {
    for (size_t i = 0; i < window_.size(); ++i) {
      (*data)[i] *= window_[i];
    }
  }

  int NumFrames(int num_samples) const {
    if (num_samples < frame_length_) return 0;
    return 1 + ((num_samples - frame_length_) / frame_shift_);
  }

  // Compute fbank feat, return num frames
  // Output is flattened: [num_frames * num_bins]
  int Compute(const std::vector<float>& wave, std::vector<float>* feat) {
    if (!feat) return 0;
    int num_frames = NumFrames(static_cast<int>(wave.size()));
    if (num_frames <= 0) return 0;
    feat->resize(static_cast<size_t>(num_frames) * num_bins_);
    return ComputeImpl(wave.data(), static_cast<int>(wave.size()), feat->data(),
                       pre_emphasis_state_);
  }

  // Stateless thread-safe computation with zero mutable state touched.
  int ComputeStateless(const float* wave, int num_samples,
                       std::vector<float>* feat) const {
    if (!wave || !feat) return 0;
    int num_frames = NumFrames(num_samples);
    if (num_frames <= 0) return 0;
    feat->resize(static_cast<size_t>(num_frames) * num_bins_);
    float pre_emphasis_state = 0.0f;
    return ComputeImpl(wave, num_samples, feat->data(), pre_emphasis_state);
  }

  // Stateless thread-safe computation directly into caller-allocated buffer
  // of size [NumFrames(num_samples) * num_bins()].
  int ComputeStatelessToPtr(const float* wave, int num_samples,
                            float* out_feat) const {
    float pre_emphasis_state = 0.0f;
    return ComputeImpl(wave, num_samples, out_feat, pre_emphasis_state);
  }

  int num_bins() const { return num_bins_; }

  // Reset pre-emphasis state (for new audio)
  void reset() { pre_emphasis_state_ = 0.0f; }

 private:
  int ComputeImpl(const float* wave, int num_samples, float* out_feat,
                  float& pre_emphasis_state) const {
    if (!wave || !out_feat || num_samples < frame_length_) return 0;
    const int num_frames = NumFrames(num_samples);
    const bool use_rfft = (fft_points_ >= 8 && half_fft_ >= 4);
    const int num_power_bins = fft_points_ / 2;
    const float inv_frame_len = 1.0f / static_cast<float>(frame_length_);

    // Stack scratch for standard frame sizes (<= 1024 FFT points, e.g. 400-sample / 512-FFT)
    // to eliminate all per-call heap allocations in the shared stateless path.
    float stack_re[1024];
    float stack_im[1024];
    float stack_power[512];
    std::vector<float> heap_re, heap_im, heap_power;
    float* re = stack_re;
    float* im = stack_im;
    float* power = stack_power;
    if (fft_points_ > 1024) {
      heap_re.resize(fft_points_);
      heap_im.resize(fft_points_);
      heap_power.resize(num_power_bins);
      re = heap_re.data();
      im = heap_im.data();
      power = heap_power.data();
    }

    for (int i = 0; i < num_frames; ++i) {
      const float* frame = wave + i * frame_shift_;

      // 1) Optional DC offset mean over the frame.
      float mean = 0.0f;
      if (remove_dc_offset_) {
        for (int j = 0; j < frame_length_; ++j) mean += frame[j];
        mean *= inv_frame_len;
      }

      if (use_rfft) {
        // 2) Fused DC removal + pre-emphasis (preserving exact post-emphasis
        //    last_post_emph before windowing) + Povey window + even/odd pack
        //    into N/2 complex FFT input.
        float prev = pre_emphasis_state;
        const int pair_count = frame_length_ / 2;
        if (pre_emphasis_) {
          float last_post = prev;
          for (int m = 0; m < pair_count; ++m) {
            const int j0 = 2 * m;
            const int j1 = j0 + 1;
            const float c0 = frame[j0] - mean;
            const float p0 = c0 - 0.97f * prev;
            const float c1 = frame[j1] - mean;
            const float p1 = c1 - 0.97f * c0;
            prev = c1;
            last_post = p1;
            re[m] = p0 * window_[j0];
            im[m] = p1 * window_[j1];
          }
          if (frame_length_ & 1) {
            const int jlast = frame_length_ - 1;
            const float cl = frame[jlast] - mean;
            const float pl = cl - 0.97f * prev;
            last_post = pl;
            re[pair_count] = pl * window_[jlast];
            im[pair_count] = 0.0f;
          }
          pre_emphasis_state = last_post;
        } else {
          for (int m = 0; m < pair_count; ++m) {
            const int j0 = 2 * m;
            const int j1 = j0 + 1;
            re[m] = (frame[j0] - mean) * window_[j0];
            im[m] = (frame[j1] - mean) * window_[j1];
          }
          if (frame_length_ & 1) {
            const int jlast = frame_length_ - 1;
            re[pair_count] = (frame[jlast] - mean) * window_[jlast];
            im[pair_count] = 0.0f;
          }
        }
        const int packed = (frame_length_ + 1) / 2;
        if (packed < half_fft_) {
          memset(re + packed, 0, sizeof(float) * (half_fft_ - packed));
          memset(im + packed, 0, sizeof(float) * (half_fft_ - packed));
        }

        // 3) N/2-point complex FFT + real-FFT power spectrum unpack.
        fft(half_bitrev_.data(), half_sintbl_.data(), re, im, half_fft_);

        const float dc = re[0] + im[0];
        power[0] = dc * dc;
        const int quarter_fft = half_fft_ / 2;
        for (int k = 1; k < quarter_fft; ++k) {
          const int mk = half_fft_ - k;
          const float ar = re[k];
          const float ai = im[k];
          const float br = re[mk];
          const float bi = im[mk];
          const float er = 0.5f * (ar + br);
          const float ei = 0.5f * (ai - bi);
          const float or_ = 0.5f * (ai + bi);
          const float oi = 0.5f * (br - ar);
          const float c = rfft_cos_[k];
          const float s = rfft_sin_[k];
          const float tr = c * or_ + s * oi;
          const float ti = c * oi - s * or_;
          const float r1 = er + tr;
          const float i1 = ei + ti;
          power[k] = r1 * r1 + i1 * i1;
          const float r2 = er - tr;
          const float i2 = ti - ei;
          power[mk] = r2 * r2 + i2 * i2;
        }
        power[quarter_fft] =
            re[quarter_fft] * re[quarter_fft] + im[quarter_fft] * im[quarter_fft];
      } else {
        // Fallback full complex FFT path for tiny fft_points_ < 4.
        float prev = pre_emphasis_state;
        for (int j = 0; j < frame_length_; ++j) {
          float curr = frame[j] - mean;
          float val = curr;
          if (pre_emphasis_) {
            val = curr - 0.97f * prev;
            prev = curr;
          }
          re[j] = val * window_[j];
          if (j == frame_length_ - 1 && pre_emphasis_) {
            pre_emphasis_state = val;
          }
        }
        memset(im, 0, sizeof(float) * fft_points_);
        if (frame_length_ < fft_points_) {
          memset(re + frame_length_, 0,
                 sizeof(float) * (fft_points_ - frame_length_));
        }
        fft(bitrev_.data(), sintbl_.data(), re, im, fft_points_);
        for (int j = 0; j < num_power_bins; ++j) {
          power[j] = re[j] * re[j] + im[j] * im[j];
        }
      }

      // 4) Mel filterbank + log energy.
      float* dst = out_feat + static_cast<size_t>(i) * num_bins_;
      for (int j = 0; j < num_bins_; ++j) {
        float mel_energy = 0.0f;
        const int s = bins_[j].first;
        const std::vector<float>& w = bins_[j].second;
        for (size_t k = 0; k < w.size(); ++k) {
          mel_energy += w[k] * power[s + k];
        }
        if (use_log_) {
          if (mel_energy < 1e-20f) mel_energy = 1e-20f;
          mel_energy = logf(mel_energy);
        }
        dst[j] = mel_energy;
      }
    }

    return num_frames;
  }

  int num_bins_;
  int sample_rate_;
  int frame_length_, frame_shift_;
  int fft_points_;
  int half_fft_ = 0;
  bool use_log_;
  bool remove_dc_offset_;
  bool pre_emphasis_;
  float dither_;
  float pre_emphasis_state_;

  std::vector<float> center_freqs_;
  std::vector<std::pair<int, std::vector<float>>> bins_;
  std::vector<float> window_;

  // bit reversal table
  std::vector<int> bitrev_;
  // trigonometric function table
  std::vector<float> sintbl_;
  // N/2 real-to-complex FFT tables (immutable after construction)
  std::vector<int> half_bitrev_;
  std::vector<float> half_sintbl_;
  std::vector<float> rfft_cos_;
  std::vector<float> rfft_sin_;
};

}  // namespace vad

#endif  // FRONTEND_FBANK_H_
