#pragma once

#include <JuceHeader.h>
#include <cmath>
#include <vector>

namespace humtune
{

// FFT-accelerated normalized-autocorrelation pitch detector.
//
// Uses the same core technique as Autotalent / TalentedHack:
//   1. Window the input with a raised cosine (Hann centered at N/2)
//   2. Forward FFT → magnitude squared → inverse FFT = autocorrelation
//   3. Normalize by the autocorrelation of the window itself
//   4. Peak-pick with parabolic interpolation
//
// This runs in O(N log N) instead of the O(N²) brute-force YIN,
// dramatically reducing CPU on every pitch detection cycle.
class PitchDetector
{
public:
    void prepare (double sampleRate, int /*blockSize*/)
    {
        sr = sampleRate;

        // Choose FFT size: power of 2 that fits at least 2× longest period
        // For 55 Hz at 96 kHz → ~3491 samples → next pow2 = 4096
        int minSize = static_cast<int>(sr / 55.0) * 2 + 1;
        fftOrder = 0;
        cbSize = 1;
        while (cbSize < minSize)
        {
            cbSize <<= 1;
            fftOrder++;
        }

        corrSize = cbSize / 2 + 1;

        // Allocate buffers
        cbi.assign(static_cast<size_t>(cbSize), 0.0f);
        cbiwr = 0;

        fftTimeBuf.assign(static_cast<size_t>(cbSize), 0.0f);
        fftFreqBuf.assign(static_cast<size_t>(cbSize) + 2, 0.0f);

        // Generate analysis window: raised cosine from N/4 to 3N/4
        cbWindow.assign(static_cast<size_t>(cbSize), 0.0f);
        for (int i = 0; i < cbSize / 2; ++i)
        {
            cbWindow[static_cast<size_t>(i + cbSize / 4)] =
                -0.5f * std::cos(4.0f * pi * static_cast<float>(i)
                                 / static_cast<float>(cbSize - 1)) + 0.5f;
        }

        // Pre-compute autocorrelation of window for normalization
        acWinInv.assign(static_cast<size_t>(cbSize), 0.0f);
        computeWindowAutocorrelation();

        // Create JUCE FFT object
        fft = std::make_unique<juce::dsp::FFT>(fftOrder);

        detectedHz = 0.0f;
        conf = 0.0f;

        // Pitch range limits in samples
        minPeriodSamples = static_cast<int>(sr / 1500.0);  // ~1500 Hz ceiling
        maxPeriodSamples = static_cast<int>(sr / 55.0);    // ~55 Hz floor
        if (maxPeriodSamples >= corrSize)
            maxPeriodSamples = corrSize - 1;

        // Smoothing for stability
        smoothedHz = 0.0f;
    }

    // Feed one sample into the circular input buffer.
    void pushSample (float sample)
    {
        cbi[static_cast<size_t>(cbiwr)] = sample;
        cbiwr = (cbiwr + 1) % cbSize;
    }

    // Feed a block of samples.
    void feedSamples (const float* data, int numSamples)
    {
        for (int i = 0; i < numSamples; ++i)
            pushSample(data[i]);
    }

    // Run pitch detection. Returns detected fundamental in Hz (0 if unvoiced).
    float detectPitch()
    {
        if (!fft)
            return 0.0f;

        // Step 1: Window the input and compute autocorrelation via FFT
        for (int i = 0; i < cbSize; ++i)
        {
            float windowVal = cbWindow[static_cast<size_t>(i)];
            float inputVal  = cbi[static_cast<size_t>((cbiwr - i + cbSize) % cbSize)];
            fftTimeBuf[static_cast<size_t>(i)] = inputVal * windowVal;
        }

        // Forward FFT (JUCE performRealOnlyForwardTransform works in-place)
        // Copy to freq buf (needs 2x size for JUCE FFT)
        std::copy(fftTimeBuf.begin(), fftTimeBuf.end(), fftFreqBuf.begin());
        std::fill(fftFreqBuf.begin() + cbSize, fftFreqBuf.end(), 0.0f);
        fft->performRealOnlyForwardTransform(fftFreqBuf.data());

        // Magnitude squared (power spectrum)
        // JUCE stores: [re0, im0, re1, im1, ... reN/2, imN/2]
        for (int i = 0; i <= cbSize / 2; ++i)
        {
            float re = fftFreqBuf[static_cast<size_t>(i * 2)];
            float im = fftFreqBuf[static_cast<size_t>(i * 2 + 1)];
            fftFreqBuf[static_cast<size_t>(i * 2)]     = re * re + im * im;
            fftFreqBuf[static_cast<size_t>(i * 2 + 1)] = 0.0f;
        }

        // Remove DC
        fftFreqBuf[0] = 0.0f;
        fftFreqBuf[1] = 0.0f;

        // Inverse FFT → autocorrelation
        fft->performRealOnlyInverseTransform(fftFreqBuf.data());

        // Normalize: divide by autocorrelation at lag 0, clamp to [0, 1]
        float noiseFloor = 0.05f;
        float acf0 = std::max(fftFreqBuf[0], noiseFloor);
        float invAcf0 = 1.0f / acf0;

        fftFreqBuf[0] = 1.0f;
        for (int i = 1; i < cbSize; ++i)
            fftFreqBuf[static_cast<size_t>(i)] =
                std::min(fftFreqBuf[static_cast<size_t>(i)] * invAcf0, 1.0f);

        // Step 2: Peak-picking (MPM-style from TalentedHack)
        const float* autocorr = fftFreqBuf.data();

        // Skip to first positive region past the first zero crossing
        int i = 1;
        while (i < maxPeriodSamples && autocorr[i] >= 0.0f) ++i;
        while (i < maxPeriodSamples && autocorr[i] <= 0.0f) ++i;
        if (i < minPeriodSamples) i = minPeriodSamples;

        // Find highest peak above threshold
        float bestPeakVal = -1.0f;
        int   bestPeakIdx = -1;
        float peakThreshold = 0.5f;
        float currentPeak = 0.0f;
        int   currentPeakIdx = i;
        bool  aboveZero = (autocorr[i] > 0.0f);

        while (i < maxPeriodSamples)
        {
            if (autocorr[i] > 0.0f)
            {
                if (autocorr[i] > currentPeak)
                {
                    currentPeak = autocorr[i];
                    currentPeakIdx = i;
                }
                aboveZero = true;
            }
            else
            {
                if (aboveZero && currentPeak > peakThreshold)
                {
                    // Apply window-autocorrelation normalization
                    float normalizedPeak = currentPeak * acWinInv[static_cast<size_t>(currentPeakIdx)];
                    if (normalizedPeak > bestPeakVal)
                    {
                        bestPeakVal = normalizedPeak;
                        bestPeakIdx = currentPeakIdx;
                    }

                    // First peak above threshold is often the fundamental
                    if (bestPeakIdx > 0 && bestPeakVal > 0.8f)
                        break;
                }
                currentPeak = 0.0f;
                aboveZero = false;
            }
            ++i;
        }

        // Check last peak if we ended above zero
        if (aboveZero && currentPeak > peakThreshold)
        {
            float normalizedPeak = currentPeak * acWinInv[static_cast<size_t>(currentPeakIdx)];
            if (normalizedPeak > bestPeakVal)
            {
                bestPeakVal = normalizedPeak;
                bestPeakIdx = currentPeakIdx;
            }
        }

        if (bestPeakIdx < minPeriodSamples || bestPeakVal < 0.3f)
        {
            conf = 0.0f;
            detectedHz = 0.0f;
            return 0.0f;
        }

        conf = std::min(bestPeakVal, 1.0f);

        // Parabolic interpolation for sub-sample accuracy
        float betterIdx = static_cast<float>(bestPeakIdx);
        if (bestPeakIdx > 0 && bestPeakIdx < cbSize - 1)
        {
            float s0 = autocorr[bestPeakIdx - 1];
            float s1 = autocorr[bestPeakIdx];
            float s2 = autocorr[bestPeakIdx + 1];
            float denom = 2.0f * s1 - s2 - s0;
            if (std::abs(denom) > 1e-9f)
                betterIdx += (s2 - s0) / (2.0f * denom);
        }

        float rawHz = static_cast<float>(sr) / betterIdx;

        // Light exponential smoothing for stability (avoids jitter)
        if (smoothedHz > 20.0f && std::abs(rawHz - smoothedHz) < smoothedHz * 0.15f)
            smoothedHz = smoothedHz * 0.7f + rawHz * 0.3f;
        else
            smoothedHz = rawHz;

        detectedHz = smoothedHz;
        return detectedHz;
    }

    float getDetectedHz() const { return detectedHz; }
    float getConfidence() const { return conf; }
    int   getCbSize()     const { return cbSize; }

    // Expose the circular buffer for the pitch shifter to read from
    const std::vector<float>& getInputBuffer() const { return cbi; }
    int getWritePos() const { return cbiwr; }

private:
    static constexpr float pi = 3.14159265358979323846f;

    void computeWindowAutocorrelation()
    {
        // Autocorrelation of the window function via FFT
        std::vector<float> tmpTime(static_cast<size_t>(cbSize), 0.0f);
        std::vector<float> tmpFreq(static_cast<size_t>(cbSize) + 2, 0.0f);

        // Use a temporary FFT for this one-time computation
        juce::dsp::FFT tmpFft(fftOrder);

        std::copy(cbWindow.begin(), cbWindow.end(), tmpFreq.begin());
        tmpFft.performRealOnlyForwardTransform(tmpFreq.data());

        for (int i = 0; i <= cbSize / 2; ++i)
        {
            float re = tmpFreq[static_cast<size_t>(i * 2)];
            float im = tmpFreq[static_cast<size_t>(i * 2 + 1)];
            tmpFreq[static_cast<size_t>(i * 2)]     = re * re + im * im;
            tmpFreq[static_cast<size_t>(i * 2 + 1)] = 0.0f;
        }

        tmpFft.performRealOnlyInverseTransform(tmpFreq.data());

        float acw0 = tmpFreq[0];
        for (int i = 1; i < cbSize; ++i)
        {
            float normalized = tmpFreq[static_cast<size_t>(i)] / acw0;
            if (normalized > 0.000001f)
                acWinInv[static_cast<size_t>(i)] = 1.0f / normalized;
            else
                acWinInv[static_cast<size_t>(i)] = 0.0f;
        }
        acWinInv[0] = 1.0f;
    }

    double sr = 44100.0;
    int fftOrder = 0;
    int cbSize = 0;       // FFT size = circular buffer size
    int corrSize = 0;

    std::unique_ptr<juce::dsp::FFT> fft;

    std::vector<float> cbi;           // circular input buffer
    int cbiwr = 0;                    // write position

    std::vector<float> cbWindow;      // analysis window
    std::vector<float> acWinInv;      // inverse of window autocorrelation

    std::vector<float> fftTimeBuf;    // scratch for FFT
    std::vector<float> fftFreqBuf;    // scratch for FFT freq domain

    int minPeriodSamples = 0;
    int maxPeriodSamples = 0;

    float detectedHz = 0.0f;
    float conf = 0.0f;
    float smoothedHz = 0.0f;
};

} // namespace humtune
