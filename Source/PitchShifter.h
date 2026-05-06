#pragma once

#include <JuceHeader.h>
#include <cmath>
#include <vector>

namespace humtune
{

// Sample-by-sample pitch shifter using the Autotalent / Fairbanks technique.
//
// Instead of block-based grain placement (which causes phase discontinuities
// and "grain static"), this shifter:
//   1. Tracks continuous input and output phase accumulators (0→1 per period)
//   2. When input phase wraps: captures a fragment from the circular buffer
//   3. When output phase wraps: places the fragment into the output buffer
//      using cubic polynomial interpolation and Hann windowing
//   4. Reads one sample at a time from the output buffer (read-and-clear)
//
// This is the exact same architecture used by Autotalent (Tom Baran, MIT)
// and TalentedHack, which are the only open-source pitch correctors that
// produce clean, artifact-free output.
class PitchShifter
{
public:
    void prepare (int bufferSize, double sampleRate)
    {
        sr = sampleRate;
        N = bufferSize;

        // Circular output buffer
        cbo.assign(static_cast<size_t>(N), 0.0f);
        cbord = 0;

        // Fragment buffer (captured input snippet)
        frag.assign(static_cast<size_t>(N), 0.0f);
        fragSize = 0;

        // Hann window (full-length, resampled per fragment)
        hannWindow.assign(static_cast<size_t>(N), 0.0f);
        for (int i = 0; i < N; ++i)
            hannWindow[static_cast<size_t>(i)] =
                -0.5f * std::cos(2.0f * pi * static_cast<float>(i)
                                 / static_cast<float>(N)) + 0.5f;

        // Phase accumulators
        phaseIn = 0.0;
        phaseOut = 0.0;

        // Default phase increments (will be updated each detection cycle)
        inpPhaseInc = 1.0 / (0.01 * sr);   // ~100 Hz default
        outPhaseInc = inpPhaseInc;
        phIncFact = 1.0;
    }

    // Update pitch parameters from the detection cycle.
    //   inPeriod:  detected input pitch period in seconds (1/f0_in)
    //   outPeriod: desired output pitch period in seconds (1/f0_out)
    void setPitchPeriods (double inPeriod, double outPeriod)
    {
        if (inPeriod <= 0.0 || outPeriod <= 0.0)
            return;

        double invInpPhasInc = inPeriod * sr;
        inpPhaseInc = 1.0 / invInpPhasInc;
        outPhaseInc = 1.0 / (outPeriod * sr);
        phIncFact = outPhaseInc * invInpPhasInc;
    }

    // Process one sample. Call this for every sample in the audio callback.
    //   cbi:   circular input buffer (from PitchDetector or formant buffer)
    //   cbiwr: current write position in cbi
    //   N:     size of cbi
    float processSample (const float* cbi, int cbiwr, int cbSize)
    {
        // Advance phase accumulators
        phaseIn  += inpPhaseInc;
        phaseOut += outPhaseInc;

        // When input phase wraps: capture a fragment from N/2 samples ago
        if (phaseIn >= 1.0)
        {
            phaseIn -= 1.0;
            int center = cbiwr - cbSize / 2;
            for (int i = -cbSize / 2; i < cbSize / 2; ++i)
                frag[static_cast<size_t>((i + cbSize) % cbSize)] =
                    cbi[(i + center + cbSize) % cbSize];
        }

        // When output phase wraps: place the resampled fragment into output
        if (phaseOut >= 1.0)
        {
            fragSize = fragSize * 2;
            if (fragSize > cbSize)
                fragSize = cbSize;

            phaseOut -= 1.0;

            int outCenter = cbord + cbSize / 2;

            // Determine interpolation range
            int interpLen = static_cast<int>(
                static_cast<float>(fragSize) / static_cast<float>(std::max(phIncFact, 0.001)));
            if (interpLen >= cbSize / 2)
                interpLen = cbSize / 2 - 1;
            if (interpLen < 1)
                interpLen = 1;

            for (int i = -interpLen / 2; i < interpLen / 2; ++i)
            {
                // Hann window resampled to the interpolation range
                float tf = hannWindow[static_cast<size_t>(
                    cbSize / 2 + static_cast<int>(
                        static_cast<long>(i) * static_cast<long>(cbSize)
                        / static_cast<long>(interpLen)))];

                // Cubic polynomial interpolation (Hal Chamberlin)
                float indd = static_cast<float>(phIncFact) * static_cast<float>(i);
                int ind1 = static_cast<int>(std::floor(indd));
                int ind0 = ind1 - 1;
                int ind2 = ind1 + 1;
                int ind3 = ind1 + 2;
                float frac = indd - static_cast<float>(ind1);

                float val0 = frag[static_cast<size_t>((ind0 + cbSize) % cbSize)];
                float val1 = frag[static_cast<size_t>((ind1 + cbSize) % cbSize)];
                float val2 = frag[static_cast<size_t>((ind2 + cbSize) % cbSize)];
                float val3 = frag[static_cast<size_t>((ind3 + cbSize) % cbSize)];

                // 3rd-degree polynomial (Neville's method)
                float vald = 0.0f;
                vald -= 0.166666667f * val0 * (frac) * (frac - 1.0f) * (frac - 2.0f);
                vald += 0.5f         * val1 * (frac + 1.0f) * (frac - 1.0f) * (frac - 2.0f);
                vald -= 0.5f         * val2 * (frac + 1.0f) * (frac) * (frac - 2.0f);
                vald += 0.166666667f * val3 * (frac + 1.0f) * (frac) * (frac - 1.0f);

                int oIdx = (i + outCenter + cbSize) % cbSize;
                cbo[static_cast<size_t>(oIdx)] += vald * tf;
            }

            fragSize = 0;
        }

        fragSize++;

        // Read one sample from output buffer, then clear it
        float output = cbo[static_cast<size_t>(cbord)];
        cbo[static_cast<size_t>(cbord)] = 0.0f;
        cbord = (cbord + 1) % cbSize;

        return output;
    }

    // Check if the shift ratio is near unity (no audible correction needed)
    bool isNearUnity() const
    {
        return std::abs(phIncFact - 1.0) < 0.002;
    }

private:
    static constexpr float pi = 3.14159265358979323846f;

    double sr = 44100.0;
    int N = 2048;

    std::vector<float> cbo;         // circular output buffer
    int cbord = 0;                  // output read position

    std::vector<float> frag;        // captured input fragment
    int fragSize = 0;

    std::vector<float> hannWindow;  // precomputed Hann window

    double phaseIn  = 0.0;         // input phase accumulator (0→1 per period)
    double phaseOut = 0.0;         // output phase accumulator
    double inpPhaseInc = 0.0;      // input phase increment per sample
    double outPhaseInc = 0.0;      // output phase increment per sample
    double phIncFact   = 1.0;      // ratio outphinc / inphinc
};

} // namespace humtune
