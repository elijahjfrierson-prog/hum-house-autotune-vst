#pragma once

#include "PitchDetector.h"
#include "PitchShifter.h"
#include <JuceHeader.h>
#include <array>
#include <cmath>

namespace humtune
{

// Complete auto-tune engine combining:
//   - FFT-accelerated pitch detection
//   - Scale-aware pitch quantization with configurable snap
//   - Note sustain / hold logic
//   - Sample-by-sample Autotalent-style pitch shifting
//   - Formant correction post-filter
//   - CPU-saving silence gate
class AutoTuneEngine
{
public:
    static constexpr std::array<bool, 12> kMajor     = {true,false,true,false,true,true,false,true,false,true,false,true};
    static constexpr std::array<bool, 12> kMinor     = {true,false,true,true,false,true,false,true,true,false,true,false};
    static constexpr std::array<bool, 12> kChromatic = {true,true,true,true,true,true,true,true,true,true,true,true};

    void prepare (double sampleRate, int blockSize)
    {
        sr = sampleRate;
        block = blockSize;

        detector.prepare(sampleRate, blockSize);

        int cbSize = detector.getCbSize();
        noverlap = 4;
        hopCounter = 0;

        // Initialize per-channel shifters (stereo)
        shifters.resize(2);
        for (auto& s : shifters)
            s.prepare(cbSize, sampleRate);

        // Formant correction buffers
        ford = 7;  // formant filter order
        initFormantCorrector(cbSize);

        // Circular formant-corrected buffer (same size as detector's cbi)
        cbf.assign(static_cast<size_t>(cbSize), 0.0f);
        cbfWritePos = 0;
        detectorCbSize = cbSize;

        smoothedCorrectionCents = 0.0;
        lockedMidiNote = -1;
        holdCounter = 0;

        latencySamples = cbSize / 2;
        currentInPitch = 0.0;
        currentOutPitch = 0.0;

        silenceCounter = 0;
    }

    int getLatencySamples() const { return latencySamples; }

    // ---- Parameter setters ----
    void setRootNote        (int note)    { rootNote = note % 12; }
    void setScaleType       (int type)    { scaleType = type; }
    void setRetuneSpeed     (float spd)   { retuneSpeed = spd; }
    void setAmount          (float amt)   { amount = amt; }
    void setHumanize        (float h)     { humanize = h; }
    void setSustain         (float s)     { sustainCents = s; }
    void setNoteStabilizer  (bool on)     { noteStabilizer = on; }
    void setFormantPreserve (bool on)     { formantPreserve = on; }
    void setReferenceFreq   (float hz)    { referenceFreq = hz; }
    void setEnabled         (bool on)     { enabled = on; }
    void setLowLatency      (bool on)     { lowLatency = on; }
    void setCustomScale     (const std::array<bool, 12>& s) { customScale = s; useCustom = true; }
    void clearCustomScale   ()            { useCustom = false; }

    // ---- Readbacks for UI ----
    float getDetectedHz()       const { return lastDetectedHz; }
    float getTargetHz()         const { return lastTargetHz; }
    float getCorrectionCents()  const { return lastCorrectionCents; }
    float getConfidence()       const { return detector.getConfidence(); }
    int   getDetectedMidiNote() const { return lastDetectedMidi; }
    int   getTargetMidiNote()   const { return lastTargetMidi; }

    void process (juce::AudioBuffer<float>& buffer)
    {
        const int numSamples = buffer.getNumSamples();
        const int numCh      = buffer.getNumChannels();
        if (numCh == 0 || numSamples == 0 || sr <= 0.0)
            return;

        if (!enabled)
        {
            lastDetectedHz = 0.0f;
            lastTargetHz = 0.0f;
            lastCorrectionCents = 0.0f;
            return;
        }

        // Ensure we have enough shifters for all channels
        while (static_cast<int>(shifters.size()) < numCh)
        {
            shifters.emplace_back();
            shifters.back().prepare(detectorCbSize, sr);
        }

        // Process sample-by-sample (the Autotalent way)
        const float* monoIn = buffer.getReadPointer(0);

        for (int i = 0; i < numSamples; ++i)
        {
            float inSample = monoIn[i];

            // Feed sample into pitch detector's circular buffer
            detector.pushSample(inSample);

            // CPU gate: skip processing on silence
            float absVal = std::abs(inSample);
            if (absVal < 1e-6f)
            {
                silenceCounter++;
                if (silenceCounter > static_cast<int>(sr * 0.1))
                {
                    // Silent for 100ms — bypass pitch shifting, just pass through
                    for (int ch = 0; ch < numCh; ++ch)
                        buffer.getWritePointer(ch)[i] = buffer.getReadPointer(ch)[i];
                    continue;
                }
            }
            else
            {
                silenceCounter = 0;
            }

            // Run pitch detection every N/noverlap samples (low-rate section)
            hopCounter++;
            if (hopCounter >= detectorCbSize / noverlap)
            {
                hopCounter = 0;
                runPitchDetectionAndCorrection();
            }

            // Build formant-corrected buffer (or pass-through if no formant correction)
            float formantSample = inSample;
            if (formantPreserve && currentInPitch > 0.0)
                formantSample = applyFormantPreFilter(inSample);

            cbf[static_cast<size_t>(cbfWritePos)] = formantSample;
            cbfWritePos = (cbfWritePos + 1) % detectorCbSize;

            // Run pitch shifter on each channel
            for (int ch = 0; ch < numCh; ++ch)
            {
                float shifted = shifters[static_cast<size_t>(ch)].processSample(
                    cbf.data(), cbfWritePos, detectorCbSize);

                // Apply formant post-filter to restore original formants
                if (formantPreserve && currentInPitch > 0.0)
                    shifted = applyFormantPostFilter(shifted);

                buffer.getWritePointer(ch)[i] = shifted;
            }
        }
    }

private:
    void runPitchDetectionAndCorrection()
    {
        float detectedHz = detector.detectPitch();
        lastDetectedHz = detectedHz;

        if (detectedHz < 60.0f || detectedHz > 1500.0f || detector.getConfidence() < 0.3f)
        {
            lastTargetHz = detectedHz;
            lastCorrectionCents = 0.0f;
            lastDetectedMidi = -1;
            lastTargetMidi = -1;
            smoothedCorrectionCents *= 0.95;
            lockedMidiNote = -1;
            holdCounter = 0;
            currentInPitch = 0.0;
            currentOutPitch = 0.0;
            return;
        }

        // Note quantization
        float midiNote = 69.0f + 12.0f * std::log2(detectedHz / referenceFreq);
        lastDetectedMidi = static_cast<int>(std::round(midiNote));

        int targetMidi = quantizeToScale(midiNote);

        // Note stabilizer / sustain hold
        if (noteStabilizer && lockedMidiNote >= 0)
        {
            float lockedHz = referenceFreq * std::pow(2.0f,
                (static_cast<float>(lockedMidiNote) - 69.0f) / 12.0f);
            float centsDiff = std::abs(1200.0f * std::log2(detectedHz / lockedHz));

            if (centsDiff < sustainCents)
            {
                targetMidi = lockedMidiNote;
                holdCounter++;
            }
            else
            {
                holdCounter = 0;
                lockedMidiNote = targetMidi;
            }
        }
        else
        {
            lockedMidiNote = targetMidi;
        }

        lastTargetMidi = targetMidi;
        float targetHz = referenceFreq * std::pow(2.0f,
            (static_cast<float>(targetMidi) - 69.0f) / 12.0f);
        lastTargetHz = targetHz;

        // Correction calculation
        float correctionCents = 1200.0f * std::log2(targetHz / detectedHz);
        lastCorrectionCents = correctionCents;

        correctionCents *= amount;
        correctionCents *= (1.0f - humanize);

        // Retune speed smoothing
        double timeConstant;
        if (retuneSpeed < 0.01f)
            timeConstant = 0.0001;
        else
            timeConstant = 0.0005 + static_cast<double>(retuneSpeed) * 0.15;

        double coeff = std::exp(-1.0 / (sr * timeConstant));
        smoothedCorrectionCents = smoothedCorrectionCents * coeff
                                + static_cast<double>(correctionCents) * (1.0 - coeff);

        // Compute input and output pitch for the shifter
        currentInPitch = static_cast<double>(detectedHz);
        double outHz = detectedHz * std::pow(2.0, smoothedCorrectionCents / 1200.0);
        currentOutPitch = outHz;

        // Update all shifters with new pitch periods
        double inPeriod  = 1.0 / currentInPitch;
        double outPeriod = 1.0 / outHz;

        for (auto& s : shifters)
            s.setPitchPeriods(inPeriod, outPeriod);
    }

    int quantizeToScale (float midiNote) const
    {
        const auto& scale = useCustom ? customScale
                          : (scaleType == 1) ? kMinor
                          : (scaleType == 2) ? kChromatic
                          : kMajor;

        int nearest = static_cast<int>(std::round(midiNote));
        int noteInOctave = ((nearest % 12) - rootNote + 120) % 12;

        if (scale[static_cast<size_t>(noteInOctave)])
            return nearest;

        for (int offset = 1; offset <= 6; ++offset)
        {
            int up   = (noteInOctave + offset) % 12;
            int down = (noteInOctave - offset + 12) % 12;

            bool upOk   = scale[static_cast<size_t>(up)];
            bool downOk = scale[static_cast<size_t>(down)];

            if (upOk && downOk)
            {
                float fracPart = midiNote - static_cast<float>(nearest);
                return (fracPart >= 0.0f) ? nearest + offset : nearest - offset;
            }
            if (upOk)   return nearest + offset;
            if (downOk) return nearest - offset;
        }

        return nearest;
    }

    // ---- Simplified formant correction ----
    // Pre-filter: estimate and remove formant envelope from the signal
    // Post-filter: re-apply the formant envelope after pitch shifting
    // This uses a simple low-order all-pole model (LPC-style)

    void initFormantCorrector (int cbSize)
    {
        fk.assign(static_cast<size_t>(ford), 0.0f);
        fb.assign(static_cast<size_t>(ford), 0.0f);
        fc.assign(static_cast<size_t>(ford), 0.0f);
        frb.assign(static_cast<size_t>(ford), 0.0f);
        frc.assign(static_cast<size_t>(ford), 0.0f);
        fsmooth.assign(static_cast<size_t>(ford), 0.0f);
        fz.assign(static_cast<size_t>(ford), 0.0f);

        // Formant buffer (per-sample state)
        std::vector<std::vector<float>> newFbuff(static_cast<size_t>(ford));
        for (auto& v : newFbuff)
            v.assign(static_cast<size_t>(cbSize), 0.0f);
        fbuff = std::move(newFbuff);
        fbuffIdx = 0;

        flpa = 0.0f;
        flamb = 1.0f - std::pow(0.001f, 80.0f / static_cast<float>(sr));
        fhp = 0.0f;
    }

    float applyFormantPreFilter (float input)
    {
        // High-pass at ~40 Hz to remove DC
        float hpOut = input - fhp;
        fhp = input - hpOut * (1.0f - 40.0f / static_cast<float>(sr));

        float fa = hpOut;

        // Forward lattice filter — estimate formant envelope
        float localFb = fa;
        for (int ti = 0; ti < ford; ++ti)
        {
            float localFc = (localFb - frc[static_cast<size_t>(ti)]) * flamb
                          + frb[static_cast<size_t>(ti)];
            float tf = fbuff[static_cast<size_t>(ti)][static_cast<size_t>(fbuffIdx)];
            localFb = localFc - tf * fa;
            frb[static_cast<size_t>(ti)] = localFb;
            frc[static_cast<size_t>(ti)] = localFc;
            fk[static_cast<size_t>(ti)] = tf;
            fsmooth[static_cast<size_t>(ti)] = fsmooth[static_cast<size_t>(ti)]
                + (tf - fsmooth[static_cast<size_t>(ti)]) * flamb;
        }

        // Residual (formant-removed signal)
        float residual = fa;
        localFb = residual;
        for (int ti = 0; ti < ford; ++ti)
        {
            residual -= fsmooth[static_cast<size_t>(ti)]
                      * fbuff[static_cast<size_t>(ti)][static_cast<size_t>(fbuffIdx)];
        }

        // Update formant buffer
        for (int ti = ford - 1; ti > 0; --ti)
            fbuff[static_cast<size_t>(ti)][static_cast<size_t>(fbuffIdx)] =
                fbuff[static_cast<size_t>(ti - 1)][static_cast<size_t>(fbuffIdx)];
        fbuff[0][static_cast<size_t>(fbuffIdx)] = fa;

        fbuffIdx = (fbuffIdx + 1) % static_cast<int>(fbuff[0].size());

        return residual;
    }

    float applyFormantPostFilter (float input)
    {
        // Re-apply the formant envelope to the pitch-shifted signal
        float output = input;
        for (int ti = 0; ti < ford; ++ti)
            output += fsmooth[static_cast<size_t>(ti)]
                    * fz[static_cast<size_t>(ti)];

        // Update post-filter state
        for (int ti = ford - 1; ti > 0; --ti)
            fz[static_cast<size_t>(ti)] = fz[static_cast<size_t>(ti - 1)];
        fz[0] = output;

        return output;
    }

    double sr = 44100.0;
    int block = 512;
    PitchDetector detector;
    std::vector<PitchShifter> shifters;

    int noverlap = 4;
    int hopCounter = 0;
    int detectorCbSize = 2048;

    // Formant-corrected circular buffer
    std::vector<float> cbf;
    int cbfWritePos = 0;

    // Parameters
    int   rootNote       = 0;
    int   scaleType      = 0;
    float retuneSpeed    = 0.0f;
    float amount         = 1.0f;
    float humanize       = 0.0f;
    float sustainCents   = 50.0f;
    bool  noteStabilizer = true;
    bool  formantPreserve = true;
    float referenceFreq  = 440.0f;
    bool  enabled        = true;
    bool  lowLatency     = false;
    bool  useCustom      = false;
    std::array<bool, 12> customScale = kChromatic;

    // State
    double smoothedCorrectionCents = 0.0;
    int    lockedMidiNote = -1;
    int    holdCounter    = 0;
    int    latencySamples = 0;
    double currentInPitch  = 0.0;
    double currentOutPitch = 0.0;
    int    silenceCounter  = 0;

    // Formant corrector state
    int ford = 7;
    std::vector<float> fk, fb, fc, frb, frc, fsmooth, fz;
    std::vector<std::vector<float>> fbuff;
    int fbuffIdx = 0;
    float flpa = 0.0f;
    float flamb = 0.0f;
    float fhp = 0.0f;

    // Readbacks
    float lastDetectedHz      = 0.0f;
    float lastTargetHz        = 0.0f;
    float lastCorrectionCents = 0.0f;
    int   lastDetectedMidi    = -1;
    int   lastTargetMidi      = -1;
};

} // namespace humtune
