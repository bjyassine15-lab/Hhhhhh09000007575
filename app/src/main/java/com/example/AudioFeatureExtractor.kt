package com.example

import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.ln

object AudioFeatureExtractor {

    private const val SAMPLE_RATE = 16000
    private const val NUM_FRAMES = 8
    private const val NUM_BINS = 16
    private const val VECTOR_SIZE = NUM_FRAMES * NUM_BINS

    // Logarithmically spaced frequencies from 150 Hz to 3500 Hz
    private val TARGET_FREQUENCIES: DoubleArray = DoubleArray(NUM_BINS) { k ->
        150.0 * Math.pow(3500.0 / 150.0, k.toDouble() / (NUM_BINS - 1))
    }

    /**
     * Extracts a 128-dimensional normalized embedding vector from 16-bit PCM bytes.
     */
    fun extractEmbedding(pcmBytes: ByteArray): FloatArray {
        val floats = pcmToFloat(pcmBytes)
        if (floats.isEmpty()) {
            return FloatArray(VECTOR_SIZE)
        }

        // Step 1: Voice Activity Detection (VAD) / Silence Trimming
        val speech = trimSilence(floats)
        if (speech.isEmpty()) {
            return FloatArray(VECTOR_SIZE)
        }

        // Step 2: Divide into 8 equal frames
        val frameLength = speech.size / NUM_FRAMES
        val vector = FloatArray(VECTOR_SIZE)

        for (f in 0 until NUM_FRAMES) {
            val startIdx = f * frameLength
            // For the last frame, include any remaining samples
            val length = if (f == NUM_FRAMES - 1) speech.size - startIdx else frameLength
            if (length <= 0) continue

            // Compute DFT magnitude for each target frequency
            for (b in 0 until NUM_BINS) {
                val freq = TARGET_FREQUENCIES[b]
                var real = 0.0
                var imag = 0.0

                for (n in 0 until length) {
                    val sample = speech[startIdx + n]
                    // Apply Hamming window to reduce spectral leakage
                    val window = 0.54 - 0.46 * cos(2.0 * Math.PI * n / (length - 1))
                    val windowedSample = sample * window
                    val angle = 2.0 * Math.PI * freq * n / SAMPLE_RATE
                    real += windowedSample * cos(angle)
                    imag += windowedSample * sin(angle)
                }

                val magnitude = sqrt(real * real + imag * imag) / length
                // Logarithmic compression of energy
                val logEnergy = ln(1.0 + magnitude * 1000.0).toFloat()
                vector[f * NUM_BINS + b] = logEnergy
            }
        }

        // Step 3: L2 Normalization of the vector
        var sumSquares = 0f
        for (v in vector) {
            sumSquares += v * v
        }
        val norm = sqrt(sumSquares)
        if (norm > 0f) {
            for (i in vector.indices) {
                vector[i] /= norm
            }
        }

        return vector
    }

    /**
     * Converts a 16-bit signed PCM ByteArray (Little Endian) to FloatArray in range [-1.0, 1.0].
     */
    private fun pcmToFloat(pcmBytes: ByteArray): FloatArray {
        val size = pcmBytes.size / 2
        val floats = FloatArray(size)
        for (i in 0 until size) {
            val low = pcmBytes[2 * i].toInt() and 0xFF
            val high = pcmBytes[2 * i + 1].toInt()
            val sample = ((high shl 8) or low).toShort()
            floats[i] = sample.toFloat() / 32768.0f
        }
        return floats
    }

    /**
     * Trims leading and trailing silence based on frame-level RMS energy.
     */
    private fun trimSilence(audio: FloatArray): FloatArray {
        val windowSize = 160 // 10ms windows at 16kHz
        val numWindows = audio.size / windowSize
        if (numWindows == 0) return audio

        val energies = DoubleArray(numWindows)
        var maxEnergy = 0.0

        for (w in 0 until numWindows) {
            var sumSquares = 0.0
            val start = w * windowSize
            for (n in 0 until windowSize) {
                val sample = audio[start + n]
                sumSquares += sample * sample
            }
            val rms = sqrt(sumSquares / windowSize)
            energies[w] = rms
            if (rms > maxEnergy) {
                maxEnergy = rms
            }
        }

        // Threshold of speech is 10% of maximum RMS energy or a absolute floor of 0.01
        val threshold = (0.10 * maxEnergy).coerceAtLeast(0.01)

        var firstActive = -1
        var lastActive = -1

        for (w in 0 until numWindows) {
            if (energies[w] >= threshold) {
                if (firstActive == -1) {
                    firstActive = w
                }
                lastActive = w
            }
        }

        if (firstActive == -1) {
            return audio // No active speech found, return original
        }

        // Pad slightly to avoid cutting off phonemes
        val startPadding = (firstActive - 2).coerceAtLeast(0)
        val endPadding = (lastActive + 2).coerceAtMost(numWindows - 1)

        val startSample = startPadding * windowSize
        val endSample = (endPadding + 1) * windowSize

        return audio.copyOfRange(startSample, endSample)
    }

    /**
     * Computes Cosine Similarity between two L2-normalized float arrays.
     * Since vectors are already L2-normalized, Cosine Similarity is simply the Dot Product!
     */
    fun cosineSimilarity(vectorA: FloatArray, vectorB: FloatArray): Float {
        if (vectorA.size != vectorB.size || vectorA.isEmpty()) return 0f
        var dotProduct = 0f
        for (i in vectorA.indices) {
            dotProduct += vectorA[i] * vectorB[i]
        }
        return dotProduct
    }
}
