package kr.snu.airendil.dsp

/**
 * Heart rate from the model's beat probability, the same method as python/airendil/hr_eval.py
 * (the one the reported accuracy uses): each 8 s window gives a normalised autocorrelation of
 * p[EDGE until 800-EDGE]; the last [nWin] windows (30 s at a 1 s hop) are averaged; the
 * strongest peak between 40 and 150 bpm is the rate, with a half-lag check and parabolic
 * refinement.
 */
class HrEstimator(private val nWin: Int = 30, private val minWin: Int = 30) {
    companion object {
        const val FS = 100.0
        const val EDGE = 65
        const val LAG_MIN = 40      // 0.4 s -> 150 bpm
        const val LAG_MAX = 150     // 1.5 s -> 40 bpm

        /** Normalised autocorrelation of one window, lags 0..LAG_MAX (matches numpy rfft/irfft / n). */
        fun acf(p: FloatArray): DoubleArray {
            val n = p.size - 2 * EDGE
            var mean = 0.0
            for (i in 0 until n) mean += p[EDGE + i]
            mean /= n
            var v = 0.0
            for (i in 0 until n) { val d = p[EDGE + i] - mean; v += d * d }
            val sd = Math.sqrt(v / n) + 1e-9
            val x = DoubleArray(n) { (p[EDGE + it] - mean) / sd }
            return DoubleArray(LAG_MAX + 1) { lag ->
                var s = 0.0
                for (i in 0 until n - lag) s += x[i] * x[i + lag]
                s / n
            }
        }

        fun hrFromAcf(r: DoubleArray): Double {
            var k = LAG_MIN
            for (i in LAG_MIN..LAG_MAX) if (r[i] > r[k]) k = i
            val half = k / 2
            if (half >= LAG_MIN) {
                var hk = half - 2
                for (i in half - 2..half + 2) if (r[i] > r[hk]) hk = i
                if (r[hk] >= 0.8 * r[k]) k = hk
            }
            var kk = k.toDouble()
            if (k in 1 until r.size - 1) {
                val a = r[k - 1]; val b = r[k]; val c = r[k + 1]
                val d = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
                kk += d.coerceIn(-0.5, 0.5)
            }
            return 60.0 * FS / kk
        }
    }

    private val hist = ArrayDeque<DoubleArray>()

    fun reset() = hist.clear()

    /** Add one window's beat probability (800 samples); returns HR in bpm, or NaN until [minWin] windows. */
    fun push(p: FloatArray): Double {
        hist.addLast(acf(p))
        while (hist.size > nWin) hist.removeFirst()
        if (hist.size < minWin) return Double.NaN
        val avg = DoubleArray(LAG_MAX + 1)
        for (r in hist) for (i in avg.indices) avg[i] += r[i]
        for (i in avg.indices) avg[i] /= hist.size
        return hrFromAcf(avg)
    }

    val windows: Int get() = hist.size
}
