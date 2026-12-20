package kr.snu.airendil.dsp

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.log10
import kotlin.math.sin
import kotlin.math.sqrt

/** In-place iterative radix-2 complex FFT of fixed size n (power of two). */
class Fft(val n: Int) {
    private val cosT = DoubleArray(n / 2) { cos(2 * PI * it / n) }
    private val sinT = DoubleArray(n / 2) { sin(2 * PI * it / n) }
    private val rev = IntArray(n).also { r ->
        val bits = Integer.numberOfTrailingZeros(n)
        for (i in 0 until n) r[i] = Integer.reverse(i) ushr (32 - bits)
    }

    fun transform(re: DoubleArray, im: DoubleArray, inverse: Boolean) {
        for (i in 0 until n) {
            val j = rev[i]
            if (j > i) {
                var t = re[i]; re[i] = re[j]; re[j] = t
                t = im[i]; im[i] = im[j]; im[j] = t
            }
        }
        var size = 2
        while (size <= n) {
            val half = size / 2
            val step = n / size
            var i = 0
            while (i < n) {
                var k = 0
                for (j in i until i + half) {
                    val wr = cosT[k]
                    val wi = if (inverse) sinT[k] else -sinT[k]
                    val xr = re[j + half] * wr - im[j + half] * wi
                    val xi = re[j + half] * wi + im[j + half] * wr
                    re[j + half] = re[j] - xr; im[j + half] = im[j] - xi
                    re[j] += xr; im[j] += xi
                    k += step
                }
                i += size
            }
            size *= 2
        }
        if (inverse) for (i in 0 until n) { re[i] /= n; im[i] /= n }
    }
}

/**
 * Port of python/airendil/frontend.py. Same constants, same order of operations.
 * Input: window [W][K] amplitudes (row = time). Output: X [8][800], A [5][800].
 */
class Frontend {
    companion object {
        const val FS = 100.0
        const val W = 2400
        const val WX = 800
        const val NSEL = 8
        const val NFFT = 4096
        const val HAMPEL_HALF = 5
        const val HAMPEL_NSIG = 3.0
        const val SLOPE_HALF = 75
        const val POW_HALF = 300
        const val SNR_MID_DB = 13.0
        const val SNR_SCALE_DB = 2.5
        const val BW_BREATH = 0.4
        const val BW_NOISE = 4.5
        const val EPS = 1e-9

        private fun taper(f: Double, f0: Double, w: Double): Double {
            val x = (f - (f0 - w / 2)) / w
            return if (x <= 0) 0.0 else if (x >= 1) 1.0 else 0.5 * (1 - cos(PI * x))
        }

        fun bandMask(lo: Double, hi: Double?, wlo: Double, whi: Double): DoubleArray =
            DoubleArray(NFFT / 2 + 1) { i ->
                val f = i * FS / NFFT
                var m = 1.0
                if (lo > 0) m *= taper(f, lo, wlo)
                if (hi != null) m *= 1.0 - taper(f, hi, whi)
                m
            }

        val M_BREATH = bandMask(0.1, 0.5, 0.05, 0.1)
        val M_LOW = bandMask(0.0, 0.8, 0.0, 0.2)
        val M_CARD = bandMask(0.8, 3.0, 0.2, 0.4)
        val M_NOISE = bandMask(3.5, 8.0, 0.4, 0.4)
    }

    class Result(
        val x: Array<FloatArray>, val a: Array<FloatArray>, val sel: IntArray,
        val snrDb: Double, val bFull: DoubleArray, val phiFull: DoubleArray,
    )

    private val fft = Fft(NFFT)
    private val re = DoubleArray(NFFT)
    private val im = DoubleArray(NFFT)

    /** Forward FFT of zero-padded real x; spectrum left in re/im. */
    private fun forward(x: DoubleArray) {
        java.util.Arrays.fill(re, 0.0); java.util.Arrays.fill(im, 0.0)
        System.arraycopy(x, 0, re, 0, x.size)
        fft.transform(re, im, false)
    }

    /** Apply mask to a copy of spectrum (sr, si) and return first n samples of the inverse. */
    private fun inverseMasked(sr: DoubleArray, si: DoubleArray, mask: DoubleArray, n: Int): DoubleArray {
        val r = DoubleArray(NFFT); val i = DoubleArray(NFFT)
        for (k in 0..NFFT / 2) {
            r[k] = sr[k] * mask[k]; i[k] = si[k] * mask[k]
            if (k in 1 until NFFT / 2) { r[NFFT - k] = sr[NFFT - k] * mask[k]; i[NFFT - k] = si[NFFT - k] * mask[k] }
        }
        fft.transform(r, i, true)
        return r.copyOf(n)
    }

    private fun filter(x: DoubleArray, mask: DoubleArray): DoubleArray {
        forward(x)
        return inverseMasked(re.copyOf(), im.copyOf(), mask, x.size)
    }

    private fun median(v: DoubleArray): Double {
        val s = v.sortedArray(); val n = s.size
        return if (n % 2 == 1) s[n / 2] else 0.5 * (s[n / 2 - 1] + s[n / 2])
    }

    fun hampel(x: DoubleArray): DoubleArray {
        val n = x.size; val y = x.copyOf()
        val seg = DoubleArray(2 * HAMPEL_HALF + 1)
        for (i in 0 until n) {
            val a = maxOf(0, i - HAMPEL_HALF); val b = minOf(n, i + HAMPEL_HALF + 1)
            val s = seg.copyOf(b - a)
            for (k in a until b) s[k - a] = x[k]
            val med = median(s)
            for (k in s.indices) s[k] = abs(s[k] - med)
            val mad = 1.4826 * median(s)
            if (abs(x[i] - med) > HAMPEL_NSIG * mad) y[i] = med
        }
        return y
    }

    fun movavg(x: DoubleArray, half: Int): DoubleArray {
        val n = x.size
        val c = DoubleArray(n + 1)
        for (i in 0 until n) c[i + 1] = c[i] + x[i]
        return DoubleArray(n) { i ->
            val a = maxOf(i - half, 0); val b = minOf(i + half + 1, n)
            (c[b] - c[a]) / (b - a)
        }
    }

    private fun std(x: DoubleArray, from: Int = 0): Double {
        val n = x.size - from
        var m = 0.0; for (i in from until x.size) m += x[i]; m /= n
        var v = 0.0; for (i in from until x.size) { val d = x[i] - m; v += d * d }
        return sqrt(v / n)
    }

    private fun analyticPhase(b: DoubleArray): DoubleArray {
        forward(b)
        for (k in 1 until NFFT / 2) { re[k] *= 2.0; im[k] *= 2.0 }
        for (k in NFFT / 2 + 1 until NFFT) { re[k] = 0.0; im[k] = 0.0 }
        fft.transform(re, im, true)
        return DoubleArray(b.size) { atan2(im[it], re[it]) }
    }

    /** Returns null if fewer than 8 usable subcarriers. */
    fun run(amp: Array<FloatArray>): Result? {
        require(amp.size == W)
        val k = amp[0].size
        val mean = DoubleArray(k)
        for (t in 0 until W) for (j in 0 until k) mean[j] += amp[t][j].toDouble()
        for (j in 0 until k) mean[j] /= W
        val valid = (0 until k).filter { mean[it] > 1.0 }
        if (valid.size < NSEL) return null

        val cols = valid.map { j -> DoubleArray(W) { t -> amp[t][j] - mean[j] } }
        val eb = DoubleArray(valid.size)
        for ((v, x) in cols.withIndex()) {
            forward(x)
            var e = 0.0
            for (f in 0..NFFT / 2) e += (re[f] * re[f] + im[f] * im[f]) * M_BREATH[f]
            eb[v] = e
        }
        val order = valid.indices.sortedWith(compareBy<Int>({ -eb[it] }, { it })).take(NSEL)
        val sel = IntArray(NSEL) { valid[order[it]] }
        val xs = Array(NSEL) { hampel(cols[order[it]]) }

        // one forward FFT per selected channel, three masked inverses
        val bk = arrayOfNulls<DoubleArray>(NSEL); val lk = arrayOfNulls<DoubleArray>(NSEL); val yk = arrayOfNulls<DoubleArray>(NSEL)
        for (j in 0 until NSEL) {
            forward(xs[j])
            val sr = re.copyOf(); val si = im.copyOf()
            bk[j] = inverseMasked(sr, si, M_BREATH, W)
            lk[j] = inverseMasked(sr, si, M_LOW, W)
            yk[j] = inverseMasked(sr, si, M_CARD, W)
        }
        val ref = bk[0]!!
        val signs = DoubleArray(NSEL) { j ->
            var s = 0.0; val b = bk[j]!!
            for (t in 0 until W) s += b[t] * ref[t]
            if (s >= 0) 1.0 else -1.0
        }
        val bRaw = DoubleArray(W) { t -> var s = 0.0; for (j in 0 until NSEL) s += signs[j] * bk[j]!![t]; s / NSEL }
        var d3 = 0.0
        for (t in 0 until W - 1) { val d = bRaw[t + 1] - bRaw[t]; d3 += d * d * d }
        if (d3 / (W - 1) < 0) {
            for (j in 0 until NSEL) signs[j] = -signs[j]
            for (t in 0 until W) bRaw[t] = -bRaw[t]
        }
        val sb = std(bRaw) + EPS
        val b = DoubleArray(W) { bRaw[it] / sb }
        val phi = analyticPhase(b)

        val mb = movavg(b, SLOPE_HALF)
        val b2 = movavg(DoubleArray(W) { b[it] * b[it] }, SLOPE_HALF)
        val vb = DoubleArray(W) { b2[it] - mb[it] * mb[it] }
        val sl2 = DoubleArray(W)
        for (j in 0 until NSEL) {
            val l = lk[j]!!
            val ml = movavg(l, SLOPE_HALF)
            val lb = movavg(DoubleArray(W) { l[it] * b[it] }, SLOPE_HALF)
            for (t in 0 until W) {
                val s = (lb[t] - ml[t] * mb[t]) / (vb[t] + EPS)
                sl2[t] += s * s
            }
        }
        val g = DoubleArray(W) { sqrt(sl2[it] / NSEL) }
        val gm = median(g) + EPS
        for (t in 0 until W) g[t] = (g[t] / gm).coerceIn(0.0, 5.0)

        val nIn = DoubleArray(W) { t -> var s = 0.0; for (j in 0 until NSEL) s += xs[j][t] * signs[j]; s / NSEL }
        val nRaw = filter(nIn, M_NOISE)
        val pb = movavg(DoubleArray(W) { bRaw[it] * bRaw[it] }, POW_HALF)
        val pn = movavg(DoubleArray(W) { nRaw[it] * nRaw[it] }, POW_HALF)
        val snr = DoubleArray(W) { 10 * log10(((pb[it] + EPS) / BW_BREATH) / ((pn[it] + EPS) / BW_NOISE)) }
        val c = DoubleArray(W) { 1.0 / (1.0 + exp(-(snr[it] - SNR_MID_DB) / SNR_SCALE_DB)) }

        val off = W - WX
        val x = Array(NSEL) { j ->
            val y = yk[j]!!
            val s = std(y, off) + EPS
            FloatArray(WX) { (y[off + it] / s).toFloat() }
        }
        val a = arrayOf(
            FloatArray(WX) { sin(phi[off + it]).toFloat() },
            FloatArray(WX) { cos(phi[off + it]).toFloat() },
            FloatArray(WX) { b[off + it].toFloat() },
            FloatArray(WX) { g[off + it].toFloat() },
            FloatArray(WX) { c[off + it].toFloat() },
        )
        return Result(x, a, sel, median(snr.copyOfRange(off, W)), b, phi)
    }
}
