package kr.snu.airendil.dsp

import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.sin

/** Port of python/airendil/decoder.py. */
class BeatDecoder(a: Double = 0.02, theta: Double = -0.52, sigmaRel: Double = 0.06, var useRsa: Boolean = true) {
    companion object {
        const val FS = 100.0
        const val P_MIN = 0.15
        const val NMS = 25
        const val MIN_IBI = 0.33
        const val MAX_IBI = 2.2
        const val COMMIT_LAG = 2.0
        val LOG_START = ln(0.3)
        val LOG_RESTART = ln(1e-3)
        val LOG_SKIP = ln(0.1)
        const val RIDGE = 30.0

        fun candidates(p: FloatArray): List<Int> {
            val idx = (1 until p.size - 1).filter { p[it] > P_MIN && p[it] > p[it - 1] && p[it] >= p[it + 1] }
                .sortedWith(compareBy<Int>({ -p[it] }, { it }))
            val kept = ArrayList<Int>()
            for (i in idx) if (kept.all { kotlin.math.abs(i - it) > NMS }) kept.add(i)
            return kept.sorted()
        }
    }

    val a0 = a; val theta0 = theta
    var a = a; private set
    var theta = theta; private set
    val sigmaRel = sigmaRel
    val committed = ArrayList<Long>()
    val ibis = ArrayList<Double>()
    private val sxx = DoubleArray(3); private val sxy = DoubleArray(2)
    var nRsa = 0; private set

    fun reset() { committed.clear(); ibis.clear(); sxx.fill(0.0); sxy.fill(0.0); nRsa = 0; a = a0; theta = theta0 }

    fun mu(): Double {
        val ib = ibis.takeLast(8)
        if (ib.size < 3) return 1.0
        val s = ib.sorted(); val n = s.size
        return if (n % 2 == 1) s[n / 2] else 0.5 * (s[n / 2 - 1] + s[n / 2])
    }

    private fun lognorm(x: Double, mu: Double, sd: Double) = -0.5 * ((x - mu) / sd) * ((x - mu) / sd) - ln(sd)

    private fun trans(dt: Double, phi: Double, c: Double, mu: Double): Double {
        if (dt < MIN_IBI || dt > MAX_IBI) return Double.NEGATIVE_INFINITY
        val r = 1.0 + if (useRsa) a * sin(phi + theta) * c else 0.0
        val m1 = mu * r; val sd = sigmaRel * mu
        return maxOf(lognorm(dt, m1, sd), lognorm(dt, 2 * m1, 2 * sd) + LOG_SKIP)
    }

    private fun updateRsa(phi: Double, ratio: Double) {
        val s = sin(phi); val c = cos(phi)
        sxx[0] += s * s; sxx[1] += s * c; sxx[2] += c * c
        sxy[0] += s * ratio; sxy[1] += c * ratio
        nRsa++
        val u0 = a0 * cos(theta0); val v0 = a0 * sin(theta0)
        val a11 = sxx[0] + RIDGE; val a12 = sxx[1]; val a22 = sxx[2] + RIDGE
        val b1 = sxy[0] + RIDGE * u0; val b2 = sxy[1] + RIDGE * v0
        val det = a11 * a22 - a12 * a12
        val u = (a22 * b1 - a12 * b2) / det
        val v = (a11 * b2 - a12 * b1) / det
        a = minOf(hypot(u, v), 0.15)
        theta = atan2(v, u)
    }

    class Step(val newBeats: List<Long>, val provisional: List<Long>)

    /** p, phi, c over the window; last sample has absolute index endIndex. */
    fun step(p: FloatArray, phi: DoubleArray, c: DoubleArray, endIndex: Long): Step {
        val n = p.size
        val start = endIndex - n + 1
        val mu = mu()
        val cand = candidates(p)
        if (cand.isEmpty()) return Step(emptyList(), emptyList())
        val last = committed.lastOrNull()
        val score = DoubleArray(cand.size); val back = IntArray(cand.size)
        for ((jj, j) in cand.withIndex()) {
            val tj = (start + j) / FS
            val e = ln(maxOf(p[j].toDouble(), 1e-6))
            var best = Double.NEGATIVE_INFINITY; var arg = -1
            if (last != null) {
                val li = (last - start).toInt()
                val ph = if (li in 0 until n) phi[li] else 0.0
                val cc = if (li in 0 until n) c[li] else 0.0
                best = trans(tj - last / FS, ph, cc, mu)
            }
            if (best == Double.NEGATIVE_INFINITY)
                best = if (j / FS < 1.5 * mu && (last == null || last < start)) LOG_START else LOG_RESTART
            for (ii in 0 until jj) {
                if (score[ii] == Double.NEGATIVE_INFINITY) continue
                val i = cand[ii]
                val v = score[ii] + trans((j - i) / FS, phi[i], c[i], mu)
                if (v > best) { best = v; arg = ii }
            }
            score[jj] = best + e; back[jj] = arg
        }
        var jj = 0; var bestEnd = Double.NEGATIVE_INFINITY
        for ((k, j) in cand.withIndex()) {
            val gap = (n - 1 - j) / FS
            val v = score[k] + if (gap < 1.5 * mu) 0.0 else LOG_SKIP * gap / mu
            if (v > bestEnd) { bestEnd = v; jj = k }
        }
        val path = ArrayList<Long>()
        while (jj >= 0) { path.add(start + cand[jj]); jj = back[jj] }
        path.reverse()
        val newB = ArrayList<Long>()
        val lim = endIndex - (COMMIT_LAG * FS).toLong()
        for (b in path) {
            val lastc = committed.lastOrNull()
            if (b <= lim && (lastc == null || b > lastc + (MIN_IBI * FS).toLong())) {
                if (lastc != null) {
                    val ibi = (b - lastc) / FS
                    if (ibi <= MAX_IBI) {
                        val li = (lastc - start).toInt()
                        if (li in 0 until n && c[li] > 0.5 && ibis.size >= 3) updateRsa(phi[li], ibi / mu - 1.0)
                        ibis.add(ibi)
                        if (ibis.size > 32) ibis.removeAt(0)
                    }
                }
                committed.add(b); newB.add(b)
            }
        }
        return Step(newB, path.filter { it > lim })
    }
}
