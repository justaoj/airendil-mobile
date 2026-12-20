package kr.snu.airendil.dsp

object Stats {
    fun percentile(v: List<Double>, q: Double): Double {
        if (v.isEmpty()) return Double.NaN
        val s = v.sorted()
        return s[((s.size - 1) * q).toInt()]
    }
}
