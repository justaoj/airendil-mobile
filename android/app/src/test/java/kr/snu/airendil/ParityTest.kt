package kr.snu.airendil

import kr.snu.airendil.dsp.BeatDecoder
import kr.snu.airendil.dsp.Frontend
import kr.snu.airendil.usb.Frame
import kr.snu.airendil.usb.FrameParser
import kr.snu.airendil.usb.Proto
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/** Checks the Kotlin DSP against vectors written by python/tests/make_parity_vectors.py. */
class ParityTest {
    private fun res(name: String) = JSONObject(javaClass.classLoader!!.getResource("parity/$name")!!.readText())
    private fun JSONArray.d(i: Int) = getDouble(i)

    @Test
    fun frontendMatchesPython() {
        val j = res("frontend_case.json")
        val amp = j.getJSONArray("amp")
        val win = Array(amp.length()) { t -> val r = amp.getJSONArray(t); FloatArray(r.length()) { r.d(it).toFloat() } }
        val r = Frontend().run(win)!!
        val sel = j.getJSONArray("sel")
        assertEquals((0 until sel.length()).map { sel.getInt(it) }, r.sel.toList())
        var maxX = 0.0; var maxA = 0.0
        val X = j.getJSONArray("X"); val A = j.getJSONArray("A")
        for (c in 0 until 8) { val row = X.getJSONArray(c); for (t in 0 until 800) maxX = maxOf(maxX, abs(row.d(t) - r.x[c][t])) }
        for (c in 0 until 5) { val row = A.getJSONArray(c); for (t in 0 until 800) maxA = maxOf(maxA, abs(row.d(t) - r.a[c][t])) }
        println("frontend max |dX| = $maxX, max |dA| = $maxA, snr ${r.snrDb} vs ${j.getDouble("snr_db")}")
        assertTrue("X differs by $maxX", maxX < 1e-3)
        assertTrue("A differs by $maxA", maxA < 1e-3)
    }

    @Test
    fun decoderMatchesPython() {
        val j = res("decoder_case.json")
        val pr = j.getJSONArray("prior")
        val dec = BeatDecoder(pr.d(0), pr.d(1), pr.d(2))
        val steps = j.getJSONArray("steps")
        var total = 0
        for (s in 0 until steps.length()) {
            val o = steps.getJSONObject(s)
            val p = o.getJSONArray("p"); val ph = o.getJSONArray("phi"); val c = o.getJSONArray("c")
            val st = dec.step(FloatArray(800) { p.d(it).toFloat() }, DoubleArray(800) { ph.d(it) }, DoubleArray(800) { c.d(it) }, o.getLong("end"))
            val exp = o.getJSONArray("new").let { a -> (0 until a.length()).map { a.getLong(it) } }
            assertEquals("step $s new beats", exp, st.newBeats)
            total += exp.size
        }
        assertEquals(j.getDouble("a_end"), dec.a, 1e-9)
        assertEquals(j.getDouble("theta_end"), dec.theta, 1e-9)
        println("decoder: $total beats identical, a=${dec.a} theta=${dec.theta}")
    }

    @Test
    fun parserRoundTrip() {
        val payload = ByteArray(Proto.CSI_HDR + 8)
        payload[Proto.CSI_HDR - 2] = 8
        payload[Proto.CSI_HDR] = 3; payload[Proto.CSI_HDR + 1] = 4
        val body = byteArrayOf(1, payload.size.toByte(), 0) + payload
        val crc = Proto.crc16(body, 0, body.size)
        val frame = byteArrayOf(0xA5.toByte(), 0x5A) + body + byteArrayOf((crc and 0xFF).toByte(), (crc shr 8).toByte())
        val junk = byteArrayOf(0x5A, 0xA5.toByte(), 7) + frame + frame.copyOf(10)
        val got = ArrayList<Frame>()
        val p = FrameParser()
        p.feed(junk, junk.size) { got.add(it) }
        p.feed(frame.copyOfRange(10, frame.size), frame.size - 10) { got.add(it) }
        assertEquals(2, got.size)
        assertEquals(5.0f, (got[0] as Frame.Csi).amp[0], 1e-6f)
    }

    @Test
    fun demoFileParsesLikePython() {
        val f = java.io.File("src/main/assets/demo/demo_session.bin")
        val data = f.readBytes()
        val p = FrameParser()
        val counts = IntArray(6)
        var i = 0
        while (i < data.size) {             // feed in uneven chunks
            val n = minOf(777, data.size - i)
            p.feed(data.copyOfRange(i, i + n), n) { fr ->
                counts[when (fr) { is Frame.Csi -> 1; is Frame.Ecg -> 2; is Frame.Sync -> 3; is Frame.Log -> 4; is Frame.Hello -> 5; else -> 0 }]++
            }
            i += n
        }
        assertEquals(listOf(16665, 0, 0, 1, 169), counts.drop(1))
        assertEquals(0L, p.badCrc)
    }

    @Test
    fun recorderFramesAndBandParse() {
        val bytes = kr.snu.airendil.usb.hostFrame(1_800_000_000_123L, 42_000_000L) +
            kr.snu.airendil.usb.bandFrame(1_800_000_000_500L, 63, intArrayOf(970, 1001))
        val got = ArrayList<Frame>()
        var rawBytes = 0
        FrameParser().feed(bytes, bytes.size, { _, _, n -> rawBytes += n }) { got.add(it) }
        assertEquals(bytes.size, rawBytes)
        val h = got[0] as Frame.Host; val b = got[1] as Frame.Band
        assertEquals(1_800_000_000_123L, h.wallMs); assertEquals(42_000_000L, h.devUs)
        assertEquals(63, b.hr); assertEquals(listOf(970, 1001), b.rr.toList())
        // BLE Heart Rate Measurement: flags 0x10 (u8 HR + RR), 72 bpm, RR 830/1024 s
        val (hr, rr) = kr.snu.airendil.ble.BandHr.parse(byteArrayOf(0x10, 72, 0x3E, 0x03))
        assertEquals(72, hr); assertEquals(listOf(830), rr.toList())
    }

    @Test
    fun hrEstimatorMatchesPython() {
        val j = res("hr_acf.json")
        val P = j.getJSONArray("p"); val H = j.getJSONArray("hr"); val A0 = j.getJSONArray("acf0")
        val win = { i: Int -> val a = P.getJSONArray(i); FloatArray(a.length()) { a.getDouble(it).toFloat() } }
        val r0 = kr.snu.airendil.dsp.HrEstimator.acf(win(0))
        for (i in 0 until A0.length()) assertEquals(A0.d(i), r0[i], 1e-4)
        val est = kr.snu.airendil.dsp.HrEstimator()
        var checked = 0
        for (i in 0 until P.length()) {
            val hr = est.push(win(i))
            if (H.isNull(i)) assertTrue(hr.isNaN()) else { assertEquals(H.d(i), hr, 0.05); checked++ }
        }
        assertTrue(checked >= 5)
    }
}
