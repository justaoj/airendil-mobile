package kr.snu.airendil.usb

import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Mirror of firmware/common/airendil_proto.h and python/airendil/proto.py. */
object Proto {
    const val T_CSI = 1
    const val T_ECG = 2
    const val T_SYNC = 3
    const val T_LOG = 4
    const val T_HELLO = 5
    const val T_HOST = 6      // written by the recorder: wall clock + newest device time
    const val T_BAND = 7      // written by the recorder: Xiaomi band HR (BLE)
    const val CSI_HDR = 20
    const val ECG_HDR = 13

    fun crc16(d: ByteArray, off: Int, n: Int, init: Int = 0xFFFF): Int {
        var crc = init
        for (i in off until off + n) {
            crc = crc xor ((d[i].toInt() and 0xFF) shl 8)
            repeat(8) {
                crc = if (crc and 0x8000 != 0) ((crc shl 1) xor 0x1021) and 0xFFFF else (crc shl 1) and 0xFFFF
            }
        }
        return crc
    }
}

sealed class Frame {
    /** amp: amplitude per subcarrier; tUs: device time. */
    class Csi(val tUs: Long, val rssi: Int, val seq: Int, val amp: FloatArray) : Frame()
    class Ecg(val tUs: Long, val firstIdx: Long, val samples: IntArray) : Frame()
    class Sync(val tUs: Long, val level: Int) : Frame()
    class Log(val text: String) : Frame()
    class Hello(val ecgPresent: Boolean, val csiRate: Int, val ecgRate: Int, val dropped: Long, val channel: Int) : Frame()
    class Host(val wallMs: Long, val devUs: Long) : Frame()
    class Band(val wallMs: Long, val hr: Int, val rr: IntArray) : Frame()
}

/** Incremental parser; resyncs on bad CRC. Not thread-safe. */
class FrameParser {
    private var buf = ByteArray(1 shl 16)
    private var len = 0
    var badCrc = 0L; private set
    var frames = 0L; private set

    /** raw (optional) gets each valid frame's bytes, for recording whole frames only. */
    fun feed(data: ByteArray, n: Int, raw: ((ByteArray, Int, Int) -> Unit)? = null, out: (Frame) -> Unit) {
        if (len + n > buf.size) buf = buf.copyOf(maxOf(buf.size * 2, len + n))
        System.arraycopy(data, 0, buf, len, n)
        len += n
        var i = 0
        while (true) {
            var j = i
            while (j + 1 < len && !(buf[j] == 0xA5.toByte() && buf[j + 1] == 0x5A.toByte())) j++
            if (j + 1 >= len) { i = maxOf(len - 1, i); break }
            if (len - j < 7) { i = j; break }
            val type = buf[j + 2].toInt() and 0xFF
            val ln = (buf[j + 3].toInt() and 0xFF) or ((buf[j + 4].toInt() and 0xFF) shl 8)
            if (ln > 2048 || type !in 1..7) { i = j + 1; continue }
            val end = j + 5 + ln + 2
            if (len < end) { i = j; break }
            val crc = (buf[end - 2].toInt() and 0xFF) or ((buf[end - 1].toInt() and 0xFF) shl 8)
            if (Proto.crc16(buf, j + 2, 3 + ln) != crc) { badCrc++; i = j + 1; continue }
            raw?.invoke(buf, j, end - j)
            decode(type, j + 5, ln)?.let { frames++; out(it) }
            i = end
        }
        System.arraycopy(buf, i, buf, 0, len - i)
        len -= i
    }

    private fun decode(type: Int, off: Int, ln: Int): Frame? {
        val bb = ByteBuffer.wrap(buf, off, ln).order(ByteOrder.LITTLE_ENDIAN)
        return when (type) {
            Proto.T_CSI -> {
                val tUs = bb.long; bb.int
                val rssi = bb.get().toInt(); bb.get(); bb.get()
                val flags = bb.get().toInt()
                val seq = bb.short.toInt() and 0xFFFF
                val n = bb.short.toInt() and 0xFFFF
                val k = n / 2
                val amp = FloatArray(k)
                val p = off + Proto.CSI_HDR
                for (s in 0 until k) {
                    val im = buf[p + 2 * s].toFloat()
                    val re = buf[p + 2 * s + 1].toFloat()
                    amp[s] = kotlin.math.sqrt(im * im + re * re)
                }
                if (flags and 1 != 0 && k >= 2) { amp[0] = 0f; amp[1] = 0f }
                Frame.Csi(tUs, rssi, seq, amp)
            }
            Proto.T_ECG -> {
                val tUs = bb.long
                val first = bb.int.toLong() and 0xFFFFFFFFL
                val cnt = bb.get().toInt() and 0xFF
                Frame.Ecg(tUs, first, IntArray(cnt) { bb.int })
            }
            Proto.T_SYNC -> { val t = bb.long; bb.int; Frame.Sync(t, bb.get().toInt()) }
            Proto.T_LOG -> Frame.Log(String(buf, off, ln, Charsets.UTF_8))
            Proto.T_HELLO -> {
                bb.get(); bb.short
                val ch = bb.get().toInt(); val ecg = bb.get().toInt() != 0
                val cr = bb.short.toInt() and 0xFFFF; val er = bb.short.toInt() and 0xFFFF
                Frame.Hello(ecg, cr, er, bb.int.toLong() and 0xFFFFFFFFL, ch)
            }
            Proto.T_HOST -> Frame.Host(bb.long, bb.long)
            Proto.T_BAND -> {
                val w = bb.long; val hr = bb.short.toInt() and 0xFFFF
                val n = bb.get().toInt() and 0xFF
                Frame.Band(w, hr, IntArray(n) { bb.short.toInt() and 0xFFFF })
            }
            else -> null
        }
    }
}

/** Builds one frame (recorder side: HOST and BAND frames). */
fun buildFrame(type: Int, payload: ByteArray): ByteArray {
    val body = ByteArray(3 + payload.size)
    body[0] = type.toByte(); body[1] = (payload.size and 0xFF).toByte(); body[2] = (payload.size shr 8).toByte()
    System.arraycopy(payload, 0, body, 3, payload.size)
    val crc = Proto.crc16(body, 0, body.size)
    return byteArrayOf(0xA5.toByte(), 0x5A) + body + byteArrayOf((crc and 0xFF).toByte(), (crc shr 8).toByte())
}

fun hostFrame(wallMs: Long, devUs: Long): ByteArray =
    buildFrame(Proto.T_HOST, ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN).putLong(wallMs).putLong(devUs).array())

fun bandFrame(wallMs: Long, hr: Int, rr: IntArray): ByteArray {
    val n = minOf(rr.size, 20)
    val bb = ByteBuffer.allocate(11 + 2 * n).order(ByteOrder.LITTLE_ENDIAN).putLong(wallMs).putShort(hr.toShort()).put(n.toByte())
    for (i in 0 until n) bb.putShort(rr[i].toShort())
    return buildFrame(Proto.T_BAND, bb.array())
}
