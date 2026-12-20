package kr.snu.airendil.usb

import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbDeviceConnection
import android.hardware.usb.UsbEndpoint
import android.hardware.usb.UsbInterface
import android.hardware.usb.UsbManager
import java.io.File
import java.io.InputStream
import kotlin.concurrent.thread

/** A byte source feeding the engine: the RX board over USB, or a recorded file. */
interface ByteSource {
    val name: String
    fun start(onBytes: (ByteArray, Int) -> Unit, onEnd: (String) -> Unit)
    fun stop()
}

/**
 * Minimal CDC-ACM reader for the ESP32-S3 USB-Serial-JTAG port (VID 0x303A).
 * Only the bulk IN endpoint is used; DTR/RTS are never set because toggling them
 * resets the ESP32-S3.
 */
class UsbCdcSource(private val mgr: UsbManager, private val dev: UsbDevice) : ByteSource {
    override val name = "USB ${dev.productName ?: "ESP32-S3"}"
    @Volatile private var running = false
    private var conn: UsbDeviceConnection? = null
    private var t: Thread? = null

    override fun start(onBytes: (ByteArray, Int) -> Unit, onEnd: (String) -> Unit) {
        var dataIf: UsbInterface? = null
        var epIn: UsbEndpoint? = null
        for (i in 0 until dev.interfaceCount) {
            val itf = dev.getInterface(i)
            for (e in 0 until itf.endpointCount) {
                val ep = itf.getEndpoint(e)
                if (ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK && ep.direction == UsbConstants.USB_DIR_IN &&
                    (itf.interfaceClass == UsbConstants.USB_CLASS_CDC_DATA || epIn == null)) {
                    dataIf = itf; epIn = ep
                }
            }
        }
        val c = mgr.openDevice(dev)
        if (c == null || dataIf == null || epIn == null) { onEnd("cannot open USB device"); return }
        if (!c.claimInterface(dataIf, true)) { c.close(); onEnd("cannot claim interface"); return }
        conn = c
        running = true
        t = thread(name = "usb-rx", priority = Thread.MAX_PRIORITY) {
            val buf = ByteArray(16384)
            var why = "stopped"
            while (running) {
                val n = c.bulkTransfer(epIn, buf, buf.size, 200)
                if (n > 0) onBytes(buf, n)
                else if (n < 0 && !mgr.deviceList.values.any { it.deviceId == dev.deviceId }) { why = "USB detached"; break }
            }
            running = false
            runCatching { c.releaseInterface(dataIf); c.close() }
            onEnd(why)
        }
    }

    override fun stop() { running = false; t?.join(500) }
}

/** Replays a recorded .bin in real time, pacing by the CSI device timestamps. */
class ReplaySource(override val name: String, private val open: () -> InputStream, private val speed: Double = 1.0) : ByteSource {
    @Volatile private var running = false
    private var t: Thread? = null

    override fun start(onBytes: (ByteArray, Int) -> Unit, onEnd: (String) -> Unit) {
        running = true
        t = thread(name = "replay") {
            val data = open().use { it.readBytes() }
            // pace: find CSI frame times with a light pre-scan
            val starts = ArrayList<Int>(); val times = ArrayList<Long>()
            var i = 0
            while (i + 7 < data.size) {
                if (data[i] == 0xA5.toByte() && data[i + 1] == 0x5A.toByte()) {
                    val type = data[i + 2].toInt() and 0xFF
                    val ln = (data[i + 3].toInt() and 0xFF) or ((data[i + 4].toInt() and 0xFF) shl 8)
                    if (type in 1..7 && ln <= 2048 && i + 7 + ln <= data.size) {
                        if (type == Proto.T_CSI) {
                            var tu = 0L
                            for (b in 7 downTo 0) tu = (tu shl 8) or (data[i + 5 + b].toLong() and 0xFF)
                            starts.add(i); times.add(tu)
                        }
                        i += 7 + ln; continue
                    }
                }
                i++
            }
            if (starts.isEmpty()) { onEnd("no CSI in file"); return@thread }
            val t0dev = times[0]; val t0 = System.nanoTime()
            var pos = 0
            var k = 0
            while (running && k < starts.size) {
                val due = ((times[k] - t0dev) * 1000 / speed).toLong()
                val wait = due - (System.nanoTime() - t0)
                if (wait > 2_000_000) Thread.sleep(wait / 1_000_000)
                val end = if (k + 1 < starts.size) starts[k + 1] else data.size
                val chunk = data.copyOfRange(pos, end)
                onBytes(chunk, chunk.size)
                pos = end; k++
            }
            running = false
            onEnd("replay finished")
        }
    }

    override fun stop() { running = false; t?.join(500) }

    companion object {
        fun file(f: File) = ReplaySource(f.name, { f.inputStream() })
    }
}
