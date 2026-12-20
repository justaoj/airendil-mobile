package kr.snu.airendil

import android.content.Context
import android.os.SystemClock
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kr.snu.airendil.dsp.BeatDecoder
import kr.snu.airendil.dsp.HrEstimator
import kr.snu.airendil.dsp.Frontend
import kr.snu.airendil.ml.BeatModel
import kr.snu.airendil.ml.ModelInfo
import kr.snu.airendil.usb.ByteSource
import kr.snu.airendil.usb.Frame
import kr.snu.airendil.usb.FrameParser
import kr.snu.airendil.usb.bandFrame
import kr.snu.airendil.usb.hostFrame
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.atan2

data class UiState(
    val source: String = "none",
    val status: String = "Not connected",
    val running: Boolean = false,
    val csiRate: Int = 0,
    val rssi: Int = 0,
    val badCrc: Long = 0,
    val fwDropped: Long = 0,
    val bufferedSec: Double = 0.0,
    val recording: String? = null,
    val model: String = "",
    // live
    val breath: FloatArray = FloatArray(0),      // last 24 s at 10 Hz
    val breathPhase: FloatArray = FloatArray(0),
    val beatsSec: List<Double> = emptyList(),     // committed beats within the breathing window (s from window start)
    val provSec: List<Double> = emptyList(),
    val ibis: List<Double> = emptyList(),
    val rsa: List<Pair<Double, Double>> = emptyList(),   // (phase, ibi)
    val hr: Double = Double.NaN,
    val hrWindows: Int = 0,          // windows in the 30 s heart-rate average (30 = full)
    val conf: Double = 0.0,
    val snrDb: Double = Double.NaN,
    val rsaA: Double = 0.0,
    val rsaTheta: Double = 0.0,
    val loss: Double = 0.0,
    val skipped: Int = 0,
    // latency
    val frontMs: List<Double> = emptyList(),
    val inferMs: List<Double> = emptyList(),
    val e2eMs: List<Double> = emptyList(),
    val bandHr: Int = 0,
    val bandStatus: String = "Band not connected",
    val hrErr: Double = Double.NaN,         // mean |app HR - band HR| over the last 60 band readings
    val hrPairs: Int = 0,
    val log: List<String> = emptyList(),
)

/**
 * Pipeline: bytes -> frames -> 100 Hz resampler -> 24 s ring buffer -> every 1 s on a
 * background thread: frontend -> model -> decoder -> UiState.
 */
class Engine(private val ctx: Context) {
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state

    private val parser = FrameParser()
    private val worker = Executors.newSingleThreadExecutor { Thread(it, "infer").apply { priority = Thread.NORM_PRIORITY } }
    private val busy = AtomicBoolean(false)
    private val frontend = Frontend()
    @Volatile private var model: BeatModel? = null
    var threads = 4
    private var decoder = loadDecoder()
    @Volatile private var hrEst = HrEstimator()
    private val pendingBand = java.util.concurrent.ConcurrentLinkedQueue<ByteArray>()
    @Volatile private var lastDevUs = 0L
    private var lastHostWall = 0L
    private val hrDiff = ArrayDeque<Double>()
    @Volatile private var appHrAt = 0L       // device-time (us) of the newest app HR
    private var source: ByteSource? = null
    private var rec: BufferedOutputStream? = null

    // resampler + ring buffer (touched only by the source thread)
    private var k = 0
    private var ring = Array(Frontend.W) { FloatArray(0) }
    private val got = BooleanArray(Frontend.W)
    private val arrival = LongArray(Frontend.W)
    private var nGrid = 0L
    private var gridT0 = 0.0
    private var lastT = Double.NaN
    private var lastAmp = FloatArray(0)
    private var lastHop = 0L

    private val front = ArrayDeque<Double>(); private val infer = ArrayDeque<Double>(); private val e2e = ArrayDeque<Double>()
    private val beatsAbs = ArrayList<Long>()
    private val rsaPts = ArrayList<Pair<Double, Double>>()
    private val logs = ArrayDeque<String>()
    private var skipped = 0

    private fun loadDecoder(): BeatDecoder = runCatching {
        val j = JSONObject(ctx.assets.open("prior.json").bufferedReader().readText())
        BeatDecoder(j.getDouble("a"), j.getDouble("theta"), j.getDouble("sigma_rel"))
    }.getOrElse { BeatDecoder() }

    fun setModel(info: ModelInfo?) {
        worker.execute {
            model?.close()
            model = info?.let { runCatching { BeatModel(it, threads) }.onFailure { e -> log("model: ${e.message}") }.getOrNull() }
            decoder.useRsa = (info?.meta?.optString("variant") ?: "B2") == "B2"
            hrEst = HrEstimator()
            _state.value = _state.value.copy(model = info?.label ?: "none")
        }
    }

    private fun log(s: String) {
        synchronized(logs) { logs.addLast(s); while (logs.size > 30) logs.removeFirst() }
        _state.value = _state.value.copy(log = synchronized(logs) { logs.toList() })
    }

    fun start(src: ByteSource) {
        stop()
        reset()
        source = src
        _state.value = _state.value.copy(source = src.name, status = "Connected: ${src.name}", running = true)
        src.start({ b, n ->
            val r = rec
            parser.feed(b, n, if (r == null) null else { buf, off, len -> r.write(buf, off, len) }) { onFrame(it) }
            if (r != null && lastDevUs != 0L) {
                val now = System.currentTimeMillis()
                if (now - lastHostWall >= 1000) { r.write(hostFrame(now, lastDevUs)); lastHostWall = now }
                while (true) r.write(pendingBand.poll() ?: break)     // band frames from the BLE thread
            }
        }, { why ->
            _state.value = _state.value.copy(status = "Stopped: $why", running = false)
            log(why)
        })
    }

    fun stop() { source?.stop(); source = null; stopRecording() }

    private fun reset() {
        k = 0; nGrid = 0; lastT = Double.NaN; lastHop = 0
        decoder = loadDecoder().also { it.useRsa = decoder.useRsa }
        hrEst = HrEstimator()
        hrDiff.clear(); lastDevUs = 0L
        beatsAbs.clear(); rsaPts.clear(); front.clear(); infer.clear(); e2e.clear(); skipped = 0
    }

    fun startRecording(): String {
        val dir = File(ctx.getExternalFilesDir(null), "recordings").apply { mkdirs() }
        val name = "rec_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".bin"
        rec = BufferedOutputStream(File(dir, name).outputStream(), 1 shl 16)
        _state.value = _state.value.copy(recording = name)
        return name
    }

    fun stopRecording() {
        rec?.flush(); rec?.close(); rec = null
        _state.value = _state.value.copy(recording = null)
    }

    private fun onFrame(f: Frame) {
        when (f) {
            is Frame.Csi -> ingest(f)
            is Frame.Ecg -> {}
            is Frame.Hello -> _state.value = _state.value.copy(csiRate = f.csiRate, fwDropped = f.dropped, badCrc = parser.badCrc)
            is Frame.Host -> {}
            is Frame.Band -> compareBand(f.hr)       // replay of a phone recording
            is Frame.Log -> log(f.text)
            is Frame.Sync -> {}
        }
    }

    /** Live band HR from BLE: record it and compare with the app's HR. */
    fun onBandHr(hr: Int, rr: IntArray) {
        if (rec != null) pendingBand.add(bandFrame(System.currentTimeMillis(), hr, rr))
        compareBand(hr)
    }

    fun setBandStatus(s: String) { _state.value = _state.value.copy(bandStatus = s) }

    private fun compareBand(hr: Int) {
        val app = _state.value.hr
        var err = _state.value.hrErr
        if (hr > 0 && !app.isNaN() && lastDevUs - appHrAt < 3_000_000) {
            synchronized(hrDiff) {
                hrDiff.addLast(kotlin.math.abs(app - hr)); while (hrDiff.size > 60) hrDiff.removeFirst()
                err = hrDiff.average()
            }
        }
        _state.value = _state.value.copy(bandHr = hr, hrErr = err, hrPairs = hrDiff.size)
    }

    /** Streaming linear interpolation onto t0 + i/100 (same rule as signals.resample_csi). */
    private fun ingest(f: Frame.Csi) {
        val t = f.tUs * 1e-6
        lastDevUs = f.tUs
        val now = SystemClock.elapsedRealtimeNanos()
        if (!lastT.isNaN() && t < lastT - 1.0) { log("RX restarted, buffer reset"); k = 0 }   // board clock jumped back
        if (k != f.amp.size) {             // first packet, subcarrier count changed, or RX restart
            reset(); k = f.amp.size
            ring = Array(Frontend.W) { FloatArray(k) }
            gridT0 = t; lastT = t; lastAmp = f.amp
            put(f.amp, true, now)
            return
        }
        if (t <= lastT) return
        val gap = t - lastT
        while (true) {
            val tg = gridT0 + nGrid / Frontend.FS
            if (tg > t) break
            val w = ((tg - lastT) / gap).toFloat()
            val v = FloatArray(k) { lastAmp[it] + w * (f.amp[it] - lastAmp[it]) }
            put(v, gap < 0.025, now)
        }
        lastT = t; lastAmp = f.amp
        _state.value = _state.value.copy(rssi = f.rssi)
    }

    private fun put(v: FloatArray, ok: Boolean, now: Long) {
        val i = (nGrid % Frontend.W).toInt()
        System.arraycopy(v, 0, ring[i], 0, k); got[i] = ok; arrival[i] = now
        nGrid++
        if (nGrid >= Frontend.W && nGrid - lastHop >= 100) {
            lastHop = nGrid
            if (busy.compareAndSet(false, true)) {
                val end = nGrid - 1
                val win = Array(Frontend.W) { j -> ring[((end - Frontend.W + 1 + j) % Frontend.W).toInt()].copyOf() }
                var nGot = 0; for (b in got) if (b) nGot++
                val arr = arrival[(end % Frontend.W).toInt()]
                worker.execute { try { compute(win, end, 1.0 - nGot / Frontend.W.toDouble(), arr) } finally { busy.set(false) } }
            } else skipped++
        }
        if (nGrid % 50 == 0L) _state.value = _state.value.copy(bufferedSec = minOf(nGrid, Frontend.W.toLong()) / Frontend.FS)
    }

    private fun push(q: ArrayDeque<Double>, v: Double) { q.addLast(v); while (q.size > 120) q.removeFirst() }

    private fun compute(win: Array<FloatArray>, end: Long, loss: Double, arrivalNs: Long) {
        if (loss > 0.10) { _state.value = _state.value.copy(loss = loss, status = "window skipped: ${"%.0f".format(loss * 100)}% packets lost"); return }
        val t0 = System.nanoTime()
        val r = frontend.run(win) ?: run { log("fewer than 8 usable subcarriers"); return }
        val t1 = System.nanoTime()
        val m = model
        var newBeats: List<Long> = emptyList(); var prov: List<Long> = emptyList()
        val phi = DoubleArray(Frontend.WX) { atan2(r.a[0][it].toDouble(), r.a[1][it].toDouble()) }
        val c = DoubleArray(Frontend.WX) { r.a[4][it].toDouble() }
        var t2 = t1
        var hr = Double.NaN
        if (m != null) {
            val p = m.run(r.x, r.a)
            t2 = System.nanoTime()
            hr = hrEst.push(p)            // 30 s rhythm method, as in hr_eval.py
            val st = decoder.step(p, phi, c, end)
            newBeats = st.newBeats; prov = st.provisional
        }
        for (b in newBeats) {
            if (beatsAbs.isNotEmpty()) {
                val ibi = (b - beatsAbs.last()) / Frontend.FS
                val li = (beatsAbs.last() - (end - Frontend.WX + 1)).toInt()
                if (ibi < 2.2 && li in 0 until Frontend.WX) rsaPts.add(phi[li] to ibi)
                if (rsaPts.size > 300) rsaPts.removeAt(0)
            }
            beatsAbs.add(b)
        }
        if (beatsAbs.size > 3000) beatsAbs.subList(0, 1000).clear()
        push(front, (t1 - t0) / 1e6); if (m != null) push(infer, (t2 - t1) / 1e6)
        push(e2e, (SystemClock.elapsedRealtimeNanos() - arrivalNs) / 1e6)

        val ws = end - Frontend.W + 1
        val bDown = FloatArray(Frontend.W / 10) { r.bFull[it * 10].toFloat() }
        val pDown = FloatArray(Frontend.W / 10) { r.phiFull[it * 10].toFloat() }
        val ibis = beatsAbs.zipWithNext { a, b -> (b - a) / Frontend.FS }.filter { it < 2.2 }.takeLast(120)
        if (!hr.isNaN()) appHrAt = lastDevUs
        _state.value = _state.value.copy(
            breath = bDown, breathPhase = pDown,
            beatsSec = beatsAbs.filter { it >= ws }.map { (it - ws) / Frontend.FS },
            provSec = prov.map { (it - ws) / Frontend.FS },
            ibis = ibis, rsa = rsaPts.toList(), hr = hr, hrWindows = hrEst.windows, conf = c.takeLast(100).average(),
            snrDb = r.snrDb, rsaA = decoder.a, rsaTheta = decoder.theta, loss = loss, skipped = skipped,
            frontMs = front.toList(), inferMs = infer.toList(), e2eMs = e2e.toList(),
            status = if (m == null) "No model selected (Bench tab)" else "Running",
        )
    }
}
