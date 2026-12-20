package kr.snu.airendil.ui

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbManager
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kr.snu.airendil.Engine
import kr.snu.airendil.UiState
import kr.snu.airendil.dsp.Stats
import kr.snu.airendil.ble.BandHr
import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.result.contract.ActivityResultContracts
import kr.snu.airendil.ml.BeatModel
import kr.snu.airendil.ml.ModelInfo
import kr.snu.airendil.usb.ReplaySource
import kr.snu.airendil.usb.UsbCdcSource
import java.io.File
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

private const val ACTION_PERM = "kr.snu.airendil.USB_PERMISSION"
private const val ESP_VID = 0x303A
private val Accent = Color(0xFF5CC8FF)
private val Beat = Color(0xFFFF6B6B)
private val Dim = Color(0xFF8A8F98)

class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    private lateinit var usb: UsbManager
    private lateinit var band: BandHr
    private val bandList = mutableStateListOf<BandHr.Found>()
    private val blePerms = if (android.os.Build.VERSION.SDK_INT >= 31)
        arrayOf(Manifest.permission.BLUETOOTH_SCAN, Manifest.permission.BLUETOOTH_CONNECT)
        else arrayOf(Manifest.permission.ACCESS_FINE_LOCATION)
    private val permLauncher = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { res ->
        if (res.values.all { it }) startBandScan() else engine.setBandStatus("Bluetooth permission denied")
    }

    private fun startBandScan() {
        if (blePerms.any { checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED }) { permLauncher.launch(blePerms); return }
        band.scan { runOnUiThread { bandList.clear(); bandList.addAll(band.found.values) } }
    }

    private val permReceiver = object : BroadcastReceiver() {
        override fun onReceive(c: Context, i: Intent) {
            val dev = androidx.core.content.IntentCompat.getParcelableExtra(i, UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
            if (i.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false) && dev != null) engine.start(UsbCdcSource(usb, dev))
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        usb = getSystemService(UsbManager::class.java)
        engine = Engine(applicationContext)
        band = BandHr(this, { hr, rr -> engine.onBandHr(hr, rr) }, { engine.setBandStatus(it) })
        ContextCompat.registerReceiver(this, permReceiver, IntentFilter(ACTION_PERM), ContextCompat.RECEIVER_NOT_EXPORTED)
        val models = ModelInfo.list(this)
        engine.setModel(models.firstOrNull { it.name.contains("B2") } ?: models.firstOrNull())
        setContent { MaterialTheme(colorScheme = darkColorScheme(primary = Accent)) { App() } }
        handleIntent(intent)
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); handleIntent(intent) }

    private fun handleIntent(i: Intent?) {
        if (i?.action == UsbManager.ACTION_USB_DEVICE_ATTACHED) connectUsb()
    }

    override fun onDestroy() { engine.stop(); band.disconnect(); band.stopScan(); unregisterReceiver(permReceiver); super.onDestroy() }

    fun connectUsb(): String {
        val dev = usb.deviceList.values.firstOrNull { it.vendorId == ESP_VID } ?: return "No ESP32-S3 on USB. Check the OTG adapter."
        if (usb.hasPermission(dev)) { engine.start(UsbCdcSource(usb, dev)); return "Connecting" }
        val pi = PendingIntent.getBroadcast(this, 0, Intent(ACTION_PERM).setPackage(packageName), PendingIntent.FLAG_MUTABLE)
        usb.requestPermission(dev, pi)
        return "Asking for USB permission"
    }

    @Composable
    fun App() {
        val st by engine.state.collectAsState()
        var tab by remember { mutableIntStateOf(0) }
        Scaffold(containerColor = Color.Black, bottomBar = {
            NavigationBar(containerColor = Color(0xFF111316)) {
                listOf("Connect", "Live", "Bench").forEachIndexed { i, s ->
                    NavigationBarItem(selected = tab == i, onClick = { tab = i }, icon = {}, label = { Text(s) })
                }
            }
        }) { pad ->
            Box(Modifier.padding(pad).fillMaxSize().background(Color.Black).padding(12.dp)) {
                when (tab) {
                    0 -> ConnectScreen(st)
                    1 -> LiveScreen(st)
                    else -> BenchScreen(st)
                }
            }
        }
    }

    @Composable
    fun ConnectScreen(st: UiState) {
        var msg by remember { mutableStateOf("") }
        val recDir = File(getExternalFilesDir(null), "recordings")
        var files by remember { mutableStateOf(recDir.listFiles().orEmpty().filter { it.name.endsWith(".bin") }.sortedBy { it.name }) }
        Column(Modifier.verticalScroll(rememberScrollState())) {
            Text("AIRENDIL Mobile", fontSize = 22.sp, color = Accent)
            Text(st.status, color = Color.White)
            Spacer(Modifier.height(8.dp))
            Row {
                Button(onClick = { msg = connectUsb() }) { Text("Connect RX board") }
                Spacer(Modifier.width(8.dp))
                OutlinedButton(onClick = { engine.stop() }) { Text("Stop") }
            }
            if (msg.isNotEmpty()) Text(msg, color = Dim)
            Spacer(Modifier.height(8.dp))
            Stat("CSI packets/s", "${st.csiRate}", st.csiRate in 95..105)
            Stat("RSSI", "${st.rssi} dBm", st.rssi in -70..-25)
            Stat("CRC errors / FW drops", "${st.badCrc} / ${st.fwDropped}", st.badCrc == 0L)
            Stat("Buffered", "%.0f / 24 s".format(st.bufferedSec), st.bufferedSec >= 24)
            Stat("Window loss", "%.1f %%".format(st.loss * 100), st.loss < 0.1)
            Spacer(Modifier.height(8.dp))
            Row {
                if (st.recording == null) Button(onClick = { engine.startRecording() }, enabled = st.running) { Text("Record raw stream") }
                else Button(onClick = {
                    engine.stopRecording()
                    files = recDir.listFiles().orEmpty().filter { it.name.endsWith(".bin") }.sortedBy { it.name }
                }) { Text("Stop recording") }
            }
            st.recording?.let { Text("Recording to Android/data/kr.snu.airendil/files/recordings/$it (with clock and band frames)", color = Beat, fontSize = 12.sp) }
            Spacer(Modifier.height(12.dp))
            Text("Xiaomi band (live HR check)", color = Accent)
            Text(st.bandStatus + if (st.bandHr > 0) "  ·  ${st.bandHr} bpm" else "", color = Dim, fontSize = 12.sp)
            Row {
                OutlinedButton(onClick = { startBandScan() }) { Text("Scan") }
                Spacer(Modifier.width(8.dp))
                OutlinedButton(onClick = { band.disconnect(); engine.setBandStatus("Band not connected") }) { Text("Disconnect") }
            }
            bandList.forEach { f ->
                TextButton(onClick = { band.connect(f.device) }) { Text("${f.name}  ${f.rssi} dBm${if (f.hrs) "  [HR service]" else ""}") }
            }
            Spacer(Modifier.height(12.dp))
            Text("Replay (no hardware needed)", color = Accent)
            OutlinedButton(onClick = { engine.start(ReplaySource("demo (synthetic)", { assets.open("demo/demo_session.bin") })) }) {
                Text("Replay synthetic demo")
            }
            files.forEach { f ->
                TextButton(onClick = { engine.start(ReplaySource.file(f)) }) { Text("Replay ${f.name}") }
            }
            Spacer(Modifier.height(12.dp))
            Text("Log", color = Accent)
            st.log.takeLast(10).forEach { Text(it, color = Dim, fontSize = 11.sp, fontFamily = FontFamily.Monospace) }
        }
    }

    @Composable
    fun Stat(k: String, v: String, ok: Boolean?) {
        Row(Modifier.fillMaxWidth().padding(vertical = 2.dp)) {
            Text(k, color = Dim, modifier = Modifier.weight(1f))
            Text(v, color = when (ok) { true -> Color(0xFF7CE38B); false -> Beat; null -> Color.White })
        }
    }

    @Composable
    fun LiveScreen(st: UiState) {
        val jank = rememberJank()
        Column(Modifier.verticalScroll(rememberScrollState())) {
            Row(verticalAlignment = androidx.compose.ui.Alignment.Bottom) {
                Text(if (st.hr.isNaN()) "--" else "%.0f".format(st.hr), fontSize = 48.sp, color = Color.White)
                Text(if (st.hr.isNaN()) " bpm · averaging ${st.hrWindows}/30 s" else " bpm · last 30 s", color = Dim)
                Spacer(Modifier.weight(1f))
                Column {
                    Text("anchor c %.2f".format(st.conf), color = if (st.conf > 0.5) Accent else Beat, fontSize = 12.sp)
                    Text("breath SNR %.1f dB".format(st.snrDb), color = Dim, fontSize = 12.sp)
                    Text("RSA a=%.3f θ=%+.2f".format(st.rsaA, st.rsaTheta), color = Dim, fontSize = 12.sp)
                }
            }
            Text("Breathing (colour = phase), beats", color = Accent, fontSize = 12.sp)
            BreathPlot(st, Modifier.fillMaxWidth().height(150.dp))
            Text("IBI tachogram (last 120 beats)", color = Accent, fontSize = 12.sp)
            Tacho(st.ibis, Modifier.fillMaxWidth().height(110.dp))
            Row {
                Column(Modifier.weight(1f)) {
                    Text("RSA ring: IBI vs breathing phase", color = Accent, fontSize = 12.sp)
                    RsaRing(st.rsa, Modifier.size(170.dp))
                }
                Column(Modifier.weight(1f).padding(start = 8.dp)) {
                    Text("Latency (ms)", color = Accent, fontSize = 12.sp)
                    Lat("frontend", st.frontMs); Lat("inference", st.inferMs); Lat("frame→screen", st.e2eMs)
                    Text("skipped hops ${st.skipped}", color = Dim, fontSize = 11.sp)
                    Text("janky UI frames ${jank.value}", color = Dim, fontSize = 11.sp)
                    if (st.bandHr > 0) {
                        Spacer(Modifier.height(6.dp))
                        Text("vs Xiaomi band", color = Accent, fontSize = 12.sp)
                        Text("band ${st.bandHr} bpm", color = Color.White, fontSize = 12.sp)
                        Text(if (st.hrErr.isNaN()) "|Δ| --" else "mean |Δ| %.1f bpm (n=%d)".format(st.hrErr, st.hrPairs), color = Dim, fontSize = 11.sp)
                    }
                }
            }
            Text("Model: ${st.model}", color = Dim, fontSize = 11.sp)
        }
    }

    @Composable
    fun Lat(name: String, v: List<Double>) {
        Text("$name  p50 %.1f  p95 %.1f".format(Stats.percentile(v, 0.5), Stats.percentile(v, 0.95)), color = Color.White, fontSize = 11.sp)
    }

    @Composable
    fun rememberJank(): State<Int> {
        val n = remember { mutableIntStateOf(0) }
        LaunchedEffect(Unit) {
            var last = 0L
            while (true) {
                withFrameNanos { t -> if (last != 0L && t - last > 34_000_000) n.intValue++; last = t }
            }
        }
        return n
    }

    @Composable
    fun BreathPlot(st: UiState, mod: Modifier) {
        Canvas(mod.background(Color(0xFF0B0D10))) {
            val b = st.breath
            if (b.size < 2) return@Canvas
            val lo = b.min(); val hi = b.max(); val span = (hi - lo).coerceAtLeast(1e-3f)
            val dx = size.width / (b.size - 1)
            for (i in 1 until b.size) {
                val ph = st.breathPhase[i]
                val col = Color.hsv(((ph + PI) / (2 * PI) * 300).toFloat(), 0.6f, 1f)
                drawLine(col, Offset((i - 1) * dx, size.height * (1 - (b[i - 1] - lo) / span)),
                    Offset(i * dx, size.height * (1 - (b[i] - lo) / span)), strokeWidth = 3f)
            }
            val sec = size.width / 24f
            st.beatsSec.forEach { t -> drawLine(Beat, Offset(t.toFloat() * sec, 0f), Offset(t.toFloat() * sec, size.height * 0.25f), 4f) }
            st.provSec.forEach { t -> drawLine(Beat.copy(alpha = 0.35f), Offset(t.toFloat() * sec, 0f), Offset(t.toFloat() * sec, size.height * 0.25f), 4f) }
        }
    }

    @Composable
    fun Tacho(ibi: List<Double>, mod: Modifier) {
        Canvas(mod.background(Color(0xFF0B0D10))) {
            if (ibi.size < 2) return@Canvas
            val lo = 0.4; val hi = 1.6
            val dx = size.width / 119f
            val p = Path()
            ibi.forEachIndexed { i, v ->
                val x = (120 - ibi.size + i) * dx
                val y = (size.height * (1 - (v - lo) / (hi - lo))).toFloat()
                if (i == 0) p.moveTo(x, y) else p.lineTo(x, y)
            }
            drawPath(p, Accent, style = Stroke(3f))
        }
    }

    @Composable
    fun RsaRing(pts: List<Pair<Double, Double>>, mod: Modifier) {
        Canvas(mod.background(Color(0xFF0B0D10))) {
            val c = Offset(size.width / 2, size.height / 2)
            val rMax = size.minDimension / 2 * 0.95f
            drawCircle(Dim, rMax * 0.5f, c, style = Stroke(1f))
            drawCircle(Dim, rMax, c, style = Stroke(1f))
            if (pts.isEmpty()) return@Canvas
            val m = pts.map { it.second }.average()
            for ((ph, ibi) in pts) {
                val r = (rMax * (0.5 + 2.5 * (ibi / m - 1))).toFloat().coerceIn(0f, rMax)
                drawCircle(Beat, 3f, Offset(c.x + r * cos(ph).toFloat(), c.y - r * sin(ph).toFloat()))
            }
        }
    }

    @Composable
    fun BenchScreen(st: UiState) {
        val models = remember { ModelInfo.list(this) }
        val scope = rememberCoroutineScope()
        var results by remember { mutableStateOf(mapOf<String, String>()) }
        var running by remember { mutableStateOf(false) }
        Column(Modifier.verticalScroll(rememberScrollState())) {
            Text("Models", color = Accent, fontSize = 18.sp)
            Text("Active: ${st.model}", color = Dim, fontSize = 12.sp)
            Text("Add models: adb push <name>.tflite <name>.json /sdcard/Android/data/kr.snu.airendil/files/models/", color = Dim, fontSize = 11.sp)
            Button(enabled = !running, onClick = {
                running = true
                scope.launch {
                    val out = HashMap<String, String>()
                    for (m in models) {
                        val r1 = withContext(Dispatchers.Default) { runCatching { BeatModel.benchmark(m, 1) }.getOrNull() }
                        val r4 = withContext(Dispatchers.Default) { runCatching { BeatModel.benchmark(m, 4) }.getOrNull() }
                        out[m.name] = if (r1 == null || r4 == null) "failed" else
                            "1 thr p50 %.2f p95 %.2f ms | 4 thr p50 %.2f p95 %.2f ms".format(r1.medianMs, r1.p95Ms, r4.medianMs, r4.p95Ms)
                        results = HashMap(out)
                    }
                    running = false
                }
            }) { Text(if (running) "Benchmarking…" else "Benchmark all (200 runs each)") }
            models.forEach { m ->
                Card(Modifier.fillMaxWidth().padding(vertical = 4.dp), colors = CardDefaults.cardColors(containerColor = Color(0xFF111316))) {
                    Column(Modifier.padding(8.dp)) {
                        Text(m.label, color = Color.White, fontSize = 13.sp)
                        val meta = m.meta
                        Text("%d KB, %s params, %s MMAC, %s [%s]".format(m.bytes / 1024, meta?.optInt("params_nonzero")?.toString() ?: "?",
                            meta?.optLong("macs")?.let { "%.1f".format(it / 1e6) } ?: "?", meta?.optString("quant", "fp32") ?: "fp32",
                            m.source), color = Dim, fontSize = 11.sp)
                        meta?.optJSONObject("metrics")?.let { mt ->
                            Text("offline: F1 %.3f PPV %.3f IBI %.0f ms HR err %.1f bpm".format(mt.optDouble("f1"), mt.optDouble("ppv"),
                                mt.optDouble("ibi_mae_ms"), mt.optDouble("hr_err_bpm")), color = Dim, fontSize = 11.sp)
                        }
                        results[m.name]?.let { Text(it, color = Accent, fontSize = 11.sp) }
                        TextButton(onClick = { engine.setModel(m) }) { Text("Use for live") }
                    }
                }
            }
        }
    }
}
