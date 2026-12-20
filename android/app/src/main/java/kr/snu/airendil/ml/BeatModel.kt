package kr.snu.airendil.ml

import android.content.Context
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.random.Random

/** A .tflite beat model plus its JSON sidecar (written by python/airendil/export.py). */
class ModelInfo(val name: String, val source: String, val bytes: Long, val meta: JSONObject?, val load: () -> ByteBuffer) {
    val label: String get() {
        val kind = meta?.optString("kind", "") ?: ""
        val keep = meta?.optDouble("keep", 1.0) ?: 1.0
        return if (meta == null) name else "$name  (${meta.optString("variant")}, $kind, keep ${(keep * 100).toInt()}%)"
    }

    companion object {
        fun list(ctx: Context): List<ModelInfo> {
            val out = ArrayList<ModelInfo>()
            val am = ctx.assets
            for (f in am.list("models").orEmpty().filter { it.endsWith(".tflite") }.sorted()) {
                val meta = runCatching { JSONObject(am.open("models/" + f.removeSuffix(".tflite") + ".json").bufferedReader().readText()) }.getOrNull()
                val fd = am.openFd("models/$f")
                out.add(ModelInfo(f.removeSuffix(".tflite"), "bundled", fd.length, meta) {
                    am.openFd("models/$f").use { d ->
                        FileInputStream(d.fileDescriptor).channel.map(FileChannel.MapMode.READ_ONLY, d.startOffset, d.declaredLength)
                    }
                })
            }
            val dir = File(ctx.getExternalFilesDir(null), "models").apply { mkdirs() }
            for (f in dir.listFiles().orEmpty().filter { it.name.endsWith(".tflite") }.sortedBy { it.name }) {
                val side = File(dir, f.nameWithoutExtension + ".json")
                val meta = if (side.exists()) runCatching { JSONObject(side.readText()) }.getOrNull() else null
                out.add(ModelInfo(f.nameWithoutExtension, "phone", f.length(), meta) { mapFile(f) })
            }
            return out
        }

        private fun mapFile(f: File): MappedByteBuffer =
            FileInputStream(f).channel.use { it.map(FileChannel.MapMode.READ_ONLY, 0, f.length()) }
    }
}

class BeatModel(val info: ModelInfo, threads: Int) : AutoCloseable {
    private val itp = Interpreter(info.load(), Interpreter.Options().setNumThreads(threads).setUseXNNPACK(true))
    private val xIdx: Int
    private val aIdx: Int
    private val out = Array(1) { FloatArray(800) }
    /** Static int8 models (export.py --quant int8) take and return int8; floats are quantized here. */
    val int8: Boolean
    private val xBuf: ByteBuffer
    private val aBuf: ByteBuffer
    private val yBuf: ByteBuffer

    init {
        var xi = 0; var ai = -1
        for (i in 0 until itp.inputTensorCount) {
            val s = itp.getInputTensor(i).shape()
            if (s.size == 3 && s[1] == 8) xi = i else if (s.size == 3 && s[1] == 5) ai = i
        }
        xIdx = xi; aIdx = ai
        int8 = itp.getInputTensor(xIdx).dataType() == DataType.INT8
        xBuf = direct(8 * 800); aBuf = direct(5 * 800); yBuf = direct(800)
    }

    private fun putQ(buf: ByteBuffer, v: Array<FloatArray>, idx: Int) {
        val q = itp.getInputTensor(idx).quantizationParams()
        buf.rewind()
        for (row in v) for (f in row) {
            val z = Math.round(f / q.scale) + q.zeroPoint
            buf.put(z.coerceIn(-128, 127).toByte())
        }
        buf.rewind()
    }

    /** Returns beat probability per sample (sigmoid of logits). */
    fun run(x: Array<FloatArray>, a: Array<FloatArray>): FloatArray {
        val inputs = arrayOfNulls<Any>(itp.inputTensorCount)
        if (!int8) {
            inputs[xIdx] = arrayOf(x)
            if (aIdx >= 0) inputs[aIdx] = arrayOf(a)
            itp.runForMultipleInputsOutputs(inputs, mapOf(0 to out))
            return FloatArray(800) { sig(out[0][it]) }
        }
        putQ(xBuf, x, xIdx); inputs[xIdx] = xBuf
        if (aIdx >= 0) { putQ(aBuf, a, aIdx); inputs[aIdx] = aBuf }
        yBuf.rewind()
        itp.runForMultipleInputsOutputs(inputs, mapOf(0 to yBuf))
        val q = itp.getOutputTensor(0).quantizationParams()
        yBuf.rewind()
        return FloatArray(800) { sig((yBuf.get() - q.zeroPoint) * q.scale) }
    }

    private fun sig(v: Float) = (1.0 / (1.0 + exp(-v.toDouble()))).toFloat()

    override fun close() = itp.close()

    companion object {
        class Bench(val threads: Int, val medianMs: Double, val p95Ms: Double)

        fun benchmark(info: ModelInfo, threads: Int, runs: Int = 200, warmup: Int = 20): Bench {
            BeatModel(info, threads).use { m ->
                val r = Random(0)
                val x = Array(8) { FloatArray(800) { r.nextFloat() * 2 - 1 } }
                val a = Array(5) { FloatArray(800) { r.nextFloat() * 2 - 1 } }
                repeat(warmup) { m.run(x, a) }
                val t = DoubleArray(runs)
                for (i in 0 until runs) {
                    val s = System.nanoTime(); m.run(x, a); t[i] = (System.nanoTime() - s) / 1e6
                }
                t.sort()
                return Bench(threads, t[runs / 2], t[(runs * 0.95).toInt()])
            }
        }

        fun direct(n: Int): ByteBuffer = ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder())
    }
}
