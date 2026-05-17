package com.example.hdr.domain

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import com.example.hdr.data.preferences.InputScale
import com.example.hdr.data.preferences.SelectedModel
import java.io.Closeable
import java.io.File
import java.nio.FloatBuffer

/**
 * ONNX Runtime tabanlı HDR inference motoru.
 *
 * PC'deki inference.py + image_preprocessing.py mantığının Kotlin karşılığı.
 * Model 3 adet [1, 6, H, W] float32 tensör bekliyor:
 *   6 kanal = [HDR_B, HDR_G, HDR_R, LDR_B, LDR_G, LDR_R]  (BGR sırası)
 */
class OnnxInferenceEngine(private val context: Context) : Closeable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var loadedModel: SelectedModel? = null

    // ── Model yükleme ──────────────────────────────────────────────────────────
    fun loadModel(model: SelectedModel) {
        if (loadedModel == model && session != null) return
        session?.close()
        val modelFile = copyModelAssetsToCache(model)
        val opts  = OrtSession.SessionOptions()
        val sess  = env.createSession(modelFile.absolutePath, opts)
        // Log giriş/çıkış isimleri (ilk çalıştırmada doğrulama için)
        android.util.Log.d("OnnxEngine", "Model: ${model.assetFile}")
        android.util.Log.d("OnnxEngine", "Inputs : ${sess.inputNames.joinToString()}")
        android.util.Log.d("OnnxEngine", "Outputs: ${sess.outputNames.joinToString()}")
        session      = sess
        loadedModel  = model
    }

    private fun copyModelAssetsToCache(model: SelectedModel): File {
        val assetDir = "models"
        val cacheDir = File(context.cacheDir, "onnx_models").apply { mkdirs() }
        val modelFile = File(cacheDir, model.assetFile)

        copyAsset("$assetDir/${model.assetFile}", modelFile)

        val dataFileName = "${model.assetFile}.data"
        val assetFiles = context.assets.list(assetDir)?.toSet().orEmpty()
        if (assetFiles.contains(dataFileName)) {
            copyAsset("$assetDir/$dataFileName", File(cacheDir, dataFileName))
        }

        return modelFile
    }

    private fun copyAsset(assetPath: String, target: File) {
        context.assets.open(assetPath).use { input ->
            target.outputStream().use { output -> input.copyTo(output) }
        }
    }

    // ── Bitmap → float array (BGR, normalized [0,1]) ──────────────────────────
    private fun bitmapToFloatBgr(bmp: Bitmap): FloatArray {
        val w = bmp.width; val h = bmp.height
        val pixels = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)
        val arr = FloatArray(h * w * 3)
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = ((p shr 16) and 0xFF) / 255f
            val g = ((p shr  8) and 0xFF) / 255f
            val b = ( p         and 0xFF) / 255f
            arr[i * 3 + 0] = b   // BGR
            arr[i * 3 + 1] = g
            arr[i * 3 + 2] = r
        }
        return arr
    }

    // ── Scale bitmap ──────────────────────────────────────────────────────────
    fun scaleBitmap(bmp: Bitmap, scale: InputScale): Bitmap {
        if (scale == InputScale.FULL) return bmp
        val newW = (bmp.width  * scale.factor).toInt().coerceAtLeast(8)
        val newH = (bmp.height * scale.factor).toInt().coerceAtLeast(8)
        return Bitmap.createScaledBitmap(bmp, newW, newH, true)
    }

    // ── URI → scaled Bitmap ───────────────────────────────────────────────────
    fun loadBitmap(uri: Uri, scale: InputScale): Bitmap {
        val bmp = context.contentResolver.openInputStream(uri)!!.use {
            BitmapFactory.decodeStream(it)
        }.let { if (it.config != Bitmap.Config.ARGB_8888)
                    it.copy(Bitmap.Config.ARGB_8888, false) else it }
        return scaleBitmap(bmp, scale)
    }

    fun readBitmapSize(uri: Uri): Pair<Int, Int> {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)!!.use {
            BitmapFactory.decodeStream(it, null, opts)
        }
        return opts.outWidth to opts.outHeight
    }

    fun loadBitmap(uri: Uri, targetSize: Int): Bitmap {
        val (origW, origH) = readBitmapSize(uri)
        val sampleSize = calculateInSampleSize(origW, origH, targetSize, targetSize)
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = context.contentResolver.openInputStream(uri)!!.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: error("Görsel yüklenemedi")
        val bmp = if (decoded.config != Bitmap.Config.ARGB_8888) {
            decoded.copy(Bitmap.Config.ARGB_8888, false)
        } else {
            decoded
        }
        return if (bmp.width == targetSize && bmp.height == targetSize) {
            bmp
        } else {
            Bitmap.createScaledBitmap(bmp, targetSize, targetSize, true)
        }
    }

    private fun calculateInSampleSize(origW: Int, origH: Int, reqW: Int, reqH: Int): Int {
        var sampleSize = 1
        if (origH > reqH || origW > reqW) {
            var halfH = origH / 2
            var halfW = origW / 2
            while (halfH / sampleSize >= reqH && halfW / sampleSize >= reqW) {
                sampleSize *= 2
            }
        }
        return sampleSize
    }

    // ── 6-channel input ───────────────────────────────────────────────────────
    /**
     * PC: _make_6ch_inputs()
     * hdr = img^gamma / (exp + 1e-8)
     * concat([hdr, img]) → [H, W, 6]
     */
    private fun make6ch(imgBgr: FloatArray, expValue: Float, gamma: Float = 2.2f): FloatArray {
        val n   = imgBgr.size / 3
        val out = FloatArray(n * 6)
        val exp = Math.pow(2.0, expValue.toDouble()).toFloat()
        for (i in 0 until n) {
            val b = imgBgr[i * 3 + 0].coerceIn(0f, 1f)
            val g = imgBgr[i * 3 + 1].coerceIn(0f, 1f)
            val r = imgBgr[i * 3 + 2].coerceIn(0f, 1f)
            val hdrB = (Math.pow(b.toDouble(), gamma.toDouble()) / (exp + 1e-8f)).toFloat()
            val hdrG = (Math.pow(g.toDouble(), gamma.toDouble()) / (exp + 1e-8f)).toFloat()
            val hdrR = (Math.pow(r.toDouble(), gamma.toDouble()) / (exp + 1e-8f)).toFloat()
            out[i * 6 + 0] = hdrB; out[i * 6 + 1] = hdrG; out[i * 6 + 2] = hdrR
            out[i * 6 + 3] = b;    out[i * 6 + 4] = g;    out[i * 6 + 5] = r
        }
        return out
    }

    // ── Padding ───────────────────────────────────────────────────────────────
    data class PadInfo(val top: Int, val bottom: Int, val left: Int, val right: Int,
                       val origH: Int, val origW: Int)

    /** HWC [H, W, C] → padded HWC, reflect-fill kenar pikselleri */
    private fun padHWC(arr: FloatArray, h: Int, w: Int, c: Int,
                       targetH: Int, targetW: Int): Pair<FloatArray, PadInfo> {
        if (h >= targetH && w >= targetW)
            return arr to PadInfo(0, 0, 0, 0, h, w)
        val padH    = targetH - h; val padW = targetW - w
        val padTop  = padH / 2;    val padBot  = padH - padTop
        val padLeft = padW / 2;    val padRight = padW - padLeft
        val out = FloatArray(targetH * targetW * c)

        fun srcRow(row: Int) = row.coerceIn(0, h - 1)
        fun srcCol(col: Int) = col.coerceIn(0, w - 1)

        for (y in 0 until targetH) {
            val sy = srcRow(y - padTop)
            for (x in 0 until targetW) {
                val sx = srcCol(x - padLeft)
                for (ch in 0 until c)
                    out[(y * targetW + x) * c + ch] = arr[(sy * w + sx) * c + ch]
            }
        }
        return out to PadInfo(padTop, padBot, padLeft, padRight, h, w)
    }

    private fun unpadHWC(arr: FloatArray, padded_H: Int, padded_W: Int, c: Int,
                         info: PadInfo): FloatArray {
        val out = FloatArray(info.origH * info.origW * c)
        for (y in 0 until info.origH)
            for (x in 0 until info.origW)
                for (ch in 0 until c)
                    out[(y * info.origW + x) * c + ch] =
                        arr[((y + info.top) * padded_W + (x + info.left)) * c + ch]
        return out
    }

    // ── HWC → NCHW tensor (1 sample) ─────────────────────────────────────────
    private fun hwcToNchw(arr: FloatArray, h: Int, w: Int, c: Int): FloatArray {
        val out = FloatArray(c * h * w)
        for (y in 0 until h) for (x in 0 until w) for (ch in 0 until c)
            out[ch * h * w + y * w + x] = arr[(y * w + x) * c + ch]
        return out
    }

    // ── NCHW output → HWC, BGR→RGB ────────────────────────────────────────────
    private fun nchwToHwcRgb(arr: FloatArray, h: Int, w: Int): FloatArray {
        // Model BGR çıkış veriyor → RGB'ye çevir
        val out = FloatArray(h * w * 3)
        for (y in 0 until h) for (x in 0 until w) {
            val ob = arr[0 * h * w + y * w + x]  // B
            val og = arr[1 * h * w + y * w + x]  // G
            val or2= arr[2 * h * w + y * w + x]  // R
            out[(y * w + x) * 3 + 0] = or2  // R first in RGB
            out[(y * w + x) * 3 + 1] = og
            out[(y * w + x) * 3 + 2] = ob
        }
        return out
    }

    // ── Single forward pass ───────────────────────────────────────────────────
    private fun forward(inputs6ch: List<FloatArray>, h: Int, w: Int): FloatArray {
        val sess = session ?: error("Model yüklü değil")
        loadedModel?.fixedInputSize?.let { fixedSize ->
            require(h == fixedSize && w == fixedSize) {
                "${loadedModel?.displayName} sabit ${fixedSize}x${fixedSize} giriş bekliyor; gelen boyut ${w}x${h}"
            }
        }
        fun makeTensor(arr6: FloatArray): OnnxTensor {
            val nchw = hwcToNchw(arr6, h, w, 6)
            val buf  = FloatBuffer.wrap(nchw)
            return OnnxTensor.createTensor(env, buf, longArrayOf(1, 6, h.toLong(), w.toLong()))
        }
        val t1 = makeTensor(inputs6ch[0])
        val t2 = makeTensor(inputs6ch[1])
        val t3 = makeTensor(inputs6ch[2])
        return try {
            val inputNames = sess.inputInfo.keys.toList()
            fun inputName(preferred: List<String>, index: Int): String =
                when {
                    preferred.any { inputNames.contains(it) } -> preferred.first { inputNames.contains(it) }
                    index < inputNames.size -> inputNames[index]
                    else -> error("Model ${loadedModel?.displayName} için 3 giriş bulunamadı: $inputNames")
                }

            sess.run(
                mapOf(
                    inputName(listOf("input0", "x1"), 0) to t1,
                    inputName(listOf("input1", "x2"), 1) to t2,
                    inputName(listOf("input2", "x3"), 2) to t3,
                )
            ).use { result ->
                val outTensor = result[0].value as Array<*>
                // ONNX output shape: [1, 3, H, W]
                val flat = (outTensor[0] as Array<*>).flatMap { row ->
                    (row as Array<*>).flatMap { col -> (col as FloatArray).toList() }
                }.toFloatArray()
                nchwToHwcRgb(flat, h, w)
            }
        } finally {
            t1.close(); t2.close(); t3.close()
        }
    }

    // ── Run Single ────────────────────────────────────────────────────────────
    fun runSingle(
        bitmaps:   List<Bitmap>,
        exposures: List<Float>,
        onProgress: (Float) -> Unit = {},
    ): InferenceResult {
        val h = bitmaps[0].height; val w = bitmaps[0].width
        val align = 8
        val pH = ((h + align - 1) / align) * align
        val pW = ((w + align - 1) / align) * align

        val inputs6ch = bitmaps.mapIndexed { i, bmp ->
            val (padded, _) = padHWC(make6ch(bitmapToFloatBgr(bmp), exposures[i]), h, w, 6, pH, pW)
            padded
        }
        onProgress(0.2f)
        val t0  = System.currentTimeMillis()
        val out = forward(inputs6ch, pH, pW)
        val ms  = System.currentTimeMillis() - t0

        // unpad output (RGB HWC)
        val (unpadded, _) = padHWC(out, pH, pW, 3, h, w)   // crop trick: unpad via padHWC inverse
        val unpaddedReal  = unpadHWC(out, pH, pW, 3, PadInfo(
            top    = (pH - h) / 2,
            bottom = pH - h - (pH - h) / 2,
            left   = (pW - w) / 2,
            right  = pW - w - (pW - w) / 2,
            origH  = h, origW  = w,
        ))
        onProgress(1f)
        return InferenceResult(unpaddedReal, h, w, ms)
    }

    // ── Patch helpers ─────────────────────────────────────────────────────────
    data class Patch(val data: FloatArray, val y: Int, val x: Int)

    private fun createPatches(arr: FloatArray, h: Int, w: Int, c: Int,
                               patchSize: Int, overlap: Int): List<Patch> {
        val stride  = patchSize - overlap
        val patches = mutableListOf<Patch>()
        var y = 0
        while (y + patchSize <= h) {
            var x = 0
            while (x + patchSize <= w) {
                patches += Patch(extractPatch(arr, h, w, c, y, x, patchSize), y, x)
                x += stride
            }
            if (x < w) {
                patches += Patch(extractPatch(arr, h, w, c, y, w - patchSize, patchSize), y, w - patchSize)
            }
            y += stride
        }
        if (y < h) {
            val ys = h - patchSize
            var x  = 0
            while (x + patchSize <= w) {
                patches += Patch(extractPatch(arr, h, w, c, ys, x, patchSize), ys, x)
                x += stride
            }
            if (x < w)
                patches += Patch(extractPatch(arr, h, w, c, ys, w - patchSize, patchSize), ys, w - patchSize)
        }
        return patches
    }

    private fun extractPatch(arr: FloatArray, h: Int, w: Int, c: Int,
                              y0: Int, x0: Int, pSize: Int): FloatArray {
        val out = FloatArray(pSize * pSize * c)
        for (dy in 0 until pSize) for (dx in 0 until pSize) for (ch in 0 until c)
            out[(dy * pSize + dx) * c + ch] = arr[((y0 + dy) * w + (x0 + dx)) * c + ch]
        return out
    }

    /** Cosine-blended patch stitching — mirrors stitch_patches() in Python */
    private fun stitchPatches(patches: List<Triple<FloatArray, Int, Int>>,
                               h: Int, w: Int, patchSize: Int, overlap: Int): FloatArray {
        val output    = FloatArray(h * w * 3)
        val weightMap = FloatArray(h * w)

        fun cosine(i: Int, zone: Int): Float {
            val t = i.toFloat() / zone
            return ((1f - Math.cos(Math.PI * t)) / 2f).toFloat()
        }

        for ((patch, py, px) in patches) {
            for (dy in 0 until patchSize) for (dx in 0 until patchSize) {
                val wy = when {
                    dy < overlap && py > 0              -> cosine(dy, overlap)
                    dy >= patchSize - overlap && py + patchSize < h -> cosine(patchSize - 1 - dy, overlap)
                    else -> 1f
                }
                val wx = when {
                    dx < overlap && px > 0              -> cosine(dx, overlap)
                    dx >= patchSize - overlap && px + patchSize < w -> cosine(patchSize - 1 - dx, overlap)
                    else -> 1f
                }
                val wt = wy * wx
                val gi = (py + dy) * w + (px + dx)
                weightMap[gi] += wt
                for (ch in 0 until 3)
                    output[gi * 3 + ch] += patch[(dy * patchSize + dx) * 3 + ch] * wt
            }
        }
        for (i in 0 until h * w) {
            val wt = weightMap[i].coerceAtLeast(1e-8f)
            for (ch in 0 until 3) output[i * 3 + ch] /= wt
        }
        return output
    }

    // ── Run Patch ─────────────────────────────────────────────────────────────
    fun runPatch(
        bitmaps:    List<Bitmap>,
        exposures:  List<Float>,
        patchSize:  Int = 256,
        overlap:    Int = 32,
        onProgress: (Float) -> Unit = {},
    ): InferenceResult {
        val h  = bitmaps[0].height; val w = bitmaps[0].width
        val pH = ((h + patchSize - 1) / patchSize) * patchSize
        val pW = ((w + patchSize - 1) / patchSize) * patchSize

        // 6ch + pad
        val inputs6ch = bitmaps.mapIndexed { i, bmp ->
            val (padded, _) = padHWC(make6ch(bitmapToFloatBgr(bmp), exposures[i]), h, w, 6, pH, pW)
            padded
        }

        // Create patches for all 3 images
        val patchesPerImage = inputs6ch.map { createPatches(it, pH, pW, 6, patchSize, overlap) }
        val total = patchesPerImage[0].size
        val outputPatches = mutableListOf<Triple<FloatArray, Int, Int>>()

        val t0 = System.currentTimeMillis()
        for (i in 0 until total) {
            val p1 = patchesPerImage[0][i].data
            val p2 = patchesPerImage[1][i].data
            val p3 = patchesPerImage[2][i].data
            val py = patchesPerImage[0][i].y
            val px = patchesPerImage[0][i].x
            val out = forward(listOf(p1, p2, p3), patchSize, patchSize)
            outputPatches += Triple(out, py, px)
            onProgress(0.1f + 0.85f * (i + 1) / total)
        }

        val stitched  = stitchPatches(outputPatches, pH, pW, patchSize, overlap)
        val unpadded  = unpadHWC(stitched, pH, pW, 3, PadInfo(
            top    = (pH - h) / 2,
            bottom = pH - h - (pH - h) / 2,
            left   = (pW - w) / 2,
            right  = pW - w - (pW - w) / 2,
            origH  = h, origW  = w,
        ))
        val ms = System.currentTimeMillis() - t0
        onProgress(1f)
        return InferenceResult(unpadded, h, w, ms)
    }

    // ── Tone-mapping → Bitmap ─────────────────────────────────────────────────
    /** gamma = 2.2, exposure = 1.0 */
    fun tonemapToBitmap(
        result: InferenceResult,
        gamma: Float = 2.2f,
        exposure: Float = 1.0f,
        logCompress: Boolean = false,
        targetWidth: Int? = null,
        targetHeight: Int? = null,
    ): Bitmap {
        val h = result.height; val w = result.width
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(w * h)
        val inv = 1f / gamma
        val mu = 5000.0
        val logDenominator = Math.log1p(mu)
        for (i in 0 until h * w) {
            val r = result.hdrData[i * 3 + 0]
            val g = result.hdrData[i * 3 + 1]
            val b = result.hdrData[i * 3 + 2]
            fun toSrgb(v: Float): Int {
                val mapped = if (logCompress) {
                    Math.log1p(mu * v.toDouble().coerceAtLeast(0.0)) / logDenominator
                } else {
                    Math.pow((v * exposure).toDouble().coerceIn(0.0, 1.0), inv.toDouble())
                }
                return (mapped.coerceIn(0.0, 1.0) * 255 + 0.5).toInt().coerceIn(0, 255)
            }
            pixels[i] = (0xFF shl 24) or (toSrgb(r) shl 16) or (toSrgb(g) shl 8) or toSrgb(b)
        }
        bmp.setPixels(pixels, 0, w, 0, 0, w, h)
        return if (targetWidth != null && targetHeight != null && (targetWidth != w || targetHeight != h)) {
            Bitmap.createScaledBitmap(bmp, targetWidth, targetHeight, true)
        } else {
            bmp
        }
    }

    // ── Radiance HDR encoding (.hdr RGBE) ────────────────────────────────────
    /**
     * PC'deki save_hdr() fonksiyonunun karşılığı.
     * Radiance (.hdr) formatı: RGBE encoding, her piksel 4 byte.
     */
    fun encodeRadianceHdr(result: InferenceResult): ByteArray {
        val h = result.height; val w = result.width
        val sb = StringBuilder()
        sb.append("#?RADIANCE\n")
        sb.append("FORMAT=32-bit_rle_rgbe\n")
        sb.append("EXPOSURE=1.0\n\n")
        sb.append("-Y $h +X $w\n")
        val header = sb.toString().toByteArray(Charsets.US_ASCII)
        val body   = ByteArray(h * w * 4)
        for (i in 0 until h * w) {
            val r = result.hdrData[i * 3 + 0].coerceAtLeast(0f)
            val g = result.hdrData[i * 3 + 1].coerceAtLeast(0f)
            val b = result.hdrData[i * 3 + 2].coerceAtLeast(0f)
            val maxV = maxOf(r, g, b)
            if (maxV < 1e-32f) {
                body[i * 4]   = 0; body[i * 4 + 1] = 0; body[i * 4 + 2] = 0; body[i * 4 + 3] = 0
            } else {
                var exp = Math.ceil(Math.log(maxV.toDouble()) / Math.log(2.0)).toInt() + 1
                val scale = Math.pow(2.0, -exp.toDouble()).toFloat()
                body[i * 4 + 0] = ((r * scale) * 256).toInt().coerceIn(0, 255).toByte()
                body[i * 4 + 1] = ((g * scale) * 256).toInt().coerceIn(0, 255).toByte()
                body[i * 4 + 2] = ((b * scale) * 256).toInt().coerceIn(0, 255).toByte()
                body[i * 4 + 3] = (exp + 128).coerceIn(0, 255).toByte()
            }
        }
        return header + body
    }

    override fun close() { session?.close() }
}

data class InferenceResult(
    val hdrData:   FloatArray,
    val height:    Int,
    val width:     Int,
    val elapsedMs: Long,
)
