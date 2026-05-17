package com.example.hdr.domain

import android.content.Context
import android.graphics.Bitmap
import android.media.ExifInterface
import android.net.Uri
import com.example.hdr.data.preferences.InferenceMode
import com.example.hdr.data.preferences.InputScale
import com.example.hdr.data.preferences.SelectedModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import kotlin.math.log2

data class HdrOutput(
    val jpegUri:         Uri,
    val hdrUri:          Uri?,
    val elapsedMs:       Long,
    val modelName:       String,
    val inferenceModeStr: String,
    val patchSize:       Int,
    val inputScaleStr:   String,
)

class HdrProcessUseCase(private val context: Context) {

    suspend operator fun invoke(
        inputUris:       List<Uri>,
        exposures:       List<Float>,
        model:           SelectedModel,
        mode:            InferenceMode,
        patchSize:       Int,
        inputScale:      InputScale,
        saveHdrFile:     (ByteArray) -> Uri?,
        saveJpegFile:    (Bitmap)   -> Uri?,
        remoteServerUrl: String = "http://192.168.1.100:5000",
        remoteTimeout:   Int = 120,
        onProgress:      (Float) -> Unit = {},
    ): Result<HdrOutput> = withContext(Dispatchers.Default) {
        require(inputUris.size == 3)   { "Tam 3 görsel gerekli" }
        require(exposures.size == 3)   { "Tam 3 pozlama değeri gerekli" }

        runCatching {
            val effectiveMode = if (model.fixedInputSize != null) InferenceMode.SINGLE else mode
            val effectiveExposures = if (model.fixedInputSize != null) {
                normalizeRelativeExposures(exposures)
            } else {
                exposures
            }
            val sortedInputs = inputUris.zip(effectiveExposures).sortedBy { it.second }
            val sortedExposures = sortedInputs.map { it.second }
            android.util.Log.d("HdrProcess", "Model=${model.displayName}, exposures=${sortedExposures.joinToString()}")
            val fixedLocalInputSize = model.fixedInputSize?.takeIf {
                effectiveMode == InferenceMode.SINGLE || effectiveMode == InferenceMode.PATCH
            }
            val originalSize = fixedLocalInputSize?.let {
                OnnxInferenceEngine(context).use { engine -> engine.readBitmapSize(sortedInputs[1].first) }
            }

            // Görselleri yükle (ölçekleme sadece lokal inference için gerekli)
            val bitmaps: List<Bitmap> = sortedInputs.map { (uri, _) ->
                val bitmap = if (fixedLocalInputSize != null) {
                    OnnxInferenceEngine(context).loadBitmap(uri, fixedLocalInputSize)
                } else if (effectiveMode == InferenceMode.REMOTE || effectiveMode == InferenceMode.REMOTE_PATCH) {
                    OnnxInferenceEngine(context).loadBitmap(uri, InputScale.FULL)
                } else {
                    OnnxInferenceEngine(context).loadBitmap(uri, inputScale)
                }

                bitmap
            }

            val effectivePatchSize = fixedLocalInputSize ?: patchSize

            // Inference
            val result = when (effectiveMode) {
                InferenceMode.REMOTE -> {
                    RemoteInferenceEngine(context).apply {
                        initialize(remoteServerUrl, remoteTimeout)
                    }.use { engine ->
                        engine.runRemote(bitmaps, sortedExposures, model.displayName, remoteServerUrl)
                    }
                }
                InferenceMode.REMOTE_PATCH -> {
                    RemoteInferenceEngine(context).apply {
                        initialize(remoteServerUrl, remoteTimeout)
                    }.use { engine ->
                        engine.runRemotePatch(bitmaps, sortedExposures, model.displayName, remoteServerUrl, patchSize, onProgress = onProgress)
                    }
                }
                InferenceMode.SINGLE -> {
                    OnnxInferenceEngine(context).use { engine ->
                        engine.loadModel(model)
                        engine.runSingle(bitmaps, sortedExposures)
                    }
                }
                InferenceMode.PATCH -> {
                    OnnxInferenceEngine(context).use { engine ->
                        engine.loadModel(model)
                        engine.runPatch(bitmaps, sortedExposures, effectivePatchSize, onProgress = onProgress)
                    }
                }
            }
            OnnxInferenceEngine(context).use { engine ->
                // JPEG kaydet
                val jpegBitmap = engine.tonemapToBitmap(
                    result = result,
                    logCompress = model.fixedInputSize != null,
                    targetWidth = originalSize?.first,
                    targetHeight = originalSize?.second,
                )
                val jpegUri    = withContext(Dispatchers.IO) {
                    saveJpegFile(jpegBitmap)
                } ?: error("JPEG kaydedilemedi")

                // HDR kaydet
                val hdrUri = withContext(Dispatchers.IO) {
                    val hdrBytes = engine.encodeRadianceHdr(result)
                    saveHdrFile(hdrBytes)
                }

                HdrOutput(
                    jpegUri          = jpegUri,
                    hdrUri           = hdrUri,
                    elapsedMs        = result.elapsedMs,
                    modelName        = model.displayName,
                    inferenceModeStr = effectiveMode.name,
                    patchSize        = if (effectiveMode == InferenceMode.PATCH || effectiveMode == InferenceMode.REMOTE_PATCH) effectivePatchSize else 0,
                    inputScaleStr    = if (fixedLocalInputSize != null) "FIXED_${fixedLocalInputSize}" else inputScale.name,
                )
            }
        }
    }

    private fun normalizeRelativeExposures(values: List<Float>): List<Float> {
        val minValue = values.minOrNull() ?: 0f
        return values.map { it - minValue }
    }

    private fun readNormalizedExifExposures(uris: List<Uri>): List<Float>? {
        val rawValues = uris.map { uri ->
            context.contentResolver.openInputStream(uri)?.use { input ->
                val exif = ExifInterface(input)
                val exposureTime = exif.getAttributeDouble(ExifInterface.TAG_EXPOSURE_TIME, Double.NaN)
                val iso = readIso(exif)
                val aperture = exif.getAttributeDouble(ExifInterface.TAG_F_NUMBER, Double.NaN)

                if (!exposureTime.isFinite() || exposureTime <= 0.0 || !iso.isFinite() || iso <= 0.0) {
                    return@map null
                }

                val apertureDivider = if (aperture.isFinite() && aperture > 0.0) aperture * aperture else 1.0
                log2(exposureTime * iso / apertureDivider)
            }
        }

        if (rawValues.any { it == null }) return null

        val nonNullRawValues = rawValues.filterNotNull()
        val minValue = nonNullRawValues.minOrNull() ?: return null
        return nonNullRawValues.map { (it - minValue).toFloat() }
    }

    private fun readIso(exif: ExifInterface): Double {
        val isoString = exif.getAttribute("ISOSpeedRatings")
            ?: exif.getAttribute("PhotographicSensitivity")
            ?: return Double.NaN
        return isoString.split(',', ' ').firstNotNullOfOrNull { it.toDoubleOrNull() } ?: Double.NaN
    }

    private fun resizeHwcRgb(
        src: FloatArray,
        srcH: Int,
        srcW: Int,
        dstH: Int,
        dstW: Int,
    ): FloatArray {
        if (srcH == dstH && srcW == dstW) return src

        val dst = FloatArray(dstH * dstW * 3)
        val scaleY = if (dstH > 1) (srcH - 1).toFloat() / (dstH - 1).toFloat() else 0f
        val scaleX = if (dstW > 1) (srcW - 1).toFloat() / (dstW - 1).toFloat() else 0f

        for (y in 0 until dstH) {
            val sy = y * scaleY
            val y0 = sy.toInt().coerceIn(0, srcH - 1)
            val y1 = (y0 + 1).coerceAtMost(srcH - 1)
            val wy = sy - y0

            for (x in 0 until dstW) {
                val sx = x * scaleX
                val x0 = sx.toInt().coerceIn(0, srcW - 1)
                val x1 = (x0 + 1).coerceAtMost(srcW - 1)
                val wx = sx - x0

                for (ch in 0 until 3) {
                    val top = src[(y0 * srcW + x0) * 3 + ch] * (1f - wx) +
                        src[(y0 * srcW + x1) * 3 + ch] * wx
                    val bottom = src[(y1 * srcW + x0) * 3 + ch] * (1f - wx) +
                        src[(y1 * srcW + x1) * 3 + ch] * wx
                    dst[(y * dstW + x) * 3 + ch] = top * (1f - wy) + bottom * wy
                }
            }
        }

        return dst
    }
}
