package com.example.hdr.data.preferences

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map
import java.io.IOException

private val Context.dataStore: DataStore<Preferences> by preferencesDataStore(name = "hdr_settings")

// ── Mevcut enum'lar ───────────────────────────────────────────────────────────
enum class ProcessingMode { FAST, DETAILED }
enum class OutputQuality  { LOW, MEDIUM, HIGH }

// ── Yeni: Inference modu ──────────────────────────────────────────────────────
enum class InferenceMode { SINGLE, PATCH, REMOTE, REMOTE_PATCH }

// ── Yeni: Model seçimi ───────────────────────────────────────────────────────
enum class SelectedModel(
    val displayName: String,
    val assetFile: String,
    val description: String,
    val fixedInputSize: Int? = null,
) {
    BASELINE(
        displayName  = "Base Model",
        assetFile    = "baseline.onnx",
        description  = "embed=60, depths=[6,6,6] — En yüksek kalite",
    ),
    DEPTHS444(
        displayName  = "Depth444",
        assetFile    = "depths444.onnx",
        description  = "embed=60, depths=[4,4,4]",
    ),
    DEPTHS333_EMBED30(
        displayName  = "Depth333-E30",
        assetFile    = "depths333_embed30.onnx",
        description  = "embed=30, depths=[3,3,3]",
    ),
    MOBILE_D333_E30_H222(
        displayName  = "Mobile D333-E30-H2",
        assetFile    = "mobile_d333_e30_h222.onnx",
        description  = "Hafif — embed=30, depths=[3,3,3], heads=[2,2,2]",
    ),
    MOBILE_D333_E48_H333(
        displayName  = "Mobile D333-E48-H3",
        assetFile    = "mobile_d333_e48_h333.onnx",
        description  = "Dengeli — embed=48, depths=[3,3,3], heads=[3,3,3]",
    ),
    MOBILE_D444_E48(
        displayName  = "Mobile D444-E48",
        assetFile    = "mobile_d444_e48.onnx",
        description  = "Yüksek kalite mobil — embed=48, depths=[4,4,4]",
    ),
    HDR_TRANSFORMER_512(
        displayName    = "HDR Transformer 512",
        assetFile      = "hdr_transformer_512.onnx",
        description    = "Harici ağırlıklı ONNX — sabit 512x512",
        fixedInputSize = 512,
    ),
    HDR_TRANSFORMER_1024(
        displayName    = "HDR Transformer 1024",
        assetFile      = "hdr_transformer_1024.onnx",
        description    = "Harici ağırlıklı ONNX — sabit 1024x1024, yüksek RAM",
        fixedInputSize = 1024,
    ),
}

// ── Yeni: Giriş ölçeği (RAM yönetimi için) ───────────────────────────────────
enum class InputScale(val label: String, val factor: Float) {
    FULL("Orijinal (1x)",        1.00f),
    SCALE_75("3/4 Boyut (0.75x)", 0.75f),
    SCALE_50("Yarı Boyut (0.50x)", 0.50f),
    SCALE_25("Çeyrek (0.25x)",    0.25f),
}

// ── Ayarlar data class ────────────────────────────────────────────────────────
data class UserSettings(
    val processingMode: ProcessingMode = ProcessingMode.FAST,
    val outputQuality:  OutputQuality  = OutputQuality.HIGH,
    val inferenceMode:  InferenceMode  = InferenceMode.SINGLE,
    val selectedModel:  SelectedModel  = SelectedModel.MOBILE_D333_E30_H222,
    val patchSize:      Int            = 256,
    val inputScale:     InputScale     = InputScale.FULL,
    val remoteServerUrl: String        = "http://192.168.1.100:5000",
    val remoteTimeout:  Int            = 120,  // seconds
)

// ── DataStore ─────────────────────────────────────────────────────────────────
class UserPreferences(private val context: Context) {

    private object Keys {
        val PROCESSING_MODE = stringPreferencesKey("processing_mode")
        val OUTPUT_QUALITY  = stringPreferencesKey("output_quality")
        val INFERENCE_MODE  = stringPreferencesKey("inference_mode")
        val SELECTED_MODEL  = stringPreferencesKey("selected_model")
        val PATCH_SIZE      = intPreferencesKey("patch_size")
        val INPUT_SCALE     = stringPreferencesKey("input_scale")
        val REMOTE_SERVER_URL = stringPreferencesKey("remote_server_url")
        val REMOTE_TIMEOUT  = intPreferencesKey("remote_timeout")
    }

    val settingsFlow: Flow<UserSettings> = context.dataStore.data
        .catch { e ->
            if (e is IOException) emit(emptyPreferences()) else throw e
        }
        .map { prefs ->
            UserSettings(
                processingMode = ProcessingMode.valueOf(
                    prefs[Keys.PROCESSING_MODE] ?: ProcessingMode.FAST.name
                ),
                outputQuality = OutputQuality.valueOf(
                    prefs[Keys.OUTPUT_QUALITY] ?: OutputQuality.HIGH.name
                ),
                inferenceMode = InferenceMode.valueOf(
                    prefs[Keys.INFERENCE_MODE] ?: InferenceMode.SINGLE.name
                ),
                selectedModel = SelectedModel.valueOf(
                    prefs[Keys.SELECTED_MODEL] ?: SelectedModel.MOBILE_D333_E30_H222.name
                ),
                patchSize = prefs[Keys.PATCH_SIZE] ?: 256,
                inputScale = InputScale.valueOf(
                    prefs[Keys.INPUT_SCALE] ?: InputScale.FULL.name
                ),
                remoteServerUrl = prefs[Keys.REMOTE_SERVER_URL] ?: "http://192.168.1.100:5000",
                remoteTimeout = prefs[Keys.REMOTE_TIMEOUT] ?: 120,
            )
        }

    suspend fun updateProcessingMode(mode: ProcessingMode) {
        context.dataStore.edit { it[Keys.PROCESSING_MODE] = mode.name }
    }

    suspend fun updateOutputQuality(quality: OutputQuality) {
        context.dataStore.edit { it[Keys.OUTPUT_QUALITY] = quality.name }
    }

    suspend fun updateInferenceMode(mode: InferenceMode) {
        context.dataStore.edit { it[Keys.INFERENCE_MODE] = mode.name }
    }

    suspend fun updateSelectedModel(model: SelectedModel) {
        context.dataStore.edit { it[Keys.SELECTED_MODEL] = model.name }
    }

    suspend fun updatePatchSize(size: Int) {
        context.dataStore.edit { it[Keys.PATCH_SIZE] = size }
    }

    suspend fun updateInputScale(scale: InputScale) {
        context.dataStore.edit { it[Keys.INPUT_SCALE] = scale.name }
    }

    suspend fun updateRemoteServerUrl(url: String) {
        context.dataStore.edit { it[Keys.REMOTE_SERVER_URL] = url }
    }

    suspend fun updateRemoteTimeout(timeoutSeconds: Int) {
        context.dataStore.edit { it[Keys.REMOTE_TIMEOUT] = timeoutSeconds }
    }
}
