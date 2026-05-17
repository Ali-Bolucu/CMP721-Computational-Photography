package com.example.hdr.ui.viewmodel

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.hdr.data.preferences.InferenceMode
import com.example.hdr.data.preferences.InputScale
import com.example.hdr.data.preferences.SelectedModel
import com.example.hdr.domain.HdrOutput
import com.example.hdr.domain.HdrProcessUseCase
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

class ProcessingViewModel : ViewModel() {

    sealed interface ProcessingState {
        object Idle       : ProcessingState
        object Processing : ProcessingState
        data class Success(val output: HdrOutput) : ProcessingState
        data class Error(val message: String)     : ProcessingState
    }

    private val _state = MutableStateFlow<ProcessingState>(ProcessingState.Idle)
    val state: StateFlow<ProcessingState> = _state.asStateFlow()

    /** 0.0–1.0 patch ilerlemesi */
    private val _progress = MutableStateFlow(0f)
    val progress: StateFlow<Float> = _progress.asStateFlow()

    fun process(
        context:         Context,
        inputUris:       List<Uri>,
        exposures:       List<Float>,
        model:           SelectedModel,
        mode:            InferenceMode,
        patchSize:       Int,
        inputScale:      InputScale,
        saveHdrFile:     (ByteArray) -> Uri?,
        saveJpegFile:    (Bitmap) -> Uri?,
        remoteServerUrl: String = "http://192.168.1.100:5000",
        remoteTimeout:   Int = 120,
    ) {
        if (_state.value is ProcessingState.Processing) return
        viewModelScope.launch {
            _state.value    = ProcessingState.Processing
            _progress.value = 0f
            val useCase = HdrProcessUseCase(context)
            _state.value = useCase(
                inputUris       = inputUris,
                exposures       = exposures,
                model           = model,
                mode            = mode,
                patchSize       = patchSize,
                inputScale      = inputScale,
                saveHdrFile     = saveHdrFile,
                saveJpegFile    = saveJpegFile,
                remoteServerUrl = remoteServerUrl,
                remoteTimeout   = remoteTimeout,
                onProgress      = { _progress.value = it },
            ).fold(
                onSuccess = { ProcessingState.Success(it) },
                onFailure = { ProcessingState.Error(it.localizedMessage ?: "Bilinmeyen hata") },
            )
        }
    }

    fun reset() {
        _state.value    = ProcessingState.Idle
        _progress.value = 0f
    }
}
