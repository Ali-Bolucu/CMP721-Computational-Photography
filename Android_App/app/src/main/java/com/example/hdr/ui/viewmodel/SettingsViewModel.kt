package com.example.hdr.ui.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.hdr.data.preferences.InferenceMode
import com.example.hdr.data.preferences.InputScale
import com.example.hdr.data.preferences.OutputQuality
import com.example.hdr.data.preferences.ProcessingMode
import com.example.hdr.data.preferences.SelectedModel
import com.example.hdr.data.preferences.UserPreferences
import com.example.hdr.data.preferences.UserSettings
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class SettingsViewModel(private val preferences: UserPreferences) : ViewModel() {

    val settings: StateFlow<UserSettings> = preferences.settingsFlow
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), UserSettings())

    fun setProcessingMode(mode: ProcessingMode) {
        viewModelScope.launch { preferences.updateProcessingMode(mode) }
    }

    fun setOutputQuality(quality: OutputQuality) {
        viewModelScope.launch { preferences.updateOutputQuality(quality) }
    }

    fun setInferenceMode(mode: InferenceMode) {
        viewModelScope.launch { preferences.updateInferenceMode(mode) }
    }

    fun setSelectedModel(model: SelectedModel) {
        viewModelScope.launch {
            preferences.updateSelectedModel(model)
            if (model.fixedInputSize != null) {
                preferences.updateInferenceMode(InferenceMode.SINGLE)
                preferences.updateInputScale(InputScale.FULL)
                preferences.updatePatchSize(model.fixedInputSize)
            }
        }
    }

    fun setPatchSize(size: Int) {
        viewModelScope.launch { preferences.updatePatchSize(size) }
    }

    fun setInputScale(scale: InputScale) {
        viewModelScope.launch { preferences.updateInputScale(scale) }
    }

    fun setRemoteServerUrl(url: String) {
        viewModelScope.launch { preferences.updateRemoteServerUrl(url) }
    }

    fun setRemoteTimeout(timeoutSeconds: Int) {
        viewModelScope.launch { preferences.updateRemoteTimeout(timeoutSeconds) }
    }
}
