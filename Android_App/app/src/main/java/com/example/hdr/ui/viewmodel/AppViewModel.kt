package com.example.hdr.ui.viewmodel

import android.net.Uri
import androidx.lifecycle.ViewModel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Activity-scoped ViewModel: tüm ekranlar arası paylaşılan geçici durum.
 * Seçilen görsel URI'leri, exposure değerleri ve HDR sonuç URI'yi tutar.
 */
class AppViewModel : ViewModel() {

    private val _selectedUris = MutableStateFlow<List<Uri>>(emptyList())
    val selectedUris: StateFlow<List<Uri>> = _selectedUris.asStateFlow()

    private val _resultUri = MutableStateFlow<Uri?>(null)
    val resultUri: StateFlow<Uri?> = _resultUri.asStateFlow()

    private val _hdrResultUri = MutableStateFlow<Uri?>(null)
    val hdrResultUri: StateFlow<Uri?> = _hdrResultUri.asStateFlow()

    /** Dataset-style relative exposure values: shortest exposure starts at 0. */
    private val _exposureValues = MutableStateFlow(listOf(0f, 2f, 4f))
    val exposureValues: StateFlow<List<Float>> = _exposureValues.asStateFlow()

    fun setSelectedUris(uris: List<Uri>) {
        _selectedUris.value = uris
    }

    fun removeUri(uri: Uri) {
        _selectedUris.value = _selectedUris.value.filter { it != uri }
    }

    fun setResultUri(uri: Uri?) {
        _resultUri.value = uri
    }

    fun setHdrResultUri(uri: Uri?) {
        _hdrResultUri.value = uri
    }

    fun setExposureValues(evs: List<Float>) {
        _exposureValues.value = evs
    }

    /** Clears all shared state (called when starting a new HDR session). */
    fun reset() {
        _selectedUris.value   = emptyList()
        _resultUri.value      = null
        _hdrResultUri.value   = null
        _exposureValues.value = listOf(0f, 2f, 4f)
    }
}
