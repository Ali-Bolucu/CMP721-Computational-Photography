package com.example.hdr.ui.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.hdr.data.db.HdrHistoryEntity
import com.example.hdr.data.repository.HdrRepository
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class HistoryViewModel(private val repository: HdrRepository) : ViewModel() {

    val history: StateFlow<List<HdrHistoryEntity>> = repository.historyFlow
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), emptyList())

    fun delete(entity: HdrHistoryEntity) {
        viewModelScope.launch { repository.deleteFromHistory(entity) }
    }
}
