package com.example.hdr.ui.screen

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.outlined.Apps
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.GridView
import androidx.compose.material.icons.outlined.HighQuality
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.PhotoSizeSelectLarge
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material.icons.outlined.Tag
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.hdr.data.preferences.InferenceMode
import com.example.hdr.data.preferences.InputScale
import com.example.hdr.data.preferences.OutputQuality
import com.example.hdr.data.preferences.ProcessingMode
import com.example.hdr.data.preferences.SelectedModel
import com.example.hdr.ui.theme.CardBorder
import com.example.hdr.ui.theme.DarkBackground
import com.example.hdr.ui.theme.DarkSurface
import com.example.hdr.ui.theme.DarkSurfaceVariant
import com.example.hdr.ui.theme.DividerColor
import com.example.hdr.ui.theme.ElectricBlue
import com.example.hdr.ui.theme.ElectricBlueGlow
import com.example.hdr.ui.theme.HdrAmber
import com.example.hdr.ui.theme.TextHigh
import com.example.hdr.ui.theme.TextLow
import com.example.hdr.ui.theme.TextMed
import com.example.hdr.ui.viewmodel.SettingsViewModel

@Composable
fun SettingsScreen(
    viewModel: SettingsViewModel,
    onBack: () -> Unit,
) {
    val settings by viewModel.settings.collectAsState()
    val fixedModelSize = settings.selectedModel.fixedInputSize

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(DarkBackground)
            .systemBarsPadding()
            .verticalScroll(rememberScrollState()),
    ) {
        // ── Top Bar ───────────────────────────────────────────────────────
        Row(
            modifier          = Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            IconButton(onClick = onBack) {
                Icon(Icons.Filled.ArrowBack, "Geri", tint = TextHigh)
            }
            Text(
                text       = "Ayarlar",
                style      = MaterialTheme.typography.headlineMedium,
                color      = TextHigh,
                fontWeight = FontWeight.Bold,
                modifier   = Modifier.padding(start = 4.dp),
            )
        }

        // ── Model Seçimi ──────────────────────────────────────────────────
        SettingsSection(title = "Model Seçimi") {
            SelectedModel.entries.forEachIndexed { i, model ->
                val isSelected = settings.selectedModel == model
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(if (isSelected) ElectricBlueGlow else DarkSurface)
                        .clickable { viewModel.setSelectedModel(model) }
                        .padding(horizontal = 16.dp, vertical = 14.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(
                        Icons.Outlined.Memory, null,
                        tint     = if (isSelected) ElectricBlue else TextLow,
                        modifier = Modifier.size(20.dp),
                    )
                    Spacer(modifier = Modifier.width(12.dp))
                    Column(modifier = Modifier.weight(1f)) {
                        Text(model.displayName,
                            style      = MaterialTheme.typography.titleSmall,
                            color      = if (isSelected) TextHigh else TextMed,
                            fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal)
                        Text(model.description,
                            style = MaterialTheme.typography.labelSmall, color = TextLow)
                    }
                    if (isSelected) {
                        Icon(Icons.Filled.CheckCircle, null,
                            tint = ElectricBlue, modifier = Modifier.size(18.dp))
                    }
                }
                if (i < SelectedModel.entries.size - 1)
                    HorizontalDivider(color = DividerColor, thickness = 0.5.dp)
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // ── Inference Modu ────────────────────────────────────────────────
        SettingsSection(title = "Inference Modu") {
            SettingsSegmentedRow(
                label         = "Çalışma Yeri",
                icon          = Icons.Outlined.AutoAwesome,
                options       = listOf("Local", "Remote"),
                selectedIndex = if (fixedModelSize != null) 0 else when (settings.inferenceMode) {
                    InferenceMode.SINGLE,
                    InferenceMode.PATCH -> 0
                    InferenceMode.REMOTE,
                    InferenceMode.REMOTE_PATCH -> 1
                },
                enabled       = fixedModelSize == null,
                onSelect      = { idx ->
                    val isPatch = settings.inferenceMode == InferenceMode.PATCH ||
                        settings.inferenceMode == InferenceMode.REMOTE_PATCH
                    viewModel.setInferenceMode(
                        if (idx == 0) {
                            if (isPatch) InferenceMode.PATCH else InferenceMode.SINGLE
                        } else {
                            if (isPatch) InferenceMode.REMOTE_PATCH else InferenceMode.REMOTE
                        }
                    )
                },
            )
            HorizontalDivider(color = DividerColor, thickness = 0.5.dp)
            SettingsSegmentedRow(
                label         = "Inference Şekli",
                icon          = Icons.Outlined.GridView,
                options       = listOf("Single", "Patch"),
                selectedIndex = if (fixedModelSize != null) 0 else when (settings.inferenceMode) {
                    InferenceMode.SINGLE,
                    InferenceMode.REMOTE -> 0
                    InferenceMode.PATCH,
                    InferenceMode.REMOTE_PATCH -> 1
                },
                enabled       = fixedModelSize == null,
                onSelect      = { idx ->
                    val isRemote = settings.inferenceMode == InferenceMode.REMOTE ||
                        settings.inferenceMode == InferenceMode.REMOTE_PATCH
                    viewModel.setInferenceMode(
                        if (idx == 0) {
                            if (isRemote) InferenceMode.REMOTE else InferenceMode.SINGLE
                        } else {
                            if (isRemote) InferenceMode.REMOTE_PATCH else InferenceMode.PATCH
                        }
                    )
                },
            )
            AnimatedVisibility(
                fixedModelSize == null && (
                    settings.inferenceMode == InferenceMode.PATCH ||
                        settings.inferenceMode == InferenceMode.REMOTE_PATCH
                )
            ) {
                Column {
                    HorizontalDivider(color = DividerColor, thickness = 0.5.dp)
                    SettingsSegmentedRow(
                        label         = "Patch Boyutu",
                        icon          = Icons.Outlined.GridView,
                        options       = listOf("128", "256", "512"),
                        selectedIndex = when (settings.patchSize) { 128 -> 0; 512 -> 2; else -> 1 },
                        onSelect      = { idx -> viewModel.setPatchSize(when (idx) { 0 -> 128; 2 -> 512; else -> 256 }) },
                    )
                    HorizontalDivider(color = DividerColor, thickness = 0.5.dp)
                    SettingsInfoRow(icon = Icons.Outlined.GridView, label = "Patch overlap", value = "32 px")
                    SettingsInfoRow(icon = Icons.Outlined.Tag, label = "Patch config", value = "Kotlin hardcoded")
                }
            }
            AnimatedVisibility(
                fixedModelSize == null && (
                    settings.inferenceMode == InferenceMode.REMOTE ||
                        settings.inferenceMode == InferenceMode.REMOTE_PATCH
                )
            ) {
                Column {
                    HorizontalDivider(color = DividerColor, thickness = 0.5.dp)
                    RemoteServerSettings(
                        serverUrl = settings.remoteServerUrl,
                        timeout = settings.remoteTimeout,
                        onServerUrlChange = { viewModel.setRemoteServerUrl(it) },
                        onTimeoutChange = { viewModel.setRemoteTimeout(it) },
                    )
                }
            }
            if (fixedModelSize != null) {
                HorizontalDivider(color = DividerColor, thickness = 0.5.dp)
                SettingsInfoRow(
                    icon = Icons.Outlined.GridView,
                    label = "Kilitli preset",
                    value = "Local Single ${fixedModelSize}x$fixedModelSize",
                )
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // ── Giriş Boyutu (RAM kontrolü) ───────────────────────────────────
        SettingsSection(title = "Giriş Boyutu (RAM Kontrolü)") {
            if (fixedModelSize != null) {
                SettingsInfoRow(
                    icon = Icons.Outlined.PhotoSizeSelectLarge,
                    label = "Model girişi",
                    value = "${fixedModelSize}x$fixedModelSize",
                )
            } else InputScale.entries.forEachIndexed { i, scale ->
                val isSelected = settings.inputScale == scale
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(if (isSelected) ElectricBlueGlow else DarkSurface)
                        .clickable { viewModel.setInputScale(scale) }
                        .padding(horizontal = 16.dp, vertical = 14.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(
                        Icons.Outlined.PhotoSizeSelectLarge, null,
                        tint     = if (isSelected) ElectricBlue else TextLow,
                        modifier = Modifier.size(20.dp),
                    )
                    Spacer(modifier = Modifier.width(12.dp))
                    Text(
                        scale.label,
                        modifier   = Modifier.weight(1f),
                        style      = MaterialTheme.typography.titleSmall,
                        color      = if (isSelected) TextHigh else TextMed,
                        fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal,
                    )
                    if (scale == InputScale.FULL) {
                        Box(
                            modifier = Modifier
                                .background(HdrAmber.copy(alpha = 0.12f), RoundedCornerShape(6.dp))
                                .padding(horizontal = 6.dp, vertical = 2.dp)
                        ) {
                            Text("Yüksek RAM", style = MaterialTheme.typography.labelSmall, color = HdrAmber)
                        }
                    }
                    if (isSelected) {
                        Spacer(modifier = Modifier.width(8.dp))
                        Icon(Icons.Filled.CheckCircle, null,
                            tint = ElectricBlue, modifier = Modifier.size(18.dp))
                    }
                }
                if (i < InputScale.entries.size - 1)
                    HorizontalDivider(color = DividerColor, thickness = 0.5.dp)
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // ── Hakkında ──────────────────────────────────────────────────────
        SettingsSection(title = "Hakkında") {
            SettingsInfoRow(icon = Icons.Outlined.Apps,        label = "Uygulama", value = "HDR Studio")
            SettingsInfoRow(icon = Icons.Outlined.Tag,         label = "Sürüm",    value = "2.0.0")
            SettingsInfoRow(icon = Icons.Outlined.Memory,      label = "Runtime",  value = "ONNX Runtime")
        }

        Spacer(modifier = Modifier.height(24.dp))
    }
}

// ── Private composables ────────────────────────────────────────────────────

@Composable
private fun SettingsSection(title: String, content: @Composable ColumnScope.() -> Unit) {
    Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp)) {
        Text(
            text     = title.uppercase(),
            style    = MaterialTheme.typography.labelMedium,
            color    = ElectricBlue,
            modifier = Modifier.padding(bottom = 10.dp, top = 8.dp, start = 4.dp),
        )
        Surface(
            color          = DarkSurface,
            shape          = RoundedCornerShape(18.dp),
            tonalElevation = 0.dp,
            modifier       = Modifier.border(1.dp, CardBorder, RoundedCornerShape(18.dp)),
        ) {
            Column { content() }
        }
    }
}

@Composable
private fun SettingsSegmentedRow(
    label: String, icon: ImageVector, options: List<String>,
    selectedIndex: Int, enabled: Boolean = true, onSelect: (Int) -> Unit,
) {
    Column(modifier = Modifier.padding(16.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(icon, null, tint = TextMed, modifier = Modifier.size(18.dp))
            Spacer(modifier = Modifier.width(8.dp))
            Text(label, style = MaterialTheme.typography.titleMedium, color = TextHigh)
        }
        Spacer(modifier = Modifier.height(12.dp))
        SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
            options.forEachIndexed { index, option ->
                SegmentedButton(
                    selected = index == selectedIndex,
                    enabled  = enabled,
                    onClick  = { onSelect(index) },
                    shape    = SegmentedButtonDefaults.itemShape(index, options.size),
                    colors   = SegmentedButtonDefaults.colors(
                        activeContainerColor   = ElectricBlue.copy(alpha = 0.15f),
                        activeContentColor     = ElectricBlue,
                        inactiveContainerColor = DarkSurfaceVariant,
                        inactiveContentColor   = TextMed,
                        activeBorderColor      = ElectricBlue.copy(alpha = 0.6f),
                    ),
                ) { Text(option, style = MaterialTheme.typography.bodySmall) }
            }
        }
    }
}

@Composable
private fun SettingsInfoRow(icon: ImageVector, label: String, value: String) {
    Row(
        modifier          = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(icon, null, tint = TextMed, modifier = Modifier.size(20.dp))
        Spacer(modifier = Modifier.width(12.dp))
        Text(label, style = MaterialTheme.typography.bodyMedium, color = TextHigh, modifier = Modifier.weight(1f))
        Text(value, style = MaterialTheme.typography.bodySmall, color = TextMed)
    }
    HorizontalDivider(color = DividerColor, thickness = 0.5.dp)
}

@Composable
private fun RemoteServerSettings(
    serverUrl: String,
    timeout: Int,
    onServerUrlChange: (String) -> Unit,
    onTimeoutChange: (Int) -> Unit,
) {
    var urlText by remember { mutableStateOf(serverUrl) }
    var timeoutText by remember { mutableStateOf(timeout.toString()) }

    Column(modifier = Modifier.padding(16.dp)) {
        // Server URL
        Text(
            text       = "Sunucu Ayarları",
            style      = MaterialTheme.typography.titleSmall,
            color      = TextHigh,
            fontWeight = FontWeight.SemiBold,
            modifier   = Modifier.padding(bottom = 12.dp),
        )

        Text(
            text  = "Sunucu URL:",
            style = MaterialTheme.typography.labelSmall,
            color = TextMed,
            modifier = Modifier.padding(bottom = 4.dp),
        )
        TextField(
            value       = urlText,
            onValueChange = {
                urlText = it
                onServerUrlChange(it)
            },
            modifier    = Modifier
                .fillMaxWidth()
                .background(DarkSurfaceVariant, RoundedCornerShape(8.dp)),
            placeholder = { Text("http://192.168.1.100:5000", color = TextLow.copy(alpha = 0.5f)) },
            colors      = TextFieldDefaults.colors(
                focusedContainerColor = DarkSurfaceVariant,
                unfocusedContainerColor = DarkSurfaceVariant,
                focusedTextColor = TextHigh,
                unfocusedTextColor = TextMed,
                focusedIndicatorColor = ElectricBlue,
                unfocusedIndicatorColor = DarkSurface,
            ),
            singleLine  = true,
            textStyle   = MaterialTheme.typography.bodySmall,
        )

        Spacer(modifier = Modifier.height(12.dp))

        // Timeout
        Text(
            text  = "Timeout (saniye):",
            style = MaterialTheme.typography.labelSmall,
            color = TextMed,
            modifier = Modifier.padding(bottom = 4.dp),
        )
        TextField(
            value       = timeoutText,
            onValueChange = {
                timeoutText = it
                it.toIntOrNull()?.let { seconds ->
                    if (seconds in 10..600) {  // 10 seconds to 10 minutes
                        onTimeoutChange(seconds)
                    }
                }
            },
            modifier    = Modifier
                .fillMaxWidth()
                .background(DarkSurfaceVariant, RoundedCornerShape(8.dp)),
            placeholder = { Text("120", color = TextLow.copy(alpha = 0.5f)) },
            colors      = TextFieldDefaults.colors(
                focusedContainerColor = DarkSurfaceVariant,
                unfocusedContainerColor = DarkSurfaceVariant,
                focusedTextColor = TextHigh,
                unfocusedTextColor = TextMed,
                focusedIndicatorColor = ElectricBlue,
                unfocusedIndicatorColor = DarkSurface,
            ),
            singleLine  = true,
            textStyle   = MaterialTheme.typography.bodySmall,
        )

        Text(
            text  = "İpucu: Sunucu IP'nizi ağ ayarlarından bulabilirsiniz",
            style = MaterialTheme.typography.labelSmall,
            color = TextLow,
            modifier = Modifier.padding(top = 8.dp),
        )
    }
}
