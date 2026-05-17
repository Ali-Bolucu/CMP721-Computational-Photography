package com.example.hdr.ui.screen

import android.net.Uri
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.outlined.Exposure
import androidx.compose.material.icons.outlined.Info
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import com.example.hdr.ui.theme.CardBorder
import com.example.hdr.ui.theme.DarkBackground
import com.example.hdr.ui.theme.DarkSurface
import com.example.hdr.ui.theme.DarkSurfaceVariant
import com.example.hdr.ui.theme.ElectricBlue
import com.example.hdr.ui.theme.ElectricBlueBright
import com.example.hdr.ui.theme.ElectricBlueGlow
import com.example.hdr.ui.theme.ErrorRed
import com.example.hdr.ui.theme.HdrAmber
import com.example.hdr.ui.theme.TextHigh
import com.example.hdr.ui.theme.TextLow
import com.example.hdr.ui.theme.TextMed
import com.example.hdr.ui.viewmodel.AppViewModel

@Composable
fun ExposureInputScreen(
    appViewModel: AppViewModel,
    onBack:       () -> Unit,
    onConfirm:    () -> Unit,
) {
    val selectedUris by appViewModel.selectedUris.collectAsState()
    val currentEvs  by appViewModel.exposureValues.collectAsState()

    // Yerel editable state (String olarak, kullanıcı yazabilsin)
    val evTexts = remember(currentEvs) {
        mutableStateListOf(*currentEvs.map { it.toString() }.toTypedArray())
    }

    fun parseEv(s: String): Float? = s.toFloatOrNull()
    fun allValid() = evTexts.all { parseEv(it) != null }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(DarkBackground)
            .systemBarsPadding()
            .verticalScroll(rememberScrollState()),
    ) {
        // ── Top Bar ───────────────────────────────────────────────────────
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            IconButton(onClick = onBack) {
                Icon(Icons.Filled.ArrowBack, "Geri", tint = TextHigh)
            }
            Column(modifier = Modifier.padding(start = 4.dp)) {
                Text("Pozlama Değerleri", style = MaterialTheme.typography.titleLarge, color = TextHigh)
                Text("En kısa pozlama 0 olacak şekilde değer girin", style = MaterialTheme.typography.bodySmall, color = TextMed)
            }
        }

        // ── Bilgi kutusu ──────────────────────────────────────────────────
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 4.dp)
                .background(ElectricBlueGlow, RoundedCornerShape(12.dp))
                .padding(12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(Icons.Outlined.Info, null, tint = ElectricBlue, modifier = Modifier.size(16.dp))
            Spacer(modifier = Modifier.width(8.dp))
            Text(
                text  = "Model değeri: en karanlık/kısa pozlama 0 olmalı. Tipik bracket örneği: 0, 2, 4 veya 0, 3, 6.",
                style = MaterialTheme.typography.bodySmall,
                color = ElectricBlueBright,
            )
        }

        Spacer(modifier = Modifier.height(20.dp))

        // ── Her fotoğraf için satır ───────────────────────────────────────
        selectedUris.forEachIndexed { index, uri ->
            ExposureRow(
                index   = index,
                uri     = uri,
                evText  = evTexts.getOrElse(index) { "0.0" },
                isValid = parseEv(evTexts.getOrElse(index) { "" }) != null,
                onEvChange = { newText ->
                    if (index < evTexts.size) evTexts[index] = newText
                },
            )
            if (index < selectedUris.size - 1) Spacer(modifier = Modifier.height(12.dp))
        }

        Spacer(modifier = Modifier.height(32.dp))

        // ── Onay butonu ───────────────────────────────────────────────────
        Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp)) {
            if (!allValid()) {
                Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
                    Text(
                        text  = "Tüm EV değerleri geçerli sayı olmalı",
                        color = ErrorRed,
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
                Spacer(modifier = Modifier.height(8.dp))
            }
            HdrGradientButton(
                text    = "HDR'a Dönüştür  →",
                enabled = allValid(),
                onClick = {
                    val evs = evTexts.mapNotNull { parseEv(it) }
                    appViewModel.setExposureValues(evs)
                    onConfirm()
                },
            )
        }

        Spacer(modifier = Modifier.height(16.dp))
    }
}

@Composable
private fun ExposureRow(
    index:      Int,
    uri:        Uri,
    evText:     String,
    isValid:    Boolean,
    onEvChange: (String) -> Unit,
) {
    val labels = listOf("Karanlık (0)", "Normal (orta)", "Aydınlık (yüksek)")
    val label  = labels.getOrElse(index) { "Fotoğraf ${index + 1}" }

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp)
            .background(DarkSurface, RoundedCornerShape(16.dp))
            .border(1.dp, CardBorder, RoundedCornerShape(16.dp))
            .padding(12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        // Küçük thumbnail
        Box(
            modifier = Modifier
                .size(72.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(DarkSurfaceVariant),
        ) {
            AsyncImage(
                model              = uri,
                contentDescription = null,
                contentScale       = ContentScale.Crop,
                modifier           = Modifier.fillMaxSize(),
            )
            // Numara badge
            Box(
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .padding(4.dp)
                    .background(Color.Black.copy(alpha = 0.7f), RoundedCornerShape(6.dp))
                    .padding(horizontal = 5.dp, vertical = 2.dp),
            ) {
                Text(
                    text  = "${index + 1}",
                    color = Color.White,
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.Bold,
                )
            }
        }

        Spacer(modifier = Modifier.width(14.dp))

        Column(modifier = Modifier.weight(1f)) {
            Text(
                text  = label,
                style = MaterialTheme.typography.labelMedium,
                color = TextLow,
            )
            Spacer(modifier = Modifier.height(6.dp))
            OutlinedTextField(
                value         = evText,
                onValueChange = onEvChange,
                singleLine    = true,
                isError       = !isValid,
                label         = { Text("Pozlama Değeri") },
                leadingIcon   = {
                    Icon(Icons.Outlined.Exposure, null, tint = ElectricBlue, modifier = Modifier.size(18.dp))
                },
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                colors = OutlinedTextFieldDefaults.colors(
                    focusedBorderColor   = ElectricBlue,
                    unfocusedBorderColor = CardBorder,
                    errorBorderColor     = ErrorRed,
                    focusedLabelColor    = ElectricBlue,
                    cursorColor          = ElectricBlue,
                    focusedTextColor     = TextHigh,
                    unfocusedTextColor   = TextMed,
                ),
                modifier = Modifier.fillMaxWidth(),
            )
            if (!isValid && evText.isNotEmpty()) {
                Text(
                    text  = "Geçersiz sayı",
                    color = ErrorRed,
                    style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.padding(top = 2.dp),
                )
            }
        }

        Spacer(modifier = Modifier.width(8.dp))

        // EV önizleme badge
        if (isValid) {
            val ev = evText.toFloatOrNull() ?: 0f
            val color = when {
                ev < -0.5f -> HdrAmber
                ev > 0.5f  -> ElectricBlueBright
                else       -> TextMed
            }
            Box(
                modifier = Modifier
                    .background(DarkSurfaceVariant, RoundedCornerShape(8.dp))
                    .padding(horizontal = 8.dp, vertical = 6.dp),
            ) {
                Text(
                    text  = if (ev >= 0) "+$evText" else evText,
                    color = color,
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.Bold,
                )
            }
        }
    }
}
