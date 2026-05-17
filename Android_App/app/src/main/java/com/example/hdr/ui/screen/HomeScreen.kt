package com.example.hdr.ui.screen

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowForwardIos
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.PhotoLibrary
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.hdr.ui.theme.CardBorder
import com.example.hdr.ui.theme.DarkBackground
import com.example.hdr.ui.theme.DarkSurface
import com.example.hdr.ui.theme.DarkSurfaceHigh
import com.example.hdr.ui.theme.DarkSurfaceVariant
import com.example.hdr.ui.theme.ElectricBlue
import com.example.hdr.ui.theme.ElectricBlueDark
import com.example.hdr.ui.theme.ElectricBlueGlow
import com.example.hdr.ui.theme.GradientDeep
import com.example.hdr.ui.theme.GradientNavy
import com.example.hdr.ui.theme.HdrAmber
import com.example.hdr.ui.theme.TextHigh
import com.example.hdr.ui.theme.TextLow
import com.example.hdr.ui.theme.TextMed
import com.example.hdr.ui.viewmodel.AppViewModel

@Composable
fun HomeScreen(
    onSelectFromGallery: () -> Unit,
    onHistoryClick: () -> Unit,
    onSettingsClick: () -> Unit,
    appViewModel: AppViewModel,
) {
    val launcher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(3)
    ) { uris: List<Uri> ->
        if (uris.isNotEmpty()) {
            appViewModel.setSelectedUris(uris)
            onSelectFromGallery()
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(DarkBackground)
            .systemBarsPadding()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp),
    ) {
        // ── Top Bar ───────────────────────────────────────────────────────
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 20.dp, bottom = 28.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column {
                Text(
                    text       = "HDR Studio",
                    style      = MaterialTheme.typography.headlineLarge,
                    color      = TextHigh,
                    fontWeight = FontWeight.Bold,
                )
                Text(
                    text  = "Fotoğraflarını HDR'a dönüştür",
                    style = MaterialTheme.typography.bodyMedium,
                    color = TextMed,
                )
            }
            IconButton(
                onClick  = onSettingsClick,
                modifier = Modifier
                    .background(DarkSurfaceHigh, RoundedCornerShape(14.dp))
                    .size(46.dp),
            ) {
                Icon(Icons.Outlined.Settings, "Ayarlar", tint = TextMed)
            }
        }

        // ── Main Gallery Pick Card ────────────────────────────────────────
        GalleryPickerCard(
            onClick = {
                launcher.launch(
                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                )
            }
        )

        Spacer(modifier = Modifier.height(20.dp))

        // ── Feature chips ─────────────────────────────────────────────────
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            InfoChip(icon = Icons.Outlined.AutoAwesome, label = "AI İşleme",  modifier = Modifier.weight(1f))
            InfoChip(icon = Icons.Outlined.Speed,       label = "Hızlı",      modifier = Modifier.weight(1f))
            InfoChip(icon = Icons.Outlined.PhotoLibrary,label = "Çoklu Görsel",modifier = Modifier.weight(1f))
        }

        Spacer(modifier = Modifier.height(32.dp))

        // ── Navigation Cards ─────────────────────────────────────────────
        Text(
            text     = "MENÜ",
            style    = MaterialTheme.typography.labelMedium,
            color    = ElectricBlue,
            modifier = Modifier.padding(bottom = 12.dp),
        )

        HdrMenuCard(
            icon     = Icons.Outlined.History,
            title    = "Geçmiş",
            subtitle = "Önceki HDR dönüşümlerini görüntüle",
            onClick  = onHistoryClick,
        )

        Spacer(modifier = Modifier.height(10.dp))

        HdrMenuCard(
            icon     = Icons.Outlined.Tune,
            title    = "Ayarlar",
            subtitle = "İşleme modu ve kalite tercihlerini düzenle",
            onClick  = onSettingsClick,
        )

        Spacer(modifier = Modifier.height(28.dp))
    }
}

// ── Private composables ────────────────────────────────────────────────────

@Composable
private fun GalleryPickerCard(onClick: () -> Unit) {
    val infiniteTransition = rememberInfiniteTransition(label = "card_border")
    val shift by infiniteTransition.animateFloat(
        initialValue  = 0f,
        targetValue   = 1f,
        label         = "border_shift",
        animationSpec = infiniteRepeatable(
            animation = tween(3_000, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
    )

    val animatedBorder = Brush.linearGradient(
        colors = listOf(ElectricBlue, HdrAmber, ElectricBlue),
        start  = Offset(shift * 700f, 0f),
        end    = Offset(shift * 700f + 500f, 280f),
    )

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(210.dp)
            .clip(RoundedCornerShape(24.dp))
            .background(
                Brush.linearGradient(
                    colors = listOf(GradientNavy, GradientDeep),
                )
            )
            .border(1.5.dp, animatedBorder, RoundedCornerShape(24.dp))
            .clickable(onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        // Subtle radial glow
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    Brush.radialGradient(
                        colors = listOf(
                            ElectricBlue.copy(alpha = 0.06f),
                            Color.Transparent,
                        )
                    )
                )
        )

        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Box(
                modifier = Modifier
                    .size(68.dp)
                    .background(ElectricBlueGlow, RoundedCornerShape(22.dp)),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    imageVector        = Icons.Outlined.PhotoLibrary,
                    contentDescription = null,
                    tint               = ElectricBlue,
                    modifier           = Modifier.size(34.dp),
                )
            }
            Spacer(modifier = Modifier.height(18.dp))
            Text(
                text       = "Galeriden Seç",
                style      = MaterialTheme.typography.titleLarge,
                color      = TextHigh,
                fontWeight = FontWeight.Bold,
            )
            Spacer(modifier = Modifier.height(5.dp))
            Text(
                text  = "1–5 fotoğraf seçin · HDR'a dönüştür",
                style = MaterialTheme.typography.bodySmall,
                color = TextMed,
            )
        }
    }
}

@Composable
private fun InfoChip(icon: ImageVector, label: String, modifier: Modifier = Modifier) {
    Row(
        modifier = modifier
            .background(DarkSurfaceVariant, RoundedCornerShape(12.dp))
            .padding(horizontal = 10.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
    ) {
        Icon(icon, null, tint = ElectricBlue, modifier = Modifier.size(15.dp))
        Spacer(modifier = Modifier.width(5.dp))
        Text(label, style = MaterialTheme.typography.labelSmall, color = TextMed)
    }
}

@Composable
private fun HdrMenuCard(
    icon: ImageVector,
    title: String,
    subtitle: String,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(DarkSurface, RoundedCornerShape(18.dp))
            .border(1.dp, CardBorder, RoundedCornerShape(18.dp))
            .clickable(onClick = onClick)
            .padding(16.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(
            modifier = Modifier
                .size(48.dp)
                .background(
                    Brush.radialGradient(listOf(ElectricBlueDark.copy(alpha = 0.4f), Color.Transparent)),
                    RoundedCornerShape(14.dp),
                )
                .border(1.dp, ElectricBlue.copy(alpha = 0.2f), RoundedCornerShape(14.dp)),
            contentAlignment = Alignment.Center,
        ) {
            Icon(icon, null, tint = ElectricBlue, modifier = Modifier.size(22.dp))
        }
        Spacer(modifier = Modifier.width(16.dp))
        Column(modifier = Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleMedium, color = TextHigh)
            Text(subtitle, style = MaterialTheme.typography.bodySmall, color = TextMed)
        }
        Icon(
            Icons.AutoMirrored.Filled.ArrowForwardIos,
            null,
            tint = TextLow,
            modifier = Modifier.size(14.dp),
        )
    }
}
