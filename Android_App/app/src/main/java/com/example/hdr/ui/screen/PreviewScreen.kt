package com.example.hdr.ui.screen

import android.net.Uri
import androidx.compose.animation.AnimatedVisibility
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
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.outlined.Info
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import com.example.hdr.ui.theme.CardBorder
import com.example.hdr.ui.theme.DarkBackground
import com.example.hdr.ui.theme.ElectricBlue
import com.example.hdr.ui.theme.ElectricBlueBright
import com.example.hdr.ui.theme.ElectricBlueDark
import com.example.hdr.ui.theme.ElectricBlueGlow
import com.example.hdr.ui.theme.HdrAmber
import com.example.hdr.ui.theme.TextHigh
import com.example.hdr.ui.theme.TextMed
import com.example.hdr.ui.viewmodel.AppViewModel

@Composable
fun PreviewScreen(
    appViewModel: AppViewModel,
    onBack: () -> Unit,
    onConfirm: () -> Unit,
) {
    val selectedUris by appViewModel.selectedUris.collectAsState()
    val canConfirm = selectedUris.size == 3

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(DarkBackground)
            .systemBarsPadding(),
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
                Text(
                    text  = "Fotoğraf Önizleme",
                    style = MaterialTheme.typography.titleLarge,
                    color = TextHigh,
                )
                Text(
                    text  = "${selectedUris.size} / 3 görsel seçildi",
                    style = MaterialTheme.typography.bodySmall,
                    color = if (canConfirm) ElectricBlueBright else TextMed,
                )
            }
        }

        // ── Info banner ───────────────────────────────────────────────────
        AnimatedVisibility(selectedUris.isNotEmpty()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 6.dp)
                    .background(
                        if (canConfirm) ElectricBlueGlow
                        else HdrAmber.copy(alpha = 0.12f),
                        RoundedCornerShape(12.dp)
                    )
                    .padding(12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Icon(Icons.Outlined.Info, null,
                    tint = if (canConfirm) ElectricBlue else HdrAmber,
                    modifier = Modifier.size(17.dp))
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = if (canConfirm)
                        "3 fotoğraf seçildi – çoklu pozlama HDR'a dönüştürülecek"
                    else
                        "HDR için tam 3 fotoğraf gerekli (şu an: ${selectedUris.size})",
                    style = MaterialTheme.typography.bodySmall,
                    color = if (canConfirm) ElectricBlueBright else HdrAmber,
                )
            }
        }

        Spacer(modifier = Modifier.height(12.dp))

        // ── Thumbnail carousel ────────────────────────────────────────────
        LazyRow(
            contentPadding        = PaddingValues(horizontal = 16.dp),
            horizontalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            items(selectedUris, key = { it.toString() }) { uri ->
                ThumbnailCard(uri = uri, onRemove = { appViewModel.removeUri(uri) })
            }
        }

        Spacer(modifier = Modifier.weight(1f))

        // ── Bottom action ─────────────────────────────────────────────────
        Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 16.dp)) {
            HdrGradientButton(
                text    = "Exposure Değerlerini Gir  →",
                onClick = onConfirm,
                enabled = canConfirm,
            )
        }
    }
}

// ── Shared composables (also used by ResultScreen) ─────────────────────────

@Composable
private fun ThumbnailCard(uri: Uri, onRemove: () -> Unit) {
    Box(modifier = Modifier.size(width = 160.dp, height = 200.dp)) {
        AsyncImage(
            model              = uri,
            contentDescription = null,
            contentScale       = ContentScale.Crop,
            modifier           = Modifier
                .fillMaxSize()
                .clip(RoundedCornerShape(18.dp))
                .border(1.dp, CardBorder, RoundedCornerShape(18.dp)),
        )
        // Remove button overlay
        Box(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(6.dp)
                .size(30.dp)
                .background(Color.Black.copy(alpha = 0.65f), CircleShape)
                .clickable(onClick = onRemove),
            contentAlignment = Alignment.Center,
        ) {
            Icon(
                Icons.Filled.Close,
                "Kaldır",
                tint     = Color.White,
                modifier = Modifier.size(16.dp),
            )
        }
    }
}

@Composable
fun HdrGradientButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
) {
    val infiniteTransition = rememberInfiniteTransition(label = "btn_gradient")
    val shift by infiniteTransition.animateFloat(
        initialValue  = 0f,
        targetValue   = 1f,
        label         = "gradient_shift",
        animationSpec = infiniteRepeatable(
            animation  = tween(2_400, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
    )

    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(56.dp)
            .clip(RoundedCornerShape(16.dp))
            .background(
                if (enabled)
                    Brush.horizontalGradient(
                        colors = listOf(ElectricBlueDark, ElectricBlue, HdrAmber),
                        startX = shift * 400f,
                        endX   = shift * 400f + 700f,
                    )
                else
                    Brush.horizontalGradient(listOf(Color.DarkGray, Color.Gray))
            )
            .then(if (enabled) Modifier.clickable(onClick = onClick) else Modifier),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text       = text,
            style      = MaterialTheme.typography.titleMedium,
            color      = Color.White,
            fontWeight = FontWeight.SemiBold,
        )
    }
}
