package com.example.hdr.ui.screen

import android.net.Uri
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.outlined.History
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import com.example.hdr.data.db.HdrHistoryEntity
import com.example.hdr.ui.theme.CardBorder
import com.example.hdr.ui.theme.DarkBackground
import com.example.hdr.ui.theme.DarkSurface
import com.example.hdr.ui.theme.ElectricBlue
import com.example.hdr.ui.theme.ElectricBlueBright
import com.example.hdr.ui.theme.ErrorRed
import com.example.hdr.ui.theme.TextHigh
import com.example.hdr.ui.theme.TextLow
import com.example.hdr.ui.theme.TextMed
import com.example.hdr.ui.viewmodel.HistoryViewModel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun HistoryScreen(
    viewModel: HistoryViewModel,
    onBack: () -> Unit,
) {
    val history by viewModel.history.collectAsState()
    var deleteTarget by remember { mutableStateOf<HdrHistoryEntity?>(null) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(DarkBackground)
            .systemBarsPadding(),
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
                text       = "Geçmiş",
                style      = MaterialTheme.typography.headlineMedium,
                color      = TextHigh,
                fontWeight = FontWeight.Bold,
                modifier   = Modifier.padding(start = 4.dp),
            )
        }

        if (history.isEmpty()) {
            // ── Empty state ───────────────────────────────────────────────
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Icon(
                        Icons.Outlined.History,
                        null,
                        tint     = TextLow,
                        modifier = Modifier.size(72.dp),
                    )
                    Spacer(Modifier.height(18.dp))
                    Text(
                        "Henüz HDR görsel yok",
                        style = MaterialTheme.typography.titleMedium,
                        color = TextMed,
                    )
                    Spacer(Modifier.height(6.dp))
                    Text(
                        "İlk HDR dönüşümünüzü başlatın!",
                        style = MaterialTheme.typography.bodySmall,
                        color = TextLow,
                    )
                }
            }
        } else {
            // ── Grid ──────────────────────────────────────────────────────
            LazyVerticalGrid(
                columns               = GridCells.Fixed(2),
                contentPadding        = PaddingValues(14.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalArrangement   = Arrangement.spacedBy(12.dp),
            ) {
                items(history, key = { it.id }) { entity ->
                    HistoryGridItem(
                        entity      = entity,
                        onLongPress = { deleteTarget = entity },
                    )
                }
            }
        }
    }

    // ── Delete confirm dialog ─────────────────────────────────────────────
    deleteTarget?.let { entity ->
        AlertDialog(
            onDismissRequest = { deleteTarget = null },
            containerColor   = DarkSurface,
            title  = { Text("Sil?", color = TextHigh) },
            text   = { Text("Bu HDR görsel geçmişten silinecek.", color = TextMed) },
            confirmButton = {
                TextButton(onClick = { viewModel.delete(entity); deleteTarget = null }) {
                    Text("Sil", color = ErrorRed, fontWeight = FontWeight.SemiBold)
                }
            },
            dismissButton = {
                TextButton(onClick = { deleteTarget = null }) {
                    Text("İptal", color = ElectricBlue)
                }
            },
        )
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun HistoryGridItem(
    entity: HdrHistoryEntity,
    onLongPress: () -> Unit,
) {
    val dateFormatter = remember { SimpleDateFormat("dd MMM yyyy", Locale.getDefault()) }
    val dateLabel     = remember(entity.createdAt) { dateFormatter.format(Date(entity.createdAt)) }

    Box(
        modifier = Modifier
            .aspectRatio(0.78f)
            .clip(RoundedCornerShape(18.dp))
            .background(DarkSurface)
            .border(1.dp, CardBorder, RoundedCornerShape(18.dp))
            .combinedClickable(onLongClick = onLongPress, onClick = {}),
    ) {
        AsyncImage(
            model              = Uri.parse(entity.filePath),
            contentDescription = null,
            contentScale       = ContentScale.Crop,
            modifier           = Modifier.fillMaxSize(),
        )
        // Bottom gradient overlay
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.BottomCenter)
                .background(
                    Brush.verticalGradient(
                        listOf(Color.Transparent, Color.Black.copy(alpha = 0.75f))
                    )
                )
                .padding(10.dp),
        ) {
            Column {
                Text(dateLabel, color = Color.White, style = MaterialTheme.typography.bodySmall)
                Text(
                    "${entity.inputCount} görsel",
                    color = ElectricBlueBright,
                    style = MaterialTheme.typography.labelSmall,
                )
            }
        }
    }
}
