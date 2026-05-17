package com.example.hdr.ui.screen

import androidx.compose.foundation.BorderStroke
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AddPhotoAlternate
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import com.example.hdr.data.repository.HdrRepository
import com.example.hdr.ui.theme.CardBorder
import com.example.hdr.ui.theme.DarkBackground
import com.example.hdr.ui.theme.DarkSurface
import com.example.hdr.ui.theme.DarkSurfaceVariant
import com.example.hdr.ui.theme.ElectricBlue
import com.example.hdr.ui.theme.HdrAmber
import com.example.hdr.ui.theme.HdrAmberGlow
import com.example.hdr.ui.theme.TextHigh
import com.example.hdr.ui.theme.TextMed
import com.example.hdr.ui.viewmodel.AppViewModel
import kotlinx.coroutines.launch

@Composable
fun ResultScreen(
    appViewModel: AppViewModel,
    repository:   HdrRepository,
    onNewHdr:     () -> Unit,
) {
    val resultUri    by appViewModel.resultUri.collectAsState()
    val hdrResultUri by appViewModel.hdrResultUri.collectAsState()
    val selectedUris by appViewModel.selectedUris.collectAsState()
    val snackbarHostState = remember { SnackbarHostState() }
    val scope             = rememberCoroutineScope()
    var isSavingJpeg  by remember { mutableStateOf(false) }
    var isSavingHdr   by remember { mutableStateOf(false) }
    var jpegSaved     by remember { mutableStateOf(false) }
    var hdrSaved      by remember { mutableStateOf(false) }

    Scaffold(
        snackbarHost   = { SnackbarHost(snackbarHostState) },
        containerColor = DarkBackground,
    ) { paddingValues ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .systemBarsPadding(),
        ) {
            // ── Header ────────────────────────────────────────────────────
            Column(modifier = Modifier.padding(horizontal = 20.dp, vertical = 16.dp)) {
                Text(
                    text       = "HDR Hazır! ✓",
                    style      = MaterialTheme.typography.headlineMedium,
                    color      = TextHigh,
                    fontWeight = FontWeight.Bold,
                )
                Text(
                    text  = "Görseliniz başarıyla işlendi",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextMed,
                )
            }

            // ── Result image ──────────────────────────────────────────────
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .padding(horizontal = 16.dp)
                    .clip(RoundedCornerShape(22.dp))
                    .background(DarkSurface)
                    .border(1.dp, CardBorder, RoundedCornerShape(22.dp)),
                contentAlignment = Alignment.Center,
            ) {
                if (resultUri != null) {
                    AsyncImage(
                        model              = resultUri,
                        contentDescription = "HDR Sonuç",
                        contentScale       = ContentScale.Fit,
                        modifier           = Modifier.fillMaxSize(),
                    )
                    // HDR badge
                    Box(
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(12.dp)
                            .background(
                                Brush.horizontalGradient(listOf(ElectricBlue, HdrAmber)),
                                RoundedCornerShape(8.dp),
                            )
                            .padding(horizontal = 10.dp, vertical = 5.dp),
                    ) {
                        Text("HDR", style = MaterialTheme.typography.labelLarge,
                            color = Color.White, fontWeight = FontWeight.Bold)
                    }
                    // HDR file badge (sağ alt)
                    if (hdrResultUri != null) {
                        Box(
                            modifier = Modifier
                                .align(Alignment.BottomStart)
                                .padding(12.dp)
                                .background(HdrAmberGlow, RoundedCornerShape(8.dp))
                                .border(1.dp, HdrAmber.copy(alpha = 0.4f), RoundedCornerShape(8.dp))
                                .padding(horizontal = 8.dp, vertical = 4.dp),
                        ) {
                            Text(".hdr ✓", style = MaterialTheme.typography.labelSmall,
                                color = HdrAmber, fontWeight = FontWeight.SemiBold)
                        }
                    }
                } else {
                    CircularProgressIndicator(color = ElectricBlue)
                }
            }

            Spacer(modifier = Modifier.height(16.dp))

            // ── Action buttons ────────────────────────────────────────────
            Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp)) {

                // JPEG kaydet
                HdrGradientButton(
                    text    = if (isSavingJpeg) "Kaydediliyor…"
                              else if (jpegSaved) "JPEG Kaydedildi ✓"
                              else "JPEG Olarak Kaydet  ↓",
                    enabled = !isSavingJpeg && !isSavingHdr && resultUri != null,
                    onClick = {
                        isSavingJpeg = true
                        scope.launch {
                            try {
                                // Zaten kaydedildi (ProcessingScreen'de), geçmiş kaydı yeterli
                                jpegSaved = true
                                snackbarHostState.showSnackbar("JPEG görsel galerinize kaydedildi ✓")
                            } catch (e: Exception) {
                                snackbarHostState.showSnackbar("Hata: ${e.localizedMessage}")
                            } finally {
                                isSavingJpeg = false
                            }
                        }
                    },
                )

                Spacer(modifier = Modifier.height(10.dp))

                // HDR kaydet (amber renkli outlined butonu)
                OutlinedButton(
                    onClick  = {
                        if (hdrResultUri != null) {
                            scope.launch {
                                hdrSaved = true
                                snackbarHostState.showSnackbar(".hdr dosyası Downloads/HDR Studio'ya kaydedildi ✓")
                            }
                        }
                    },
                    modifier = Modifier.fillMaxWidth().height(54.dp),
                    shape   = RoundedCornerShape(16.dp),
                    border  = BorderStroke(1.dp,
                        if (hdrSaved) HdrAmber.copy(alpha = 0.3f) else HdrAmber.copy(alpha = 0.6f)),
                    enabled = !isSavingJpeg && !isSavingHdr && hdrResultUri != null,
                    colors  = ButtonDefaults.outlinedButtonColors(contentColor = HdrAmber),
                ) {
                    Icon(Icons.Outlined.Memory, null, modifier = Modifier.size(18.dp))
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        if (hdrSaved) "HDR Kaydedildi ✓" else "HDR Dosyası (.hdr) Kaydet",
                        fontWeight = FontWeight.Medium,
                    )
                }

                Spacer(modifier = Modifier.height(10.dp))

                // Yeni HDR
                OutlinedButton(
                    onClick  = onNewHdr,
                    modifier = Modifier.fillMaxWidth().height(54.dp),
                    shape   = RoundedCornerShape(16.dp),
                    border  = BorderStroke(1.dp, ElectricBlue.copy(alpha = 0.45f)),
                    colors  = ButtonDefaults.outlinedButtonColors(contentColor = ElectricBlue),
                ) {
                    Icon(Icons.Outlined.AddPhotoAlternate, null, modifier = Modifier.size(20.dp))
                    Spacer(modifier = Modifier.width(8.dp))
                    Text("Yeni HDR Oluştur", fontWeight = FontWeight.Medium)
                }

                Spacer(modifier = Modifier.height(8.dp))
            }
        }
    }
}
