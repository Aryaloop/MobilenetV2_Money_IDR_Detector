package com.arya.androidmoneyidrdetector

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.arya.androidmoneyidrdetector.databinding.ActivityMainBinding
// HAPUS IMPORT YANG SALAH INI:
// import org.tensorflow.lite.task.vision.classifier.Classifications
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var currencyClassifierHelper: CurrencyClassifierHelper
    private var camera: Camera? = null

    // Variabel untuk TTS
    private var tts: TextToSpeech? = null
    private var isTtsInitialized = false
    private var lastSpokenLabel: String? = null

    // Variabel untuk delay analisis
    private var lastAnalysisTimeMs = 0L
    private val ANALYSIS_INTERVAL_MS = 1000L // 1 detik

    companion object {
        private const val TAG = "MoneyDetector"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Inisialisasi TTS
        tts = TextToSpeech(this, this)

        // Minta izin kamera
        if (allPermissionsGranted()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(
                this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS
            )
        }

        cameraExecutor = Executors.newSingleThreadExecutor()
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS) {
            if (allPermissionsGranted()) {
                startCamera()
            } else {
                Toast.makeText(this, "Izin kamera ditolak.", Toast.LENGTH_SHORT).show()
                finish()
            }
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder()
                .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                .build()
                .also {
                    // --- PERBAIKAN: Menggunakan ID 'preview_view' dari XML ---
                    it.setSurfaceProvider(binding.previewView.surfaceProvider)
                }

            // --- PERBAIKAN: Menggunakan parameter konstruktor yang benar ---
            currencyClassifierHelper = CurrencyClassifierHelper(
                context = this,
                scoreThreshold = 0.85f, // 'threshold' diganti 'scoreThreshold'
                // 'numThreads' dihapus
                listener = object : CurrencyClassifierHelper.ClassifierListener {
                    override fun onError(error: String) {
                        Log.e(TAG, "Classifier Error: $error")
                        runOnUiThread {
                            Toast.makeText(this@MainActivity, "Gagal memuat model", Toast.LENGTH_SHORT).show()
                        }
                    }

                    // --- PERBAIKAN: Menggunakan interface 'onResults' yang benar ---
                    override fun onResults(
                        result: CurrencyClassifierHelper.Result?,
                        inferenceTime: Long
                    ) {
                        runOnUiThread {
                            if (result == null) {
                                // --- PERBAIKAN: Menggunakan ID 'result_text' dari XML ---
                                binding.resultText.text = "Tidak terdeteksi"
                                lastSpokenLabel = null // Reset label jika tidak ada deteksi
                            } else {
                                // Ambil hasil
                                val label = result.label
                                val score = result.score

                                // --- PERBAIKAN: Menggunakan ID 'result_text' dari XML ---
                                binding.resultText.text = "$label (%.2f%%)".format(score * 100)

                                // --- Logika 75% Anda sudah benar ---
                                if (score >= 0.85f && lastSpokenLabel != label) {
                                    speakResult(label)
                                    lastSpokenLabel = label
                                }
                                // --- BATAS PERUBAHAN ---
                            }
                        }
                    }
                }
            )


            val imageAnalyzer = ImageAnalysis.Builder()
                .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor) { image -> // 'image' adalah ImageProxy
                        // --- Optimasi Delay 1 Detik ---
                        val currentTimeMs = SystemClock.uptimeMillis()
                        try {
                            if (currentTimeMs - lastAnalysisTimeMs < ANALYSIS_INTERVAL_MS) {
                                return@setAnalyzer // Lewati frame ini
                            }
                            // Update waktu terakhir
                            lastAnalysisTimeMs = currentTimeMs

                            // --- PERBAIKAN: Konversi ImageProxy ke Bitmap ---
                            val bitmap = image.toBitmap()
                            val rotationDegrees = image.imageInfo.rotationDegrees

                            // Kirim Bitmap ke helper
                            currencyClassifierHelper.classify(bitmap, rotationDegrees)

                        } finally {
                            image.close() // Selalu tutup gambar
                        }
                    }
                }


            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

            try {
                cameraProvider.unbindAll()
                camera = cameraProvider.bindToLifecycle(
                    this, cameraSelector, preview, imageAnalyzer
                )

                // Coba nyalakan flash
                if (camera?.cameraInfo?.hasFlashUnit() == true) {
                    camera?.cameraControl?.enableTorch(true)
                }

            } catch (exc: Exception) {
                Log.e(TAG, "Gagal binding kamera", exc)
            }

        }, ContextCompat.getMainExecutor(this))
    }

    // --- Fungsi TTS ---

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val result = tts?.setLanguage(Locale("id", "ID")) // Set bahasa Indonesia
            if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                Log.e(TAG, "Bahasa Indonesia tidak didukung TTS.")
                // Coba fallback ke bahasa Inggris
                tts?.setLanguage(Locale.US)
            }
            isTtsInitialized = true
        } else {
            Log.e(TAG, "Inisialisasi TTS Gagal!")
        }
    }

    private fun speakResult(text: String) {
        if (isTtsInitialized && tts?.isSpeaking == false) {
            // Mengganti "Rp" dengan "Rupiah" agar lebih jelas diucapkan
            val textToSpeak = text
                .replace("Rp", "Rupiah ")
                .replace(".", "") // Hapus titik

            tts?.speak(textToSpeak, TextToSpeech.QUEUE_FLUSH, null, null)
        }
    }

    override fun onDestroy() {
        // Matikan TTS
        if (tts != null) {
            tts?.stop()
            tts?.shutdown()
        }
        // Matikan executor kamera
        cameraExecutor.shutdown()
        super.onDestroy()
    }
}