package com.arya.androidmoneyidrdetector

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter // <-- TAMBAHKAN BARIS INI
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import org.tensorflow.lite.support.image.ops.Rot90Op
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.io.IOException

class CurrencyClassifierHelper(
    val context: Context,
    val modelName: String = "mobilenetv2_currency_final.tflite",
    val labelFileName: String = "labels.txt",
    val scoreThreshold: Float = 0.5f,
    val listener: ClassifierListener
) {

    private var interpreter: Interpreter? = null
    private var labels = listOf<String>()

    // Ukuran input yang diharapkan model (dari Python: 224x224)
    private var modelInputWidth = 0
    private var modelInputHeight = 0
    private var modelInputType = DataType.FLOAT32

    // Buffer output
    private lateinit var outputBuffer: TensorBuffer

    init {
        try {
            setupClassifier()
        } catch (e: Exception) {
            listener.onError("Gagal inisialisasi TFLite: ${e.message}")
            Log.e(TAG, "Gagal setup TFLite", e)
        }
    }

    private fun setupClassifier() {
        // 1. Muat Model
        val model = loadModelFile(context, modelName)
        val options = Interpreter.Options()
        // Anda bisa tambahkan numThreads di sini jika mau
        // options.setNumThreads(4)
        interpreter = Interpreter(model, options)

        // 2. Baca metadata input/output
        val inputTensor = interpreter!!.getInputTensor(0)
        val inputShape = inputTensor.shape()
        modelInputHeight = inputShape[1] // misal: 224
        modelInputWidth = inputShape[2] // misal: 224
        modelInputType = inputTensor.dataType()

        val outputTensor = interpreter!!.getOutputTensor(0)
        outputBuffer = TensorBuffer.createFixedSize(outputTensor.shape(), outputTensor.dataType())

        // 3. Muat Label
        labels = FileUtil.loadLabels(context, labelFileName)
        Log.i(TAG, "Model $modelName dimuat. Input: $modelInputHeight x $modelInputWidth. Label: ${labels.size}")
    }

    @Throws(IOException::class)
    private fun loadModelFile(context: Context, modelName: String): MappedByteBuffer {
        val assetFileDescriptor = context.assets.openFd(modelName)
        val fileInputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
        val fileChannel = fileInputStream.channel
        val startOffset = assetFileDescriptor.startOffset
        val declaredLength = assetFileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    fun classify(bitmap: Bitmap, rotation: Int) {
        if (interpreter == null) {
            Log.e(TAG, "Classifier belum diinisialisasi.")
            return
        }

        var inferenceTime = SystemClock.uptimeMillis()

        // 1. Buat ImageProcessor (INI KUNCINYA)
        // Kita meniru kode Python:
        // - Resize ke (modelInputHeight, modelInputWidth)
        // - Rotasi (jika perlu)
        // - Normalisasi / 255.0 (NormalizeOp(0f, 255f))
        val imageProcessor = ImageProcessor.Builder()
            .add(ResizeOp(modelInputHeight, modelInputWidth, ResizeOp.ResizeMethod.BILINEAR))
            .add(Rot90Op(-rotation / 90))
            .add(NormalizeOp(0f, 255f)) // <-- INI SOLUSI ANDA
            .build()

        // 2. Proses gambar
        val tensorImage = TensorImage(modelInputType)
        tensorImage.load(bitmap)
        val processedImage = imageProcessor.process(tensorImage)

        // 3. Jalankan Inference
        interpreter?.run(processedImage.buffer, outputBuffer.buffer)

        inferenceTime = SystemClock.uptimeMillis() - inferenceTime

        // 4. Proses Hasil
        val outputProbabilities = outputBuffer.floatArray

        // Cari probabilitas tertinggi
        var maxScore = -1f
        var maxIndex = -1
        for (i in outputProbabilities.indices) {
            if (outputProbabilities[i] > maxScore) {
                maxScore = outputProbabilities[i]
                maxIndex = i
            }
        }

        // Kirim hasil jika di atas threshold
        if (maxScore >= scoreThreshold && maxIndex != -1 && maxIndex < labels.size) {
            val result = Result(labels[maxIndex], maxScore)
            listener.onResults(result, inferenceTime)
        } else {
            listener.onResults(null, inferenceTime) // Tidak ada hasil
        }
    }

    // Ubah interface agar lebih sederhana
    interface ClassifierListener {
        fun onError(error: String)
        fun onResults(
            result: Result?, // Hanya kirim satu hasil terbaik
            inferenceTime: Long
        )
    }

    // Class data sederhana untuk hasil
    data class Result(val label: String, val score: Float)

    companion object {
        private const val TAG = "CurrencyClassifierHelper"
    }
}