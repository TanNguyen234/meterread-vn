# Preserve ONNX Runtime Java classes referenced via JNI (fixes R8 SIGABRT in OrtSession.run)
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
