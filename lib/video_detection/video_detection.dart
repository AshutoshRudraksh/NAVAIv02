import 'dart:isolate';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:yolo_test/detection/detection.dart';
import 'package:yolo_test/main.dart';
import 'package:yolo_test/timer.dart';

class RealTimeDetectionScreen extends StatefulWidget {
  final List<CameraDescription> cameras;

  const RealTimeDetectionScreen({required this.cameras});

  @override
  _RealTimeDetectionScreenState createState() =>
      _RealTimeDetectionScreenState();
}

class _RealTimeDetectionScreenState extends State<RealTimeDetectionScreen> {
  CameraController? _cameraController;
  late YoloDetector _yoloDetector;
  bool _isDetecting = false;
  List<Detection> _detections = [];
  TimerUtil timerUtil = TimerUtil();
  int _frameCount = 0;
  static const int _skipFrames = 30; // Process every 30th frame - ~1 FPS detection
  
  // FPS tracking
  int _fpsCount = 0;
  DateTime _lastFpsUpdate = DateTime.now();
  double _currentFps = 0.0;
  
  // Detection stats
  int _totalDetections = 0;
  bool _showDetectionList = false;
  
  @override
  void initState() {
    super.initState();

    _initializeCamera();
  }

  Future<void> _initializeCamera() async {
    try {
      timerUtil.startTimer();
      await _initializeYolo();

      _cameraController = CameraController(
        widget.cameras[0], // Use the first camera
        ResolutionPreset.low, // Use low for best performance
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );

      await _cameraController!.initialize();
      if (!mounted) return;

      setState(() {});

      _cameraController!.startImageStream((CameraImage cameraImage) {
        // Frame skipping to reduce processing load
        _frameCount++;
        if (_frameCount % _skipFrames != 0) {
          return;
        }

        if (!_isDetecting && mounted) {
          _isDetecting = true;
          
          // Fire and forget - don't await, just start processing
          _processFrame(cameraImage).then((_) {
            // Processing complete
          }).catchError((e) {
            print("Error during inference: $e");
          });
        }
      });

      timerUtil.stopTimer("Initilaize Camera");
    } catch (e) {
      print("Error initializing camera: $e");
      if (mounted) {
        setState(() {});
      }
    }
  }

  // Process frame asynchronously to avoid blocking camera stream
  Future<void> _processFrame(CameraImage cameraImage) async {
    try {
      // Keep 640x640 for model compatibility
      final input = _convertCameraImageToInputDirect(cameraImage, 640, 640);

      // Run YOLO inference directly (no isolate)
      final output = await _runInference(input);

      // Decode YOLO output
      if (mounted) {
        final detections = await decodeYoloVideoOutput(
          context,
          output,
          0.4, // Lower confidence threshold to catch more objects
          0.8, // NMS threshold
        );

        if (mounted) {
          // Update FPS counter
          _fpsCount++;
          final now = DateTime.now();
          if (now.difference(_lastFpsUpdate).inMilliseconds >= 1000) {
            _currentFps = _fpsCount / (now.difference(_lastFpsUpdate).inMilliseconds / 1000);
            _fpsCount = 0;
            _lastFpsUpdate = now;
          }
          
          setState(() {
            _detections = detections;
            _totalDetections += detections.length;
          });
        }
      }
    } catch (e) {
      print("Error during inference: $e");
    } finally {
      _isDetecting = false;
    }
  }
  
  // Direct conversion without isolate - optimized with sampling
  Float32List _convertCameraImageToInputDirect(
      CameraImage image, int targetHeight, int targetWidth) {
    final inputBuffer = Float32List(1 * targetHeight * targetWidth * 3);
    int bufferIndex = 0;

    final yBuffer = image.planes[0].bytes;
    final uBuffer = image.planes[1].bytes;
    final vBuffer = image.planes[2].bytes;

    final yRowStride = image.planes[0].bytesPerRow;
    final uvRowStride = image.planes[1].bytesPerRow;
    final uvPixelStride = image.planes[1].bytesPerPixel!;

    // Calculate scale factors - use larger steps for faster processing
    final double scaleX = image.width / targetWidth;
    final double scaleY = image.height / targetHeight;

    // Simplified conversion with nearest neighbor sampling
    for (int h = 0; h < targetHeight; h++) {
      final int sourceY = (h * scaleY).toInt().clamp(0, image.height - 1);
      final int yRow = sourceY * yRowStride;
      final int uvRow = (sourceY >> 1) * uvRowStride;
      
      for (int w = 0; w < targetWidth; w++) {
        final int sourceX = (w * scaleX).toInt().clamp(0, image.width - 1);
        
        final int yIndex = yRow + sourceX;
        final int uvIndex = uvRow + ((sourceX >> 1) * uvPixelStride);

        final y = yBuffer[yIndex] & 0xFF;
        final u = uBuffer[uvIndex] & 0xFF;
        final v = vBuffer[uvIndex] & 0xFF;

        // Fast YUV to RGB conversion
        final r = (y + 1.402 * (v - 128)).clamp(0, 255);
        final g = (y - 0.344136 * (u - 128) - 0.714136 * (v - 128)).clamp(0, 255);
        final b = (y + 1.772 * (u - 128)).clamp(0, 255);

        // Normalize to [0, 1]
        inputBuffer[bufferIndex++] = r / 255.0;
        inputBuffer[bufferIndex++] = g / 255.0;
        inputBuffer[bufferIndex++] = b / 255.0;
      }
    }

    return inputBuffer;
  }

  Future<List<List<List<double>>>> _runInference(Float32List input) async {
    var output = List.generate(
      1,
      (_) => List.generate(
        300,
        (_) => List<double>.filled(6, 0),
      ),
    );

    // Properly reshape Float32List to [1, 640, 640, 3] format
    // The input Float32List has 1 * 640 * 640 * 3 = 1,228,800 elements
    var reshapedInput = [
      List.generate(640, (y) => 
        List.generate(640, (x) => 
          List.generate(3, (c) {
            int index = y * 640 * 3 + x * 3 + c;
            return input[index];
          })
        )
      )
    ];
    
    _yoloDetector.interpreter.run(reshapedInput, output);

    return output;
  }

  Future<void> _initializeYolo() async {
    timerUtil.startTimer();
    _yoloDetector = YoloDetector();
    await _yoloDetector.loadModel();
    timerUtil.stopTimer("Int Yolo");
  }

  Future<Float32List> convertCameraImageToInputIsolate(
      CameraImage image, int height, int width) async {
    final ReceivePort receivePort = ReceivePort();
    await Isolate.spawn(
        _imageProcessingIsolate, [receivePort.sendPort, image, height, width]);

    return await receivePort.first; // Wait for result
  }

  void _imageProcessingIsolate(List<dynamic> args) {
    SendPort sendPort = args[0];
    CameraImage image = args[1];
    int height = args[2];
    int width = args[3];

    final inputBuffer = Float32List(1 * height * width * 3);
    int bufferIndex = 0;

    if (image.format.group == ImageFormatGroup.yuv420) {
      final yBuffer = image.planes[0].bytes;
      final uBuffer = image.planes[1].bytes;
      final vBuffer = image.planes[2].bytes;

      final yRowStride = image.planes[0].bytesPerRow;
      final uvRowStride = image.planes[1].bytesPerRow;
      final uvPixelStride = image.planes[1].bytesPerPixel!;

      for (int h = 0; h < height; h++) {
        final int yRow = h * yRowStride;
        final int uvRow = (h >> 1) * uvRowStride;
        for (int w = 0; w < width; w++) {
          final int yIndex = yRow + w;
          final int uvIndex = uvRow + ((w >> 1) * uvPixelStride);

          final y = yBuffer[yIndex];
          final u = uBuffer[uvIndex];
          final v = vBuffer[uvIndex];

          // Convert YUV to RGB
          final r = (y + 1.402 * (v - 128)).clamp(0, 255);
          final g =
              (y - 0.344136 * (u - 128) - 0.714136 * (v - 128)).clamp(0, 255);
          final b = (y + 1.772 * (u - 128)).clamp(0, 255);

          // Normalize to [0, 1]
          inputBuffer[bufferIndex++] = r / 255.0;
          inputBuffer[bufferIndex++] = g / 255.0;
          inputBuffer[bufferIndex++] = b / 255.0;
        }
      }
    } else if (image.format.group == ImageFormatGroup.bgra8888) {
      final buffer = image.planes[0].bytes;
      for (int h = 0; h < height; h++) {
        for (int w = 0; w < width; w++) {
          final pixelOffset = h * height * 4 + w * 4;

          // Extract BGRA values
          final b = buffer[pixelOffset];
          final g = buffer[pixelOffset + 1];
          final r = buffer[pixelOffset + 2];

          // Normalize to [0, 1]
          inputBuffer[bufferIndex++] = r / 255.0;
          inputBuffer[bufferIndex++] = g / 255.0;
          inputBuffer[bufferIndex++] = b / 255.0;
        }
      }
    } else {
      throw UnsupportedError("Unsupported image format");
    }

    // Send processed data back to main thread
    sendPort.send(inputBuffer);
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _yoloDetector.closeInterpreter();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_cameraController == null || !_cameraController!.value.isInitialized) {
      return Scaffold(
        appBar: AppBar(title: Text("Real-Time Object Detection")),
        body: Center(child: CircularProgressIndicator()),
      );
    }

    // Get actual camera preview size
    Size previewSize = _cameraController!.value.previewSize!;
    double previewWidth = previewSize.height; // Flip width and height
    double previewHeight = previewSize.width;

    // Get screen dimensions
    double screenWidth = MediaQuery.of(context).size.width;
    double screenHeight = MediaQuery.of(context).size.height;

    // Aspect ratio adjustments
    double scaleX = screenWidth / previewWidth;
    double scaleY = screenHeight / previewHeight;

    return Scaffold(
      appBar: AppBar(
        title: Text("Real-Time Object Detection"),
        actions: [
          // Toggle detection list button
          IconButton(
            icon: Icon(_showDetectionList ? Icons.list : Icons.list_outlined),
            onPressed: () {
              setState(() {
                _showDetectionList = !_showDetectionList;
              });
            },
          ),
        ],
      ),
      body: Stack(
        children: [
          // Camera preview
          CameraPreview(_cameraController!),
          
          // Detection bounding boxes
          ..._detections.map((detection) {
            // Adjust bounding box from 640x640 to actual preview size
            double x = detection.box.left * scaleX;
            double y = detection.box.top * scaleY;
            double width = detection.box.width * scaleX;
            double height = detection.box.height * scaleY;

            return Positioned(
              left: x,
              top: y,
              width: width,
              height: height,
              child: Container(
                decoration: BoxDecoration(
                  border: Border.all(color: Colors.green, width: 3),
                  borderRadius: BorderRadius.circular(8),
                ),
                child: Align(
                  alignment: Alignment.topLeft,
                  child: Container(
                    decoration: BoxDecoration(
                      color: Colors.green,
                      borderRadius: BorderRadius.only(
                        topLeft: Radius.circular(6),
                        bottomRight: Radius.circular(8),
                      ),
                    ),
                    padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 4),
                    child: Text(
                      "${detection.className}\n${(detection.confidence * 100).toStringAsFixed(1)}%",
                      style: const TextStyle(
                        color: Colors.white,
                        fontWeight: FontWeight.bold,
                        fontSize: 11,
                        height: 1.2,
                      ),
                    ),
                  ),
                ),
              ),
            );
          }).toList(),
          
          // Top overlay - FPS and detection count
          Positioned(
            top: 0,
            left: 0,
            right: 0,
            child: Container(
              decoration: BoxDecoration(
                gradient: LinearGradient(
                  begin: Alignment.topCenter,
                  end: Alignment.bottomCenter,
                  colors: [
                    Colors.black.withOpacity(0.7),
                    Colors.transparent,
                  ],
                ),
              ),
              padding: const EdgeInsets.all(12),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  // FPS Counter
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                    decoration: BoxDecoration(
                      color: Colors.black.withOpacity(0.6),
                      borderRadius: BorderRadius.circular(20),
                      border: Border.all(color: Colors.green, width: 2),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(Icons.speed, color: Colors.green, size: 16),
                        SizedBox(width: 6),
                        Text(
                          "${_currentFps.toStringAsFixed(1)} FPS",
                          style: TextStyle(
                            color: Colors.white,
                            fontWeight: FontWeight.bold,
                            fontSize: 14,
                          ),
                        ),
                      ],
                    ),
                  ),
                  
                  // Detection count badge
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                    decoration: BoxDecoration(
                      color: Colors.black.withOpacity(0.6),
                      borderRadius: BorderRadius.circular(20),
                      border: Border.all(
                        color: _detections.isEmpty ? Colors.grey : Colors.orange,
                        width: 2,
                      ),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          Icons.remove_red_eye,
                          color: _detections.isEmpty ? Colors.grey : Colors.orange,
                          size: 16,
                        ),
                        SizedBox(width: 6),
                        Text(
                          "${_detections.length} detected",
                          style: TextStyle(
                            color: Colors.white,
                            fontWeight: FontWeight.bold,
                            fontSize: 14,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
          
          // Detection list panel (slides from right)
          if (_showDetectionList)
            Positioned(
              top: 60,
              right: 0,
              bottom: 0,
              width: MediaQuery.of(context).size.width * 0.75,
              child: Container(
                decoration: BoxDecoration(
                  color: Colors.black.withOpacity(0.85),
                  borderRadius: BorderRadius.only(
                    topLeft: Radius.circular(20),
                    bottomLeft: Radius.circular(20),
                  ),
                  boxShadow: [
                    BoxShadow(
                      color: Colors.black.withOpacity(0.5),
                      blurRadius: 10,
                      offset: Offset(-2, 0),
                    ),
                  ],
                ),
                child: Column(
                  children: [
                    // Panel header
                    Container(
                      padding: const EdgeInsets.all(16),
                      decoration: BoxDecoration(
                        border: Border(
                          bottom: BorderSide(color: Colors.white24, width: 1),
                        ),
                      ),
                      child: Row(
                        children: [
                          Icon(Icons.assessment, color: Colors.green, size: 24),
                          SizedBox(width: 12),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  "Detections",
                                  style: TextStyle(
                                    color: Colors.white,
                                    fontSize: 18,
                                    fontWeight: FontWeight.bold,
                                  ),
                                ),
                                Text(
                                  "Total: $_totalDetections",
                                  style: TextStyle(
                                    color: Colors.white70,
                                    fontSize: 12,
                                  ),
                                ),
                              ],
                            ),
                          ),
                          IconButton(
                            icon: Icon(Icons.close, color: Colors.white),
                            onPressed: () {
                              setState(() {
                                _showDetectionList = false;
                              });
                            },
                          ),
                        ],
                      ),
                    ),
                    
                    // Detection list
                    Expanded(
                      child: _detections.isEmpty
                          ? Center(
                              child: Column(
                                mainAxisAlignment: MainAxisAlignment.center,
                                children: [
                                  Icon(
                                    Icons.search_off,
                                    size: 64,
                                    color: Colors.white24,
                                  ),
                                  SizedBox(height: 16),
                                  Text(
                                    "No objects detected",
                                    style: TextStyle(
                                      color: Colors.white54,
                                      fontSize: 16,
                                    ),
                                  ),
                                ],
                              ),
                            )
                          : ListView.builder(
                              padding: const EdgeInsets.all(8),
                              itemCount: _detections.length,
                              itemBuilder: (context, index) {
                                final detection = _detections[index];
                                return Card(
                                  color: Colors.white.withOpacity(0.1),
                                  margin: const EdgeInsets.symmetric(
                                    horizontal: 8,
                                    vertical: 4,
                                  ),
                                  child: ListTile(
                                    leading: Container(
                                      width: 48,
                                      height: 48,
                                      decoration: BoxDecoration(
                                        color: Colors.green.withOpacity(0.2),
                                        borderRadius: BorderRadius.circular(8),
                                        border: Border.all(
                                          color: Colors.green,
                                          width: 2,
                                        ),
                                      ),
                                      child: Center(
                                        child: Text(
                                          "${index + 1}",
                                          style: TextStyle(
                                            color: Colors.green,
                                            fontWeight: FontWeight.bold,
                                            fontSize: 18,
                                          ),
                                        ),
                                      ),
                                    ),
                                    title: Text(
                                      detection.className,
                                      style: TextStyle(
                                        color: Colors.white,
                                        fontWeight: FontWeight.bold,
                                        fontSize: 16,
                                      ),
                                    ),
                                    subtitle: Column(
                                      crossAxisAlignment: CrossAxisAlignment.start,
                                      children: [
                                        SizedBox(height: 4),
                                        // Confidence bar
                                        Row(
                                          children: [
                                            Text(
                                              "Confidence: ",
                                              style: TextStyle(
                                                color: Colors.white70,
                                                fontSize: 12,
                                              ),
                                            ),
                                            Text(
                                              "${(detection.confidence * 100).toStringAsFixed(1)}%",
                                              style: TextStyle(
                                                color: Colors.green,
                                                fontWeight: FontWeight.bold,
                                                fontSize: 12,
                                              ),
                                            ),
                                          ],
                                        ),
                                        SizedBox(height: 4),
                                        // Confidence progress bar
                                        ClipRRect(
                                          borderRadius: BorderRadius.circular(4),
                                          child: LinearProgressIndicator(
                                            value: detection.confidence,
                                            backgroundColor: Colors.white24,
                                            valueColor: AlwaysStoppedAnimation<Color>(
                                              Colors.green,
                                            ),
                                            minHeight: 6,
                                          ),
                                        ),
                                      ],
                                    ),
                                    trailing: Icon(
                                      Icons.check_circle,
                                      color: Colors.green,
                                      size: 20,
                                    ),
                                  ),
                                );
                              },
                            ),
                    ),
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }
}