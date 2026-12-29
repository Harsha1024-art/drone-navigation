// Raw RGBA frames on stdin to an H.264 MP4: encode_video WIDTH HEIGHT FPS OUT.mp4 [BITS_PER_SECOND]
import AVFoundation
import Foundation
let a = CommandLine.arguments, w = Int(a[1])!, h = Int(a[2])!, fps = Int32(a[3])!
let writer = try! AVAssetWriter(outputURL: URL(fileURLWithPath: a[4]), fileType: .mp4)
let input = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h, AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: a.count > 5 ? Int(a[5])! : 5_000_000]])
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
input.expectsMediaDataInRealTime = false; writer.add(input); writer.startWriting(); writer.startSession(atSourceTime: .zero)
var n: Int64 = 0
while true {
    var data = Data(); while data.count < w*h*4 { let d = FileHandle.standardInput.readData(ofLength: w*h*4-data.count); if d.isEmpty { break }; data.append(d) }
    if data.count < w*h*4 { break }
    while !input.isReadyForMoreMediaData { usleep(1000) }
    var pb: CVPixelBuffer?; CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pb); CVPixelBufferLockBaseAddress(pb!, [])
    let base = CVPixelBufferGetBaseAddress(pb!)!, stride = CVPixelBufferGetBytesPerRow(pb!)
    data.withUnsafeBytes { p in for y in 0..<h { memcpy(base+y*stride, p.baseAddress!+y*w*4, w*4) } }
    CVPixelBufferUnlockBaseAddress(pb!, []); adaptor.append(pb!, withPresentationTime: CMTime(value: n, timescale: fps)); n += 1
}
input.markAsFinished(); let done = DispatchSemaphore(value: 0); writer.finishWriting { done.signal() }; done.wait()
guard writer.status == .completed else { print(writer.error!); exit(1) }
print("wrote \(n) frames")
