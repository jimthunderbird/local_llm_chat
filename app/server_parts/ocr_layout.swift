import Foundation
import Vision
import AppKit

// Usage: ocr_layout <image>
// Prints a JSON array of {"text": ..., "bbox": [x0,y0,x1,y1]}.
// Bboxes are normalized to 0..1000 with a top-left origin.

guard CommandLine.arguments.count >= 2 else {
    fputs("usage: ocr_layout <image>\n", stderr)
    exit(2)
}
let path = CommandLine.arguments[1]
guard let image = NSImage(contentsOfFile: path),
      let tiff = image.tiffRepresentation,
      let bitmap = NSBitmapImageRep(data: tiff),
      let cgImage = bitmap.cgImage else {
    fputs("cannot read image\n", stderr)
    exit(3)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true
request.recognitionLanguages = ["en-US", "zh-Hans", "zh-Hant"]
if #available(macOS 13.0, *) {
    request.revision = VNRecognizeTextRequestRevision3
}

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
} catch {
    fputs("ocr failed: \(error)\n", stderr)
    exit(4)
}

var rows: [[String: Any]] = []
for observation in request.results ?? [] {
    guard let candidate = observation.topCandidates(1).first else { continue }
    let box = observation.boundingBox
    let x0 = max(0.0, min(1000.0, box.minX * 1000.0))
    let x1 = max(0.0, min(1000.0, box.maxX * 1000.0))
    let y0 = max(0.0, min(1000.0, (1.0 - box.maxY) * 1000.0))
    let y1 = max(0.0, min(1000.0, (1.0 - box.minY) * 1000.0))
    rows.append([
        "text": candidate.string,
        "bbox": [x0, y0, x1, y1],
        "confidence": Double(candidate.confidence),
    ])
}

do {
    let data = try JSONSerialization.data(withJSONObject: rows, options: [])
    if let output = String(data: data, encoding: .utf8) {
        print(output)
    }
} catch {
    fputs("json failed: \(error)\n", stderr)
    exit(5)
}
