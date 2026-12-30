// Audio tokens -> 24 kHz float samples, with the speech decoder that macOS ships.
// usage: afm-detok <detokenizer asset dir> <locale> <voice> <tokens.txt> <out.f32>
import Foundation
import SpeechEngine

func fail(_ s: String) -> Never { FileHandle.standardError.write(Data(("error: " + s + "\n").utf8)); exit(1) }

let a = CommandLine.arguments
if a.count != 6 { fail("usage: afm-detok <asset dir> <locale> <voice> <tokens.txt> <out.f32>") }
let map = try PropertyListSerialization.propertyList(
    from: Data(contentsOf: URL(fileURLWithPath: a[1] + "/VoiceEmbeddingMapping_\(a[2]).plist")), format: nil) as? [String: [Double]]
guard let voice = map?[a[3]] else { fail("no voice \(a[3]) for \(a[2])") }

var config = AudioDetokenizerConfiguration(assetURL: URL(fileURLWithPath: a[1]))
config.speakerEmbeddings = voice.map { Float($0) }
let core = try AudioDetokenizerCore(config)
try core.prewarm()

var out: [Float] = []
for t in try String(contentsOfFile: a[4], encoding: .utf8).split(whereSeparator: { $0.isWhitespace }) {
    guard let id = Int32(t) else { fail("bad token \(t)") }
    out += try core.decode(token: id)
}
out += try core.flush()
try out.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: a[5])) }
