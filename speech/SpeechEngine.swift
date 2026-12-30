// Declarations only, for linking: the installed macOS framework provides the implementation at run time.
import Foundation
public struct AudioDetokenizerConfiguration {
    public init(assetURL: URL) { fatalError() }
    public var speakerEmbeddings: [Float]? { get { fatalError() } set { } }
}
public class AudioDetokenizerCore {
    public init(_ c: AudioDetokenizerConfiguration) throws { fatalError() }
    public func prewarm() throws { fatalError() }
    public func decode(token: Int32) throws -> [Float] { fatalError() }
    public func flush() throws -> [Float] { fatalError() }
}
