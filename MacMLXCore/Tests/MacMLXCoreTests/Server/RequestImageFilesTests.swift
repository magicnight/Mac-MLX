import Foundation
import Hummingbird
import Testing
@testable import MacMLXCore

/// `RequestImageFiles` on its own: what it writes, when the files go, and how
/// `withRequestImageFiles` ties them to a response.
@Suite("RequestImageFiles")
struct RequestImageFilesTests {

    private struct HandlerFailure: Error {}

    private func exists(_ url: URL) -> Bool {
        FileManager.default.fileExists(atPath: url.path)
    }

    @Test
    func writesIntoTheTempDirectoryUnderThePrefix() throws {
        let files = RequestImageFiles()
        let bytes = Data([1, 2, 3])
        let url = try #require(files.write(bytes, pathExtension: "png"))
        #expect(url.deletingLastPathComponent().standardizedFileURL
            == FileManager.default.temporaryDirectory.standardizedFileURL)
        #expect(url.lastPathComponent.hasPrefix("macmlx-http-img-"))
        #expect(url.pathExtension == "png")
        #expect(try Data(contentsOf: url) == bytes)
    }

    @Test
    func removeAllRemovesEveryFileAndCanRepeat() throws {
        let files = RequestImageFiles()
        let first = try #require(files.write(Data([1]), pathExtension: "png"))
        let second = try #require(files.write(Data([2]), pathExtension: "jpg"))
        files.removeAll()
        #expect(!exists(first))
        #expect(!exists(second))
        files.removeAll()
        // A file written after a removal is still owned.
        let third = try #require(files.write(Data([3]), pathExtension: "png"))
        files.removeAll()
        #expect(!exists(third))
    }

    @Test
    func releasingTheLastReferenceRemovesTheFiles() throws {
        var files: RequestImageFiles? = RequestImageFiles()
        let url = try #require(files?.write(Data([1]), pathExtension: "png"))
        #expect(exists(url))
        files = nil
        #expect(!exists(url))
    }

    @Test
    func aHandlerThatThrowsLeavesNoFiles() async throws {
        let written = LockedBox<URL?>(nil)
        await #expect(throws: HandlerFailure.self) {
            _ = try await HummingbirdServer.withRequestImageFiles { files in
                written.value = files.write(Data([1]), pathExtension: "png")
                throw HandlerFailure()
            }
        }
        let url = try #require(written.value)
        #expect(!exists(url))
    }

    /// The files outlive the handler, because a streaming handler returns
    /// before the engine has read them, and go once the body is written.
    @Test
    func filesLastUntilTheResponseBodyIsWritten() async throws {
        let written = LockedBox<URL?>(nil)
        let seenWhileWriting = LockedBox<Bool?>(nil)
        let response = try await HummingbirdServer.withRequestImageFiles { files in
            let url = files.write(Data([1]), pathExtension: "png")
            written.value = url
            return Response(status: .ok, body: ResponseBody { writer in
                seenWhileWriting.value = url.map { FileManager.default.fileExists(atPath: $0.path) }
                try await writer.finish(nil)
            })
        }
        let url = try #require(written.value)
        #expect(exists(url), "the handler has returned, the body has not been written")
        try await response.body.write(DiscardingWriter())
        #expect(seenWhileWriting.value == true)
        #expect(!exists(url))
    }

    @Test
    func aBodyThatFailsToWriteLeavesNoFiles() async throws {
        let written = LockedBox<URL?>(nil)
        let response = try await HummingbirdServer.withRequestImageFiles { files in
            written.value = files.write(Data([1]), pathExtension: "png")
            return Response(status: .ok, body: ResponseBody { _ in throw HandlerFailure() })
        }
        await #expect(throws: HandlerFailure.self) {
            try await response.body.write(DiscardingWriter())
        }
        #expect(!exists(try #require(written.value)))
    }

    /// A response dropped before its body is written, as when the connection
    /// is already gone.
    @Test
    func aResponseDroppedUnwrittenLeavesNoFiles() async throws {
        let written = LockedBox<URL?>(nil)
        var response: Response? = try await HummingbirdServer.withRequestImageFiles { files in
            written.value = files.write(Data([1]), pathExtension: "png")
            return Response(status: .ok, body: ResponseBody { writer in try await writer.finish(nil) })
        }
        let url = try #require(written.value)
        #expect(exists(url))
        #expect(response != nil)
        response = nil
        #expect(!exists(url))
    }

    @Test
    func theWrappedBodyKeepsItsContentLength() async throws {
        let response = try await HummingbirdServer.withRequestImageFiles { files in
            _ = files.write(Data([1]), pathExtension: "png")
            return Response(status: .ok, body: ResponseBody(byteBuffer: ByteBuffer(string: "hello")))
        }
        #expect(response.body.contentLength == 5)
    }

    @Test
    func aWriteThatFailsReturnsNilAndLeavesNothing() {
        let files = RequestImageFiles()
        // No such directory under the temp directory, so the write fails.
        let missing = "\(UUID().uuidString)/x"
        #expect(files.write(Data([1]), pathExtension: missing) == nil)
        #expect(files.isEmpty)
    }
}

private struct DiscardingWriter: ResponseBodyWriter {
    mutating func write(_ buffer: ByteBuffer) async throws {}
    consuming func finish(_ trailingHeaders: HTTPFields?) async throws {}
}

/// A value the handler closure can set and the test can read afterwards.
private final class LockedBox<Value: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Value
    init(_ value: Value) { stored = value }
    var value: Value {
        get { lock.withLock { stored } }
        set { lock.withLock { stored = newValue } }
    }
}
