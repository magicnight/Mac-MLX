import Foundation
import Hummingbird
import os

/// The temp files one HTTP request's base64 images were decoded into.
///
/// The engine reads an image from disk, so each inline image of a request is
/// written to a temp file first. Agent clients replay their whole history on
/// every turn, so a file that outlived its request would be written again,
/// and kept again, each turn. This type owns those files: every decoder
/// writes through it, and the files go when the request is over.
///
/// A request is over when its response body has been written, or failed to
/// write, or was dropped unwritten; `HummingbirdServer.withRequestImageFiles`
/// ties the files to that. Releasing the last reference removes them too, so
/// a path that never reaches a response body cannot leak.
final class RequestImageFiles: Sendable {
    /// Decoded image files are named `<prefix><uuid>.<ext>` in the temp
    /// directory.
    static let filenamePrefix = "macmlx-http-img-"

    private let urls = OSAllocatedUnfairLock(initialState: [URL]())

    init() {}

    deinit { removeAll() }

    /// Writes `bytes` to a new temp file this request owns. Returns nil when
    /// the file cannot be written.
    func write(_ bytes: Data, pathExtension: String) -> URL? {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(Self.filenamePrefix)\(UUID().uuidString).\(pathExtension)")
        do {
            try bytes.write(to: url)
        } catch {
            // A write that ran out of space can leave part of the file.
            try? FileManager.default.removeItem(at: url)
            return nil
        }
        urls.withLock { $0.append(url) }
        return url
    }

    /// Whether no file is owned now.
    var isEmpty: Bool { urls.withLock { $0.isEmpty } }

    /// Removes every file written so far. Safe to call more than once.
    func removeAll() {
        let owned = urls.withLock { urls -> [URL] in
            defer { urls.removeAll() }
            return urls
        }
        for url in owned {
            try? FileManager.default.removeItem(at: url)
        }
    }
}

extension HummingbirdServer {
    /// Runs a route handler that may decode request images, and removes the
    /// files it decoded once the request is over.
    ///
    /// A streaming handler returns before it generates: the engine reads the
    /// images while the response body is being written. So the files are kept
    /// until the body has been written or has failed, which covers a
    /// non-streaming reply, a finished stream, an engine error, a stall and a
    /// client that went away. If the handler throws, or the response is
    /// dropped without its body being written, the last reference to `files`
    /// goes with it and the files with that.
    ///
    /// A request that decoded no image gets its response back untouched.
    /// Decoding is over by the time the handler returns, so nothing can be
    /// written later.
    static func withRequestImageFiles(
        _ handle: (RequestImageFiles) async throws -> Response
    ) async rethrows -> Response {
        let files = RequestImageFiles()
        var response = try await handle(files)
        if files.isEmpty { return response }
        let body = response.body
        response.body = ResponseBody(contentLength: body.contentLength) { writer in
            defer { files.removeAll() }
            try await body.write(writer)
        }
        return response
    }
}
