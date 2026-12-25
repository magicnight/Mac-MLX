import Foundation

extension String {
    /// This text as the inside of a JSON string literal, without the quotes
    /// around it, for a frame that is written by hand.
    var jsonEscaped: String {
        // Encoding a string cannot fail; the fallback keeps the frame valid.
        guard let data = try? JSONEncoder().encode(self) else { return "" }
        return String(decoding: data.dropFirst().dropLast(), as: UTF8.self)
    }
}
