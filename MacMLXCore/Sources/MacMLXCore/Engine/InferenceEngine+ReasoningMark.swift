import Foundation

extension InferenceEngine {
    /// `generate(_:)`, with the reasoning a chat template opened made visible
    /// in the text.
    ///
    /// Qwen 3.5, 3.6 and others open the `<think>` block in the prompt, so
    /// the model's text starts inside it with no tag, and a turn cut off
    /// before `</think>` cannot be told from an answer. This puts the
    /// `<think>` in front of the first text when the prompt opened one. A
    /// caller that shows, stores and replays the text as a chat turn uses
    /// this; the HTTP server splits the raw stream itself, and a benchmark
    /// must not time the extra prompt render.
    public nonisolated func generateMarkingReasoning(
        _ request: GenerateRequest
    ) -> AsyncThrowingStream<GenerateChunk, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    var opensThink = await promptOpensThinkBlock(request)
                    // Stopped during the probe: start no generation.
                    try Task.checkCancellation()
                    for try await chunk in generate(request) {
                        var chunk = chunk
                        if opensThink, !chunk.text.isEmpty {
                            chunk = GenerateChunk(
                                text: LeadingThinkBlock.open + chunk.text, finishReason: chunk.finishReason,
                                usage: chunk.usage, toolCalls: chunk.toolCalls,
                                speculativeDecoding: chunk.speculativeDecoding, logprobs: chunk.logprobs)
                            opensThink = false
                        }
                        if case .terminated = continuation.yield(chunk) { break }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
