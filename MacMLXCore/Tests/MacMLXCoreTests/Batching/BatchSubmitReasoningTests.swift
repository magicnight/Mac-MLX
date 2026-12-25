import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MacMLXCore

/// What a batched stream begins with when the chat template opened the
/// `<think>` block in the prompt (DeepSeek-R1 distills and Qwen3-Thinking are
/// Qwen2, Llama and Qwen3 architectures, which batch). Without the tag the
/// server takes the reasoning for the answer.
///
/// No model: admission renders with a scripted tokenizer, and with no
/// container to decode in, the drive loop ends the admitted row with
/// `BatchServingUnavailableError`.
@Suite("BatchSubmitReasoning", .timeLimit(.minutes(1)))
struct BatchSubmitReasoningTests {

    /// Never run: `loadedModel` needs a container to stand next to.
    private final class WeightlessModel: Module, LanguageModel {
        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult { fatalError("never run") }
        func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
            fatalError("never run")
        }
        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { fatalError("never run") }
        func newCache(parameters: GenerateParameters?) throws -> [KVCache] { fatalError("never run") }
        func cacheStatus(parameters: GenerateParameters?) throws -> KVCacheStatus { fatalError("never run") }
    }

    private struct NoInputProcessor: UserInputProcessor {
        func prepare(input: UserInput) async throws -> LMInput { fatalError("never run") }
    }

    /// Renders every conversation to `prompt`, one token per character.
    private struct CharacterTokenizer: Tokenizer {
        let prompt: String
        let bosToken: String? = nil
        let eosToken: String? = nil
        let unknownToken: String? = nil
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) } }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            String(String.UnicodeScalarView(tokenIds.compactMap { UnicodeScalar($0) }))
        }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }
        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { encode(text: prompt, addSpecialTokens: false) }
    }

    /// The text of a batched stream before the row is ended.
    private func streamedText(prompt: String) async throws -> String {
        let engine = MLXSwiftEngine(promptCache: PromptCacheConfig(coldEnabled: false))
        let tokenizer = CharacterTokenizer(prompt: prompt)
        await engine.installForTesting(
            container: ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(
                    directory: URL(fileURLWithPath: "/nonexistent/weightless", isDirectory: true)),
                model: WeightlessModel(), processor: NoInputProcessor(), tokenizer: tokenizer)),
            model: LocalModel(
                id: "m", displayName: "m",
                directory: URL(fileURLWithPath: "/nonexistent/weightless", isDirectory: true),
                sizeBytes: 0, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil))
        await engine.admitForTesting(with: BatchAdmissionProcessor(
            tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator()))
        // Another submission under way: a lone request is left to the
        // single-stream path.
        await engine.batchCoordinator.enterSubmission()

        let stream = try #require(await engine.submit(GenerateRequest(
            model: "m", messages: [ChatMessage(role: .user, content: "Hi")])))
        var text = ""
        await #expect(throws: BatchServingUnavailableError.self) {
            for try await chunk in stream { text += chunk.text }
        }
        return text
    }

    @Test
    func aPromptThatOpensTheBlockStartsTheStreamWithTheTag() async throws {
        #expect(try await streamedText(prompt: "user: Hi\nassistant: <think>\n") == "<think>")
    }

    @Test
    func aPromptThatDoesNotLeavesTheStreamAlone() async throws {
        #expect(try await streamedText(prompt: "user: Hi\nassistant: <think>\n\n</think>\n\n") == "")
        #expect(try await streamedText(prompt: "user: what is <think>?\nassistant: ") == "")
    }

    /// The tag is found in the tail of a prompt longer than the part decoded.
    @Test
    func aLongPromptIsReadAtItsEnd() async throws {
        let long = String(repeating: "x", count: 10_000)
        #expect(try await streamedText(prompt: "\(long)<think>\n") == "<think>")
        #expect(try await streamedText(prompt: "<think>\n\(long)") == "")
    }
}

extension MLXSwiftEngine {
    /// Take requests for the installed model on the batched path, rendering
    /// their prompts with `processor`.
    fileprivate func admitForTesting(with processor: BatchAdmissionProcessor) {
        batchAdmissionProcessor = processor
        batchServingCoverage = true
    }
}
