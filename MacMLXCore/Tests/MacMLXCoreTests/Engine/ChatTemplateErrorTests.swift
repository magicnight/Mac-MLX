import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
import Tokenizers

@testable import MacMLXCore

/// A chat template refuses a request with `raise_exception("…")`. The text is
/// the only thing that says what to change, so it must reach whoever asked.
@Suite("ChatTemplateError", .timeLimit(.minutes(1)))
struct ChatTemplateErrorTests {

    /// Never run: rendering fails before the model is used.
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

    private struct RenderingProcessor: UserInputProcessor {
        let tokenizer: any MLXLMCommon.Tokenizer
        func prepare(input: UserInput) async throws -> LMInput {
            let ids = try tokenizer.applyChatTemplate(
                messages: DefaultMessageGenerator().generate(from: input), tools: input.tools,
                additionalContext: input.additionalContext)
            return LMInput(tokens: MLXArray(ids))
        }
    }

    private func tokenizer(template: String) async throws -> any MLXLMCommon.Tokenizer {
        let directory = try #require(
            Bundle.module.url(
                forResource: "ascii_bytelevel_chat_tokenizer", withExtension: nil, subdirectory: "Fixtures"))
        return TokenizerBridge(
            try await AutoTokenizer.from(modelFolder: directory), chatTemplateOverride: template)
    }

    private func engine(template: String) async throws -> MLXSwiftEngine {
        let directory = URL(fileURLWithPath: "/nonexistent/weightless", isDirectory: true)
        let tokenizer = try await tokenizer(template: template)
        let engine = MLXSwiftEngine(promptCache: PromptCacheConfig(coldEnabled: false))
        await engine.installForTesting(
            container: ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(directory: directory), model: WeightlessModel(),
                processor: RenderingProcessor(tokenizer: tokenizer), tokenizer: tokenizer)),
            model: LocalModel(
                id: "m", displayName: "m", directory: directory, sizeBytes: 0, format: .mlx,
                quantization: nil, parameterCount: nil, architecture: nil))
        return engine
    }

    private let request = GenerateRequest(model: "m", messages: [ChatMessage(role: .user, content: "Hi")])

    private func message(of body: () async throws -> Void) async -> String? {
        do { try await body() } catch { return error.localizedDescription }
        return nil
    }

    private let refusal = "{{ raise_exception('Supported efforts are xhigh, high, low and off.') }}"

    @Test
    func generationReportsWhatTheTemplateSaid() async throws {
        let engine = try await engine(template: refusal)
        let message = await message { for try await _ in engine.generate(request) {} }
        #expect(
            message == "Could not build the prompt: the model's chat template raised an error: "
                + "Supported efforts are xhigh, high, low and off.")
    }

    @Test
    func countingTokensReportsWhatTheTemplateSaid() async throws {
        let engine = try await engine(template: refusal)
        let message = await message { _ = try await engine.countPromptTokens(request) }
        #expect(message?.contains("Supported efforts are xhigh, high, low and off.") == true)
    }

    @Test
    func aRaiseWithoutAMessageStillNamesTheTemplate() async throws {
        let engine = try await engine(template: "{{ raise_exception() }}")
        let message = await message { for try await _ in engine.generate(request) {} }
        #expect(message == "Could not build the prompt: the model's chat template raised an error without a message.")
    }

    /// Any other failure to render is about the prompt too: the model is
    /// loaded.
    @Test
    func anotherRenderingErrorIsNotCalledALoadFailure() async throws {
        let engine = try await engine(template: "{{ messages | no_such_filter }}")
        let message = await message { for try await _ in engine.generate(request) {} }
        #expect(message?.hasPrefix("Could not build the prompt: ") == true)
        #expect(message?.contains("no_such_filter") == true)
    }

    /// A base model often ships no chat template. Its messages are then sent
    /// as plain text, which both prompt paths do on this one error.
    @Test
    func aModelWithoutATemplateGetsAPlainTextPrompt() async throws {
        let fixture = try #require(
            Bundle.module.url(
                forResource: "ascii_bytelevel_chat_tokenizer", withExtension: nil, subdirectory: "Fixtures"))
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-no-template-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.copyItem(at: fixture, to: directory)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = directory.appendingPathComponent("tokenizer_config.json")
        var fields = try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: config)) as? [String: Any])
        fields["chat_template"] = nil
        try JSONSerialization.data(withJSONObject: fields).write(to: config)
        let tokenizer = try await HuggingFaceTokenizerLoader().load(from: directory)

        #expect(throws: MLXLMCommon.TokenizerError.missingChatTemplate) {
            try tokenizer.applyChatTemplate(messages: [["role": "user", "content": "Hi"]])
        }

        let admission = BatchAdmissionProcessor(
            tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator())
        let ids = try await admission.prepare(UserInput(chat: [.system("Be brief."), .user("Hi")]))
        #expect(tokenizer.decode(tokenIds: ids, skipSpecialTokens: true) == "Be brief.\n\nHi")
    }
}
