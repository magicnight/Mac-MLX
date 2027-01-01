/// The contract every inference engine implementation must satisfy.
///
/// Implementations are `actor` types — concurrent calls into a single engine
/// are serialised by the actor. Coordination across multiple engines is the
/// responsibility of `EngineCoordinator` (added in Stage 3).
public protocol InferenceEngine: Actor {
    /// Stable identifier for this engine implementation.
    var engineID: EngineID { get }

    /// Current lifecycle state.
    var status: EngineStatus { get }

    /// The model currently in memory, if any.
    var loadedModel: LocalModel? { get }

    /// Version string of the underlying engine library (e.g. mlx-swift-lm tag).
    var version: String { get }

    /// Bring a model into memory. Replaces any previously loaded model.
    func load(_ model: LocalModel) async throws

    /// Throws what `load(_:)` would throw without trying, when the engine
    /// can tell: today, that the model's weights cannot fit this machine.
    /// Changes nothing. A caller that releases the resident model before
    /// loading the next one (the server's cold swap) asks first, so a
    /// refusal leaves the resident model in place.
    func checkCanLoad(_ model: LocalModel) async throws

    /// Apply a LoRA adapter to the currently-loaded model (v0.5+).
    ///
    /// Called after `load(_:)` to layer adapter weights on top of the
    /// base model. The protocol-extension default is a no-op so engines
    /// that don't support adapters (test stubs, future CPU/Python
    /// engines) compile unchanged. The MLX engine routes through
    /// `LoRAContainer.from(directory:)` + `LanguageModel.load(adapter:)`,
    /// auto-converting PEFT-format adapters via
    /// `LoRAAdapterConverter` when needed. It does nothing while the model is
    /// in use: each request names its adapter (`GenerateRequest.adapters`) and
    /// waits for it if need be.
    func applyAdapter(_ adapter: LocalAdapter) async throws

    /// Release the loaded model (and any caches) from memory.
    func unload() async throws

    /// Stream tokens for a generation request.
    ///
    /// The stream finishes naturally on `.stop`, on `.length` when `maxTokens`
    /// is reached, or with an error on engine failure.
    ///
    /// Declared `nonisolated` so callers (including @MainActor SwiftUI views)
    /// can invoke it without awaiting the actor's executor; implementations
    /// must not touch actor-isolated state in this method's synchronous body
    /// (use a `Task` inside the stream's continuation if you need to).
    nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error>

    /// Synchronously confirm the engine is responsive.
    func healthCheck() async -> Bool

    /// Whether applying the chat template to this request opens a
    /// `<think>` reasoning block the model will continue — qwen3's
    /// template injects `<think>` into the prompt, so the first generated
    /// token is reasoning with no opening tag in the output stream.
    /// Streaming callers seed `ReasoningStreamSplitter` with this to
    /// classify that first token correctly. Default false.
    func promptOpensThinkBlock(_ request: GenerateRequest) async -> Bool

    /// How many tokens the prompt `request` renders to — the chat template
    /// applied exactly as `generate` applies it, tools and images included,
    /// so the count equals the prompt length a cold-cache generation of the
    /// same request reports (`TokenUsage.promptTokens`). Serves Anthropic's
    /// `POST /v1/messages/count_tokens`. The default throws
    /// `EngineError.tokenCountingUnsupported`.
    func countPromptTokens(_ request: GenerateRequest) async throws -> Int
}

extension InferenceEngine {
    /// Default for engines with nothing to check before a load.
    public func checkCanLoad(_ model: LocalModel) async throws {}

    /// Default no-op for engines that don't yet support LoRA adapters
    /// (test stubs, future CPU/Python engines, …). Throws nothing,
    /// silently leaves the model unchanged.
    public func applyAdapter(_ adapter: LocalAdapter) async throws {
        // intentional no-op
    }

    /// Default for engines that can't inspect the rendered prompt (test
    /// stubs, future CPU/Python engines): assume no open think block. The
    /// MLX engine overrides this by applying the chat template.
    public func promptOpensThinkBlock(_ request: GenerateRequest) async -> Bool {
        false
    }

    /// Default for engines that can't render the prompt (test stubs, future
    /// CPU/Python engines): counting is unsupported. The MLX engine overrides
    /// this by applying the chat template.
    public func countPromptTokens(_ request: GenerateRequest) async throws -> Int {
        throw EngineError.tokenCountingUnsupported
    }
}
