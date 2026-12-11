// Copyright © 2026 macMLX. English comments only.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
import os

@testable import MacMLXCore

/// The engine side of ``FullPathVLM``, on a tiny random model behind a
/// processor shaped like the VLM ones (`[1, N]` tokens and a mask, an image
/// when the request has one) and a model wrapper that records what each
/// `prepare` is handed:
/// - a text prompt is flattened before the cache hit and the history
///   boundary slice it (without that, the hit slices away the whole prompt);
/// - every iterator on a warm cache starts from the family's state, so a
///   Qwen3.5 continuation finds its rope delta (the stock, constrained and
///   boundary iterators all start one);
/// - a request with an image reuses the cache only up to its first media
///   block, never leaves an entry or a boundary snapshot behind, and never
///   speculates.
@Suite(
    "MLXSwiftEngine full-path VLM input",
    .serialized, .enabled(if: mlxMetallibIsAvailable, "needs the MLX Metal library"))
@MLXTestActor
struct FullPathVLMEngineTests {

    private static let noColdTier = PromptCacheConfig(coldEnabled: false)

    private struct Collected {
        var text = ""
        var promptTokens: Int?
        var cachedPromptTokens: Int?
    }

    private func collect(_ engine: MLXSwiftEngine, _ request: GenerateRequest) async throws -> Collected {
        var out = Collected()
        for try await chunk in engine.generate(request) {
            out.text += chunk.text
            if let usage = chunk.usage {
                out.promptTokens = usage.promptTokens
                out.cachedPromptTokens = usage.cachedPromptTokens
            }
        }
        return out
    }

    private static let model = LocalModel(
        id: "tiny-vlm", displayName: "tiny-vlm",
        directory: URL(fileURLWithPath: "/nonexistent/tiny-vlm", isDirectory: true),
        sizeBytes: 0, format: .mlxVLM, quantization: nil, parameterCount: nil, architecture: nil)

    private func container(_ model: any LanguageModel) -> ModelContainer {
        ModelContainer(
            context: ModelContext(
                configuration: ModelConfiguration(directory: Self.model.directory),
                model: model,
                processor: BatchShapedProcessor(),
                tokenizer: LetterTokenizer()))
    }

    private func engine(
        family: FullPathVLM.Family, recorder: PrepareRecorder = PrepareRecorder(), withDraft: Bool = false,
        reusesPrefixBeforeMedia: Bool = true, quantizable: Bool = false,
        allocatesQuantizedCache: Bool = false
    ) async throws -> MLXSwiftEngine {
        let target = RecordingModel(
            quantizable ? try TinyRandomLanguageModel.qwen3(headDim: 32) : try TinyRandomLanguageModel.qwen3.make(),
            recorder: recorder, allocatesQuantizedCache: allocatesQuantizedCache)
        let draft = withDraft ? container(try TinyRandomLanguageModel.qwen3.make()) : nil
        let engine = MLXSwiftEngine(promptCache: Self.noColdTier)
        await engine.installForTesting(
            container: container(target), draft: draft, model: Self.model,
            fullPath: FullPathVLM(
                family: family, mediaTokenIDs: BatchShapedProcessor.mediaTokenIDs,
                reusesPrefixBeforeMedia: reusesPrefixBeforeMedia))
        return engine
    }

    /// `imageAt` puts a media block in that message. `pixels: false` leaves
    /// the block's ids in a text prompt with no image attached, the same ids
    /// an image request would have.
    private func request(
        turns: Int, imageAt: Int? = nil, pixels: Bool = true, logprobs: Bool = false, draft: Bool = false,
        kvBits: Int? = nil, quantizedKVStart: Int? = nil
    ) -> GenerateRequest {
        let picture = ImageAttachment(fileURL: URL(fileURLWithPath: "/nonexistent/cat.png"), mimeType: "image/png")
        let messages = (0..<turns).map {
            ChatMessage(
                role: $0.isMultiple(of: 2) ? .user : .assistant,
                content: ($0 == imageAt ? BatchShapedProcessor.imageMarker : "") + "turn \($0)",
                images: $0 == imageAt && pixels ? [picture] : [])
        }
        var parameters = GenerationParameters(temperature: 0, topP: 1.0, maxTokens: 3, stream: true)
        parameters.logprobs = logprobs
        parameters.kvBits = kvBits
        parameters.quantizedKVStart = quantizedKVStart
        var request = GenerateRequest(model: "tiny-vlm", messages: messages, parameters: parameters)
        // `installForTesting` names the draft it holds `<model>-draft`, so
        // this keeps it rather than loading one.
        if draft { request.draftModelID = "tiny-vlm-draft" }
        return request
    }

    // MARK: kv_bits and the prompt cache

    /// mlx-swift-lm 3.33.0 quantizes by replacing the iterator's
    /// `KVCacheSimple` layers after prefill; the engine's own array keeps
    /// them as they were, a full-precision snapshot of the prompt, and that
    /// is what the turn stores: fewer positions than the whole turn, none of
    /// them quantized.
    @Test
    func aKVBitsTurnStoresTheFullPrecisionPositionsItsCacheKept() async throws {
        let engine = try await engine(family: .gemma4, quantizable: true)
        let out = try await collect(engine, request(turns: 1, kvBits: 4))
        let record = try #require(await engine.lastPromptCacheRecord)
        #expect(record.recorded)
        let prompt = try #require(out.promptTokens)
        #expect(record.tokenCount > 0)
        #expect(record.tokenCount == prompt, "the layers were replaced at the end of the prompt")
        let next = try await collect(engine, request(turns: 3, kvBits: 4))
        #expect(next.cachedPromptTokens ?? 0 > 0, "the next kv_bits turn reuses it")
    }

    /// A hit hands the iterator a full-precision prefix, it prefills the
    /// rest at full precision and quantizes after, which is what a cold
    /// kv_bits run does over the whole prompt.
    @Test
    func aKVBitsTurnOnAHitAnswersAsItDoesCold() async throws {
        let warm = try await engine(family: .gemma4, quantizable: true)
        _ = try await collect(warm, request(turns: 1, kvBits: 4))
        let hit = try await collect(warm, request(turns: 3, kvBits: 4))
        #expect(hit.cachedPromptTokens ?? 0 > 0)
        let cold = try await engine(family: .gemma4, quantizable: true)
        let reference = try await collect(cold, request(turns: 3, kvBits: 4))
        #expect(reference.cachedPromptTokens ?? 0 == 0)
        #expect(hit.text == reference.text)
    }

    /// Entries are full precision whatever stored them, so a plain turn
    /// reuses what a kv_bits turn left and answers as it does cold.
    @Test
    func aPlainTurnReusesWhatAKVBitsTurnStored() async throws {
        let warm = try await engine(family: .gemma4, quantizable: true)
        _ = try await collect(warm, request(turns: 1, kvBits: 4))
        let plain = try await collect(warm, request(turns: 3))
        #expect(plain.cachedPromptTokens ?? 0 > 0)
        let cold = try await engine(family: .gemma4, quantizable: true)
        #expect(plain.text == (try await collect(cold, request(turns: 3))).text)
    }

    /// A model that allocates a quantized cache for `kvBits` (FalconH1 and
    /// LFM2 in 3.33.0) is handed a full-precision one: the engine allocates
    /// without the quantization fields and the iterator quantizes after
    /// prefill. Otherwise its history-boundary snapshot would store
    /// quantized layers, and a plain request would generate on them.
    @Test
    func aModelThatAllocatesAQuantizedCacheStillStoresFullPrecision() async throws {
        let recorder = PrepareRecorder()
        let engine = try await engine(
            family: .gemma4, recorder: recorder, quantizable: true, allocatesQuantizedCache: true)
        await engine.setForcedHistoryBoundary(BatchShapedProcessor.tokenCount(messages: 1))
        _ = try await collect(engine, request(turns: 3, kvBits: 4))
        await engine.setForcedHistoryBoundary(nil)
        let record = try #require(await engine.lastPromptCacheRecord)
        #expect(record.recorded)
        let plain = try await collect(engine, request(turns: 5))
        #expect(plain.cachedPromptTokens ?? 0 > 0)
        let quantizedCalls = recorder.calls.filter(\.quantized)
        #expect(quantizedCalls.isEmpty, "\(recorder.calls)")
    }

    /// With `quantized_kv_start` past the whole turn nothing is quantized,
    /// and the turn stores what a plain turn stores.
    @Test
    func aKVBitsTurnThatQuantizedNothingStoresTheWholeTurn() async throws {
        let engine = try await engine(family: .gemma4, quantizable: true)
        _ = try await collect(engine, request(turns: 1, kvBits: 4, quantizedKVStart: 10_000))
        let quantizing = try #require(await engine.lastPromptCacheRecord)
        let plainEngine = try await self.engine(family: .gemma4, quantizable: true)
        _ = try await collect(plainEngine, request(turns: 1))
        let plain = try #require(await plainEngine.lastPromptCacheRecord)
        #expect(quantizing.recorded)
        #expect(quantizing.tokenCount == plain.tokenCount)
    }

    // MARK: Text prompts

    @Test(arguments: FullPathVLM.Family.allCases)
    func aLongerPromptHitsTheCacheItsPrefixLeft(_ family: FullPathVLM.Family) async throws {
        let engine = try await engine(family: family)
        let first = try await collect(engine, request(turns: 1))
        #expect(first.promptTokens == BatchShapedProcessor.tokenCount(messages: 1))
        #expect(first.cachedPromptTokens ?? 0 == 0)

        let second = try await collect(engine, request(turns: 3))
        #expect(second.promptTokens == BatchShapedProcessor.tokenCount(messages: 3), "usage counts the whole prompt")
        let reused = try #require(second.cachedPromptTokens)
        #expect(reused >= BatchShapedProcessor.tokenCount(messages: 1), "the first prompt's tokens are served from the cache")
        let record = try #require(await engine.lastPromptCacheRecord)
        #expect(record.recorded)
    }

    @Test(arguments: FullPathVLM.Family.allCases)
    func theHistoryBoundarySplitsAFlatPrompt(_ family: FullPathVLM.Family) async throws {
        let engine = try await engine(family: family)
        await engine.setForcedHistoryBoundary(BatchShapedProcessor.tokenCount(messages: 1))
        let out = try await collect(engine, request(turns: 3))
        #expect(out.promptTokens == BatchShapedProcessor.tokenCount(messages: 3), "the boundary prefill is counted")
        #expect(out.text.count == 3)
    }

    /// The stock iterator on a hit, the constrained one (logprobs) on a hit,
    /// and the generation leg after a boundary prefill all start on a warm
    /// cache; each must carry Qwen3.5's delta, and Gemma 4 none.
    @Test(arguments: FullPathVLM.Family.allCases)
    func everyWarmIteratorStartsFromTheFamilysState(_ family: FullPathVLM.Family) async throws {
        let recorder = PrepareRecorder()
        let engine = try await engine(family: family, recorder: recorder)
        _ = try await collect(engine, request(turns: 1))
        _ = try await collect(engine, request(turns: 3))
        _ = try await collect(engine, request(turns: 5, logprobs: true))
        await engine.setForcedHistoryBoundary(BatchShapedProcessor.tokenCount(messages: 6))
        _ = try await collect(engine, request(turns: 7))

        let warm = recorder.calls.filter { $0.cacheOffset > 0 }
        #expect(warm.count >= 4, "a hit, a constrained hit, and the boundary's prefill and generation legs: \(recorder.calls)")
        let wantsDelta = family == .qwen35
        #expect(warm.allSatisfy { $0.hasRopeDelta == wantsDelta }, "\(recorder.calls)")
    }

    // MARK: Prompts with an image

    /// The warm `prepare` gets the remainder in the processor's shape, its
    /// mask sliced with it (Qwen3.5's `getRopeIndex` reads it), the image
    /// still attached, and the family's state.
    @Test(arguments: FullPathVLM.Family.allCases)
    func anImageRequestReusesTheCacheUpToItsFirstBlock(_ family: FullPathVLM.Family) async throws {
        let recorder = PrepareRecorder()
        let engine = try await engine(family: family, recorder: recorder)
        _ = try await collect(engine, request(turns: 3))
        let out = try await collect(engine, request(turns: 3, imageAt: 2))
        let blockStart = BatchShapedProcessor.blockStart(imageAt: 2)
        let total = BatchShapedProcessor.tokenCount(messages: 3, blocks: 1)
        #expect(out.cachedPromptTokens == blockStart)
        #expect(out.promptTokens == total, "usage counts the whole prompt")
        #expect(await engine.lastPromptCacheRecord == nil, "an image request records no entry")

        switch family {
        case .qwen35:
            let warm = try #require(recorder.calls.last)
            #expect(warm.cacheOffset == blockStart)
            #expect(warm.tokensShape == [1, total - blockStart])
            #expect(warm.maskShape == [1, total - blockStart])
            #expect(warm.hasImage)
            #expect(warm.hasRopeDelta)
        case .gemma4:
            // The block with its pixels, then the text after it on its own
            // (``FullPathVLM/mediaPrefillSplit(_:)``).
            let calls = recorder.calls.suffix(2)
            try #require(calls.count == 2)
            let (head, tail) = (calls[calls.startIndex], calls[calls.startIndex + 1])
            let blockEnd = blockStart + BatchShapedProcessor.block.count
            #expect(head.cacheOffset == blockStart)
            #expect(head.tokensShape == [1, blockEnd - blockStart])
            #expect(head.maskShape == [1, blockEnd - blockStart])
            #expect(head.hasImage)
            #expect(tail.cacheOffset == blockEnd)
            #expect(tail.tokensShape == [total - blockEnd])
            #expect(tail.maskShape == nil)
            #expect(!tail.hasImage)
            #expect(!head.hasRopeDelta && !tail.hasRopeDelta)
        }
    }

    /// A cold image request prefills the text before its block on its own,
    /// as text, so its `prepare` with the pixels starts at the block as a
    /// warm one does (``FullPathVLM/textPrefillBeforeMedia(_:)``).
    @Test(arguments: FullPathVLM.Family.allCases)
    func aColdImageRequestPrefillsTheTextBeforeItsBlockOnItsOwn(_ family: FullPathVLM.Family) async throws {
        let recorder = PrepareRecorder()
        let engine = try await engine(family: family, recorder: recorder)
        let out = try await collect(engine, request(turns: 3, imageAt: 2))
        let blockStart = BatchShapedProcessor.blockStart(imageAt: 2)
        let total = BatchShapedProcessor.tokenCount(messages: 3, blocks: 1)
        #expect(out.cachedPromptTokens ?? 0 == 0)
        #expect(out.promptTokens == total)

        let calls = recorder.calls
        let text = try #require(calls.first)
        #expect(text.cacheOffset == 0)
        #expect(text.tokensShape == [blockStart])
        #expect(!text.hasImage)
        let withImage = calls.filter(\.hasImage)
        try #require(withImage.count == 1, "the pixels go over once: \(calls)")
        #expect(withImage[0].cacheOffset == blockStart)
        #expect(withImage[0].maskShape == withImage[0].tokensShape, "the mask is sliced with the tokens")
        let wantsDelta = family == .qwen35
        #expect(calls.allSatisfy { $0.hasRopeDelta == wantsDelta }, "\(calls)")
        switch family {
        case .qwen35:
            #expect(withImage[0].tokensShape == [1, total - blockStart])
        case .gemma4:
            let blockEnd = blockStart + BatchShapedProcessor.block.count
            #expect(withImage[0].tokensShape == [1, blockEnd - blockStart])
            let tail = try #require(calls.last)
            #expect(tail.cacheOffset == blockEnd)
            #expect(tail.tokensShape == [total - blockEnd])
        }
    }

    /// With bidirectional vision attention the history and the block go to
    /// `prepare` together, since a warm start would lose the attention
    /// inside the block.
    @Test
    func aBidirectionalCheckpointPrefillsTheTextBeforeItsBlockWithIt() async throws {
        let recorder = PrepareRecorder()
        let engine = try await engine(family: .gemma4, recorder: recorder, reusesPrefixBeforeMedia: false)
        _ = try await collect(engine, request(turns: 3, imageAt: 2))
        let head = try #require(recorder.calls.first)
        let blockEnd = BatchShapedProcessor.blockStart(imageAt: 2) + BatchShapedProcessor.block.count
        #expect(head.cacheOffset == 0)
        #expect(head.tokensShape == [1, blockEnd])
        #expect(head.hasImage)
    }

    /// An input that ends in its block has no text to split off, Qwen3.5
    /// never splits, and the engine hands the pixels over once.
    @Test
    func anImageAtTheEndPrefillsInOnePiece() async throws {
        let recorder = PrepareRecorder()
        let engine = try await engine(family: .gemma4, recorder: recorder)
        let vlm = FullPathVLM(family: .gemma4, mediaTokenIDs: BatchShapedProcessor.mediaTokenIDs)
        let ids = [1, 2] + BatchShapedProcessor.block
        let endsInBlock = LMInput(
            text: .init(tokens: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count)),
            image: .init(pixels: MLXArray.zeros([1, 3, 2, 2])))
        #expect(vlm.mediaPrefillSplit(endsInBlock) == nil)
        #expect(FullPathVLM(family: .qwen35, mediaTokenIDs: BatchShapedProcessor.mediaTokenIDs)
            .mediaPrefillSplit(LMInput(
                text: .init(tokens: MLXArray((ids + [3]).map(Int32.init)).reshaped(1, ids.count + 1)),
                image: .init(pixels: MLXArray.zeros([1, 3, 2, 2])))) == nil, "Qwen3.5 does not split")
        _ = try await collect(engine, request(turns: 1, imageAt: 0))
        #expect(recorder.calls.filter(\.hasImage).count == 1)
    }

    /// An entry whose ids run on past the block (a text prompt that spelled
    /// out the block's ids) is still reused only up to the block: past it the
    /// KV depends on pixels the ids do not name.
    @Test
    func anImageRequestNeverReusesPastItsFirstBlock() async throws {
        let engine = try await engine(family: .gemma4)
        _ = try await collect(engine, request(turns: 3, imageAt: 2, pixels: false))
        #expect(await engine.lastPromptCacheRecord?.recorded == true, "the text prompt recorded its entry")
        let out = try await collect(engine, request(turns: 3, imageAt: 2))
        #expect(out.cachedPromptTokens == BatchShapedProcessor.blockStart(imageAt: 2))
    }

    @Test
    func aRepeatedImageRequestReusesNothingPastItsBlock() async throws {
        let engine = try await engine(family: .gemma4)
        _ = try await collect(engine, request(turns: 1))
        for _ in 0..<2 {
            let out = try await collect(engine, request(turns: 1, imageAt: 0))
            #expect(
                out.cachedPromptTokens == BatchShapedProcessor.blockStart(imageAt: 0),
                "the same placeholder ids must not reuse the first image's KV")
            #expect(await engine.lastPromptCacheRecord == nil)
        }
    }

    @Test
    func aBidirectionalGemma4CheckpointRunsImageRequestsCold() async throws {
        let engine = try await engine(family: .gemma4, reusesPrefixBeforeMedia: false)
        _ = try await collect(engine, request(turns: 3))
        let image = try await collect(engine, request(turns: 3, imageAt: 2))
        #expect(image.cachedPromptTokens ?? 0 == 0)
        let text = try await collect(engine, request(turns: 3))
        #expect(text.cachedPromptTokens ?? 0 > 0, "text requests keep the cache")
    }

    /// `kv_bits` no longer keeps a request off the cache: an image request
    /// that carries it looks up the prefix before its first image like any
    /// other (logprobs keep the tiny model off quantization).
    @Test
    func anImageRequestWithKVBitsReusesThePrefixBeforeTheImage() async throws {
        let engine = try await engine(family: .gemma4)
        _ = try await collect(engine, request(turns: 3))
        let out = try await collect(engine, request(turns: 3, imageAt: 2, logprobs: true, kvBits: 4))
        #expect(out.cachedPromptTokens ?? 0 > 0)
    }

    /// A text prompt with the image request's token ids finds nothing it
    /// left: no entry, no boundary snapshot.
    @Test
    func anImageRequestLeavesNoBoundarySnapshotBehind() async throws {
        let engine = try await engine(family: .gemma4)
        await engine.setForcedHistoryBoundary(BatchShapedProcessor.tokenCount(messages: 1))
        _ = try await collect(engine, request(turns: 3, imageAt: 0))
        await engine.setForcedHistoryBoundary(nil)
        let text = try await collect(engine, request(turns: 3, imageAt: 0, pixels: false))
        #expect(text.cachedPromptTokens ?? 0 == 0, "nothing the image request computed is served")
    }

    /// With a draft resident, a text request speculates (the speculative path
    /// leaves `lastPromptTokensHash` nil) and an image request does not.
    @Test
    func anImageRequestNeverSpeculates() async throws {
        let engine = try await engine(family: .gemma4, withDraft: true)
        _ = try await collect(engine, request(turns: 1, draft: true))
        #expect(await engine.lastPromptTokensHash == nil, "the text request took the speculative path")
        _ = try await collect(engine, request(turns: 1, imageAt: 0, draft: true))
        #expect(await engine.lastPromptTokensHash != nil, "the image request took the plain path")
        #expect(await engine.hasDraftContainer, "and left the resident draft alone")
    }

    /// An image request that names no draft leaves the resident one alone:
    /// it never speculates, so its `draftModelID` is not reconciled (a text
    /// request naming none would unload it).
    @Test
    func anImageRequestDoesNotReconcileTheDraft() async throws {
        let engine = try await engine(family: .gemma4, withDraft: true)
        _ = try await collect(engine, request(turns: 1, imageAt: 0))
        #expect(await engine.hasDraftContainer)
        _ = try await collect(engine, request(turns: 1))
        #expect(await engine.hasDraftContainer == false, "a text request naming no draft unloads it")
    }
}

/// Answers like the VLM processors do: `[1, N]` tokens and an all-ones int8
/// mask, plus a placeholder image when the request carries one. Each message
/// adds a fixed run of text tokens, so a longer conversation's prompt extends
/// a shorter one's. A message with an image, or whose content starts with
/// ``imageMarker``, opens with a media block (an opening token and
/// placeholders) whose ids do not depend on the pixels, as a real image's do
/// not.
private struct BatchShapedProcessor: UserInputProcessor {
    static let tokensPerMessage = 12
    static let opener = 60
    static let placeholder = 61
    static let mediaTokenIDs: Set<Int> = [opener, placeholder]
    static let block = [opener, placeholder, placeholder, placeholder]
    static let imageMarker = "[image] "

    static func tokenCount(messages: Int, blocks: Int = 0) -> Int {
        4 + messages * tokensPerMessage + blocks * block.count
    }

    /// Whether `message` carries an image part or text starting with
    /// ``imageMarker``.
    static func opensWithABlock(_ message: [String: any Sendable]) -> Bool {
        if let content = message["content"] as? String { return content.hasPrefix(imageMarker) }
        let parts = message["content"] as? [[String: any Sendable]] ?? []
        return parts.contains { $0["type"] as? String == "image" }
            || parts.contains { ($0["text"] as? String)?.hasPrefix(imageMarker) == true }
    }

    /// Where the block opens when the only one is in message `imageAt`.
    static func blockStart(imageAt: Int) -> Int { tokenCount(messages: imageAt) }

    func prepare(input: UserInput) async throws -> LMInput {
        // A full-path load hands its generator's dictionaries over, as a
        // real processor gets them; an image is a part of type `image`.
        guard case .messages(let messages) = input.prompt else {
            throw CocoaError(.featureUnsupported)
        }
        var text = 0
        func textIDs(_ count: Int) -> [Int32] {
            defer { text += count }
            return (text..<text + count).map { Int32($0 % 50 + 1) }
        }
        var ids = textIDs(4)
        for message in messages {
            if Self.opensWithABlock(message) {
                ids += Self.block.map(Int32.init)
            }
            ids += textIDs(Self.tokensPerMessage)
        }
        return LMInput(
            text: .init(
                tokens: MLXArray(ids).reshaped(1, ids.count),
                mask: MLXArray.ones([1, ids.count], dtype: .int8)),
            image: input.images.isEmpty ? nil : .init(pixels: MLXArray.zeros([1, 3, 2, 2])))
    }
}

/// What one `prepare` was handed.
private struct PrepareCall: Sendable, CustomStringConvertible {
    let cacheOffset: Int
    let hasRopeDelta: Bool
    let tokensShape: [Int]
    let maskShape: [Int]?
    let hasImage: Bool
    /// Whether a layer of the cache handed in was quantized.
    var quantized = false
    var description: String {
        "(offset \(cacheOffset), delta \(hasRopeDelta), tokens \(tokensShape), quantized \(quantized))"
    }
}

private final class PrepareRecorder: Sendable {
    private let lock = OSAllocatedUnfairLock<[PrepareCall]>(initialState: [])
    func append(_ call: PrepareCall) { lock.withLock { $0.append(call) } }
    var calls: [PrepareCall] { lock.withLock { $0 } }
}

/// A text model standing in for a VLM: records the cache offset and whether
/// the state carries Qwen3.5's rope delta at each `prepare`, then runs the
/// wrapped model on the flattened tokens with the image dropped (a text
/// model cannot read pixels, and `LLMModel.prepare` hands `[1, N]` back for
/// an extra axis on top).
private final class RecordingModel: Module, LanguageModel {
    private let inner: any LanguageModel
    private let recorder: PrepareRecorder
    /// Allocate `QuantizedKVCache` layers when the parameters carry
    /// `kvBits`, as FalconH1's and LFM2's `newCache` do in mlx-swift-lm 3.33.0.
    private let allocatesQuantizedCache: Bool

    init(_ inner: any LanguageModel, recorder: PrepareRecorder, allocatesQuantizedCache: Bool = false) {
        self.inner = inner
        self.recorder = recorder
        self.allocatesQuantizedCache = allocatesQuantizedCache
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let key = LMOutput.Key<MLXArray>(FullPathVLM.qwen35RopeDeltasKeyID)
        recorder.append(
            PrepareCall(
                cacheOffset: cache.first?.offset ?? 0, hasRopeDelta: state?[key] != nil,
                tokensShape: input.text.tokens.shape, maskShape: input.text.mask?.shape,
                hasImage: input.image != nil,
                quantized: cache.contains { $0 is QuantizedKVCacheProtocol }))
        return try inner.prepare(
            LMInput(tokens: input.text.tokens.reshaped(-1)), cache: cache, state: state, prefill: prefill)
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        inner(input, cache: cache, state: state)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        inner(inputs, cache: cache)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        let caches = try inner.newCache(parameters: parameters)
        guard allocatesQuantizedCache, let bits = parameters?.kvBits else { return caches }
        return caches.map { $0 is KVCacheSimple ? QuantizedKVCache(groupSize: 32, bits: bits) : $0 }
    }

    func cacheStatus(parameters: GenerateParameters?) throws -> KVCacheStatus {
        try inner.cacheStatus(parameters: parameters)
    }
}

/// One letter per token, no special tokens, so generation runs to its token
/// budget and the text's length counts the tokens.
private struct LetterTokenizer: Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(repeating: "a", count: tokenIds.count)
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { "a" }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}
