import Foundation
import HTTPTypes
import Hummingbird
import NIOCore
import NIOPosix
import ServiceLifecycle

// MARK: - OpenAI-compatible request/response types

/// OpenAI-compatible chat completion request body.
///
/// `Message.content` accepts either a plain string (text-only chat) or
/// an OpenAI multimodal content array of `{type, text|image_url}` parts
/// (v0.4.1+ — VLM models can read images this way). The decoder tries
/// string first, falls back to `[Part]`. See `MultimodalContent` below.
private struct ChatCompletionRequest: Decodable, Sendable {
    struct Message: Decodable, Sendable {
        let role: String
        /// Optional so an assistant tool-call turn (`{"content":null,
        /// "tool_calls":[…]}`) and any content-less turn still decode — the
        /// synthesised `decodeIfPresent` maps both an absent key AND JSON `null`
        /// to nil. A plain text/tool turn keeps its string as before.
        let content: MultimodalContent?
        /// Assistant `tool_calls` history: the calls a prior assistant turn
        /// issued, replayed by an agent client across rounds. Decoded into
        /// `ChatMessage.toolCalls` so the chat template reproduces the tool-call
        /// block and its pairing with the following `tool` results is satisfied.
        /// Optional + `decodeIfPresent` ⇒ every pre-tools client is unchanged.
        let tool_calls: [OpenAIToolCall]?
        /// For a `role:"tool"` turn: the id of the assistant call this result
        /// answers (OpenAI `tool_call_id`). Carried onto the `.tool`
        /// `ChatMessage` so the chat template pairs result ↔ call.
        let tool_call_id: String?
        /// An assistant turn's replayed reasoning: `reasoning_content` (what
        /// macMLX, DeepSeek and vLLM return), else `reasoning` (OpenRouter's
        /// spelling). Decoded as `JSONValue` so a non-string value is ignored
        /// rather than failing the request; see `replayedReasoning`.
        let reasoning_content: JSONValue?
        let reasoning: JSONValue?

        /// The reasoning this turn replays, nil when it carries none as a
        /// non-empty string.
        var replayedReasoning: String? {
            for value in [reasoning_content, reasoning] {
                if case .string(let text)? = value, !text.isEmpty { return text }
            }
            return nil
        }
    }

    let model: String
    let messages: [Message]
    let stream: Bool?
    let temperature: Double?
    let top_p: Double?
    let max_tokens: Int?
    /// OpenAI's newer spelling of `max_tokens` (which OpenAI now marks
    /// deprecated). Apple's Foundation Models client sends only this one (its
    /// `maximumResponseTokens`), so without it that setting silently fell back
    /// to the default. When a client sends both, this one wins — the same
    /// precedence as mlx-lm's and vLLM's servers.
    let max_completion_tokens: Int?
    /// OpenAI `tools` — an array of `{"type":"function","function":{name,
    /// description,parameters}}` specs. Forwarded VERBATIM into
    /// `GenerateRequest.tools` (the chat template consumes exactly this shape,
    /// so no conversion happens here). Optional + synthesised `decodeIfPresent`
    /// ⇒ absent key decodes as nil, so every pre-tools client is unchanged.
    let tools: [JSONValue]?
    /// OpenAI `tool_choice`. Only the string `"none"` is honored here — it
    /// suppresses the tools so the model can't call any. Every other value
    /// (the strings `"auto"`/`"required"`, or a `{"type":"function",...}`
    /// object naming a specific function) currently means "offer the tools and
    /// let the model decide"; fine-grained forcing is a documented follow-up.
    /// Decoded as a free-form `JSONValue` so both the string and object forms
    /// round-trip without a bespoke enum.
    let tool_choice: JSONValue?
    /// Draft model id for classic per-request speculative decoding (D1).
    /// NOT an OpenAI-standard field — mirrors mlx-lm's Python server
    /// `draft_model` request field. Absent/`null` disables speculative
    /// decoding and unloads any draft model the engine currently has
    /// resident (see `GenerateRequest.draftModelID`).
    let draft_model: String?
    /// Draft tokens proposed per speculative round — NOT an OpenAI-standard
    /// field, mirrors mlx-lm's `num_draft_tokens`. Clamped to 1...8 by
    /// `GenerateRequest`; meaningless without `draft_model`.
    let num_draft_tokens: Int?
    /// OpenAI `response_format` (Track C structured output). Decoded as a
    /// free-form `JSONValue` and validated by `ResponseFormatDecoder`, which
    /// maps `{"type":"json_object"}` / `{"type":"json_schema",…}` to a
    /// `ResponseFormat` or rejects unsupported schema features with a 400.
    /// Absent/`null` (and `{"type":"text"}`) mean no constraint. Optional +
    /// synthesised `decodeIfPresent` ⇒ every pre-Track-C client is unchanged.
    let response_format: JSONValue?
    // MARK: Track E — API-compatibility extensions (all optional / back-compat)
    /// OpenAI `logit_bias`: STRING token id → additive bias in `[-100, 100]`.
    let logit_bias: [String: Double]?
    /// OpenAI `logprobs`: emit per-token logprobs when true.
    let logprobs: Bool?
    /// OpenAI `top_logprobs`: alternatives per token, `0...10`.
    let top_logprobs: Int?
    /// mlx-lm `xtc_probability` — per-step chance of applying XTC.
    let xtc_probability: Double?
    /// mlx-lm `xtc_threshold` — probability above which a token is an XTC candidate.
    let xtc_threshold: Double?
    /// mlx-lm `kv_bits` — KV-cache quantization bit width (nil ⇒ off).
    let kv_bits: Int?
    /// mlx-lm `kv_group_size` — KV-cache quantization group size.
    let kv_group_size: Int?
    /// mlx-lm `quantized_kv_start` — token offset to begin quantizing.
    let quantized_kv_start: Int?
    /// mlx-lm `adapters` — LoRA adapter name/path to hot-swap for this request
    /// (nil/absent ⇒ base model; an explicit change reloads the model with the
    /// new adapter). See `GenerateRequest.adapters`.
    let adapters: String?
    /// OpenAI `stream_options`. Only `include_usage` is modelled: on a
    /// streaming request that sets it, every chunk carries `"usage": null` and
    /// one extra chunk — empty `choices`, populated `usage` — is sent before
    /// `[DONE]`. That is the exact OpenAI contract, and what Apple's
    /// Foundation Models `ChatCompletionsLanguageModel` sends and parses. Two
    /// deliberate leniencies: on a non-streaming request the field is ignored
    /// (OpenAI rejects it; the body already carries `usage`, so rejecting
    /// would break clients that worked before this field was read), and
    /// unknown keys inside the object are ignored.
    let stream_options: StreamOptions?
    /// OpenAI `reasoning_effort` (see `templateKwargs(for:effort:)`). Free-form,
    /// so a value of another type is ignored rather than a 400.
    let reasoning_effort: JSONValue?

    struct StreamOptions: Decodable, Sendable {
        let include_usage: Bool?
    }
}

/// One OpenAI `tool_calls[]` entry on a replayed assistant turn:
/// `{"id","type":"function","function":{"name","arguments":<JSON string>}}`.
/// `function.arguments` is a JSON-ENCODED STRING per the OpenAI wire format
/// (the same shape the server EMITS via `openAIToolCallObject`) — it is parsed
/// back into an object when building the internal `ToolCallRequest`. `id` is
/// optional for leniency (synthesised if a client omits it); `type` is decoded
/// but unused (only `"function"` tools exist today).
private struct OpenAIToolCall: Decodable, Sendable {
    let id: String?
    let type: String?
    let function: Function

    struct Function: Decodable, Sendable {
        let name: String
        /// Optional so a no-argument call (`arguments` absent) decodes; an empty
        /// or absent string means "no arguments" (`[:]`).
        let arguments: String?
    }
}

/// Legacy OpenAI text-completions body (`/v1/completions`, and the
/// `POST /` / `POST /v1` aliases): `{"model","prompt",...}` with a bare
/// `prompt` string and NO `messages` array. Decoded as a fallback when a
/// body fails to parse as `ChatCompletionRequest`, then wrapped into a
/// single user turn so these routes serve the same chat-format response
/// (the full text-completions response shape is out of scope). Honors
/// `max_tokens` / `temperature` / `top_p` / `stream` when present.
private struct LegacyCompletionRequest: Decodable, Sendable {
    let model: String
    let prompt: String
    let stream: Bool?
    let temperature: Double?
    let top_p: Double?
    let max_tokens: Int?
    /// See `ChatCompletionRequest.draft_model` — same non-standard D1 field,
    /// honored on this legacy route too since it shares `handleChatCompletions`.
    let draft_model: String?
    /// See `ChatCompletionRequest.num_draft_tokens`.
    let num_draft_tokens: Int?
    // Track E — honored on the legacy route too (shares `handleChatCompletions`).
    let logit_bias: [String: Double]?
    let logprobs: Bool?
    let top_logprobs: Int?
    let xtc_probability: Double?
    let xtc_threshold: Double?
    let kv_bits: Int?
    let kv_group_size: Int?
    let quantized_kv_start: Int?
    let adapters: String?
    /// See `ChatCompletionRequest.stream_options` — honored on the legacy route
    /// too, since it streams through the same responder.
    let stream_options: ChatCompletionRequest.StreamOptions?
}

/// OpenAI multimodal content payload. Either a plain string (text-only
/// — backwards compat with every existing client) or an array of typed
/// parts (`text` and `image_url`). The decoder tries the string form
/// first; on failure it falls through to an array of parts so we don't
/// reject older clients that send a bare string.
enum MultimodalContent: Decodable, Sendable {
    case string(String)
    case parts([Part])

    struct Part: Decodable, Sendable {
        let type: String                  // "text" or "image_url"
        let text: String?
        let image_url: ImageURL?
    }
    struct ImageURL: Decodable, Sendable {
        /// Either a `data:image/...;base64,XXXX` URL (only form we
        /// currently decode — see `extractImages()`) or `http(s)://`.
        /// `file://` is rejected by `extractImages()` for defence-in-
        /// depth even though the server is localhost-bound.
        let url: String
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let s = try? container.decode(String.self) {
            self = .string(s)
            return
        }
        let parts = try container.decode([Part].self)
        self = .parts(parts)
    }

    /// Concatenated text view — what the model sees as the prompt
    /// content for this turn. Image parts are ignored (their bytes
    /// flow into the engine separately via `extractImages()`).
    var text: String {
        switch self {
        case .string(let s):
            return s
        case .parts(let parts):
            return parts.compactMap { $0.type == "text" ? $0.text : nil }
                .joined(separator: "\n")
        }
    }

    /// A system or developer turn's text: its text parts in order, an image
    /// part as `MidConversationSystemFolding.omittedImage` in place (such a
    /// turn is text wherever it lands, so its images are never decoded).
    var systemText: String {
        guard case .parts(let parts) = self else { return text }
        return parts.compactMap { part in
            switch part.type {
            case "text": return part.text
            case "image_url": return MidConversationSystemFolding.omittedImage
            default: return nil
            }
        }
        .joined(separator: "\n")
    }

    /// Decode any base64 data URLs into `ImageAttachment` values backed
    /// by temp files that `files` owns. Caps:
    /// - 4 images per call (further parts silently dropped)
    /// - 10 MB per image (oversized parts silently dropped)
    /// - data URL only — `http(s)://` and `file://` are not fetched
    func extractImages(into files: RequestImageFiles) -> [ImageAttachment] {
        guard case .parts(let parts) = self else { return [] }
        var out: [ImageAttachment] = []
        for part in parts {
            guard part.type == "image_url",
                  let urlStr = part.image_url?.url,
                  let attachment = MultimodalContent.decodeDataURL(urlStr, into: files)
            else { continue }
            out.append(attachment)
            if out.count >= 4 { break }
        }
        return out
    }

    /// Best-effort base64 data-URL → on-disk image. Returns nil on
    /// any malformed input or unsupported MIME so callers can simply
    /// drop the part.
    static func decodeDataURL(_ urlStr: String, into files: RequestImageFiles) -> ImageAttachment? {
        guard urlStr.hasPrefix("data:") else { return nil }
        let body = urlStr.dropFirst("data:".count)
        let split = body.split(separator: ",", maxSplits: 1, omittingEmptySubsequences: false)
        guard split.count == 2 else { return nil }
        let header = String(split[0])  // e.g. "image/png;base64"
        let payload = String(split[1])
        guard header.hasSuffix(";base64") else { return nil }
        let mime = String(header.dropLast(";base64".count))

        let ext: String
        switch mime.lowercased() {
        case "image/jpeg", "image/jpg": ext = "jpg"
        case "image/png":               ext = "png"
        case "image/webp":              ext = "webp"
        case "image/gif":               ext = "gif"
        case "image/heic":              ext = "heic"
        case "image/bmp":               ext = "bmp"
        default:                        return nil
        }

        guard let bytes = Data(base64Encoded: payload, options: .ignoreUnknownCharacters) else {
            return nil
        }
        // 10 MB per image cap.
        if bytes.count > 10 * 1024 * 1024 { return nil }

        return files.write(bytes, pathExtension: ext).map { ImageAttachment(fileURL: $0, mimeType: mime) }
    }
}

/// Request body for `/x/models/load`.
private struct LoadModelRequest: Decodable, Sendable {
    let model_path: String
}

// MARK: - Embeddings / rerank request types (v0.5.2)

/// OpenAI `/v1/embeddings` `input` field. Either a single string or an
/// array of strings. The decoder tries string first, then falls through
/// to `[String]` — mirroring `MultimodalContent`'s string-or-array shape.
private enum EmbeddingsInput: Decodable, Sendable {
    case string(String)
    case array([String])

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let s = try? container.decode(String.self) {
            self = .string(s)
            return
        }
        self = .array(try container.decode([String].self))
    }

    /// Flattened list of texts to embed, in request order.
    var values: [String] {
        switch self {
        case .string(let s): return [s]
        case .array(let a): return a
        }
    }
}

/// OpenAI-compatible `/v1/embeddings` request body.
private struct EmbeddingsRequest: Decodable, Sendable {
    let model: String
    let input: EmbeddingsInput
    let encoding_format: String?
}

/// `/v1/rerank` request body (Cohere/Jina-style shape). Scored jointly by
/// `RerankEngine` when `model` is a `.reranker`, or by the bi-encoder cosine
/// fallback when it's an `.embedder` — see `handleRerank`.
private struct RerankRequest: Decodable, Sendable {
    let model: String
    let query: String
    let documents: [String]
    let top_n: Int?
    /// When `true`, each result echoes the original `document` text alongside
    /// its `index` (Cohere/Jina parity). Optional; defaults to omitting it.
    let return_documents: Bool?
}

// MARK: - Audio request types (v0.9 W1a)

/// OpenAI-compatible `/v1/audio/speech` request body.
///
/// Every field is optional at the DECODE layer on purpose: OpenAI's `model`,
/// `input`, and `voice` are all required, but decoding them as non-optional
/// would collapse "you forgot `voice`" into a generic "Invalid JSON". They are
/// validated individually in `handleAudioSpeech` so each missing field names
/// itself.
private struct SpeechRequest: Decodable, Sendable {
    let model: String?
    let input: String?
    let voice: String?
    let response_format: String?
    let speed: Double?
}

/// Ollama-compatible chat request body. Simpler than OpenAI's —
/// no `stream_options`, system message expressed the same way.
private struct OllamaChatRequest: Decodable, Sendable {
    struct Message: Decodable, Sendable {
        let role: String
        let content: String
    }
    struct Options: Decodable, Sendable {
        let temperature: Double?
        let top_p: Double?
        let num_predict: Int?  // Ollama's name for max_tokens
    }
    let model: String
    let messages: [Message]
    let stream: Bool?
    let options: Options?
}

/// Ollama-compatible /api/generate body (single-prompt completion).
private struct OllamaGenerateRequest: Decodable, Sendable {
    struct Options: Decodable, Sendable {
        let temperature: Double?
        let top_p: Double?
        let num_predict: Int?
    }
    let model: String
    let prompt: String
    let system: String?
    let stream: Bool?
    let options: Options?
}

// MARK: - Anthropic-compatible request/response types

/// Anthropic Messages API request body (`POST /v1/messages`, and
/// `POST /v1/messages/count_tokens`, which takes the same body).
///
/// Mirrors the subset of the Anthropic wire format macMLX supports:
/// a top-level `system` prompt (string or `[{type:"text", text}]`),
/// a `messages` array whose `content` is either a bare string or an
/// array of typed blocks (`text` / `image`), and the usual sampling
/// knobs. Unlike OpenAI, `max_tokens` is required by Anthropic's spec —
/// on `/v1/messages`; `count_tokens` takes no generation fields, so the
/// handler, not the decoder, requires it.
///
/// Every other key is accepted and ignored (the synthesized decoder skips
/// unknown keys): what Claude Code sends besides — `metadata`,
/// `output_config` beyond its `effort`, `context_management`, `safeguards`,
/// `cache_control` on blocks — and the sampling fields macMLX does not honor
/// here (`top_k`, `stop_sequences`, `service_tier`). A known-but-unhonored
/// field never turns a request into a 400.
private struct AnthropicMessagesRequest: Decodable, Sendable {
    let model: String
    let max_tokens: Int?
    let messages: [AnthropicMessage]
    let system: AnthropicSystem?
    let temperature: Double?
    let top_p: Double?
    let stream: Bool?
    /// Anthropic `tools` — `[{name, description?, input_schema}]`. Converted to
    /// the same internal OpenAI-function-spec `[JSONValue]` the OpenAI path
    /// forwards (`input_schema` ≙ OpenAI `function.parameters`) so both protocols
    /// feed the chat template identically. Optional + `decodeIfPresent` ⇒ every
    /// pre-tools client is unchanged.
    let tools: [AnthropicTool]?
    /// Anthropic `tool_choice`. `none` offers no tools; `auto`, `any` and
    /// `tool` offer them all, as `tool_choice` does on chat and Responses: a
    /// forced call is not enforced. `disable_parallel_tool_use` is ignored.
    let tool_choice: AnthropicToolChoice?
    /// Anthropic `thinking`. `disabled` switches a thinking template off;
    /// `enabled` / `adaptive` keep the model's default and return the
    /// reasoning as a `thinking` block, its text left empty when `display`
    /// is `"omitted"` (see `AnthropicThinkingReply`).
    let thinking: AnthropicThinking?
    /// Anthropic `output_config`. Only its `effort` is read (see
    /// `templateKwargs(for:effort:)`).
    let output_config: AnthropicOutputConfig?
}

/// Anthropic `output_config`, decoded so that no shape of it is a 400: only
/// `effort` is looked at, and one that cannot be read counts as absent.
private struct AnthropicOutputConfig: Decodable, Sendable {
    let effort: JSONValue?

    private enum CodingKeys: String, CodingKey { case effort }

    init(from decoder: Decoder) {
        effort = try? decoder.container(keyedBy: CodingKeys.self).decodeIfPresent(JSONValue.self, forKey: .effort)
    }
}

/// Anthropic `thinking`: `{type:"enabled"|"adaptive"|"disabled",
/// budget_tokens?, display?}`. `budget_tokens` is accepted and not enforced:
/// the model thinks for as long as its template and `max_tokens` let it.
private struct AnthropicThinking: Decodable, Sendable {
    let type: String
    let budget_tokens: Int?
    let display: String?
}

/// One Anthropic `tools[]` entry: `{name, description?, input_schema}`.
/// `input_schema` is the JSON-Schema object describing the tool's arguments —
/// Anthropic's analogue of OpenAI's `function.parameters`.
private struct AnthropicTool: Decodable, Sendable {
    let name: String
    let description: String?
    let input_schema: JSONValue?
}

/// Anthropic `tool_choice` object: `{type:"auto"|"any"|"tool"|"none", name?}`.
/// Decoded so the handler can drop the tools for `none` and reject a type
/// Anthropic does not define.
private struct AnthropicToolChoice: Decodable, Sendable {
    let type: String
    let name: String?
}

/// Anthropic top-level `system` field. Either a plain string or an
/// array of `{type:"text", text}` blocks (the SDK's structured form).
/// `text` flattens both into the single system-prompt string macMLX's
/// engine expects.
///
/// A block carrying Claude Code's billing header
/// (`x-anthropic-billing-header: cc_version=…; cc_entrypoint=…;`) is left
/// out. It is Anthropic billing metadata, not an instruction, and it differs
/// between sessions (the version suffix changes); as the first text of the
/// system prompt it would keep a new session from reusing any cached prompt
/// — system prompt and tools — from an earlier one.
private enum AnthropicSystem: Decodable, Sendable {
    case string(String)
    case blocks([AnthropicBlock])

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let s = try? container.decode(String.self) {
            self = .string(s)
            return
        }
        self = .blocks(try container.decode([AnthropicBlock].self))
    }

    /// The prefix that marks a billing-header block, after any leading
    /// whitespace.
    static let billingHeaderPrefix = "x-anthropic-billing-header:"

    /// Concatenated text of the system blocks (or the bare string), without
    /// a billing-header block.
    var text: String {
        switch self {
        case .string(let s):
            return s
        case .blocks(let blocks):
            return blocks.compactMap { block -> String? in
                guard block.type == "text", let text = block.text else { return nil }
                let isBillingHeader = text.drop(while: \.isWhitespace).hasPrefix(Self.billingHeaderPrefix)
                return isBillingHeader ? nil : text
            }
            .joined(separator: "\n")
        }
    }
}

/// One Anthropic message turn. `role` is "user" or "assistant";
/// `content` is a string or an array of typed content blocks.
private struct AnthropicMessage: Decodable, Sendable {
    let role: String
    let content: AnthropicContent
}

/// Anthropic message `content`. Either a bare string (text-only turn)
/// or an array of typed blocks (`text` and `image`). The decoder tries
/// the string form first, falling through to `[AnthropicBlock]`.
private enum AnthropicContent: Decodable, Sendable {
    case string(String)
    case blocks([AnthropicBlock])

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let s = try? container.decode(String.self) {
            self = .string(s)
            return
        }
        self = .blocks(try container.decode([AnthropicBlock].self))
    }

    /// Concatenated text view — what the model sees as the prompt
    /// content for this turn. Image blocks are ignored (their bytes
    /// flow into the engine separately via `extractImages()`).
    var text: String {
        switch self {
        case .string(let s):
            return s
        case .blocks(let blocks):
            return blocks.compactMap { $0.type == "text" ? $0.text : nil }
                .joined(separator: "\n")
        }
    }

    /// A `role:"system"` turn's text: its text blocks in order, an image block
    /// as `MidConversationSystemFolding.omittedImage` in place (a system turn
    /// is text wherever it lands, so its images are never decoded), any other
    /// block type skipped as `text` skips it.
    var systemText: String {
        switch self {
        case .string(let s):
            return s
        case .blocks(let blocks):
            return blocks.compactMap { block -> String? in
                switch block.type {
                case "text": return block.text
                case "image": return MidConversationSystemFolding.omittedImage
                default: return nil
                }
            }
            .joined(separator: "\n")
        }
    }

    /// The typed content blocks, or nil for the bare-string form — so the
    /// tool-turn decoder can inspect `tool_use` / `tool_result` blocks that the
    /// text-flattening `text` view discards.
    var blocks: [AnthropicBlock]? {
        if case .blocks(let b) = self { return b }
        return nil
    }

    /// Decode any base64 image blocks into `ImageAttachment` values
    /// backed by temp files that `files` owns. Caps mirror the OpenAI path:
    /// - 4 images per call (further blocks silently dropped)
    /// - 10 MB per image (oversized blocks silently dropped)
    ///
    /// Unlike OpenAI's data-URL form, Anthropic supplies `media_type` +
    /// raw base64 `data` directly, so we decode the bytes straight from
    /// `source.data` without any data-URL parsing.
    func extractImages(into files: RequestImageFiles) -> [ImageAttachment] {
        guard case .blocks(let blocks) = self else { return [] }
        var out: [ImageAttachment] = []
        for block in blocks {
            guard block.type == "image",
                  let source = block.source,
                  let attachment = AnthropicContent.decodeImageSource(source, into: files)
            else { continue }
            out.append(attachment)
            if out.count >= 4 { break }
        }
        return out
    }

    /// Best-effort base64 image block → on-disk image. Returns nil on
    /// malformed input or unsupported media type so callers can simply
    /// drop the block.
    private static func decodeImageSource(
        _ source: AnthropicImageSource, into files: RequestImageFiles
    ) -> ImageAttachment? {
        let mime = source.media_type
        let ext: String
        switch mime.lowercased() {
        case "image/jpeg", "image/jpg": ext = "jpg"
        case "image/png":               ext = "png"
        case "image/webp":              ext = "webp"
        case "image/gif":               ext = "gif"
        case "image/heic":              ext = "heic"
        case "image/bmp":               ext = "bmp"
        default:                        return nil
        }

        guard let bytes = Data(base64Encoded: source.data, options: .ignoreUnknownCharacters) else {
            return nil
        }
        // 10 MB per image cap.
        if bytes.count > 10 * 1024 * 1024 { return nil }

        return files.write(bytes, pathExtension: ext).map { ImageAttachment(fileURL: $0, mimeType: mime) }
    }
}

/// One Anthropic content block. `text` is set for `type:"text"`; `source` for
/// `type:"image"`; the `tool_use` fields (`id`/`name`/`input`) for an assistant
/// `type:"tool_use"` block; the `tool_result` fields (`tool_use_id`/`content`/
/// `is_error`) for a user `type:"tool_result"` block; `thinking`/`signature`
/// for an assistant `type:"thinking"` block. Every such field is optional so
/// the existing text/image decode paths are unaffected.
private struct AnthropicBlock: Decodable, Sendable {
    let type: String            // "text" | "image" | "tool_use" | "tool_result" | "thinking"
    let text: String?
    let source: AnthropicImageSource?
    // tool_use (assistant turn): the call the model issued.
    let id: String?
    let name: String?
    let input: JSONValue?
    // tool_result (user turn): the answer to a prior tool_use.
    let tool_use_id: String?
    let content: AnthropicToolResultContent?
    let is_error: Bool?
    // thinking (assistant turn): the replayed reasoning, and the signature
    // macMLX returned with it (see `ReasoningCarrier`). `JSONValue`, so a
    // non-string value is ignored, as before they were read, rather than
    // failing the request; see `thinkingText` / `signatureText`.
    let thinking: JSONValue?
    let signature: JSONValue?

    var thinkingText: String? {
        if case .string(let text)? = thinking { return text }
        return nil
    }

    var signatureText: String? {
        if case .string(let text)? = signature { return text }
        return nil
    }
}

/// Anthropic `tool_result.content`: either a bare string or an array of content
/// blocks (only `text` blocks are meaningful to a text model). `text` flattens
/// both into the single string fed back to the model as the tool result. The
/// decoder tries the string form first, falling through to the blocks.
private enum AnthropicToolResultContent: Decodable, Sendable {
    case string(String)
    case blocks([AnthropicToolResultBlock])

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let s = try? container.decode(String.self) {
            self = .string(s)
            return
        }
        self = .blocks(try container.decode([AnthropicToolResultBlock].self))
    }

    /// Concatenated text of the result's text blocks (or the bare string).
    var text: String {
        switch self {
        case .string(let s):
            return s
        case .blocks(let blocks):
            return blocks.compactMap { $0.type == "text" ? $0.text : nil }
                .joined(separator: "\n")
        }
    }
}

/// One block inside a `tool_result`. Only its text is read, so it is not an
/// `AnthropicBlock`: that type has a `content` of its own, and a tool result
/// inside a tool result inside a tool result decoded by recursion until a
/// body nested a few hundred levels ran off the end of the stack.
private struct AnthropicToolResultBlock: Decodable, Sendable {
    let type: String
    let text: String?
}

/// Anthropic image block `source`. Only the base64 form is decoded
/// (`type:"base64"`); `media_type` is the IANA MIME and `data` is the
/// raw base64 payload (no data-URL prefix).
private struct AnthropicImageSource: Decodable, Sendable {
    let type: String            // "base64"
    let media_type: String
    let data: String
}

// MARK: - Tool-history request decoding (agent-tools wave)
//
// Both protocol surfaces replay tool history across rounds: OpenAI as
// `role:"tool"` turns + assistant `tool_calls`, Anthropic as `tool_result` /
// `tool_use` content blocks. These free functions decode either wire shape into
// the SAME internal `[ChatMessage]` the engine already knows how to render
// (`MLXSwiftEngine.upstreamChatMessage` maps `.tool` → an upstream tool turn and
// an assistant's `toolCalls` → its tool-call block), mirroring the history that
// `MCP/ToolCallingSession` builds for the GUI loop. A malformed tool block is
// surfaced as a `ToolHistoryDecodeError` (→ HTTP 400) — never silently dropped.

/// A tool-history block that could not be decoded into a well-formed internal
/// message. The handler maps it to an HTTP 400 (project rule: no silent
/// degradation — a half-formed tool turn would otherwise trip a chat-template
/// pairing assertion downstream).
struct ToolHistoryDecodeError: Error {
    let message: String
}

/// Parse an OpenAI `function.arguments` JSON string into the internal arguments
/// object. An empty or absent string means "no arguments" (`[:]`); a non-empty
/// string that is not a JSON object is malformed (throws → 400).
func decodeToolArgumentsJSON(_ raw: String?, tool: String) throws -> [String: JSONValue] {
    guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
        return [:]
    }
    guard let data = trimmed.data(using: .utf8),
          let value = try? JSONDecoder().decode(JSONValue.self, from: data),
          case .object(let object) = value
    else {
        throw ToolHistoryDecodeError(
            message: "Malformed `arguments` for tool '\(tool)': expected a JSON object string."
        )
    }
    return object.dictionary
}

/// Convert one decoded OpenAI `tool_calls[]` entry into a `ToolCallRequest`.
/// A missing `id` is synthesised (mirrors the engine's own `call_<uuid>`
/// fallback) so downstream pairing still has a stable correlator.
private func toolCallRequest(fromOpenAI call: OpenAIToolCall) throws -> ToolCallRequest {
    let name = call.function.name
    guard !name.isEmpty else {
        throw ToolHistoryDecodeError(message: "A `tool_calls` entry is missing its function name.")
    }
    let arguments = try decodeToolArgumentsJSON(call.function.arguments, tool: name)
    let id = call.id ?? "call_\(UUID().uuidString)"
    return ToolCallRequest(id: id, name: name, arguments: arguments)
}

/// Validate call ↔ result PAIRING across an already-decoded conversation, on
/// BOTH protocol surfaces (called from `decodeOpenAIMessages` and
/// `decodeAnthropicMessages`). Field-presence alone (every `.tool` message
/// carries a non-empty `toolCallID`) is not sufficient — this additionally
/// rejects, in one linear pass over the decoded `[ChatMessage]`:
///   - a `.tool` message whose `toolCallID` was never issued by a preceding
///     assistant `toolCalls` entry (an orphan result), including one whose
///     id has already been answered by an earlier `.tool` message (a second
///     result for the same call);
///   - an assistant `toolCalls` entry whose `id` was already issued earlier
///     in the SAME history (a duplicate call id, anywhere — not just within
///     one turn).
/// Every violation throws `ToolHistoryDecodeError` (→ HTTP 400) rather than
/// reaching the chat template half-formed.
func validateToolCallPairing(_ messages: [ChatMessage]) throws {
    var everIssuedCallIDs: Set<String> = []
    var awaitingResultCallIDs: Set<String> = []
    for message in messages {
        if let toolCalls = message.toolCalls {
            for call in toolCalls {
                guard !everIssuedCallIDs.contains(call.id) else {
                    throw ToolHistoryDecodeError(
                        message: "Duplicate tool call id '\(call.id)': an assistant tool_calls "
                            + "entry must not reuse an id already issued earlier in the conversation."
                    )
                }
                everIssuedCallIDs.insert(call.id)
                awaitingResultCallIDs.insert(call.id)
            }
        }
        guard message.role == .tool else { continue }
        // The per-surface decoders (`decodeOpenAIMessages` / `toolResultMessage`)
        // already reject a missing/empty id before a `.tool` message is ever
        // constructed, so `toolCallID` is non-nil/non-empty here — but guard
        // defensively rather than assume.
        let id = message.toolCallID ?? ""
        guard awaitingResultCallIDs.contains(id) else {
            if everIssuedCallIDs.contains(id) {
                throw ToolHistoryDecodeError(
                    message: "Tool result for id '\(id)' answers a call that already has a result."
                )
            }
            throw ToolHistoryDecodeError(
                message: "Tool result references unknown tool_call id '\(id)'."
            )
        }
        awaitingResultCallIDs.remove(id)
    }
}

/// Decode OpenAI chat messages into the internal `[ChatMessage]`, fully wiring
/// and validating tool history. `system` and `developer` turns (OpenAI's newer
/// name for the same thing) both become `.system` messages for
/// `MidConversationSystemFolding` to place; other unknown roles are dropped. A
/// `role:"tool"` turn requires a non-empty `tool_call_id` — a missing/empty
/// one throws rather than being admitted half-formed (`toolCallID: nil`),
/// symmetric with the Anthropic `tool_result` guard. An assistant turn's
/// `tool_calls` → `ChatMessage.toolCalls`. After per-message decode,
/// `validateToolCallPairing` rejects an orphaned/duplicate-answered tool
/// result or a duplicate assistant call id anywhere in the history.
private func decodeOpenAIMessages(
    _ messages: [ChatCompletionRequest.Message], imageFiles: RequestImageFiles
) throws -> [ChatMessage] {
    let decoded = try messages.compactMap { msg -> ChatMessage? in
        if msg.role == "system" || msg.role == "developer" {
            return ChatMessage(role: .system, content: msg.content?.systemText ?? "")
        }
        guard let role = MessageRole(rawValue: msg.role) else {
            return nil
        }
        // Tool-result turn: the correlating id is required. Admitting one
        // without it (`toolCallID: nil`) is exactly the half-formed shape the
        // original pre-wave-2 guard existed to avoid, so this throws instead.
        if role == .tool {
            guard let toolCallID = msg.tool_call_id, !toolCallID.isEmpty else {
                throw ToolHistoryDecodeError(
                    message: "A `tool` message is missing its `tool_call_id`."
                )
            }
            return ChatMessage(
                role: .tool,
                content: msg.content?.text ?? "",
                toolCallID: toolCallID
            )
        }
        // Assistant turn that issued tool calls: decode them so the template
        // reproduces the tool-call block and the pairing assertion is satisfied.
        // Only the ASSISTANT role carries tool calls (OpenAI semantics). A user
        // message's `tool_calls` is ignored — decoding it would let a user turn
        // satisfy the role-blind `validateToolCallPairing` for a following tool
        // result, while the engine forwards only assistant tool calls to the
        // template (an opaque 500 / wrong prompt). Ignoring it lets the orphan-
        // result validation below 400 a mispaired history cleanly.
        let toolCalls = role == .assistant
            ? try msg.tool_calls?.map { try toolCallRequest(fromOpenAI: $0) }
            : nil
        return ChatMessage(
            role: role,
            content: msg.content?.text ?? "",
            images: msg.content?.extractImages(into: imageFiles) ?? [],
            toolCalls: (toolCalls?.isEmpty == false) ? toolCalls : nil,
            // Reasoning belongs to the assistant's own turns only.
            reasoning: role == .assistant ? msg.replayedReasoning : nil
        )
    }
    try validateToolCallPairing(decoded)
    return decoded
}

/// The OpenAI function-spec `JSONValue` the chat template consumes
/// (`GenerateRequest.tools`), built from an Anthropic tool. `input_schema` maps
/// to OpenAI `function.parameters`. Mirrors `ToolValueBridge.openAIToolSpec`.
private func openAIToolSpec(fromAnthropic tool: AnthropicTool) -> JSONValue {
    .object([
        "type": .string("function"),
        "function": .object([
            "name": .string(tool.name),
            "description": .string(tool.description ?? ""),
            "parameters": tool.input_schema ?? .object([:]),
        ]),
    ])
}

/// Convert one Anthropic `tool_use` block into a `ToolCallRequest`. Both `id`
/// and `name` are required (the following `tool_result` pairs on `id`, so a
/// synthesised id would mispair); `input` is an arbitrary JSON object, absent ⇒
/// no-arg call, a present non-object value is malformed.
private func toolCallRequest(fromAnthropicUse block: AnthropicBlock) throws -> ToolCallRequest {
    guard let name = block.name, !name.isEmpty else {
        throw ToolHistoryDecodeError(message: "A `tool_use` block is missing its `name`.")
    }
    guard let id = block.id, !id.isEmpty else {
        throw ToolHistoryDecodeError(message: "The `tool_use` block for '\(name)' is missing its `id`.")
    }
    let arguments: [String: JSONValue]
    switch block.input {
    case .none, .some(.null):
        arguments = [:]
    case .some(.object(let object)):
        arguments = object.dictionary
    case .some:
        throw ToolHistoryDecodeError(
            message: "The `input` of `tool_use` '\(name)' must be a JSON object."
        )
    }
    return ToolCallRequest(id: id, name: name, arguments: arguments)
}

/// Assistant turn (block form) → one `.assistant` message whose text is the
/// joined text blocks, whose `toolCalls` are the decoded `tool_use` blocks,
/// and whose reasoning is its `thinking` blocks': each block's `thinking`
/// text, or, when that is empty (macMLX's reply to `display: "omitted"`), the
/// text its signature carries (`ReasoningCarrier`); several blocks join with
/// a blank line. `redacted_thinking` and a foreign signature carry nothing
/// macMLX can read.
private func assistantMessage(
    fromAnthropic blocks: [AnthropicBlock],
    images: [ImageAttachment]
) throws -> ChatMessage {
    let text = blocks.compactMap { $0.type == "text" ? $0.text : nil }.joined(separator: "\n")
    let toolCalls = try blocks.compactMap { block -> ToolCallRequest? in
        guard block.type == "tool_use" else { return nil }
        return try toolCallRequest(fromAnthropicUse: block)
    }
    let reasoning = blocks.compactMap { block -> String? in
        guard block.type == "thinking" else { return nil }
        if let thinking = block.thinkingText, !thinking.isEmpty { return thinking }
        return ReasoningCarrier.decode(block.signatureText)
    }.joined(separator: "\n\n")
    return ChatMessage(
        role: .assistant,
        content: text,
        images: images,
        toolCalls: toolCalls.isEmpty ? nil : toolCalls,
        reasoning: reasoning.isEmpty ? nil : reasoning
    )
}

/// One Anthropic `tool_result` block → a `.tool` message. `tool_use_id` is
/// required (it is the correlator the template pairs on). `is_error` is decoded
/// so the block parses, but a text model has no dedicated error slot — the
/// result text (which the client already frames as an error when it sets the
/// flag) is fed back verbatim.
private func toolResultMessage(fromAnthropic block: AnthropicBlock) throws -> ChatMessage {
    guard let id = block.tool_use_id, !id.isEmpty else {
        throw ToolHistoryDecodeError(message: "A `tool_result` block is missing its `tool_use_id`.")
    }
    return ChatMessage(role: .tool, content: block.content?.text ?? "", toolCallID: id)
}

/// User turn (block form) → tool-result messages FIRST (so the result ↔ call
/// pairing the chat template asserts holds regardless of block order in the
/// turn), then one `.user` message for any remaining text/image content. A turn
/// mixing `tool_result` and text loses neither.
private func userMessages(
    fromAnthropic blocks: [AnthropicBlock],
    images: [ImageAttachment]
) throws -> [ChatMessage] {
    var out: [ChatMessage] = []
    for block in blocks where block.type == "tool_result" {
        out.append(try toolResultMessage(fromAnthropic: block))
    }
    let text = blocks.compactMap { $0.type == "text" ? $0.text : nil }.joined(separator: "\n")
    if !text.isEmpty || !images.isEmpty {
        out.append(ChatMessage(role: .user, content: text, images: images))
    }
    return out
}

/// Decode Anthropic message turns into internal `[ChatMessage]`, fully wiring
/// and validating tool blocks. Because one Anthropic turn can carry several
/// blocks, a turn may expand to multiple internal messages (see
/// `assistantMessage` / `userMessages`). Bare-string content is a plain text
/// turn. A `role:"system"` turn — Claude Code sends its reminders (CLAUDE.md,
/// memory, skills) as one, after the user turn, and its context-usage notes
/// as another at the end — becomes a `.system` message for
/// `MidConversationSystemFolding` to place (see `AnthropicContent.systemText`).
/// Other unknown roles are dropped; a malformed tool block throws (→ 400).
/// After per-message decode, `validateToolCallPairing` rejects an
/// orphaned/duplicate-answered tool result or a duplicate `tool_use` id
/// anywhere in the history.
private func decodeAnthropicMessages(
    _ messages: [AnthropicMessage], imageFiles: RequestImageFiles
) throws -> [ChatMessage] {
    var out: [ChatMessage] = []
    for msg in messages {
        guard let role = MessageRole(rawValue: msg.role) else {
            continue
        }
        if role == .system {
            out.append(ChatMessage(role: .system, content: msg.content.systemText))
            continue
        }
        guard let blocks = msg.content.blocks else {
            // Bare-string content — a plain text turn (never a tool turn).
            out.append(ChatMessage(role: role, content: msg.content.text))
            continue
        }
        if role == .assistant {
            out.append(try assistantMessage(fromAnthropic: blocks, images: msg.content.extractImages(into: imageFiles)))
        } else {
            out.append(
                contentsOf: try userMessages(fromAnthropic: blocks, images: msg.content.extractImages(into: imageFiles)))
        }
    }
    try validateToolCallPairing(out)
    return out
}

// MARK: - HummingbirdServer

/// OpenAI-compatible HTTP server backed by an `InferenceEngine`.
///
/// Routes:
///   GET  /health
///   GET  /v1/models
///   GET  /x/status
///   POST /v1/chat/completions  (non-streaming + SSE streaming)
///   POST /v1/responses         (OpenAI Responses API, stateless)
///   POST /v1/messages          (Anthropic Messages API)
///   POST /v1/messages/count_tokens
///   POST /x/models/load
///   POST /x/models/unload
///
/// Cold-swap (v0.3.3): when a `/v1/chat/completions` request names a
/// model that isn't the currently-loaded one, the server resolves it
/// via a caller-supplied `ModelResolver` closure, unloads the current
/// model, loads the requested one, and proceeds. Concurrent requests
/// for the same model share the load; concurrent requests for
/// different models serialise on an actor-local in-flight-load Task.
public actor HummingbirdServer {
    // MARK: Types

    /// Async lookup from an OpenAI-style model ID (the exact string the
    /// caller put in the request's `model` field) to a `LocalModel` on
    /// disk that the server can load. Returns `nil` if the ID isn't in
    /// the user's model directory. The server maps that to an HTTP 404
    /// with OpenAI's `model_not_found` code.
    public typealias ModelResolver = @Sendable (String) async -> LocalModel?

    /// Async listing of the models on disk, for `GET /v1/models` and Ollama's
    /// `/api/tags`. Every chat model in it can be named by a request and is
    /// loaded on demand through the resolver, so the lists show them all, not
    /// only the loaded one.
    public typealias ModelLister = @Sendable () async -> [LocalModel]

    /// Optional hook the caller can install to perform the actual
    /// load through a layer above the raw engine (e.g. GUI's
    /// `EngineCoordinator`, which also maintains observable state
    /// for the menu bar / toolbar / parameters inspector). When nil,
    /// cold-swap goes straight to `engine.unload()` + `engine.load()`.
    public typealias LoadHook = @Sendable (LocalModel) async throws -> Void

    // MARK: State

    /// Re-resolved per request (SRV-1). MacMLXCore never imports app-target
    /// types, so the *current* engine is fetched through this closure rather
    /// than captured once: the CLI passes `{ engine }` (a single engine it
    /// mutates in place), while the GUI passes `{ await coordinator.activeEngine }`
    /// — its `ModelPool` mints a NEW `MLXSwiftEngine` per model, so a captured
    /// reference would answer from a stale (or evicted) model after a cold-swap.
    private let engineProvider: @Sendable () async -> (any InferenceEngine)?

    /// Caller-supplied resolver for cold-swap. Defaults to returning nil
    /// (i.e. cold-swap disabled — server behaves as pre-v0.3.3: only
    /// the explicitly-loaded model can answer). The CLI's
    /// `ServeCommand` wires this up against `ModelLibraryManager.scan`.
    private let modelResolver: ModelResolver

    /// Caller-supplied library listing (see ``ModelLister``). `nil` lists
    /// only the loaded model, as before it existed.
    private let modelLister: ModelLister?

    /// Optional hook used by cold-swap instead of raw engine calls.
    /// GUI sets this to route through `EngineCoordinator.load(_:)` so
    /// `currentModel`, `status`, and `onModelLoaded` stay in sync.
    private let loadHook: LoadHook?

    /// Bearer token gate for the HTTP surface. `nil` (default) leaves the
    /// localhost server open — the dev default. When set, every `/v1/*`
    /// and `/api/*` request must carry `Authorization: Bearer <key>`;
    /// only the `/health` + `/v1/health` probes stay open.
    private let apiKey: String?

    /// Optional hook the server calls around each generation to mark the
    /// active model in-flight one layer up (the GUI's `ModelPool`), so a
    /// concurrent load can't LRU-evict a model mid-stream (POOL-3). Injected
    /// as a closure — like `loadHook` — so MacMLXCore stays free of app types.
    /// CLI leaves it nil (it has no pool).
    public typealias InFlightHook = @Sendable (_ modelID: String, _ active: Bool) async -> Void
    private let inFlightHook: InFlightHook?

    /// Where the reranker and embedder report their residency (#130): the GUI
    /// hands in its pool, so their bytes count against the budget and they are
    /// evicted and swept like chat models. An admission returns with the
    /// model in use, and a hit marks it in use in one step, or learns that
    /// the pool has already let the model go and swaps instead; the request
    /// ends its use when done. `nil` (the CLI, which has no pool) means they
    /// are loaded directly and nothing accounts for them.
    private let auxiliaryResidency: (any AuxiliaryResidency)?

    /// Where the per-model settings the server acts on come from: the alias a
    /// model is listed under and can be named by, and its chat-template
    /// kwargs. A store on `~/.mac-mlx/model-params` unless the caller hands
    /// in another, as a test does to stay out of the user's data.
    private let parameters: ModelParametersStore

    /// A2d continuous-batching seam (default `nil` = disabled → every request
    /// takes the legacy single-stream path, byte-for-byte unchanged). When
    /// installed, an OpenAI chat/completions request the ``BatchRoutingPolicy``
    /// deems eligible AND the seam accepts (``BatchGenerationServing/submit(_:)``
    /// returns a stream) is served batched, BYPASSING the FIFO generation lock —
    /// the seam's own admission provides concurrency control. A cold-swap first
    /// drains the seam (SRV-2 generalized). Injected like the other hooks so
    /// MacMLXCore stays free of scheduler construction; the CLI/GUI wire the real
    /// scheduler, tests wire a stub.
    private let batchServing: (any BatchGenerationServing)?

    /// Inter-chunk stall timeout in seconds (SRV-4 / issue #29). If a live
    /// generation emits no new chunk for this long, the watchdog cancels it,
    /// releases the generation lock, and fails loudly (HTTP 504 for
    /// non-streaming; an in-band error frame then close for streaming).
    /// `<= 0` disables the watchdog. Stall-based, NOT total-duration: a long
    /// generation that keeps producing tokens is never killed.
    let stallTimeoutSeconds: TimeInterval

    /// In-flight cold-swap Task, if any. Guards against thrashing when
    /// two requests for different models arrive at once: the second one
    /// awaits the first's completion before checking whether it can
    /// reuse the newly-loaded model or needs its own swap.
    private var loadInFlight: Task<Void, Error>?

    /// Lazily-created embedding engine for `/v1/embeddings` + `/v1/rerank`
    /// (v0.5.3). A sibling to `engine` — embedders don't conform to
    /// `InferenceEngine`. Cold-swapped by `ensureEmbedderLoaded` when a
    /// request names a different embedder than is currently resident. One
    /// slot, whose residency the pool budgets through `auxiliaryResidency`
    /// (#130).
    private var embeddingEngine: EmbeddingEngine?

    /// Lazily-created cross-encoder reranker for `/v1/rerank` (v0.7). A
    /// sibling to `embeddingEngine`: when a rerank request names a
    /// `.reranker` model, `handleRerank` routes to this joint scorer (backed
    /// by mlx-swift-lm's `MLXRerankers`) instead of the bi-encoder cosine
    /// fallback. Cold-swapped by `ensureRerankerLoaded` when a different
    /// reranker is requested. One slot, budgeted like the embedder's (#130).
    private var rerankEngine: RerankEngine?

    /// The ids the two slots hold, kept beside them so a swap and the unload
    /// door can name what they let go of without an actor hop into the engine.
    private var embedderResidentID: String?
    private var rerankResidentID: String?

    /// One token per slot, moved on whenever the slot is emptied or an
    /// admission begins. The release the pool keeps for an admission carries
    /// that admission's token and empties the slot only while it still
    /// matches, so a release for a model already swapped out does nothing,
    /// and an admission the pool released before the server installed it is
    /// not installed (#130).
    private var embedderToken: UInt64 = 0
    private var rerankToken: UInt64 = 0

    /// Lazily-created speech backend for `/v1/audio/transcriptions` +
    /// `/v1/audio/speech` (v0.9 W1a): an `AudioEngine` in production, a third
    /// sibling to `embeddingEngine` / `rerankEngine` that holds its own STT and
    /// TTS models and cold-swaps each independently. Single engine, no pool.
    /// Typed as the protocol so a test can script it (`useAudioBackend(_:)`).
    private var audioBackend: (any AudioBackend)?

    /// Binary generation lock. MLX model state (tokenizer, KV cache,
    /// MLX allocator) is not safe to share across concurrent
    /// `generate()` calls — the actor serialises method entry, but
    /// `generate` returns an AsyncStream whose iteration happens
    /// outside the actor. Parallel clients (Zed + Immersive Translate
    /// + curl, say) therefore stomp on each other and either crash
    /// or hang. `generationLocked` + `generationWaiters` implement a
    /// FIFO semaphore across response-body iteration, so at most one
    /// generation streams at a time.
    private var generationLocked: Bool = false

    /// A parked acquirer. Keyed by `id` so a cancelled waiter can be removed
    /// from the queue before a release ever hands it ownership — the old
    /// non-cancellation-aware `withCheckedContinuation` let a dead waiter
    /// receive the lock and never release it (SRV-3b permanent deadlock).
    private struct GenerationWaiter {
        let id: UInt64
        let continuation: CheckedContinuation<Void, Error>
    }
    private var generationWaiters: [GenerationWaiter] = []
    private var nextGenerationWaiterID: UInt64 = 0

    // MARK: Generation lock + lifecycle
    //
    // Lock-scope invariant (SRV-2 + SRV-3): the generation lock is acquired
    // and released within the SAME lexical scope that runs the generation —
    // the actor method for non-streaming, the `ResponseBody` writer closure
    // for streaming. It is NEVER acquired before entering that scope, so a
    // scope Hummingbird never runs never acquires (no leak), and a scope that
    // runs always releases via `defer`. The cold-swap (`ensureModelLoaded`)
    // runs AFTER the acquire, under the lock, so a swap can never race an
    // in-flight generation (SRV-2). `ensureModelLoaded` never waits on this
    // lock, so holding it across the load cannot deadlock.

    /// Await the generation lock. Cancellation-aware: a parked acquirer whose
    /// task is cancelled is removed from the queue and throws `CancellationError`
    /// instead of silently receiving ownership later (SRV-3b). Callers MUST
    /// pair a successful (non-throwing) return with `releaseGenerationLock()`.
    func acquireGenerationLock() async throws {
        if !generationLocked {
            generationLocked = true
            return
        }
        let id = nextGenerationWaiterID
        nextGenerationWaiterID &+= 1
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                generationWaiters.append(GenerationWaiter(id: id, continuation: cont))
            }
        } onCancel: {
            Task { await self.cancelGenerationWaiter(id) }
        }
        // A non-throwing return means a release handed us ownership.
    }

    /// Remove a still-parked waiter and fail its acquire. No-op if it was
    /// already handed ownership by a release (that owner still releases).
    private func cancelGenerationWaiter(_ id: UInt64) {
        guard let idx = generationWaiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = generationWaiters.remove(at: idx)
        waiter.continuation.resume(throwing: CancellationError())
    }

    /// Whether the generation lock is currently owned. `false` also means no
    /// waiter is parked (a release with waiters hands ownership on and keeps
    /// this `true`). Read by the server tests to pin the lock contract without
    /// racing an acquire against a timer, which a starved CI runner loses.
    var generationLockIsHeld: Bool { generationLocked }

    /// How many acquirers are parked on the generation lock. Read by the
    /// residency smoke that stops the server while a request is parked, so
    /// it triggers the stop only once the request is inside the server.
    var generationLockWaiterCount: Int { generationWaiters.count }

    /// Release the generation lock and hand off to the next live waiter.
    func releaseGenerationLock() {
        if !generationWaiters.isEmpty {
            let next = generationWaiters.removeFirst()
            next.continuation.resume(returning: ())
            // Ownership passes to `next`; `generationLocked` stays true.
            return
        }
        generationLocked = false
    }

    /// Acquire the lock, cold-swap to `requestedID` under it (SRV-2), and
    /// return the freshly-resolved active engine (SRV-1). The lock is HELD on
    /// a non-throwing return — the caller MUST `releaseGenerationLock()` on
    /// every exit path (via `defer`). Any thrown error releases the lock first,
    /// so a failure never leaks it.
    func beginGeneration(_ requestedID: String) async throws -> any InferenceEngine {
        try await acquireGenerationLock()
        // Race guard: if a release handed us ownership but our task was
        // concurrently cancelled, drop the lock instead of generating under a
        // cancelled task.
        if Task.isCancelled {
            releaseGenerationLock()
            throw CancellationError()
        }
        do {
            try await ensureModelLoaded(requestedID)  // SRV-2: swap under the lock
        } catch {
            releaseGenerationLock()
            throw error
        }
        guard let engine = await engineProvider() else {  // SRV-1: re-resolve
            releaseGenerationLock()
            throw ModelSwapError.loadFailed(id: requestedID, reason: "No active engine after load")
        }
        return engine
    }

    /// Mark/unmark the active model in-flight one layer up (POOL-3). Best
    /// effort — a nil hook (CLI/tests) is a no-op.
    func markInFlight(_ modelID: String, _ active: Bool) async {
        await inFlightHook?(modelID, active)
    }

    /// Map a cold-swap failure onto an OpenAI-style error `Response`
    /// (`model_not_found` / `load_failed`). Shared by every OpenAI response
    /// path — each now calls `beginGeneration` directly (SRV-2 moved the swap
    /// under the generation lock). The Anthropic paths use
    /// `anthropicSwapErrorResponse`.
    func openAIStyleSwapErrorResponse(_ err: ModelSwapError) -> Response {
        switch err {
        case .modelNotFound(let id):
            return errorResponse(
                status: .notFound,
                message: "Model not found: \(id). Download it via `macmlx pull \(id)` or check `macmlx list`.",
                code: "model_not_found"
            )
        case .loadFailed(let id, let reason):
            return errorResponse(
                status: .internalServerError,
                message: "Failed to load \(id): \(reason)",
                code: "load_failed"
            )
        }
    }

    /// Anthropic-envelope variant for `/v1/messages` and
    /// `/v1/messages/count_tokens` — the same messages as
    /// `openAIStyleSwapErrorResponse`, as `not_found_error` (404) and
    /// `api_error` (500), so an Anthropic client reads them as its own errors.
    func anthropicSwapErrorResponse(_ err: ModelSwapError) -> Response {
        switch err {
        case .modelNotFound(let id):
            return anthropicErrorResponse(
                status: .notFound,
                message: "Model not found: \(id). Download it via `macmlx pull \(id)` or check `macmlx list`.",
                type: "not_found_error"
            )
        case .loadFailed(let id, let reason):
            return anthropicErrorResponse(
                status: .internalServerError,
                message: "Failed to load \(id): \(reason)",
                type: "api_error"
            )
        }
    }

    /// Ollama-style variant — same shape, different wording/codes
    /// (`model_load_failed` vs `load_failed`) matching the pre-existing
    /// Ollama error responses.
    private func ollamaStyleSwapErrorResponse(_ err: ModelSwapError) -> Response {
        switch err {
        case .modelNotFound(let id):
            return errorResponse(status: .notFound, message: "Model not found: \(id)", code: "model_not_found")
        case .loadFailed(let id, let reason):
            return errorResponse(status: .internalServerError, message: "Failed to load \(id): \(reason)", code: "model_load_failed")
        }
    }

    /// The running ServiceGroup — held so `stop()` can trigger graceful shutdown.
    private var serviceGroup: ServiceGroup?
    private var serverTask: Task<Void, Error>?
    private var _listeningPort: Int?

    // Telemetry counters
    private var requestCount: Int = 0
    private var tokenCount: Int = 0
    private var startedAt: Date?

    // MARK: Public interface

    /// The port the server is actually listening on, or `nil` if not running.
    public var listeningPort: Int? { _listeningPort }

    /// `true` once the server has bound a port and is accepting connections.
    public var isRunning: Bool { _listeningPort != nil }

    // MARK: Init

    /// Default stall-watchdog timeout (SRV-4) when a caller doesn't
    /// specify one — mirrors `SettingsManager`'s persisted default.
    public static let defaultStallTimeoutSeconds: TimeInterval = 120

    /// Create a server without cold-swap support — a chat completion
    /// request whose `model` field doesn't match the engine's loaded
    /// model will fail at the engine layer. Back-compat convenience:
    /// wraps `engine` in a fixed provider (SRV-1's re-resolution is a
    /// no-op when there's only ever one engine instance, as with the CLI).
    public init(engine: any InferenceEngine, apiKey: String? = nil) {
        self.engineProvider = { engine }
        self.modelResolver = { _ in nil }
        self.modelLister = nil
        self.loadHook = nil
        self.inFlightHook = nil
        self.auxiliaryResidency = nil
        self.parameters = ModelParametersStore()
        self.apiKey = apiKey
        self.stallTimeoutSeconds = Self.defaultStallTimeoutSeconds
        self.batchServing = nil
    }

    /// Create a server with cold-swap support — chat completion
    /// requests naming a different model than currently loaded will
    /// trigger an unload + load before the request proceeds. Back-compat
    /// convenience — fixed provider, see `init(engine:apiKey:)`.
    public init(
        engine: any InferenceEngine,
        modelResolver: @escaping ModelResolver,
        apiKey: String? = nil
    ) {
        self.engineProvider = { engine }
        self.modelResolver = modelResolver
        self.modelLister = nil
        self.loadHook = nil
        self.inFlightHook = nil
        self.auxiliaryResidency = nil
        self.parameters = ModelParametersStore()
        self.apiKey = apiKey
        self.stallTimeoutSeconds = Self.defaultStallTimeoutSeconds
        self.batchServing = nil
    }

    /// Create a server with cold-swap + a custom load hook. Back-compat
    /// convenience — fixed provider, see `init(engine:apiKey:)`. Prefer
    /// `init(engineProvider:modelResolver:loadHook:inFlightHook:apiKey:stallTimeoutSeconds:)`
    /// for callers (like the GUI) whose active engine can change out from
    /// under a fixed reference.
    public init(
        engine: any InferenceEngine,
        modelResolver: @escaping ModelResolver,
        loadHook: @escaping LoadHook,
        apiKey: String? = nil
    ) {
        self.engineProvider = { engine }
        self.modelResolver = modelResolver
        self.modelLister = nil
        self.loadHook = loadHook
        self.inFlightHook = nil
        self.auxiliaryResidency = nil
        self.parameters = ModelParametersStore()
        self.apiKey = apiKey
        self.stallTimeoutSeconds = Self.defaultStallTimeoutSeconds
        self.batchServing = nil
    }

    /// Primary initialiser (SRV-1). `engineProvider` is invoked fresh on
    /// every request after `ensureModelLoaded` succeeds, so a caller whose
    /// active engine can change out from under it (the GUI's `ModelPool`
    /// mints a new `MLXSwiftEngine` per model) always generates against the
    /// model that's actually loaded. `inFlightHook` (POOL-3) lets the caller
    /// mark the active model busy in a pool one layer up; `auxiliaryResidency`
    /// (#130) lets that pool budget the reranker and the embedder the server
    /// keeps; `stallTimeoutSeconds` (SRV-4) bounds inter-chunk silence during
    /// generation — `<= 0` disables the watchdog. `parameters` is the store
    /// aliases and chat-template kwargs are read from; one on
    /// `~/.mac-mlx/model-params` by default.
    public init(
        engineProvider: @escaping @Sendable () async -> (any InferenceEngine)?,
        modelResolver: @escaping ModelResolver = { _ in nil },
        modelLister: ModelLister? = nil,
        loadHook: LoadHook? = nil,
        inFlightHook: InFlightHook? = nil,
        auxiliaryResidency: (any AuxiliaryResidency)? = nil,
        apiKey: String? = nil,
        stallTimeoutSeconds: TimeInterval = HummingbirdServer.defaultStallTimeoutSeconds,
        batchServing: (any BatchGenerationServing)? = nil,
        parameters: ModelParametersStore = ModelParametersStore()
    ) {
        self.engineProvider = engineProvider
        self.modelResolver = modelResolver
        self.modelLister = modelLister
        self.loadHook = loadHook
        self.inFlightHook = inFlightHook
        self.auxiliaryResidency = auxiliaryResidency
        self.parameters = parameters
        self.apiKey = apiKey
        self.stallTimeoutSeconds = stallTimeoutSeconds
        self.batchServing = batchServing
    }

    // MARK: Lifecycle

    /// Start the server on `preferredPort`, retrying up to +20 adjacent ports on bind failure.
    /// Returns the actual bound port.
    @discardableResult
    public func start(preferredPort: Int) async throws -> Int {
        guard !isRunning else { return _listeningPort! }

        startedAt = Date()

        let boundPort = try await attemptBind(startingAt: preferredPort)
        _listeningPort = boundPort
        return boundPort
    }

    /// Stop the server and release the port.
    ///
    /// Triggers a graceful shutdown of the underlying ServiceGroup and awaits
    /// full teardown so the port is released before this method returns.
    public func stop() async {
        if let group = serviceGroup {
            let task = serverTask
            serviceGroup = nil
            serverTask = nil
            _listeningPort = nil
            // Trigger graceful shutdown — this signals the ServiceGroup to stop
            // all its services (including the HTTP server) cleanly.
            await group.triggerGracefulShutdown()
            // Await the task so we know the port has been released.
            _ = try? await task?.value
        }
        // The engines kept for /v1/rerank and /v1/embeddings go with the
        // server (#130), once nothing is being served: a request still in
        // flight keeps the engine it confirmed, and one parked on the lock
        // would otherwise admit and install again after the slots were let go.
        await releaseAuxiliaryEngines()
    }

    // MARK: Private helpers

    private func attemptBind(startingAt preferredPort: Int) async throws -> Int {
        for offset in 0...20 {
            let port = preferredPort + offset
            if let actualPort = try? await bindServer(on: port) {
                return actualPort
            }
        }
        throw InferenceServiceError.noAvailablePort
    }

    /// Try to bind on the given port. Returns the actual bound port, or throws on failure.
    private func bindServer(on port: Int) async throws -> Int {
        // Use an AsyncStream to signal the bound port from `onServerRunning`.
        let (boundPortStream, continuation) = AsyncStream<Int>.makeStream()

        let router = buildRouter()
        let config = ApplicationConfiguration(
            address: .hostname("127.0.0.1", port: port),
            serverName: "macMLX"
        )

        let app = Application(
            router: router,
            configuration: config,
            onServerRunning: { channel in
                let actualPort = channel.localAddress?.port ?? port
                continuation.yield(actualPort)
                continuation.finish()
            }
        )

        // Build the ServiceGroup so we can trigger graceful shutdown later.
        let group = ServiceGroup(
            configuration: .init(
                services: [app],
                logger: app.logger
            )
        )

        let task = Task {
            do {
                try await group.run()
            } catch {
                // If the server fails to start (e.g. port in use), finish the
                // continuation so that `iterator.next()` below unblocks.
                continuation.finish()
                throw error
            }
        }
        self.serverTask = task
        self.serviceGroup = group

        // Race: wait for the port signal OR the task to fail (which finishes the stream).
        var iterator = boundPortStream.makeAsyncIterator()
        if let actual = await iterator.next() {
            return actual
        }

        // Stream finished without yielding a port — the task failed to bind.
        // Clean up: await task to propagate the error.
        self.serverTask = nil
        self.serviceGroup = nil
        do {
            try await task.value
        } catch {
            throw InferenceServiceError.portAlreadyInUse(port)
        }
        throw InferenceServiceError.portAlreadyInUse(port)
    }

    // MARK: Counters

    private func incrementRequest() { requestCount += 1 }
    func incrementTokens(_ n: Int) { tokenCount += n }

    // MARK: Router

    private func buildRouter() -> Router<BasicRequestContext> {
        let router = Router<BasicRequestContext>()

        // CORS — browser-based clients (Open WebUI, ChatGPT Next Web,
        // Cursor's embedded webview, etc.) enforce CORS on fetch and
        // fail with "fetch error" if Access-Control-Allow-Origin is
        // missing or not `*`. curl ignores CORS, which is why the
        // terminal worked while the UI didn't. `.all` is the right
        // setting for a localhost-only API bound to 127.0.0.1 — the
        // inbound reachability boundary is already the loopback
        // interface, not the origin check.
        router.add(middleware: CORSMiddleware(
            allowOrigin: .all,
            allowHeaders: [
                .accept, .authorization, .contentType, .origin, .userAgent
            ],
            allowMethods: [.get, .post, .head, .options, .put, .delete],
            allowCredentials: false,
            maxAge: .seconds(3600)
        ))

        // Request logging — see RequestLoggingMiddleware at the bottom
        // of this file. Must come before routes so every inbound request
        // (including ones that will 404 at route-matching time) is
        // observed.
        router.add(middleware: RequestLoggingMiddleware())

        // Bearer-token auth — when the server is configured with an API
        // key, gate every route except the health probes. Added after
        // logging so rejected requests still show up in the Logs tab.
        // An empty string counts as "no auth" (matches the nil default):
        // installing the middleware with "" would expect the literal
        // header "Bearer " and 401 every normal request — a bricked
        // server that provides no security either.
        if let apiKey, !apiKey.isEmpty {
            router.add(middleware: BearerAuthMiddleware(apiKey: apiKey))
        }

        // Capture self for use in route closures.
        // The actor reference is Sendable, so this is safe under Swift 6.
        let server = self

        // GET /health
        router.get("/health") { _, _ -> Response in
            await server.incrementRequest()
            return try await server.handleHealth()
        }

        // GET /v1/models
        router.get("/v1/models") { request, _ -> Response in
            await server.incrementRequest()
            return try await server.handleModels(request)
        }

        // GET /x/status
        router.get("/x/status") { _, _ -> Response in
            await server.incrementRequest()
            return try await server.handleStatus()
        }

        // POST /v1/chat/completions
        router.post("/v1/chat/completions") { request, context -> Response in
            await server.incrementRequest()
            return try await Self.withRequestImageFiles { imageFiles in
                try await server.handleChatCompletions(request: request, context: context, imageFiles: imageFiles)
            }
        }

        // POST /v1 alias — some OpenAI-compat clients ("Custom API"
        // configs in older front-ends, LM-Studio-style probes, etc.)
        // POST their full chat payload straight to the base URL root
        // rather than /v1/chat/completions. Route them through the
        // same handler. Covers `POST /v1`, `POST /`, and the legacy
        // `/v1/completions` text-completion path (we serve the same
        // chat-format response — sufficient for "did this model work?"
        // connectivity tests).
        router.post("/v1") { request, context -> Response in
            await server.incrementRequest()
            return try await Self.withRequestImageFiles { imageFiles in
                try await server.handleChatCompletions(request: request, context: context, imageFiles: imageFiles)
            }
        }
        router.post("/") { request, context -> Response in
            await server.incrementRequest()
            return try await Self.withRequestImageFiles { imageFiles in
                try await server.handleChatCompletions(request: request, context: context, imageFiles: imageFiles)
            }
        }
        router.post("/v1/completions") { request, context -> Response in
            await server.incrementRequest()
            return try await Self.withRequestImageFiles { imageFiles in
                try await server.handleChatCompletions(request: request, context: context, imageFiles: imageFiles)
            }
        }

        // POST /v1/messages — Anthropic Messages API compatibility.
        // Claude Code, the Anthropic SDKs, and other Anthropic-speaking
        // clients POST here. We translate to and from the same
        // GenerateRequest the OpenAI path uses so one engine serves both.
        router.post("/v1/messages") { request, context -> Response in
            await server.incrementRequest()
            return try await Self.withRequestImageFiles { imageFiles in
                try await server.handleAnthropicMessages(request: request, context: context, imageFiles: imageFiles)
            }
        }

        // POST /v1/messages/count_tokens — Anthropic token counting: the
        // prompt `/v1/messages` would render for the same body, counted by
        // the engine (see HummingbirdServer+CountTokens.swift).
        router.post("/v1/messages/count_tokens") { request, context -> Response in
            await server.incrementRequest()
            return try await Self.withRequestImageFiles { imageFiles in
                try await server.handleAnthropicCountTokens(request: request, context: context, imageFiles: imageFiles)
            }
        }

        // POST /v1/responses — OpenAI Responses API (v0.11). Codex and other
        // Responses clients POST here; translated statelessly onto the same
        // GenerateRequest and single-stream path as chat completions (see
        // HummingbirdServer+Responses.swift).
        router.post("/v1/responses") { request, context -> Response in
            await server.incrementRequest()
            return try await Self.withRequestImageFiles { imageFiles in
                try await server.handleResponses(request: request, context: context, imageFiles: imageFiles)
            }
        }

        // POST /v1/embeddings — OpenAI-compatible text embeddings (v0.5.2).
        // Served by the dedicated `EmbeddingEngine`, cold-swapped per model.
        router.post("/v1/embeddings") { request, context -> Response in
            await server.incrementRequest()
            return try await server.handleEmbeddings(request: request, context: context)
        }

        // POST /v1/rerank — bi-encoder rerank MVP (v0.5.2). Embeds the query
        // and documents with the same embedder and ranks by cosine similarity.
        router.post("/v1/rerank") { request, context -> Response in
            await server.incrementRequest()
            return try await server.handleRerank(request: request, context: context)
        }

        // POST /v1/audio/transcriptions — OpenAI-compatible speech-to-text
        // (v0.9 W1a). multipart/form-data; served by `AudioEngine`.
        router.post("/v1/audio/transcriptions") { request, context -> Response in
            await server.incrementRequest()
            return try await server.handleAudioTranscriptions(request: request, context: context)
        }

        // POST /v1/audio/speech — OpenAI-compatible text-to-speech (v0.9 W1a).
        // JSON in, raw audio bytes out. See `SpeechAudioFormat` for why the
        // default format is `wav` rather than OpenAI's `mp3`.
        router.post("/v1/audio/speech") { request, context -> Response in
            await server.incrementRequest()
            return try await server.handleAudioSpeech(request: request, context: context)
        }

        // POST /x/models/load
        router.post("/x/models/load") { request, context -> Response in
            await server.incrementRequest()
            return try await server.handleLoadModel(request: request, context: context)
        }

        // POST /x/models/unload
        router.post("/x/models/unload") { request, context -> Response in
            await server.incrementRequest()
            return try await server.handleUnloadModel(request: request, context: context)
        }

        // Root + /v1 "discovery" routes. OpenAI-compat clients (Open WebUI,
        // Cursor custom model, etc.) often probe these before committing
        // to the real endpoints; returning a tiny JSON body is friendlier
        // than letting them 404 and show "fetch error".
        router.get("/") { _, _ -> Response in
            await server.incrementRequest()
            return try await server.handleRootInfo()
        }
        // Hummingbird normalises trailing slashes, so `/v1` and `/v1/`
        // resolve to the same route — registering both throws at
        // runtime ("GET already has a handler"). A single registration
        // covers both shapes.
        router.get("/v1") { _, _ -> Response in
            await server.incrementRequest()
            return try await server.handleRootInfo()
        }

        // Health-check alias. Many clients probe /v1/health rather than
        // the bare /health we already expose.
        router.get("/v1/health") { _, _ -> Response in
            await server.incrementRequest()
            return try await server.handleHealth()
        }

        // Status alias under /v1 for clients that don't know about /x/.
        router.get("/v1/status") { _, _ -> Response in
            await server.incrementRequest()
            return try await server.handleStatus()
        }

        // Ollama-compatible API surface. Zed's "Ollama" provider, some
        // translation extensions, and misc CLIs probe these paths. We
        // translate to and from the equivalent OpenAI shape internally
        // so the same engine handles both protocols.
        router.get("/api/version") { _, _ -> Response in
            await server.incrementRequest()
            return try await server.handleOllamaVersion()
        }
        router.get("/api/tags") { request, _ -> Response in
            await server.incrementRequest()
            return try await server.handleOllamaTags(request)
        }
        router.post("/api/chat") { request, context -> Response in
            await server.incrementRequest()
            return try await server.handleOllamaChat(request: request, context: context)
        }
        router.post("/api/generate") { request, context -> Response in
            await server.incrementRequest()
            return try await server.handleOllamaGenerate(request: request, context: context)
        }
        router.post("/api/show") { _, _ -> Response in
            await server.incrementRequest()
            return try await server.handleOllamaShow()
        }

        // Defensive: some users misconfigure client base URL as
        // `http://localhost:8000/v1/chat/completions` (full endpoint path)
        // instead of `http://localhost:8000/v1` (base). The client then
        // appends `/chat/completions` on top, producing the doubled path.
        // Route the doubled form to the same handler.
        router.post("/v1/chat/completions/chat/completions") { request, context -> Response in
            await server.incrementRequest()
            return try await Self.withRequestImageFiles { imageFiles in
                try await server.handleChatCompletions(request: request, context: context, imageFiles: imageFiles)
            }
        }

        return router
    }

    // MARK: Route handlers

    private func handleHealth() throws -> Response {
        return try jsonResponse(["status": "ok"])
    }

    /// Minimal discovery payload. Returned at `/`, `/v1`, `/v1/` so
    /// OpenAI-compat clients that probe the root don't see a bare 404.
    private func handleRootInfo() throws -> Response {
        return try jsonResponseAny([
            "object": "api",
            "name": "macMLX",
            "version": "0.3.6",
            "openai_compatible": true,
            "endpoints": [
                "/v1/models",
                "/v1/chat/completions",
                "/v1/health",
                "/v1/status"
            ]
        ])
    }

    private func handleModels(_ request: Request) async throws -> Response {
        let data = await servableModelIDs(includeLibrary: Self.listsModelLibrary(request)).map { ["id": $0, "object": "model", "owned_by": "local"] }
        let body: [String: Any] = ["object": "list", "data": data]
        return try jsonResponseAny(body)
    }

    /// The models a request can name, as `GET /v1/models` and `/api/tags`
    /// report them: the loaded one first, then, with `includeLibrary`, every
    /// other chat model the lister finds in id order (text and vision;
    /// embedders, rerankers and audio models are served elsewhere), each under
    /// its user-facing alias when one is set (v0.5.1). Xcode 27's locally
    /// hosted provider reads an empty list as a failed connection, so listing
    /// only the loaded model left it unusable until a model was loaded by hand.
    func servableModelIDs(includeLibrary: Bool = true) async -> [String] {
        let loaded = await engineProvider()?.loadedModel
        var models = loaded.map { [$0] } ?? []
        if includeLibrary {
            models += (await modelLister?() ?? [])
                .filter { ($0.format == .mlx || $0.format == .mlxVLM) && $0.id != loaded?.id }
                .sorted { $0.id.localizedStandardCompare($1.id) == .orderedAscending }
        }
        var ids: [String] = []
        for model in models {
            let id = await reportedModelID(model.id)
            if !ids.contains(id) { ids.append(id) }
        }
        return ids
    }

    /// The id a model is reported under: its alias when one is set, else its
    /// directory id. An empty alias counts as none.
    private func reportedModelID(_ modelID: String) async -> String {
        let params = await parameters.load(for: modelID)
        if let alias = params.alias, !alias.isEmpty { return alias }
        return modelID
    }

    private func handleStatus() async throws -> Response {
        let loaded = await engineProvider()?.loadedModel
        let uptime = startedAt.map { Date().timeIntervalSince($0) } ?? 0
        let totalMemory = MemoryProbe.totalMemoryGB()

        var body: [String: Any] = [
            "status": loaded != nil ? "loaded" : "idle",
            "memory_used_gb": MemoryProbe.residentMemoryGB(),
            "memory_total_gb": totalMemory,
            "uptime_seconds": uptime,
            "requests_total": requestCount,
            "tokens_generated_total": tokenCount,
        ]
        if let m = loaded {
            body["loaded_model"] = m.id
        } else {
            body["loaded_model"] = NSNull()
        }
        body["reranker"] = rerankResidentID.map { $0 as Any } ?? NSNull()
        body["embedder"] = embedderResidentID.map { $0 as Any } ?? NSNull()
        return try jsonResponseAny(body)
    }

    private func handleChatCompletions(
        request: Request,
        context: BasicRequestContext,
        imageFiles: RequestImageFiles
    ) async throws -> Response {
        let buffer = try await request.body.collect(upTo: context.maxUploadSize)
        guard let data = buffer.getData(at: buffer.readerIndex, length: buffer.readableBytes) else {
            return errorResponse(
                status: .badRequest,
                message: "Empty request body",
                code: "invalid_request_error"
            )
        }

        let chatReq: ChatCompletionRequest
        do {
            chatReq = try JSONKeyOrder.decode(ChatCompletionRequest.self, from: data)
        } catch {
            // Legacy text-completions fallback (P3-1): `/v1/completions` (and
            // the `POST /` / `POST /v1` aliases) historically carry a bare
            // `prompt` with NO `messages`, so the chat decode above fails. Wrap
            // `prompt` into a single user turn and continue — these routes serve
            // the same chat-format response the route comment promises. A body
            // that is neither shape falls through to the original 400.
            guard let legacy = try? JSONDecoder().decode(LegacyCompletionRequest.self, from: data) else {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid JSON: \(error.localizedDescription)",
                    code: "invalid_request_error"
                )
            }
            chatReq = ChatCompletionRequest(
                model: legacy.model,
                messages: [ChatCompletionRequest.Message(
                    role: "user",
                    content: .string(legacy.prompt),
                    tool_calls: nil,
                    tool_call_id: nil,
                    reasoning_content: nil,
                    reasoning: nil
                )],
                stream: legacy.stream,
                temperature: legacy.temperature,
                top_p: legacy.top_p,
                max_tokens: legacy.max_tokens,
                max_completion_tokens: nil,
                // Legacy text-completions bodies carry no tools.
                tools: nil,
                tool_choice: nil,
                draft_model: legacy.draft_model,
                num_draft_tokens: legacy.num_draft_tokens,
                // Legacy text-completions bodies carry no response_format.
                response_format: nil,
                // Track E extensions are honored on the legacy route too.
                logit_bias: legacy.logit_bias,
                logprobs: legacy.logprobs,
                top_logprobs: legacy.top_logprobs,
                xtc_probability: legacy.xtc_probability,
                xtc_threshold: legacy.xtc_threshold,
                kv_bits: legacy.kv_bits,
                kv_group_size: legacy.kv_group_size,
                quantized_kv_start: legacy.quantized_kv_start,
                adapters: legacy.adapters,
                stream_options: legacy.stream_options,
                reasoning_effort: nil
            )
        }

        // Map the messages, dropping unknown roles. Multimodal `content` arrays are split here:
        // text parts → `content`, image_url data URLs → `images` via
        // `extractImages()`. Tool history is fully wired (agent-tools wave):
        // assistant `tool_calls` → `ChatMessage.toolCalls`, and `role:"tool"`
        // turns → `.tool` messages carrying `tool_call_id`, so a chat template
        // that asserts call ↔ result pairing is satisfied. A malformed tool
        // block is a 400 (never a silent drop).
        //
        // The system and developer turns are then placed as on `/v1/responses`:
        // the leading ones become the system prompt, which GenerateRequest
        // prepends itself, and a later one stays at its position as user text,
        // since Qwen3 / Gemma / other strict templates reject a second system
        // turn.
        let systemPrompt: String?
        let messages: [ChatMessage]
        do {
            (systemPrompt, messages) = MidConversationSystemFolding.fold(
                try decodeOpenAIMessages(chatReq.messages, imageFiles: imageFiles), appendsToToolTurns: false)
        } catch let error as ToolHistoryDecodeError {
            return errorResponse(
                status: .badRequest,
                message: error.message,
                code: "invalid_request_error"
            )
        }

        let params = GenerationParameters(
            temperature: chatReq.temperature ?? 0.7,
            topP: chatReq.top_p ?? 0.95,
            maxTokens: chatReq.max_completion_tokens ?? chatReq.max_tokens ?? Self.defaultMaxOutputTokens,
            stream: chatReq.stream ?? false,
            // Track E — the `GenerationParameters` initializer clamps every one of
            // these (see its clamp helpers), so a hostile/malformed value can't
            // reach the engine unbounded.
            logitBias: GenerationParameters.logitBias(fromOpenAI: chatReq.logit_bias),
            xtcProbability: chatReq.xtc_probability.map { Float($0) },
            xtcThreshold: chatReq.xtc_threshold.map { Float($0) },
            logprobs: chatReq.logprobs ?? false,
            topLogprobs: chatReq.top_logprobs,
            kvBits: chatReq.kv_bits,
            kvGroupSize: chatReq.kv_group_size,
            quantizedKVStart: chatReq.quantized_kv_start
        )

        // Tool pass-through (v0.5, OpenAI `/v1/chat/completions` only): forward
        // the request's `tools` into the chat template unless `tool_choice` is
        // the string "none", which suppresses tool use entirely. Passing an
        // empty `tools` array through is harmless — the engine gates its
        // tool-call detector on `tools?.isEmpty == false`, so `[]` behaves like
        // "no tools". Fine-grained forcing (a `tool_choice` object naming one
        // function) is a documented follow-up; any non-"none" value here means
        // "offer the tools".
        let toolChoiceIsNone: Bool
        if case .string("none") = chatReq.tool_choice {
            toolChoiceIsNone = true
        } else {
            toolChoiceIsNone = false
        }
        let toolsToSend = toolChoiceIsNone ? nil : chatReq.tools

        // Track C: decode + validate `response_format`. Unsupported schema
        // features or malformed bodies are rejected here with a 400 (aligned
        // with every other request-validation 400 on this path) rather than
        // silently downgraded.
        let responseFormat: ResponseFormat?
        do {
            responseFormat = try ResponseFormatDecoder.decode(chatReq.response_format)
        } catch let error as ResponseFormatError {
            return errorResponse(
                status: .badRequest,
                message: error.description,
                code: "invalid_request_error"
            )
        }

        // A vision request (image attachments) combined with `response_format`
        // (structured output) is rejected here, before generation starts, rather
        // than silently degraded: the VLM decode path carries no constraint mask,
        // so it would ignore the schema entirely (project rule: no silent
        // degradation). Checked at the request boundary — the same 400 the other
        // unsupported combos on this path return — because an engine-side throw
        // would surface mid-stream (headers already sent) rather than as a clean 400.
        if responseFormat != nil, messages.contains(where: { !$0.images.isEmpty }) {
            return errorResponse(
                status: .badRequest,
                message: "`response_format` (structured output) is not supported together "
                    + "with image inputs (vision) in this version.",
                code: "invalid_request_error"
            )
        }

        // `tools` + `response_format` together is rejected here too, symmetric with
        // the image/logprobs combo guards on this path. `toolsToSend` (post
        // `tool_choice:"none"` filtering) is the same signal the engine gates
        // `hasTools` on, so a request whose tools were suppressed via
        // `tool_choice:"none"` is unaffected. Without this, the request was
        // silently ACCEPTED and only degraded deep in the engine — `makeToolProcessor`
        // (Track E) disables just the tool-call PROCESSOR for this combination
        // (grammar-constrained output can't contain tool-call syntax anyway), which
        // is correct as defense-in-depth for the GUI's direct (non-HTTP)
        // `engine.generate` call, but left the HTTP path as the one unsupported
        // combo that didn't 400 like every sibling guard here.
        if responseFormat != nil, toolsToSend?.isEmpty == false {
            return errorResponse(
                status: .badRequest,
                message: "`tools` is not supported together with `response_format` "
                    + "(structured output) in this version.",
                code: "invalid_request_error"
            )
        }

        // Track E combination guards: reject combinations the engine cannot
        // honor, rather than silently dropping a requested feature. `logprobs`
        // capture is not composed with the constraint mask (structured output)
        // and cannot ride the speculative-decoding iterator, so both are 400s.
        // OpenAI semantics: `top_logprobs` requires `logprobs: true`.
        if !params.logprobs, let top = chatReq.top_logprobs, top > 0 {
            return errorResponse(
                status: .badRequest,
                message: "`top_logprobs` requires `logprobs` to be true.",
                code: "invalid_request_error"
            )
        }
        if params.logprobs {
            if responseFormat != nil {
                return errorResponse(
                    status: .badRequest,
                    message: "`logprobs` is not supported together with `response_format` "
                        + "(structured output) in this version.",
                    code: "invalid_request_error"
                )
            }
            if chatReq.draft_model != nil {
                return errorResponse(
                    status: .badRequest,
                    message: "`logprobs` is not supported together with `draft_model` "
                        + "(speculative decoding) in this version.",
                    code: "invalid_request_error"
                )
            }
        }

        let configuredTemplateKwargs = await templateKwargs(
            for: chatReq.model, effort: chatReq.reasoning_effort)
        if responseFormat != nil, configuredTemplateKwargs?["enable_thinking"] == .bool(true) {
            await LogManager.shared.debug(
                "response_format set: the per-model enable_thinking=true is overridden "
                    + "to false for this request (a constrained answer cannot think)",
                category: .inference)
        }
        let genRequest = GenerateRequest(
            model: chatReq.model,
            messages: messages,
            systemPrompt: systemPrompt,
            parameters: params,
            templateKwargs: Self.effectiveTemplateKwargs(
                configuredTemplateKwargs, constrainedBy: responseFormat),
            tools: toolsToSend,
            draftModelID: chatReq.draft_model,
            numDraftTokens: chatReq.num_draft_tokens,
            responseFormat: responseFormat,
            adapters: chatReq.adapters
        )

        // Cold-swap (v0.3.3) is no longer resolved here. SRV-2: the swap
        // must happen atomically with the generation lock, so each
        // responder below calls `beginGeneration(genRequest.model)` itself
        // (acquire → swap → re-resolve engine, all under the lock) instead
        // of us doing it here, unlocked, ahead of time.
        let wantsStream = chatReq.stream ?? false
        // `stream_options.include_usage` only means something on a stream; a
        // non-streaming body already carries `usage`, so it is ignored there.
        let includeUsage = wantsStream && (chatReq.stream_options?.include_usage ?? false)
        let exposeCacheFigures = Self.exposeCacheFigures(request)

        // A2d: route an eligible request to the continuous-batching path when a
        // seam is installed and accepts it. `submit` returning nil — no seam, a
        // VLM/uncoverable resident model, or a non-resident model — falls through
        // to the legacy single-stream responders below, byte-for-byte unchanged
        // and with no batched work performed (so no double-billing on fallback).
        // Only this OpenAI chat path (and its legacy `/v1/completions` alias,
        // which decodes into the same `chatReq`) is ever batched; every other
        // endpoint keeps the existing single-stream path untouched.
        // Track E: any per-request sampling/adapter feature the batched step
        // evaluator can't honor forces the single-stream path (see
        // `BatchRoutingPolicy`), and so does a request offering tools, whose
        // calls only the single-stream responders parse.
        let hasUnbatchableSamplingFeature =
            params.logitBias != nil
            || params.logprobs
            || (params.xtcProbability ?? 0) > 0
            || params.kvBits != nil
            || genRequest.adapters != nil
        if BatchRoutingPolicy.shouldAttemptBatch(
            batchingEnabled: batchServing != nil,
            hasDraftModel: genRequest.draftModelID != nil,
            hasResponseFormat: genRequest.responseFormat != nil,
            hasUnbatchableSamplingFeature: hasUnbatchableSamplingFeature,
            hasTools: !(genRequest.tools?.isEmpty ?? true)
        ) {
            // MEDIUM#3: resolve the in-flight key the same alias-aware way the
            // single-stream path does (mirrors the resolve at ~line 1897) — the
            // resident model's own id when one is loaded, falling back to the
            // request's raw `model` field otherwise.
            let batchModelID = await engineProvider()?.loadedModel?.id ?? genRequest.model
            // MEDIUM#2 / POOL-3: mark in-flight BEFORE calling `submit`, not
            // after. Per the seam's contract (`submit` is a billing/timing
            // anchor — see `BatchGenerationServing`), admission IS the start of
            // decode, so by the time `submit` returns the row may already be
            // running; marking afterward would leave a window where a
            // concurrent load could LRU-evict the model out from under an
            // already-decoding row.
            await markInFlight(batchModelID, true)
            if let batchStream = await batchServing?.submit(genRequest) {
                // Submit accepted the row: ownership of the "false" mark passes
                // to the batch responder's own `defer`. Neither responder marks
                // `true` again — that would double-count.
                if wantsStream {
                    return batchStreamingChatResponse(genRequest: genRequest, modelID: batchModelID, stream: batchStream, includeUsage: includeUsage, exposeCacheFigures: exposeCacheFigures)
                } else {
                    return try await batchNonStreamingChatResponse(genRequest: genRequest, modelID: batchModelID, stream: batchStream, exposeCacheFigures: exposeCacheFigures)
                }
            }
            // Submit declined (nil): undo the speculative mark before falling
            // through to the legacy single-stream path below, which marks
            // in-flight itself — leaving this mark set would double-count.
            await markInFlight(batchModelID, false)
        }

        if wantsStream {
            return try await streamingChatResponse(genRequest: genRequest, includeUsage: includeUsage, exposeCacheFigures: exposeCacheFigures)
        } else {
            return try await nonStreamingChatResponse(genRequest: genRequest, exposeCacheFigures: exposeCacheFigures)
        }
    }

    // MARK: - Ollama compatibility

    /// Ollama `/api/version` — tiny JSON describing our API level.
    /// Clients use this as a reachability probe before issuing real
    /// requests; returning a value that looks like Ollama is enough.
    private func handleOllamaVersion() throws -> Response {
        return try jsonResponse([
            "version": "0.3.6-macmlx"
        ])
    }

    /// Ollama `/api/tags` — list of locally-available models. We
    /// translate from our existing `/v1/models` shape into Ollama's
    /// `{"models":[{name, size, modified_at, digest, details}]}` shape.
    private func handleOllamaTags(_ request: Request) async throws -> Response {
        // The same models as `GET /v1/models`, in Ollama's shape.
        let entries: [[String: Any]] = await servableModelIDs(
            includeLibrary: Self.listsModelLibrary(request)
        ).map { id in
            [
                "name": id,
                "model": id,
                "modified_at": ISO8601DateFormatter().string(from: Date()),
                "size": 0,
                "digest": "",
                "details": [
                    "format": "mlx",
                    "family": "",
                    "parameter_size": "",
                    "quantization_level": ""
                ] as [String: Any]
            ]
        }
        return try jsonResponseAny([
            "models": entries
        ])
    }

    /// Ollama `/api/show` — minimal metadata response. Returns an empty-ish
    /// envelope so probing clients don't 404.
    private func handleOllamaShow() throws -> Response {
        return try jsonResponseAny([
            "modelfile": "",
            "parameters": "",
            "template": "",
            "details": [
                "format": "mlx",
                "family": "",
                "parameter_size": "",
                "quantization_level": ""
            ] as [String: Any]
        ])
    }

    /// Ollama `/api/chat` — translates to OpenAI-shape internally then
    /// serialises the response back into Ollama's envelope.
    private func handleOllamaChat(
        request: Request,
        context: BasicRequestContext
    ) async throws -> Response {
        let buffer = try await request.body.collect(upTo: context.maxUploadSize)
        guard let data = buffer.getData(at: buffer.readerIndex, length: buffer.readableBytes) else {
            return errorResponse(status: .badRequest, message: "Empty request body", code: "invalid_request_error")
        }
        let req: OllamaChatRequest
        do {
            req = try JSONDecoder().decode(OllamaChatRequest.self, from: data)
        } catch {
            return errorResponse(status: .badRequest, message: "Invalid JSON: \(error.localizedDescription)", code: "invalid_request_error")
        }

        let systemPrompt = req.messages.first(where: { $0.role == "system" })?.content
        let messages: [ChatMessage] = req.messages.compactMap { msg in
            // The agent-tools wave wired full tool history on the OpenAI and
            // Anthropic surfaces only. Ollama's `/api/chat` tool wire-format
            // differs (assistant `tool_calls[].function.arguments` is an OBJECT,
            // not a JSON string; results route by `tool_name`; calls carry no
            // `id`) AND this endpoint's response side emits no `tool_calls`, so a
            // working loop would need its own encode half too. Out of scope for
            // this wave: `.tool` turns are dropped rather than decoded
            // half-formed (which could trip a chat-template pairing assertion).
            guard let role = MessageRole(rawValue: msg.role),
                  role != .system, role != .tool
            else { return nil }
            return ChatMessage(role: role, content: msg.content)
        }

        let params = GenerationParameters(
            temperature: req.options?.temperature ?? 0.7,
            topP: req.options?.top_p ?? 0.95,
            maxTokens: req.options?.num_predict ?? 2048,
            stream: req.stream ?? false
        )

        let genRequest = GenerateRequest(
            model: req.model,
            messages: messages,
            systemPrompt: systemPrompt,
            parameters: params,
            templateKwargs: await templateKwargs(for: req.model)
        )

        // Cold-swap (SRV-2): resolved inside each responder, atomically with
        // the generation lock — see `beginGeneration`.
        //
        // Ollama defaults stream=true when omitted (opposite of OpenAI).
        // Zed, Immersive Translate, and most Ollama CLIs expect NDJSON
        // streaming unless they explicitly opt out.
        let wantsStream = req.stream ?? true
        if wantsStream {
            return try await streamingOllamaChatResponse(model: req.model, genRequest: genRequest)
        }
        return try await nonStreamingOllamaChatResponse(model: req.model, genRequest: genRequest)
    }

    /// Non-streaming Ollama /api/chat response. Shape:
    /// `{"model":"…","created_at":"…","message":{"role":"assistant","content":"…"},"done":true}`.
    private func nonStreamingOllamaChatResponse(model: String, genRequest: GenerateRequest) async throws -> Response {
        let engine: any InferenceEngine
        do {
            engine = try await beginGeneration(genRequest.model)
        } catch let err as ModelSwapError {
            return ollamaStyleSwapErrorResponse(err)
        }
        defer { Task { [weak self] in await self?.releaseGenerationLock() } }

        let modelID = await engine.loadedModel?.id ?? genRequest.model
        await markInFlight(modelID, true)
        defer { Task { [weak self] in await self?.markInFlight(modelID, false) } }

        let stream = await engine.generate(genRequest)
        let box = ChunkIteratorBox(stream)
        var fullText = ""
        loop: while true {
            switch try await nextGenerationStep(box, stallTimeout: stallTimeoutSeconds) {
            case .finished:
                break loop
            case .stalled:
                return errorResponse(
                    status: .gatewayTimeout,
                    message: "Generation stalled: no output for over \(Int(stallTimeoutSeconds))s.",
                    code: "generation_stalled"
                )
            case .chunk(let chunk):
                fullText += chunk.text
            }
        }
        return try jsonResponseAny([
            "model": model,
            "created_at": ISO8601DateFormatter().string(from: Date()),
            "message": [
                "role": "assistant",
                "content": fullText
            ] as [String: Any],
            "done": true
        ])
    }

    /// Streaming Ollama /api/chat — NDJSON (one JSON object per line,
    /// newline-delimited). Each line contains a partial assistant
    /// message; final line has `done:true`. This is the default when
    /// an Ollama-compat client doesn't explicitly set `stream:false`,
    /// so covers Zed, Immersive Translate, Ollama CLI, and most other
    /// Ollama-speaking tools.
    private func streamingOllamaChatResponse(model: String, genRequest: GenerateRequest) async throws -> Response {
        // A1: cheap pre-flight resolve check (no load, no lock) — reject
        // an unknown model with a real 404 before any streaming headers
        // are sent. The real (locked) resolve+load still happens inside
        // the ResponseBody closure below; SRV-2 atomicity is unchanged.
        let modelIsResolvable = await canResolveModel(model)
        if !modelIsResolvable {
            return ollamaStyleSwapErrorResponse(.modelNotFound(id: model))
        }

        // Lock-scope invariant (SRV-2/SRV-3): acquire, cold-swap, and
        // generate ALL happen inside the writer closure — see the
        // invariant comment above `acquireGenerationLock()`.
        let startedAt = Date()
        let server = self

        let responseBody = ResponseBody { writer in
            var completionTokens = 0

            let engine: any InferenceEngine
            do {
                engine = try await server.beginGeneration(genRequest.model)
            } catch {
                let msg = error.localizedDescription.jsonEscaped
                var buf = ByteBuffer()
                buf.writeString("{\"error\":\"\(msg)\",\"done\":true}\n")
                try? await writer.write(buf)
                try? await writer.finish(nil)
                return
            }
            defer { Task { await server.releaseGenerationLock() } }

            let modelID = await engine.loadedModel?.id ?? model
            await server.markInFlight(modelID, true)
            defer { Task { await server.markInFlight(modelID, false) } }

            let stream = await engine.generate(genRequest)
            let stallTimeout = await server.stallTimeoutSeconds
            let box = ChunkIteratorBox(stream)
            do {
                loop: while true {
                    switch try await nextGenerationStep(box, stallTimeout: stallTimeout) {
                    case .finished:
                        break loop
                    case .stalled:
                        var buf = ByteBuffer()
                        buf.writeString("{\"error\":\"Generation stalled: no output for over \(Int(stallTimeout))s.\",\"done\":true}\n")
                        try? await writer.write(buf)
                        try? await writer.finish(nil)
                        await server.incrementTokens(completionTokens)
                        return
                    case .chunk(let chunk):
                        // P3-4: accumulate the engine's real completion-token
                        // count (delivered on the terminal chunk's usage), not
                        // the number of SSE/NDJSON frames.
                        if let usage = chunk.usage { completionTokens = usage.completionTokens }
                        let payload: [String: Any] = [
                            "model": model,
                            "created_at": ISO8601DateFormatter().string(from: Date()),
                            "message": [
                                "role": "assistant",
                                "content": chunk.text
                            ] as [String: Any],
                            "done": false
                        ]
                        let jsonData = try JSONSerialization.data(withJSONObject: payload)
                        var buf = ByteBuffer()
                        buf.writeBytes(jsonData)
                        buf.writeString("\n")
                        try await writer.write(buf)
                    }
                }
            } catch {
                let msg = error.localizedDescription.jsonEscaped
                var buf = ByteBuffer()
                buf.writeString("{\"error\":\"\(msg)\",\"done\":true}\n")
                try? await writer.write(buf)
                try? await writer.finish(nil)
                await server.incrementTokens(completionTokens)
                return
            }

            // Final frame: empty content + done:true with timing stats.
            let totalNanos = Int(Date().timeIntervalSince(startedAt) * 1_000_000_000)
            let donePayload: [String: Any] = [
                "model": model,
                "created_at": ISO8601DateFormatter().string(from: Date()),
                "message": [
                    "role": "assistant",
                    "content": ""
                ] as [String: Any],
                "done": true,
                "done_reason": "stop",
                "total_duration": totalNanos
            ]
            let doneData = try JSONSerialization.data(withJSONObject: donePayload)
            var doneBuf = ByteBuffer()
            doneBuf.writeBytes(doneData)
            doneBuf.writeString("\n")
            try await writer.write(doneBuf)
            try await writer.finish(nil)
            await server.incrementTokens(completionTokens)
        }

        var headers = HTTPFields()
        headers[.contentType] = "application/x-ndjson"
        headers[.cacheControl] = "no-cache"
        headers[.connection] = "keep-alive"
        return Response(status: .ok, headers: headers, body: responseBody)
    }

    /// Ollama `/api/generate` — text completion. Translate to our
    /// chat shape by wrapping the prompt in a single user message.
    private func handleOllamaGenerate(
        request: Request,
        context: BasicRequestContext
    ) async throws -> Response {
        let buffer = try await request.body.collect(upTo: context.maxUploadSize)
        guard let data = buffer.getData(at: buffer.readerIndex, length: buffer.readableBytes) else {
            return errorResponse(status: .badRequest, message: "Empty request body", code: "invalid_request_error")
        }
        let req: OllamaGenerateRequest
        do {
            req = try JSONDecoder().decode(OllamaGenerateRequest.self, from: data)
        } catch {
            return errorResponse(status: .badRequest, message: "Invalid JSON: \(error.localizedDescription)", code: "invalid_request_error")
        }

        let params = GenerationParameters(
            temperature: req.options?.temperature ?? 0.7,
            topP: req.options?.top_p ?? 0.95,
            maxTokens: req.options?.num_predict ?? 2048,
            stream: req.stream ?? false
        )

        let genRequest = GenerateRequest(
            model: req.model,
            messages: [ChatMessage(role: .user, content: req.prompt)],
            systemPrompt: req.system,
            parameters: params,
            templateKwargs: await templateKwargs(for: req.model)
        )

        // Cold-swap (SRV-2): resolved inside each responder, atomically with
        // the generation lock — see `beginGeneration`.
        let wantsStream = req.stream ?? true
        if wantsStream {
            return try await streamingOllamaGenerateResponse(model: req.model, genRequest: genRequest)
        }

        let engine: any InferenceEngine
        do {
            engine = try await beginGeneration(genRequest.model)
        } catch let err as ModelSwapError {
            return ollamaStyleSwapErrorResponse(err)
        }
        defer { Task { [weak self] in await self?.releaseGenerationLock() } }

        let modelID = await engine.loadedModel?.id ?? genRequest.model
        await markInFlight(modelID, true)
        defer { Task { [weak self] in await self?.markInFlight(modelID, false) } }

        let stream = await engine.generate(genRequest)
        let box = ChunkIteratorBox(stream)
        var fullText = ""
        loop: while true {
            switch try await nextGenerationStep(box, stallTimeout: stallTimeoutSeconds) {
            case .finished:
                break loop
            case .stalled:
                return errorResponse(
                    status: .gatewayTimeout,
                    message: "Generation stalled: no output for over \(Int(stallTimeoutSeconds))s.",
                    code: "generation_stalled"
                )
            case .chunk(let chunk):
                fullText += chunk.text
            }
        }
        return try jsonResponseAny([
            "model": req.model,
            "created_at": ISO8601DateFormatter().string(from: Date()),
            "response": fullText,
            "done": true
        ])
    }

    /// Streaming Ollama /api/generate — NDJSON, each line
    /// `{"model":...,"response":"partial","done":false}`.
    private func streamingOllamaGenerateResponse(model: String, genRequest: GenerateRequest) async throws -> Response {
        // A1: cheap pre-flight resolve check (no load, no lock) — reject
        // an unknown model with a real 404 before any streaming headers
        // are sent. The real (locked) resolve+load still happens inside
        // the ResponseBody closure below; SRV-2 atomicity is unchanged.
        // (Same gap as the /api/chat streaming path — /api/generate hits
        // the identical `beginGeneration`-inside-the-closure shape.)
        let modelIsResolvable = await canResolveModel(model)
        if !modelIsResolvable {
            return ollamaStyleSwapErrorResponse(.modelNotFound(id: model))
        }

        // Lock-scope invariant (SRV-2/SRV-3): acquire, cold-swap, and
        // generate ALL happen inside the writer closure.
        let startedAt = Date()
        let server = self

        let responseBody = ResponseBody { writer in
            var completionTokens = 0

            let engine: any InferenceEngine
            do {
                engine = try await server.beginGeneration(genRequest.model)
            } catch {
                let msg = error.localizedDescription.jsonEscaped
                var buf = ByteBuffer()
                buf.writeString("{\"error\":\"\(msg)\",\"done\":true}\n")
                try? await writer.write(buf)
                try? await writer.finish(nil)
                return
            }
            defer { Task { await server.releaseGenerationLock() } }

            let modelID = await engine.loadedModel?.id ?? model
            await server.markInFlight(modelID, true)
            defer { Task { await server.markInFlight(modelID, false) } }

            let stream = await engine.generate(genRequest)
            let stallTimeout = await server.stallTimeoutSeconds
            let box = ChunkIteratorBox(stream)
            do {
                loop: while true {
                    switch try await nextGenerationStep(box, stallTimeout: stallTimeout) {
                    case .finished:
                        break loop
                    case .stalled:
                        var buf = ByteBuffer()
                        buf.writeString("{\"error\":\"Generation stalled: no output for over \(Int(stallTimeout))s.\",\"done\":true}\n")
                        try? await writer.write(buf)
                        try? await writer.finish(nil)
                        await server.incrementTokens(completionTokens)
                        return
                    case .chunk(let chunk):
                        // P3-4: accumulate the engine's real completion-token
                        // count (delivered on the terminal chunk's usage), not
                        // the number of SSE/NDJSON frames.
                        if let usage = chunk.usage { completionTokens = usage.completionTokens }
                        let payload: [String: Any] = [
                            "model": model,
                            "created_at": ISO8601DateFormatter().string(from: Date()),
                            "response": chunk.text,
                            "done": false
                        ]
                        let jsonData = try JSONSerialization.data(withJSONObject: payload)
                        var buf = ByteBuffer()
                        buf.writeBytes(jsonData)
                        buf.writeString("\n")
                        try await writer.write(buf)
                    }
                }
            } catch {
                let msg = error.localizedDescription.jsonEscaped
                var buf = ByteBuffer()
                buf.writeString("{\"error\":\"\(msg)\",\"done\":true}\n")
                try? await writer.write(buf)
                try? await writer.finish(nil)
                await server.incrementTokens(completionTokens)
                return
            }
            let totalNanos = Int(Date().timeIntervalSince(startedAt) * 1_000_000_000)
            let donePayload: [String: Any] = [
                "model": model,
                "created_at": ISO8601DateFormatter().string(from: Date()),
                "response": "",
                "done": true,
                "done_reason": "stop",
                "total_duration": totalNanos
            ]
            let doneData = try JSONSerialization.data(withJSONObject: donePayload)
            var doneBuf = ByteBuffer()
            doneBuf.writeBytes(doneData)
            doneBuf.writeString("\n")
            try await writer.write(doneBuf)
            try await writer.finish(nil)
            await server.incrementTokens(completionTokens)
        }

        var headers = HTTPFields()
        headers[.contentType] = "application/x-ndjson"
        headers[.cacheControl] = "no-cache"
        headers[.connection] = "keep-alive"
        return Response(status: .ok, headers: headers, body: responseBody)
    }

    // MARK: - Cold-swap (v0.3.3)

    /// Errors surfaced by `ensureModelLoaded`. Internal — handler maps
    /// them onto OpenAI-style HTTP codes.
    enum ModelSwapError: Error {
        case modelNotFound(id: String)
        case loadFailed(id: String, reason: String)
    }

    /// Cheap, side-effect-free check (A1): can `requestedID` be resolved
    /// to a model — either because it's already loaded, or the resolver
    /// (directly or via alias) knows about it on disk? No load, no lock —
    /// mirrors only the RESOLUTION half of `ensureModelLoaded` below.
    ///
    /// Used by the streaming responders to reject an unknown model with a
    /// real 404 BEFORE any response headers are sent, matching the
    /// non-streaming path (pre-fix, streaming requests for a nonexistent
    /// model got a 200 with an in-band SSE/NDJSON error frame instead — a
    /// regression introduced when SRV-2/SRV-3 moved the real swap inside
    /// the `ResponseBody` closure). This is a pre-flight, not a guarantee:
    /// a race where the model becomes unresolvable/evicted between this
    /// check and the real (locked) resolve+load inside the closure still
    /// surfaces as an in-band error frame — expected, and harmless, since
    /// SRV-2's atomicity is unchanged.
    func canResolveModel(_ requestedID: String) async -> Bool {
        if await engineProvider()?.loadedModel?.id == requestedID {
            return true
        }
        if await modelResolver(requestedID) != nil {
            return true
        }
        if let aliasID = await parameters.modelID(forAlias: requestedID) {
            return await modelResolver(aliasID) != nil
        }
        return false
    }

    /// Make sure the engine has `requestedID` loaded. No-op if it's
    /// already current. If another model is current, unload + load;
    /// if nothing is loaded, just load. If `requestedID` isn't on disk,
    /// throw `.modelNotFound`.
    ///
    /// Serialisation strategy (reviewer-chosen option `a`): awaits any
    /// in-flight swap before checking/starting its own. Two concurrent
    /// requests for the same newly-wanted model therefore share the
    /// same load — only one disk read, one memory bake-in.
    private func ensureModelLoaded(_ requestedID: String) async throws {
        // If a swap is already in flight, wait for it to finish first.
        // This either (a) lands our model for free or (b) lands a
        // different model that we then need to evict — both handled by
        // the check below.
        if let pending = loadInFlight {
            _ = try? await pending.value
            loadInFlight = nil
        }

        if await engineProvider()?.loadedModel?.id == requestedID {
            return
        }

        // Resolve `requestedID`. First try the direct resolver (id or
        // displayName). If that misses, treat `requestedID` as a
        // user-facing alias (v0.5.1): scan the per-model params files
        // for a matching alias, then resolve the backing directory id.
        let target: LocalModel
        if let resolved = await modelResolver(requestedID) {
            target = resolved
        } else if let aliasID = await parameters.modelID(forAlias: requestedID),
                  let aliasTarget = await modelResolver(aliasID) {
            target = aliasTarget
        } else {
            throw ModelSwapError.modelNotFound(id: requestedID)
        }

        // An alias may point at the model that is already loaded; skip
        // the swap in that case (the id-equality early return above only
        // catches a request naming the directory id directly).
        if await engineProvider()?.loadedModel?.id == target.id {
            return
        }

        // Kick off the swap as a Task we can store for concurrent
        // callers to await. Errors propagate via the Task's value.
        // When a loadHook is installed (GUI path), route through it
        // so observable state (currentModel, status, callbacks) stays
        // in sync. Otherwise fall back to raw engine calls against
        // whatever `engineProvider` currently resolves to (CLI path,
        // where the provider is a fixed single engine — SRV-1).
        // A2d (SRV-2 generalized to drain-after-swap): a resident batched cohort
        // must drain before the model is swapped out from under its live rows.
        // No-op when no seam is installed (default) — zero regression. This runs
        // under the FIFO generation lock held by `beginGeneration`, and the batched
        // path never takes that lock, so a swap waits for rows while rows never
        // wait for the swap: no deadlock.
        await batchServing?.drainForModelChange()

        let hook = loadHook
        let provider = engineProvider
        let swapTask = Task {
            if let hook {
                try await hook(target)
            } else if let engine = await provider() {
                // Asked before the resident model is released, so a model
                // the engine refuses leaves the resident one serving.
                try await engine.checkCanLoad(target)
                try? await engine.unload()
                try await engine.load(target)
            } else {
                throw EngineError.modelNotLoaded
            }
        }
        loadInFlight = swapTask
        do {
            try await swapTask.value
            loadInFlight = nil
        } catch {
            loadInFlight = nil
            throw ModelSwapError.loadFailed(
                id: requestedID,
                reason: error.localizedDescription
            )
        }
    }

    /// Per-model chat-template kwargs (v0.5.1) configured for `modelID`,
    /// or nil when none are set. Populates `GenerateRequest.templateKwargs`
    /// on every generation path so the Jinja template receives them as
    /// `additionalContext`. Alias-aware (A5): a request that names the model
    /// by its user-facing alias resolves to the backing directory id before
    /// the per-model params are loaded, mirroring the swap resolver above.
    func templateKwargs(for modelID: String) async -> [String: JSONValue]? {
        let resolvedID = await parameters.modelID(forAlias: modelID) ?? modelID
        let params = await parameters.load(for: resolvedID)
        guard let kwargs = params.templateKwargs, !kwargs.isEmpty else { return nil }
        return kwargs
    }

    /// The same with the reasoning effort a request asks for, which replaces a
    /// configured one. The client's word goes along as it is: only the renderer
    /// knows which words the model's template takes (``ChatTemplateEffort``).
    /// The two lowest levels also switch thinking off. No level switches it
    /// on: some clients send one with every request, and a user may have
    /// turned thinking off for the model. A value that is no level is ignored,
    /// like any field these endpoints do not honour.
    func templateKwargs(for modelID: String, effort: JSONValue?) async -> [String: JSONValue]? {
        let configured = await templateKwargs(for: modelID)
        guard let effort, effort != .null else { return configured }
        guard case .string(let word) = effort, let level = ReasoningEffort(word: word) else {
            await LogManager.shared.debug("Ignoring an unknown reasoning effort in the request", category: .inference)
            return configured
        }
        var kwargs = configured ?? [:]
        kwargs[ReasoningEffort.templateKey] = effort
        if level.disablesThinking { kwargs["enable_thinking"] = .bool(false) }
        return kwargs
    }

    /// The chat-template kwargs a request is rendered with. Under a
    /// `response_format` constraint the answer is JSON from its first byte, so a
    /// thinking-mode template (Qwen3's `enable_thinking`) would only open a
    /// `<think>` block the model can never close; `enable_thinking` is forced
    /// off so the model is put in answer mode — even over a per-model setting
    /// that turned it on, which the constraint could not honour anyway (the
    /// caller logs that override). Only this switch is touched: the
    /// renderer drops an effort it conflicts with, and a model whose thinking
    /// is toggled some other way relies on the splitter bypass alone. A template without the switch
    /// ignores the key. Everything else configured per model passes through
    /// unchanged; an unconstrained request is untouched.
    static func effectiveTemplateKwargs(
        _ configured: [String: JSONValue]?,
        constrainedBy responseFormat: ResponseFormat?
    ) -> [String: JSONValue]? {
        guard responseFormat != nil else { return configured }
        var kwargs = configured ?? [:]
        kwargs["enable_thinking"] = .bool(false)
        return kwargs
    }

    private func nonStreamingChatResponse(genRequest: GenerateRequest, exposeCacheFigures: Bool) async throws -> Response {
        // Serialise + cold-swap atomically (SRV-2): acquire the lock, swap
        // under it, and re-resolve the active engine (SRV-1). Release on
        // ALL exit paths (success, catch, throw).
        let engine: any InferenceEngine
        do {
            engine = try await beginGeneration(genRequest.model)
        } catch let err as ModelSwapError {
            return openAIStyleSwapErrorResponse(err)
        } catch {
            return errorResponse(status: .internalServerError, message: error.localizedDescription, code: "load_failed")
        }
        defer { Task { [weak self] in await self?.releaseGenerationLock() } }

        // POOL-3: mark the active model in-flight so a concurrent load
        // can't LRU-evict it mid-generation.
        let modelID = await engine.loadedModel?.id ?? genRequest.model
        await markInFlight(modelID, true)
        defer { Task { [weak self] in await self?.markInFlight(modelID, false) } }

        // A constrained generation is the JSON answer entire, and a think tag
        // inside a string value is data, so it is not split (see
        // `streamingChatResponse`). For any other, a template may open the
        // `<think>` block in the prompt; put the tag back, or a turn cut off
        // before `</think>` reads as an answer.
        let splitsReasoning = genRequest.responseFormat == nil
        let opensThink = splitsReasoning ? await engine.promptOpensThinkBlock(genRequest) : false
        // Hop into the engine actor to call generate, then iterate the returned stream.
        let stream = await engine.generate(genRequest)
        let box = ChunkIteratorBox(stream)
        var fullText = opensThink ? LeadingThinkBlock.open : ""
        var finishReason = "stop"
        var completionTokens = 0
        // The terminal chunk's usage, kept whole so the cached-prompt figure
        // travels with the counts (see `openAIUsageObject`).
        var capturedUsage: TokenUsage?
        // Tool calls the model requested this turn (v0.5). Populated from the
        // terminal chunk when generation ends in `.toolCalls`; empty otherwise.
        var capturedToolCalls: [ToolCallRequest] = []
        // Speculative decoding telemetry (D1). Populated from the terminal
        // chunk only when the request actually ran the speculative path AND
        // mlx-swift-lm reported counts for it; nil otherwise (never faked).
        var capturedSpeculativeDecoding: SpeculativeDecodingUsage?
        // Track E: per-token logprobs accumulated in emission order across all
        // chunks, flattened into the choice's `logprobs.content[]` below. Only
        // populated when the request set `logprobs` (the engine attaches them).
        var capturedLogprobs: [TokenLogprob] = []

        do {
            loop: while true {
                switch try await nextGenerationStep(box, stallTimeout: stallTimeoutSeconds) {
                case .finished:
                    break loop
                case .stalled:
                    // SRV-4: no chunk for `stallTimeoutSeconds` — fail loudly
                    // instead of hanging the client forever (issue #29).
                    return errorResponse(
                        status: .gatewayTimeout,
                        message: "Generation stalled: no output for over \(Int(stallTimeoutSeconds))s.",
                        code: "generation_stalled"
                    )
                case .chunk(let chunk):
                    fullText += chunk.text
                    if let usage = chunk.usage {
                        capturedUsage = usage.exposingCacheFigure(exposeCacheFigures)
                        completionTokens = usage.completionTokens
                    }
                    if let reason = chunk.finishReason {
                        finishReason = reason.rawValue
                    }
                    if let calls = chunk.toolCalls, !calls.isEmpty {
                        capturedToolCalls = calls
                    }
                    if let speculativeDecoding = chunk.speculativeDecoding {
                        capturedSpeculativeDecoding = speculativeDecoding
                    }
                    if let logprobs = chunk.logprobs {
                        capturedLogprobs.append(contentsOf: logprobs)
                    }
                }
            }
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: error.localizedDescription,
                code: "engine_error"
            )
        }

        incrementTokens(completionTokens)

        let completionID = "chatcmpl-\(UUID().uuidString)"
        let timestamp = Int(Date().timeIntervalSince1970)

        // Split reasoning into its own field (DeepSeek / mlx-lm / LM Studio
        // convention) so external agents can filter the chain-of-thought
        // instead of receiving bare `<think>…</think>` inside `content`
        // (issue #30). Non-reasoning models are untouched: `reasoning` is
        // nil and `content` is the full text.
        let (reasoning, rawAnswer): (String?, String) = splitsReasoning
            ? MessageSegmenter.splitReasoning(fullText)
            : (nil, fullText)
        // As in the stream, the answer starts at its first non-whitespace text.
        let answer = String(rawAnswer.drop(while: \.isWhitespace))
        var message: [String: Any] = ["role": "assistant", "content": answer]
        if let reasoning {
            message["reasoning_content"] = reasoning
        }
        // OpenAI tool-call turn: attach the detected calls as `message.tool_calls`
        // (each with `arguments` as a JSON-encoded string). `finishReason` is
        // already "tool_calls" (carried on the terminal chunk). Per the OpenAI
        // shape, `content` is null when the assistant only called tools and
        // produced no text; any text the model did emit is preserved.
        if !capturedToolCalls.isEmpty {
            message["tool_calls"] = capturedToolCalls.map { openAIToolCallObject($0) }
            if answer.isEmpty {
                message["content"] = NSNull()
            }
        }

        let usage = openAIUsageObject(capturedUsage, speculativeDecoding: capturedSpeculativeDecoding)

        var choice: [String: Any] = [
            "index": 0,
            "message": message,
            "finish_reason": finishReason,
        ]
        // Track E: OpenAI `choices[].logprobs` — present (with a `content` array)
        // only when the request asked for logprobs.
        if genRequest.parameters.logprobs {
            choice["logprobs"] = openAILogprobs(capturedLogprobs)
        }

        let body: [String: Any] = [
            "id": completionID,
            "object": "chat.completion",
            "created": timestamp,
            "model": genRequest.model,
            "choices": [choice],
            "usage": usage,
        ]
        return try jsonResponseAny(body)
    }

    /// - Parameter includeUsage: OpenAI `stream_options.include_usage` — when
    ///   true every chunk carries `"usage": null` and a final usage-only chunk
    ///   (empty `choices`) precedes `[DONE]`; only on a normally completed
    ///   stream, never after an error or stall frame.
    /// - Parameter exposeCacheFigures: whether `prompt_tokens_details` may be
    ///   reported to this caller (see `exposeCacheFigures(_:)`).
    private func streamingChatResponse(genRequest: GenerateRequest, includeUsage: Bool, exposeCacheFigures: Bool) async throws -> Response {
        // A1: cheap pre-flight resolve check (no load, no lock) — reject
        // an unknown model with a real 404 before any streaming headers
        // are sent. The real (locked) resolve+load still happens inside
        // the ResponseBody closure below; SRV-2 atomicity is unchanged.
        let modelIsResolvable = await canResolveModel(genRequest.model)
        if !modelIsResolvable {
            return openAIStyleSwapErrorResponse(.modelNotFound(id: genRequest.model))
        }

        // Lock-scope invariant (SRV-2/SRV-3): acquire, cold-swap, and
        // generate ALL happen inside the writer closure below, in the same
        // scope as the `defer`-guaranteed release — see the invariant
        // comment above `acquireGenerationLock()`. Headers are sent
        // immediately (below); a cold-swap failure discovered inside the
        // closure is reported as an in-band SSE error frame since the HTTP
        // status can no longer change by that point.
        let completionID = "chatcmpl-\(UUID().uuidString)"
        let timestamp = Int(Date().timeIntervalSince1970)
        let model = genRequest.model
        // Track E: whether to emit `choices[].logprobs` on delta frames.
        let wantsLogprobs = genRequest.parameters.logprobs
        let server = self

        let responseBody = ResponseBody { writer in
            var completionTokens = 0
            // B1: the terminal chunk's usage and speculative telemetry, for the
            // usage-only chunk emitted before `[DONE]` when the client asked.
            var terminalUsage: TokenUsage?
            var terminalSpeculativeDecoding: SpeculativeDecodingUsage?
            var finishedNormally = false
            // Track E: per-token logprobs not yet attached to an emitted frame (a
            // chunk fully buffered as a partial reasoning tag carries its logprobs
            // forward until the next frame flushes).
            var pendingStreamLogprobs: [TokenLogprob] = []
            var answerStart = AnswerStartTrimmer()

            let engine: any InferenceEngine
            do {
                engine = try await server.beginGeneration(model)
            } catch {
                let msg = error.localizedDescription.jsonEscaped
                var buf = ByteBuffer()
                buf.writeString("data: {\"error\":{\"message\":\"\(msg)\"}}\n\n")
                try? await writer.write(buf)
                var doneBuf = ByteBuffer()
                doneBuf.writeString("data: [DONE]\n\n")
                try? await writer.write(doneBuf)
                try? await writer.finish(nil)
                return
            }
            defer { Task { await server.releaseGenerationLock() } }

            // POOL-3: mark the active model in-flight so a concurrent load
            // can't LRU-evict it mid-generation.
            let modelID = await engine.loadedModel?.id ?? model
            await server.markInFlight(modelID, true)
            defer { Task { await server.markInFlight(modelID, false) } }

            // Seed the streaming reasoning splitter: does the rendered prompt
            // open a <think> block the model will continue (qwen3's template
            // does)? This decides whether the first streamed token is
            // reasoning even though the opening tag never appears in the
            // stream (issue #30).
            // A constrained generation (`response_format`) is the JSON answer from
            // its first byte: the automaton admits no text before or around the
            // value, and a think tag INSIDE a JSON string value is data, not a
            // boundary. So the splitter is bypassed entirely there. Seeding it
            // true used to stream the whole answer as reasoning_content, and
            // letting it run at all would strip or split a literal tag out of a
            // string value.
            let splitsReasoning = genRequest.responseFormat == nil
            let startInReasoning: Bool
            if splitsReasoning {
                startInReasoning = await engine.promptOpensThinkBlock(genRequest)
            } else {
                startInReasoning = false
            }
            let stream = await engine.generate(genRequest)
            let stallTimeout = await server.stallTimeoutSeconds
            var splitter = ReasoningStreamSplitter(startInReasoning: startInReasoning)
            let box = ChunkIteratorBox(stream)
            do {
                loop: while true {
                    switch try await nextGenerationStep(box, stallTimeout: stallTimeout) {
                    case .finished:
                        finishedNormally = true
                        break loop
                    case .stalled:
                        // SRV-4: no chunk for `stallTimeoutSeconds` — emit an
                        // in-band SSE error then close (issue #29).
                        let errPayload = "data: {\"error\":{\"message\":\"Generation stalled: no output for over \(Int(stallTimeout))s.\",\"code\":\"generation_stalled\"}}\n\n"
                        var buf = ByteBuffer()
                        buf.writeString(errPayload)
                        try? await writer.write(buf)
                        break loop
                    case .chunk(let chunk):
                        // P3-4: accumulate the engine's real completion-token
                        // count (delivered on the terminal chunk's usage), not
                        // the number of SSE/NDJSON frames.
                        if let usage = chunk.usage {
                            completionTokens = usage.completionTokens
                            terminalUsage = usage.exposingCacheFigure(exposeCacheFigures)
                        }
                        if let speculativeDecoding = chunk.speculativeDecoding {
                            terminalSpeculativeDecoding = speculativeDecoding
                        }
                        // Track E: accumulate this chunk's logprobs BEFORE any
                        // `continue` (a fully-buffered partial-tag chunk still
                        // carries logprobs for its tokens), attached to the next
                        // emitted frame below.
                        if wantsLogprobs, let logprobs = chunk.logprobs {
                            pendingStreamLogprobs.append(contentsOf: logprobs)
                        }
                        let (reasoning, rawAnswer) = splitsReasoning ? splitter.push(chunk.text) : ("", chunk.text)
                        let answer = answerStart.push(rawAnswer)
                        var delta: [String: Any] = [:]
                        if !reasoning.isEmpty { delta["reasoning_content"] = reasoning }
                        if !answer.isEmpty { delta["content"] = answer }
                        if chunk.finishReason != nil {
                            // Flush any buffered tail into this terminal chunk.
                            let (rTail, aTail) = splitsReasoning ? splitter.finish() : ("", "")
                            let r = (delta["reasoning_content"] as? String ?? "") + rTail
                            let a = (delta["content"] as? String ?? "") + answerStart.push(aTail)
                            if !r.isEmpty { delta["reasoning_content"] = r }
                            if !a.isEmpty { delta["content"] = a }
                        } else if delta.isEmpty {
                            // Chunk fully buffered as a partial tag — nothing to emit yet.
                            continue
                        }
                        // OpenAI tool-call streaming: when the terminal chunk carries
                        // detected calls, split them across their own SSE frames —
                        // mirroring the reasoning/answer split above (distinct concerns,
                        // distinct frames). Order: [optional buffered text/reasoning
                        // delta] → a `delta.tool_calls` frame → a final frame whose delta
                        // is empty and which carries `finish_reason:"tool_calls"`. Each
                        // call is emitted complete in one delta (see openAIToolCallDelta),
                        // not per-fragment argument streaming.
                        if chunk.finishReason == .toolCalls, let calls = chunk.toolCalls, !calls.isEmpty {
                            var toolFrames: [[String: Any]] = []
                            if !delta.isEmpty {
                                toolFrames.append(["index": 0, "delta": delta])
                            }
                            let toolCallDeltas = calls.enumerated().map {
                                openAIToolCallDelta(index: $0.offset, call: $0.element)
                            }
                            toolFrames.append([
                                "index": 0,
                                "delta": ["tool_calls": toolCallDeltas] as [String: Any],
                            ])
                            toolFrames.append([
                                "index": 0,
                                "delta": [String: Any](),
                                "finish_reason": FinishReason.toolCalls.rawValue,
                            ])
                            // Track E: the terminal tool-call chunk still carries any
                            // logprobs accumulated since the last emitted frame. Attach
                            // them to the FIRST frame emitted on this branch (then clear),
                            // mirroring the non-streaming path — the plain-frame attach
                            // below is unreachable here because of the `continue`.
                            if wantsLogprobs, !pendingStreamLogprobs.isEmpty, !toolFrames.isEmpty {
                                toolFrames[0]["logprobs"] = openAILogprobs(pendingStreamLogprobs)
                                pendingStreamLogprobs.removeAll()
                            }
                            for frameChoice in toolFrames {
                                var payload: [String: Any] = [
                                    "id": completionID,
                                    "object": "chat.completion.chunk",
                                    "created": timestamp,
                                    "model": model,
                                    "choices": [frameChoice],
                                ]
                                if includeUsage { payload["usage"] = NSNull() }
                                let jsonData = try JSONSerialization.data(withJSONObject: payload)
                                let jsonStr = String(decoding: jsonData, as: UTF8.self)
                                var buf = ByteBuffer()
                                buf.writeString("data: \(jsonStr)\n\n")
                                try await writer.write(buf)
                            }
                            continue
                        }
                        var choice: [String: Any] = ["index": 0, "delta": delta]
                        if let reason = chunk.finishReason {
                            choice["finish_reason"] = reason.rawValue
                        }
                        // Track E: attach any logprobs accumulated since the last
                        // emitted frame (OpenAI `choices[].logprobs`), then clear.
                        if wantsLogprobs, !pendingStreamLogprobs.isEmpty {
                            choice["logprobs"] = openAILogprobs(pendingStreamLogprobs)
                            pendingStreamLogprobs.removeAll()
                        }
                        var payload: [String: Any] = [
                            "id": completionID,
                            "object": "chat.completion.chunk",
                            "created": timestamp,
                            "model": model,
                            "choices": [choice],
                        ]
                        if includeUsage { payload["usage"] = NSNull() }
                        let jsonData = try JSONSerialization.data(withJSONObject: payload)
                        let jsonStr = String(decoding: jsonData, as: UTF8.self)
                        let sseChunk = "data: \(jsonStr)\n\n"
                        var buf = ByteBuffer()
                        buf.writeString(sseChunk)
                        try await writer.write(buf)
                    }
                }
            } catch {
                let msg = error.localizedDescription.jsonEscaped
                let errPayload = "data: {\"error\":{\"message\":\"\(msg)\"}}\n\n"
                var buf = ByteBuffer()
                buf.writeString(errPayload)
                try? await writer.write(buf)
            }

            // Only after a normal finish AND a terminal chunk that carried usage:
            // a stream that ended without one (engine torn down, task cancelled)
            // gets no usage chunk rather than an invented 0/0/0.
            if includeUsage, finishedNormally, let usage = terminalUsage {
                try await writeUsageChunk(
                    &writer, id: completionID, created: timestamp, model: model,
                    usage: openAIUsageObject(usage, speculativeDecoding: terminalSpeculativeDecoding))
            }

            var doneBuf = ByteBuffer()
            doneBuf.writeString("data: [DONE]\n\n")
            try await writer.write(doneBuf)
            try await writer.finish(nil)

            await server.incrementTokens(completionTokens)
        }

        var headers = HTTPFields()
        headers[.contentType] = "text/event-stream"
        headers[.cacheControl] = "no-cache"
        headers[.connection] = "keep-alive"

        return Response(
            status: .ok,
            headers: headers,
            body: responseBody
        )
    }

    // MARK: - A2d batched-path responders

    /// Batched-path counterpart to `nonStreamingChatResponse`. The stream is
    /// already resolved by the seam (`BatchGenerationServing.submit`), so this
    /// does NOT acquire the FIFO generation lock — the scheduler's admission is
    /// the concurrency control, and bypassing the lock is the whole point of
    /// batching. It reuses the same stall watchdog (`nextGenerationStep`),
    /// in-flight refcount (`markInFlight`, POOL-3), reasoning split, and JSON body
    /// shape as the single path. The batched stream never carries tool calls or
    /// speculative-decoding telemetry (out of the v1 batch scope), so those
    /// branches are intentionally absent.
    private func batchNonStreamingChatResponse(
        genRequest: GenerateRequest,
        modelID: String,
        stream: AsyncThrowingStream<GenerateChunk, Error>,
        exposeCacheFigures: Bool
    ) async throws -> Response {
        // POOL-3: the "true" mark already happened in `handleChatCompletions`
        // BEFORE `submit` was called (MEDIUM#2 — admission is the start of
        // decode, so marking here would be too late). Only the "false" mark
        // belongs to this responder, exactly once, on every exit path.
        defer { Task { [weak self] in await self?.markInFlight(modelID, false) } }

        let box = ChunkIteratorBox(stream)
        var fullText = ""
        var finishReason = "stop"
        var completionTokens = 0
        var capturedUsage: TokenUsage?
        do {
            loop: while true {
                switch try await nextGenerationStep(box, stallTimeout: stallTimeoutSeconds) {
                case .finished:
                    break loop
                case .stalled:
                    // SRV-4: a wedged slot trips its own watchdog and fails loudly
                    // (per slot — a stalled row never hangs its siblings).
                    return errorResponse(
                        status: .gatewayTimeout,
                        message: "Generation stalled: no output for over \(Int(stallTimeoutSeconds))s.",
                        code: "generation_stalled"
                    )
                case .chunk(let chunk):
                    fullText += chunk.text
                    if let usage = chunk.usage {
                        capturedUsage = usage.exposingCacheFigure(exposeCacheFigures)
                        completionTokens = usage.completionTokens
                    }
                    if let reason = chunk.finishReason {
                        finishReason = reason.rawValue
                    }
                }
            }
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: error.localizedDescription,
                code: "engine_error"
            )
        }

        incrementTokens(completionTokens)

        let completionID = "chatcmpl-\(UUID().uuidString)"
        let timestamp = Int(Date().timeIntervalSince1970)
        let (reasoning, rawAnswer) = MessageSegmenter.splitReasoning(fullText)
        // As on the single-stream path, the answer starts at its first
        // non-whitespace text.
        let answer = String(rawAnswer.drop(while: \.isWhitespace))
        var message: [String: Any] = ["role": "assistant", "content": answer]
        if let reasoning {
            message["reasoning_content"] = reasoning
        }
        let usage = openAIUsageObject(capturedUsage)
        let body: [String: Any] = [
            "id": completionID,
            "object": "chat.completion",
            "created": timestamp,
            "model": genRequest.model,
            "choices": [
                [
                    "index": 0,
                    "message": message,
                    "finish_reason": finishReason,
                ] as [String: Any]
            ],
            "usage": usage,
        ]
        return try jsonResponseAny(body)
    }

    /// Batched-path counterpart to `streamingChatResponse`. Streams the
    /// seam-resolved batch stream as OpenAI SSE frames WITHOUT the FIFO generation
    /// lock (the scheduler admits concurrently), reusing the same stall watchdog,
    /// in-flight refcount, reasoning-stream splitter, and `[DONE]` framing. There
    /// is no cold-swap-under-lock (the seam only accepts a request against the
    /// resident model) and no tool-call framing (out of v1 batch scope).
    private func batchStreamingChatResponse(
        genRequest: GenerateRequest,
        modelID: String,
        stream: AsyncThrowingStream<GenerateChunk, Error>,
        includeUsage: Bool,
        exposeCacheFigures: Bool
    ) -> Response {
        let completionID = "chatcmpl-\(UUID().uuidString)"
        let timestamp = Int(Date().timeIntervalSince1970)
        let model = genRequest.model
        let server = self

        let responseBody = ResponseBody { writer in
            var completionTokens = 0
            var terminalUsage: TokenUsage?
            var finishedNormally = false

            // POOL-3: the "true" mark already happened in `handleChatCompletions`
            // BEFORE `submit` was called (MEDIUM#2). Only the "false" mark
            // belongs here, exactly once, regardless of how this closure exits.
            defer { Task { await server.markInFlight(modelID, false) } }

            // `startInReasoning` is never seeded here: when the prompt opened a
            // <think> block, the seam starts the stream with the tag (see
            // `BatchGenerationServing`).
            let stallTimeout = await server.stallTimeoutSeconds
            var splitter = ReasoningStreamSplitter(startInReasoning: false)
            var answerStart = AnswerStartTrimmer()
            let box = ChunkIteratorBox(stream)
            do {
                loop: while true {
                    switch try await nextGenerationStep(box, stallTimeout: stallTimeout) {
                    case .finished:
                        finishedNormally = true
                        break loop
                    case .stalled:
                        // SRV-4: no chunk for the stall timeout — emit an in-band
                        // SSE error then close, without disturbing sibling slots.
                        let errPayload = "data: {\"error\":{\"message\":\"Generation stalled: no output for over \(Int(stallTimeout))s.\",\"code\":\"generation_stalled\"}}\n\n"
                        var buf = ByteBuffer()
                        buf.writeString(errPayload)
                        try? await writer.write(buf)
                        break loop
                    case .chunk(let chunk):
                        if let usage = chunk.usage {
                            completionTokens = usage.completionTokens
                            terminalUsage = usage.exposingCacheFigure(exposeCacheFigures)
                        }
                        let (reasoning, rawAnswer) = splitter.push(chunk.text)
                        let answer = answerStart.push(rawAnswer)
                        var delta: [String: Any] = [:]
                        if !reasoning.isEmpty { delta["reasoning_content"] = reasoning }
                        if !answer.isEmpty { delta["content"] = answer }
                        if chunk.finishReason != nil {
                            // Flush any buffered tail into this terminal chunk.
                            let (rTail, aTail) = splitter.finish()
                            let r = (delta["reasoning_content"] as? String ?? "") + rTail
                            let a = (delta["content"] as? String ?? "") + answerStart.push(aTail)
                            if !r.isEmpty { delta["reasoning_content"] = r }
                            if !a.isEmpty { delta["content"] = a }
                        } else if delta.isEmpty {
                            // Chunk fully buffered as a partial tag — nothing yet.
                            continue
                        }
                        var choice: [String: Any] = ["index": 0, "delta": delta]
                        if let reason = chunk.finishReason {
                            choice["finish_reason"] = reason.rawValue
                        }
                        var payload: [String: Any] = [
                            "id": completionID,
                            "object": "chat.completion.chunk",
                            "created": timestamp,
                            "model": model,
                            "choices": [choice],
                        ]
                        if includeUsage { payload["usage"] = NSNull() }
                        let jsonData = try JSONSerialization.data(withJSONObject: payload)
                        let jsonStr = String(decoding: jsonData, as: UTF8.self)
                        var buf = ByteBuffer()
                        buf.writeString("data: \(jsonStr)\n\n")
                        try await writer.write(buf)
                    }
                }
            } catch {
                let msg = error.localizedDescription.jsonEscaped
                let errPayload = "data: {\"error\":{\"message\":\"\(msg)\"}}\n\n"
                var buf = ByteBuffer()
                buf.writeString(errPayload)
                try? await writer.write(buf)
            }

            if includeUsage, finishedNormally, let usage = terminalUsage {
                try await writeUsageChunk(
                    &writer, id: completionID, created: timestamp, model: model,
                    usage: openAIUsageObject(usage))
            }

            var doneBuf = ByteBuffer()
            doneBuf.writeString("data: [DONE]\n\n")
            try await writer.write(doneBuf)
            try await writer.finish(nil)

            await server.incrementTokens(completionTokens)
        }

        var headers = HTTPFields()
        headers[.contentType] = "text/event-stream"
        headers[.cacheControl] = "no-cache"
        headers[.connection] = "keep-alive"

        return Response(status: .ok, headers: headers, body: responseBody)
    }

    // MARK: - Anthropic Messages API compatibility

    /// Anthropic `POST /v1/messages`. Decodes the Anthropic wire format,
    /// maps it onto the same `GenerateRequest` the OpenAI path uses (see
    /// `anthropicGenerateRequest`), runs the shared cold-swap, and dispatches
    /// to the Anthropic streaming or non-streaming responder.
    private func handleAnthropicMessages(
        request: Request,
        context: BasicRequestContext,
        imageFiles: RequestImageFiles
    ) async throws -> Response {
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.anthropicBodyLimitBytes)
        } catch {
            // Only the ceiling is a 413 (see `isUploadTooLarge`); anything else
            // takes Hummingbird's own error path, as on the other routes.
            guard Self.isUploadTooLarge(error) else { throw error }
            return anthropicBodyTooLargeResponse()
        }
        guard let data = buffer.getData(at: buffer.readerIndex, length: buffer.readableBytes) else {
            return anthropicErrorResponse(
                status: .badRequest,
                message: "Empty request body",
                type: "invalid_request_error"
            )
        }

        let genRequest: GenerateRequest
        let thinkingReply: AnthropicThinkingReply
        do {
            (genRequest, thinkingReply) = try await anthropicGenerateRequest(
                from: data, requiresMaxTokens: true, imageFiles: imageFiles)
        } catch let error as AnthropicRequestError {
            return anthropicErrorResponse(status: .badRequest, message: error.message, type: "invalid_request_error")
        }

        // Cold-swap (SRV-2): resolved inside each responder, atomically with
        // the generation lock — see `beginGeneration`. Missing model → 404,
        // load failure → 500, both mapped by the responder itself.
        let exposeCacheFigures = Self.exposeCacheFigures(request)
        if genRequest.parameters.stream {
            return try await anthropicStreamingResponse(
                genRequest: genRequest, thinkingReply: thinkingReply, exposeCacheFigures: exposeCacheFigures)
        } else {
            return try await anthropicNonStreamingResponse(
                genRequest: genRequest, thinkingReply: thinkingReply, exposeCacheFigures: exposeCacheFigures)
        }
    }

    /// Ceiling on a `/v1/messages` or `/v1/messages/count_tokens` body.
    /// Claude Code is stateless toward macMLX and replays the whole session
    /// every turn — tool results, file contents, screenshots — so the
    /// route-wide 2 MB `context.maxUploadSize` would turn a long session into
    /// a permanent 413. The same ceiling as `/v1/responses`.
    static let anthropicBodyLimitBytes = 64 * 1024 * 1024

    /// The 413 for a body over `anthropicBodyLimitBytes`, in Anthropic's
    /// envelope with its own error type for it, `request_too_large`.
    func anthropicBodyTooLargeResponse() -> Response {
        anthropicErrorResponse(
            status: .contentTooLarge,
            message: "Request body exceeds the \(Self.anthropicBodyLimitBytes)-byte limit.",
            type: "request_too_large"
        )
    }

    /// The `GenerateRequest` an Anthropic Messages body asks for. Shared by
    /// `/v1/messages` and `/v1/messages/count_tokens`, so a count renders the
    /// very prompt generation would: same turns, system placement, tools,
    /// template kwargs and images.
    ///
    /// - The top-level `system` loses Claude Code's billing-header block (see
    ///   `AnthropicSystem`), so it is the same from one session to the next.
    /// - The top-level `system` and any `role:"system"` turns go through
    ///   `MidConversationSystemFolding`: `system` first, then the leading
    ///   system turns, form the system prompt; a later system turn stays at
    ///   its position in the conversation, appended to a tool result right
    ///   before it (`appendsToToolTurns`: Claude Code's `<total_tokens>`
    ///   turn, which as a user turn would end the loop for a thinking
    ///   template).
    /// - Turns: text blocks → `content`, image blocks → `images`, assistant
    ///   `tool_use` → `ChatMessage.toolCalls`, each user `tool_result` → a
    ///   `.tool` message carrying `tool_use_id` (emitted before any residual
    ///   user text so the chat template's call ↔ result pairing holds).
    ///   An assistant turn's `thinking` blocks become its
    ///   `ChatMessage.reasoning`: the block's text, else the text its
    ///   signature carries (`ReasoningCarrier`); `redacted_thinking` is
    ///   ignored.
    /// - `tool_choice` `none` drops the tools; `auto`, `any` and `tool` offer
    ///   them all.
    /// - `thinking.type` `disabled` sets the template kwarg
    ///   `enable_thinking=false` over the per-model kwargs (as `/v1/responses`
    ///   does for `reasoning.effort:"none"`); `enabled` / `adaptive` leave the
    ///   model's default.
    ///
    /// - Parameter requiresMaxTokens: `/v1/messages` requires `max_tokens`,
    ///   `count_tokens` ignores it.
    /// - Returns: the request, and how the response returns the reasoning
    ///   (`AnthropicThinkingReply`): a `thinking` block when `thinking` is
    ///   `enabled` or `adaptive`, its text left empty when `display` is
    ///   `"omitted"` (Claude Code sends `"omitted"`). Without `thinking` the
    ///   reasoning is dropped, as it always was on this path.
    /// - Throws: `AnthropicRequestError` with the 400's message.
    func anthropicGenerateRequest(
        from data: Data,
        requiresMaxTokens: Bool,
        imageFiles: RequestImageFiles
    ) async throws -> (request: GenerateRequest, thinkingReply: AnthropicThinkingReply) {
        let req: AnthropicMessagesRequest
        do {
            req = try JSONKeyOrder.decode(AnthropicMessagesRequest.self, from: data)
        } catch {
            throw AnthropicRequestError(message: "Invalid JSON: \(error.localizedDescription)")
        }
        if requiresMaxTokens, req.max_tokens == nil {
            throw AnthropicRequestError(message: "`max_tokens` is required.")
        }

        let offersTools: Bool
        switch req.tool_choice?.type {
        case nil, "auto", "any":
            offersTools = true
        case "tool":
            guard let name = req.tool_choice?.name, !name.isEmpty else {
                throw AnthropicRequestError(message: "`tool_choice` of type 'tool' requires a `name`.")
            }
            offersTools = true
        case "none":
            offersTools = false
        case .some(let other):
            throw AnthropicRequestError(
                message: "Unsupported `tool_choice.type` '\(other)': expected 'auto', 'any', 'tool' or 'none'.")
        }

        var conversation: [ChatMessage] = []
        if let system = req.system?.text, !system.isEmpty {
            conversation.append(ChatMessage(role: .system, content: system))
        }
        do {
            conversation.append(contentsOf: try decodeAnthropicMessages(req.messages, imageFiles: imageFiles))
        } catch let error as ToolHistoryDecodeError {
            throw AnthropicRequestError(message: error.message)
        }
        let (systemPrompt, messages) = MidConversationSystemFolding.fold(conversation, appendsToToolTurns: true)

        // Convert Anthropic tools to the same internal OpenAI-function-spec shape
        // the OpenAI path forwards, so both protocols feed the chat template
        // identically. Absent ⇒ nil (byte-for-byte unchanged for no-tools calls).
        let tools: [JSONValue]? = offersTools
            ? req.tools.map { $0.map { openAIToolSpec(fromAnthropic: $0) } }
            : nil

        var kwargs = await templateKwargs(for: req.model, effort: req.output_config?.effort)
        let thinkingType = req.thinking?.type
        if thinkingType == "disabled" {
            var disabled = kwargs ?? [:]
            disabled["enable_thinking"] = .bool(false)
            kwargs = disabled
        }
        let thinkingReply = AnthropicThinkingReply(type: thinkingType, display: req.thinking?.display)

        let params = GenerationParameters(
            temperature: req.temperature ?? 0.7,
            topP: req.top_p ?? 0.95,
            // `count_tokens` generates nothing; the budget is never read there.
            maxTokens: req.max_tokens ?? 1,
            stream: req.stream ?? false
        )
        let genRequest = GenerateRequest(
            model: req.model,
            messages: messages,
            systemPrompt: systemPrompt,
            parameters: params,
            templateKwargs: kwargs,
            tools: tools
        )
        return (genRequest, thinkingReply)
    }

    /// Non-streaming Anthropic `/v1/messages` response. Accumulates the
    /// full generation, splits off the reasoning (seeded, as the stream is,
    /// by `promptOpensThinkBlock`), and emits Anthropic's message envelope:
    /// a `thinking` block first when `thinkingReply` asks for one and the
    /// model reasoned (see `anthropicThinkingBlock`), then the text block,
    /// then one `tool_use` block per call.
    private func anthropicNonStreamingResponse(
        genRequest: GenerateRequest,
        thinkingReply: AnthropicThinkingReply,
        exposeCacheFigures: Bool
    ) async throws -> Response {
        // Serialise + cold-swap atomically (SRV-2): acquire the lock, swap
        // under it, and re-resolve the active engine (SRV-1). Release on
        // ALL exit paths (success, catch, throw).
        let engine: any InferenceEngine
        do {
            engine = try await beginGeneration(genRequest.model)
        } catch let err as ModelSwapError {
            return anthropicSwapErrorResponse(err)
        } catch {
            return anthropicErrorResponse(
                status: .internalServerError, message: error.localizedDescription, type: "api_error")
        }
        defer { Task { [weak self] in await self?.releaseGenerationLock() } }

        let modelID = await engine.loadedModel?.id ?? genRequest.model
        await markInFlight(modelID, true)
        defer { Task { [weak self] in await self?.markInFlight(modelID, false) } }

        // `/v1/messages` carries no `response_format`, so unlike the OpenAI
        // path there is no constrained case to bypass the splitter for.
        let startInReasoning = await engine.promptOpensThinkBlock(genRequest)
        var splitter = ReasoningStreamSplitter(startInReasoning: startInReasoning)
        let stream = await engine.generate(genRequest)
        let box = ChunkIteratorBox(stream)
        var reasoning = ""
        var answer = ""
        var finishReason: FinishReason?
        var promptTokens = 0
        var completionTokens = 0
        var cachedPromptTokens: Int?
        // Tool calls the model requested this turn. Populated from the terminal
        // chunk when generation ends in `.toolCalls`; empty otherwise.
        var capturedToolCalls: [ToolCallRequest] = []

        do {
            loop: while true {
                switch try await nextGenerationStep(box, stallTimeout: stallTimeoutSeconds) {
                case .finished:
                    break loop
                case .stalled:
                    return anthropicErrorResponse(
                        status: .gatewayTimeout,
                        message: "Generation stalled: no output for over \(Int(stallTimeoutSeconds))s.",
                        type: "api_error"
                    )
                case .chunk(let chunk):
                    let (r, a) = splitter.push(chunk.text)
                    reasoning += r
                    answer += a
                    if let usage = chunk.usage {
                        promptTokens = usage.promptTokens
                        completionTokens = usage.completionTokens
                        cachedPromptTokens = exposeCacheFigures ? usage.cachedPromptTokens : nil
                    }
                    if let reason = chunk.finishReason {
                        finishReason = reason
                    }
                    if let calls = chunk.toolCalls, !calls.isEmpty {
                        capturedToolCalls = calls
                    }
                }
            }
        } catch {
            return anthropicErrorResponse(
                status: .internalServerError,
                message: error.localizedDescription,
                type: "api_error"
            )
        }
        let (reasoningTail, answerTail) = splitter.finish()
        reasoning += reasoningTail
        answer += answerTail

        incrementTokens(completionTokens)

        // As in the stream, the answer starts at its first non-whitespace
        // text: a thinking model emits blank lines after `</think>`, which
        // are not an answer, and must not make a tool-only reply carry a
        // whitespace text block.
        answer = String(answer.drop(while: \.isWhitespace))

        // Content: the thinking block when it is wanted and the model reasoned;
        // then the text block — UNLESS the assistant only called tools and
        // produced no text, in which case real Anthropic omits the empty text
        // block entirely (a tool-only reply is the common case in an agent
        // loop) — then one `tool_use` block per detected call (`input` is a
        // decoded JSON object, not a string). With no tool calls the text block
        // is always present, and `stop_reason` stays `end_turn`; `.toolCalls`
        // maps to `tool_use` via `anthropicStopReason`.
        var content: [[String: Any]] = []
        if let thinking = anthropicThinkingBlock(reasoning, reply: thinkingReply) {
            content.append(thinking)
        }
        if !answer.isEmpty || capturedToolCalls.isEmpty {
            content.append(["type": "text", "text": answer])
        }
        for call in capturedToolCalls {
            content.append(anthropicToolUseBlock(call))
        }

        let body: [String: Any] = [
            "id": "msg_\(UUID().uuidString)",
            "type": "message",
            "role": "assistant",
            "content": content,
            "model": genRequest.model,
            "stop_reason": anthropicStopReason(finishReason),
            "stop_sequence": NSNull(),
            "usage": anthropicUsageObject(
                inputTokens: promptTokens, outputTokens: completionTokens,
                cacheReadInputTokens: cachedPromptTokens),
        ]
        return try jsonResponseAny(body)
    }

    /// Streaming Anthropic `/v1/messages` — SSE with *named* events
    /// (`event: <name>\ndata: <json>\n\n`) in Anthropic's fixed order:
    /// message_start → [thinking block] → [text block] → [tool_use block]* →
    /// message_delta → message_stop, each block a content_block_start, its
    /// deltas and a content_block_stop, indexed in emission order.
    ///
    /// - A `.shown` thinking block opens on the first reasoning text:
    ///   `content_block_start` with
    ///   `{"type":"thinking","thinking":"","signature":""}`, a `thinking_delta`
    ///   per reasoning delta, then one `signature_delta` carrying the block's
    ///   reasoning (`ReasoningCarrier`) before its stop. An `.omitted` one
    ///   streams no text: once the reasoning ends (the next block opens, or
    ///   the reply ends), the same start, the one `signature_delta` and the
    ///   stop. With `.none` the reasoning is dropped, never streamed as text.
    /// - The text block opens LAZILY on the first non-whitespace answer text
    ///   (the blank lines a thinking model emits after `</think>` are not an
    ///   answer) and is omitted for a tool-only reply — matching real
    ///   Anthropic, which never emits an empty text block before a tool call.
    ///   A reply with neither text nor tool calls still gets an empty one.
    /// - Tool calls, which the engine reports on the terminal chunk, follow
    ///   whole.
    ///
    /// The generation lock is held for the whole body and released in `defer`.
    private func anthropicStreamingResponse(
        genRequest: GenerateRequest,
        thinkingReply: AnthropicThinkingReply,
        exposeCacheFigures: Bool
    ) async throws -> Response {
        // A1: cheap pre-flight resolve check (no load, no lock) — reject
        // an unknown model with a real 404 before any streaming headers
        // are sent. The real (locked) resolve+load still happens inside
        // the ResponseBody closure below; SRV-2 atomicity is unchanged.
        let modelIsResolvable = await canResolveModel(genRequest.model)
        if !modelIsResolvable {
            return anthropicSwapErrorResponse(.modelNotFound(id: genRequest.model))
        }

        // Lock-scope invariant (SRV-2/SRV-3): acquire, cold-swap, and
        // generate ALL happen inside the writer closure below.
        let messageID = "msg_\(UUID().uuidString)"
        let model = genRequest.model
        let server = self

        let responseBody = ResponseBody { writer in
            var completionTokens = 0
            var promptTokens = 0
            var cachedPromptTokens: Int?
            var finishReason: FinishReason?
            // Tool calls the model requested this turn — emitted as `tool_use`
            // content blocks after the other blocks close. Empty unless the
            // terminal chunk ends in `.toolCalls`.
            var capturedToolCalls: [ToolCallRequest] = []
            // Events built since the last write, in order.
            var pending: [(event: String, payload: [String: Any])] = []
            // The block text is streaming into — its index, and whether it is
            // the thinking block; nil when none is open.
            var openBlock: (index: Int, isThinking: Bool)?
            var nextIndex = 0
            var textBlockEmitted = false
            // The reasoning of the open `.shown` thinking block, which its
            // signature carries.
            var thinkingText = ""
            // `.omitted`: the reasoning not yet returned as a block.
            var omittedReasoning = ""

            func thinkingStart(_ index: Int) -> (event: String, payload: [String: Any]) {
                ("content_block_start", [
                    "type": "content_block_start",
                    "index": index,
                    "content_block": ["type": "thinking", "thinking": "", "signature": ""] as [String: Any],
                ])
            }
            func signatureDelta(_ index: Int, _ reasoning: String) -> (event: String, payload: [String: Any]) {
                ("content_block_delta", [
                    "type": "content_block_delta",
                    "index": index,
                    "delta": ["type": "signature_delta", "signature": ReasoningCarrier.encode(reasoning)]
                        as [String: Any],
                ])
            }
            func closeOpenBlock() {
                guard let block = openBlock else { return }
                if block.isThinking {
                    pending.append(signatureDelta(block.index, thinkingText))
                }
                pending.append(("content_block_stop", ["type": "content_block_stop", "index": block.index]))
                openBlock = nil
            }
            // `.omitted`: the reasoning so far as one text-less thinking
            // block, at the next index — before the block that follows it.
            func emitOmittedThinking() {
                guard !omittedReasoning.isEmpty else { return }
                closeOpenBlock()
                pending.append(thinkingStart(nextIndex))
                pending.append(signatureDelta(nextIndex, omittedReasoning))
                pending.append(("content_block_stop", ["type": "content_block_stop", "index": nextIndex]))
                nextIndex += 1
                omittedReasoning = ""
            }
            // Text of one kind continues the open block, or closes it and
            // opens the next one — normally the thinking block, then the text
            // block. A text block opens on its first non-whitespace text.
            func streamBlockText(_ text: String, thinking: Bool) {
                var text = text
                if !thinking, openBlock?.isThinking != false {
                    text = String(text.drop(while: \.isWhitespace))
                }
                guard !text.isEmpty else { return }
                if openBlock?.isThinking != thinking {
                    closeOpenBlock()
                    if thinking {
                        thinkingText = ""
                    } else {
                        emitOmittedThinking()
                    }
                    openBlock = (nextIndex, thinking)
                    if !thinking { textBlockEmitted = true }
                    pending.append(thinking ? thinkingStart(nextIndex) : ("content_block_start", [
                        "type": "content_block_start",
                        "index": nextIndex,
                        "content_block": ["type": "text", "text": ""] as [String: Any],
                    ]))
                    nextIndex += 1
                }
                if thinking { thinkingText += text }
                pending.append(("content_block_delta", [
                    "type": "content_block_delta",
                    "index": nextIndex - 1,
                    "delta": thinking
                        ? ["type": "thinking_delta", "thinking": text] as [String: Any]
                        : ["type": "text_delta", "text": text] as [String: Any],
                ]))
            }

            let engine: any InferenceEngine
            do {
                engine = try await server.beginGeneration(model)
            } catch {
                let msg = error.localizedDescription.jsonEscaped
                var buf = ByteBuffer()
                buf.writeString("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"\(msg)\"}}\n\n")
                try? await writer.write(buf)
                try? await writer.finish(nil)
                return
            }
            defer { Task { await server.releaseGenerationLock() } }

            let modelID = await engine.loadedModel?.id ?? model
            await server.markInFlight(modelID, true)
            defer { Task { await server.markInFlight(modelID, false) } }

            // Seed the reasoning splitter — does the rendered prompt open a
            // <think> block the model continues (qwen3)? (`/v1/messages`
            // carries no `response_format`, so unlike the OpenAI path there is
            // no constrained case to bypass the splitter for.)
            let startInReasoning = await engine.promptOpensThinkBlock(genRequest)
            let stream = await engine.generate(genRequest)
            let stallTimeout = await server.stallTimeoutSeconds
            var splitter = ReasoningStreamSplitter(startInReasoning: startInReasoning)
            let box = ChunkIteratorBox(stream)

            do {
                // 1. message_start
                // Wire-format limitation (P3-3): real Anthropic reports the true
                // prompt token count in `message_start.usage.input_tokens`
                // because it tokenises the prompt up front. Our MLX engine only
                // surfaces prompt/completion counts on the TERMINAL generation
                // chunk (`GenerateChunk.usage`), which arrives after this event
                // must already be on the wire — Anthropic's fixed event order
                // requires `message_start` first, before any token flows.
                // Deferring `message_start` wouldn't help (the count is still
                // unknown at the first token), so we send 0 here and deliver the
                // real counts in the closing `message_delta.usage` below.
                try await writeAnthropicSSE(&writer, event: "message_start", payload: [
                    "type": "message_start",
                    "message": [
                        "id": messageID,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": model,
                        "stop_reason": NSNull(),
                        "stop_sequence": NSNull(),
                        "usage": [
                            "input_tokens": 0,
                            "output_tokens": 0,
                        ] as [String: Any],
                    ] as [String: Any],
                ])

                // 2/3. The thinking and text blocks, opened as their text
                // arrives (see `streamBlockText`).
                stallLoop: while true {
                    switch try await nextGenerationStep(box, stallTimeout: stallTimeout) {
                    case .finished:
                        break stallLoop
                    case .stalled:
                        // SRV-4: no chunk for `stallTimeoutSeconds` — emit an
                        // in-band error event then close (issue #29).
                        var buf = ByteBuffer()
                        buf.writeString("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"Generation stalled: no output for over \(Int(stallTimeout))s.\"}}\n\n")
                        try? await writer.write(buf)
                        break stallLoop
                    case .chunk(let chunk):
                        if let usage = chunk.usage {
                            completionTokens = usage.completionTokens
                            promptTokens = usage.promptTokens
                            cachedPromptTokens = exposeCacheFigures ? usage.cachedPromptTokens : nil
                        }
                        var (reasoning, answer) = splitter.push(chunk.text)
                        if let reason = chunk.finishReason {
                            finishReason = reason
                            // Flush any buffered tail into this terminal chunk.
                            let (rTail, aTail) = splitter.finish()
                            reasoning += rTail
                            answer += aTail
                        }
                        // A tool-only terminal chunk carries no answer text but
                        // must still surface its `tool_use` blocks.
                        if let calls = chunk.toolCalls, !calls.isEmpty {
                            capturedToolCalls = calls
                        }
                        switch thinkingReply {
                        case .shown: streamBlockText(reasoning, thinking: true)
                        case .omitted: omittedReasoning += reasoning
                        case .none: break
                        }
                        streamBlockText(answer, thinking: false)
                        for frame in pending {
                            try await writeAnthropicSSE(&writer, event: frame.event, payload: frame.payload)
                        }
                        pending.removeAll()
                    }
                }
            } catch {
                let msg = error.localizedDescription.jsonEscaped
                var buf = ByteBuffer()
                buf.writeString("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"\(msg)\"}}\n\n")
                try? await writer.write(buf)
            }

            // 4. Close the open block, and return any `.omitted` reasoning
            // still held, ahead of what follows. A reply with no text block
            // AND no tool calls still gets an empty text block — the
            // content-less response has always carried one. A tool-only reply
            // skips it.
            closeOpenBlock()
            emitOmittedThinking()
            if !textBlockEmitted && capturedToolCalls.isEmpty {
                pending.append(("content_block_start", [
                    "type": "content_block_start",
                    "index": nextIndex,
                    "content_block": ["type": "text", "text": ""] as [String: Any],
                ]))
                pending.append(("content_block_stop", ["type": "content_block_stop", "index": nextIndex]))
                nextIndex += 1
            }

            // 4b. Tool-use blocks follow, at the next indexes. Detection is
            // terminal, so each call is emitted whole: a content_block_start
            // (empty `input`), ONE `input_json_delta` frame carrying the full
            // arguments JSON, then a content_block_stop.
            for call in capturedToolCalls {
                pending.append(("content_block_start", [
                    "type": "content_block_start",
                    "index": nextIndex,
                    "content_block": [
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": [String: Any](),
                    ] as [String: Any],
                ]))
                pending.append(("content_block_delta", [
                    "type": "content_block_delta",
                    "index": nextIndex,
                    "delta": [
                        "type": "input_json_delta",
                        "partial_json": openAIToolArgumentsJSON(call.arguments),
                    ] as [String: Any],
                ]))
                pending.append(("content_block_stop", ["type": "content_block_stop", "index": nextIndex]))
                nextIndex += 1
            }

            // 5. message_delta — final stop reason and the real usage: the
            // prompt's uncached tokens and the cache figure, as the
            // non-streaming body reports them (Claude Code's context meter
            // reads them here).
            pending.append(("message_delta", [
                "type": "message_delta",
                "delta": [
                    "stop_reason": anthropicStopReason(finishReason),
                    "stop_sequence": NSNull(),
                ] as [String: Any],
                "usage": anthropicUsageObject(
                    inputTokens: promptTokens, outputTokens: completionTokens,
                    cacheReadInputTokens: cachedPromptTokens),
            ]))

            // 6. message_stop
            pending.append(("message_stop", ["type": "message_stop"]))
            for frame in pending {
                try? await writeAnthropicSSE(&writer, event: frame.event, payload: frame.payload)
            }
            try await writer.finish(nil)

            await server.incrementTokens(completionTokens)
        }

        var headers = HTTPFields()
        headers[.contentType] = "text/event-stream"
        headers[.cacheControl] = "no-cache"
        headers[.connection] = "keep-alive"

        return Response(
            status: .ok,
            headers: headers,
            body: responseBody
        )
    }

    private func handleLoadModel(
        request: Request,
        context: BasicRequestContext
    ) async throws -> Response {
        let buffer = try await request.body.collect(upTo: context.maxUploadSize)
        guard let data = buffer.getData(at: buffer.readerIndex, length: buffer.readableBytes) else {
            return errorResponse(
                status: .badRequest,
                message: "Empty body",
                code: "invalid_request_error"
            )
        }

        let loadReq: LoadModelRequest
        do {
            loadReq = try JSONDecoder().decode(LoadModelRequest.self, from: data)
        } catch {
            return errorResponse(
                status: .badRequest,
                message: "Invalid JSON: \(error.localizedDescription)",
                code: "invalid_request_error"
            )
        }

        let modelPath = loadReq.model_path
        let modelID = URL(fileURLWithPath: modelPath).lastPathComponent
        let model = LocalModel(
            id: modelID,
            displayName: modelID,
            directory: URL(fileURLWithPath: modelPath),
            sizeBytes: 0,
            format: .mlx,
            quantization: nil,
            parameterCount: nil,
            architecture: nil
        )

        guard let engine = await engineProvider() else {
            return errorResponse(
                status: .internalServerError,
                message: "No active engine to load into",
                code: "load_failed"
            )
        }

        // A2: take the generation lock around the mutating load — the same
        // swap-vs-generate hazard SRV-2 fixed for the generation endpoints,
        // reached here through a different door (`/x/models/load`). A throw
        // from acquire means the task was cancelled while parked → the lock
        // is NOT held, so we must not release on that path (mirrors the
        // embeddings/rerank handlers). Intended consequence: a manual load
        // now waits for an in-flight generation to finish.
        do {
            try await acquireGenerationLock()
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: "Cancelled while waiting for the generation lock",
                code: "cancelled"
            )
        }
        // A2d: drain any resident batched cohort before the mutating load — the
        // same drain-before-model-change invariant the generation cold-swap uses,
        // reached here through the manual `/x/models/load` door. No-op without a
        // seam (default), so zero regression.
        await batchServing?.drainForModelChange()
        // Measure the load itself, not the time spent waiting for the lock.
        let start = Date()
        do {
            try await engine.load(model)
            releaseGenerationLock()
        } catch {
            releaseGenerationLock()
            return errorResponse(
                status: .internalServerError,
                message: error.localizedDescription,
                code: "load_failed"
            )
        }
        let loadTimeMs = Int(Date().timeIntervalSince(start) * 1000)

        return try jsonResponseAny([
            "status": "loaded",
            "model": modelID,
            "load_time_ms": loadTimeMs,
        ])
    }

    /// Body of `POST /x/models/unload`, optional. `model` names what to
    /// unload: the resident reranker or embedder by id (#130), or the chat
    /// model. No body, or no `model`, means the chat model.
    private struct UnloadModelRequest: Decodable {
        var model: String?
    }

    private func handleUnloadModel(
        request: Request,
        context: BasicRequestContext
    ) async throws -> Response {
        let buffer = try await request.body.collect(upTo: context.maxUploadSize)
        var requested: String?
        if buffer.readableBytes > 0,
           let data = buffer.getData(at: buffer.readerIndex, length: buffer.readableBytes) {
            do {
                requested = try JSONDecoder().decode(UnloadModelRequest.self, from: data).model
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid JSON: \(error.localizedDescription)",
                    code: "invalid_request_error"
                )
            }
        }
        if let requested, requested == rerankResidentID || requested == embedderResidentID {
            return try await unloadAuxiliary(requested)
        }

        // The chat model. A quick answer before the lock for an id that is
        // not the active model, then the same check again under the lock: a
        // cold swap that held it may have changed the active model meanwhile.
        if let requested, await engineProvider()?.loadedModel?.id != requested {
            return modelNotLoadedResponse(requested)
        }
        // A2: same lock discipline as handleLoadModel — an unload mutates
        // shared engine/MLX state and must not race an in-flight generation.
        // Throw from acquire = lock NOT held = do not release (embeddings pattern).
        do {
            try await acquireGenerationLock()
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: "Cancelled while waiting for the generation lock",
                code: "cancelled"
            )
        }
        guard let engine = await engineProvider() else {
            releaseGenerationLock()
            if let requested { return modelNotLoadedResponse(requested) }
            return try jsonResponse(["status": "unloaded"])
        }
        if let requested, await engine.loadedModel?.id != requested {
            releaseGenerationLock()
            return modelNotLoadedResponse(requested)
        }
        // A2d: drain any resident batched cohort before the unload frees the
        // model out from under its live rows (the manual `/x/models/unload`
        // door). No-op without a seam (default), so zero regression.
        await batchServing?.drainForModelChange()
        do {
            try await engine.unload()
            releaseGenerationLock()
        } catch {
            releaseGenerationLock()
            return errorResponse(
                status: .internalServerError,
                message: error.localizedDescription,
                code: "unload_failed"
            )
        }
        return try jsonResponse(["status": "unloaded"])
    }

    private func modelNotLoadedResponse(_ modelID: String) -> Response {
        errorResponse(
            status: .notFound,
            message: "Model \(modelID) is not loaded",
            code: "model_not_loaded"
        )
    }

    /// Unload the resident reranker or embedder named by `modelID`, under the
    /// generation lock like every other engine mutation, and tell the pool it
    /// is gone (#130). A 404 if it was swapped out between the check and the
    /// lock. Emptying the slot drops the engine; the drain then frees it.
    private func unloadAuxiliary(_ modelID: String) async throws -> Response {
        do {
            try await acquireGenerationLock()
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: "Cancelled while waiting for the generation lock",
                code: "cancelled"
            )
        }
        defer { releaseGenerationLock() }
        var released: [AuxiliaryKind] = []
        if rerankResidentID == modelID {
            clearRerankSlot()
            released.append(.reranker)
        }
        if embedderResidentID == modelID {
            clearEmbedderSlot()
            released.append(.embedder)
        }
        guard !released.isEmpty else {
            return modelNotLoadedResponse(modelID)
        }
        for kind in released {
            await auxiliaryResidency?.forget(kind, modelID)
        }
        EngineMemory.releaseCachedBuffers()
        return try jsonResponse(["status": "unloaded", "model": modelID])
    }

    // MARK: - Embeddings / rerank (v0.5.2)

    /// Resolve a request's `model` id to a `LocalModel` the same way the
    /// generation cold-swap does: direct id/displayName first, then a
    /// user-facing alias. Returns `nil` when nothing on disk matches. Shared
    /// by the embedder kind-gate and the rerank format router so both resolve
    /// identically.
    private func resolveModel(_ requestedID: String) async -> LocalModel? {
        if let resolved = await modelResolver(requestedID) {
            return resolved
        }
        if let aliasID = await parameters.modelID(forAlias: requestedID),
           let aliasTarget = await modelResolver(aliasID) {
            return aliasTarget
        }
        return nil
    }

    /// Make sure `embeddingEngine` has `target` resident, creating + loading a
    /// fresh `EmbeddingEngine` on a cold miss and swapping when a different
    /// embedder is requested. `target` arrives resolved and already known to
    /// be an `.embedder`: the handler does the lookup (404) and the kind gate
    /// (400) BEFORE taking the generation lock, so those answers never queue
    /// behind a running generation and the lock-held stretch is just the
    /// swap. Throws `ModelSwapError.loadFailed` when the load itself fails.
    ///
    /// Callers hold the generation lock (SRV-2 extended to the auxiliary
    /// engines): swaps serialize with each other and with generation, so a
    /// request never finds the slot being emptied by another swap, no two
    /// requests load at once, and a queued request has not yet taken a
    /// reference to the engine it will replace.
    ///
    /// Returns the engine the caller must use for THIS request. Callers never
    /// re-read `embeddingEngine` afterwards: the `await` on
    /// `current.loadedModel` is a suspension point, and a handler that re-read
    /// the slot after it could pick up an engine another request had just
    /// assigned — the wrong model, answered under the requested model's name
    /// (the pre-#133 shape, since v0.5.3). The returned instance is the one
    /// whose `loadedModel` was checked or that this call loaded.
    private func ensureEmbedderLoaded(_ target: LocalModel) async throws -> EmbeddingEngine {
        // An engine resident as this call begins is gone before the admission
        // below, one way or the other: this call clears the slot (a swap, or
        // a hit the pool refused), or the pool's release did while the
        // request was suspended on `current.loadedModel` or on `beginUse`,
        // draining then but freeing nothing, since `current` still held the
        // engine. Either way Metal is up, and the drain below, after
        // `current` is out of scope, is what hands the weights back: the
        // drains key on this (the one in the catch also on a model having
        // loaded anywhere in the process), not on what the slot holds by then.
        let hadResident = embeddingEngine != nil
        if let current = embeddingEngine, await current.loadedModel?.id == target.id {
            // In use from here, in one step with the pool (POOL-3). The pool
            // may have let the model go already (an eviction or sweep,
            // whether or not its release has reached this actor): then the
            // request goes through the swap below and admits afresh, instead
            // of computing on an engine the pool no longer counts. If the
            // release has not arrived, the slot is stale and the swap clears
            // it (the release then finds the token moved on).
            if await auxiliaryResidency?.beginUse(.embedder, target.id) ?? true {
                return current
            }
        }

        // Release the resident embedder BEFORE the replacement allocates and
        // hand MLX's cached buffers back in between — the pool's POOL-5 order
        // (it has in-flight dedup and never evicts an engine in use on top;
        // here the generation lock gives both). Otherwise both models are
        // resident for the duration of the load and the peak is their sum
        // (#130). A failed load leaves no embedder resident; the next request
        // for the previous one simply reloads it. The pool is told first, so
        // it keeps no budget for a model that is gone.
        if embeddingEngine != nil {
            let previousID = embedderResidentID
            clearEmbedderSlot()
            if let previousID { await auxiliaryResidency?.forget(.embedder, previousID) }
        }
        if hadResident {
            EngineMemory.releaseCachedBuffers()
        }
        // This admission's token: the release the pool keeps carries it, and
        // only a matching token may empty the slot (`dropEmbedder`).
        embedderToken &+= 1
        let token = embedderToken
        let newEngine = EmbeddingEngine()
        do {
            // Through the pool when there is one (#130): it evicts to fit and
            // reserves the cost before the load allocates, and keeps `release`
            // as its way to reclaim the engine later. The release captures the
            // token, never the engine: a pool holding the engine would keep its
            // weights resident after the slot let go.
            if let residency = auxiliaryResidency {
                try await residency.admit(
                    .embedder, target,
                    load: { try await newEngine.load(target) },
                    release: { [weak self] in await self?.dropEmbedder(token: token) })
            } else {
                try await newEngine.load(target)
            }
        } catch {
            // Drain what a part-way failure may have allocated (weights read
            // and evaluated before the model rejected them), but only when
            // Metal is known to be up: an engine was resident as this call
            // began (released by this call, or by the pool meanwhile), or a
            // model has loaded somewhere in this process, the chat engine's
            // rule (#136). A load that fails before touching MLX (missing
            // config, unsupported architecture) on a process that has never
            // loaded a model must never be the first thing to initialize
            // Metal — the SPM test job has no metallib and drives exactly
            // that path with bogus directories.
            if hadResident || EngineMemory.hasLoadedAModel {
                EngineMemory.releaseCachedBuffers()
            }
            throw ModelSwapError.loadFailed(id: target.id, reason: error.localizedDescription)
        }
        // The slot may have moved on while the admission was out. An
        // admission in use is neither evicted nor swept, so on a real pool
        // only an `unload` of this key (no caller today) or a stop that did
        // not wait for this handler can do it; then the pool holds no entry
        // for the engine, or must not, and this request runs on it without
        // installing it.
        guard embedderToken == token else {
            // The slot moved on while the admission was out: the pool's own
            // release (then it holds no entry any more) or the server's stop
            // (then it still does). Either way the pool keeps nothing for an
            // engine that is not installed.
            await auxiliaryResidency?.forget(.embedder, target.id)
            return newEngine
        }
        embeddingEngine = newEngine
        embedderResidentID = target.id
        return newEngine
    }

    /// Run `work` on the embedder for `target`, in use from its admission or
    /// hit until this returns, and say whether the engine was orphaned on the
    /// way: the slot moved past it (an `unload` of its key, or a stop that
    /// did not wait for this handler), so an admission was never installed,
    /// or an installed engine was dropped mid-work. The engine is held only
    /// by this frame, so once it returns the caller can drain and be sure
    /// the drain finds the weights (#130). A load failure comes back as the
    /// outcome, not orphaned.
    private func embedWithEmbedder<T: Sendable>(
        _ target: LocalModel, _ work: (EmbeddingEngine) async throws -> T
    ) async -> (outcome: Result<T, any Error>, orphaned: Bool) {
        let engine: EmbeddingEngine
        do {
            engine = try await ensureEmbedderLoaded(target)
        } catch {
            return (.failure(error), false)
        }
        let outcome: Result<T, any Error>
        do {
            outcome = .success(try await work(engine))
        } catch {
            outcome = .failure(error)
        }
        await auxiliaryResidency?.endUse(.embedder, target.id)
        return (outcome, embeddingEngine !== engine)
    }

    /// Same as `embedWithEmbedder`, for the reranker.
    private func scoreWithReranker<T: Sendable>(
        _ target: LocalModel, _ work: (RerankEngine) async throws -> T
    ) async -> (outcome: Result<T, any Error>, orphaned: Bool) {
        let engine: RerankEngine
        do {
            engine = try await ensureRerankerLoaded(target)
        } catch {
            return (.failure(error), false)
        }
        let outcome: Result<T, any Error>
        do {
            outcome = .success(try await work(engine))
        } catch {
            outcome = .failure(error)
        }
        await auxiliaryResidency?.endUse(.reranker, target.id)
        return (outcome, rerankEngine !== engine)
    }

    /// Empty the embedder slot and move its token on, so a release for what
    /// it held, or an install of what it was about to hold, is refused.
    private func clearEmbedderSlot() {
        embeddingEngine = nil
        embedderResidentID = nil
        embedderToken &+= 1
    }

    /// The pool reclaimed the embedder admitted under `token` (budget
    /// pressure, the idle sweep, an unload through the pool): let go of it if
    /// that admission is still the one in the slot, or about to be. Runs
    /// without the generation lock, from wherever the pool is, and must never
    /// take it: the pool runs a release while a handler holding the lock
    /// awaits `admit` (admitting one slot can evict the other), so a release
    /// that waited for the lock would deadlock the server. When the slot
    /// was the last holder the drain that follows frees the weights; a
    /// request about to use the engine finds its use refused and swaps,
    /// draining what it held (`ensureEmbedderLoaded`); one that confirmed
    /// the engine before an `unload` of its key or a stop that did not wait
    /// finishes on it and drains itself afterwards, since the engine is then
    /// orphaned (`embedWithEmbedder`).
    private func dropEmbedder(token: UInt64) {
        guard token == embedderToken else { return }
        clearEmbedderSlot()
        EngineMemory.releaseCachedBuffers()
    }

    /// Make sure `rerankEngine` has `target` resident, cold-swapping when a
    /// different reranker is requested. A near-clone of `ensureEmbedderLoaded`,
    /// differing only in the engine type — and in that `target` arrives
    /// PRE-RESOLVED and already known `.reranker` (the format routing lives in
    /// `handleRerank`, so there's no inline kind-gate here). Throws
    /// `ModelSwapError.loadFailed` when the load itself fails (an unsupported
    /// architecture, a weight-key mismatch, or a missing config).
    ///
    /// The resident reranker is released BEFORE the replacement loads, and
    /// MLX's buffer cache is drained in between. Rerankers are no longer a
    /// 100 MB BERT: a Qwen3-Reranker-4B in bf16 is 7.5 GB resident, and with
    /// the old load-then-assign order a swap held both copies (peak 14.98 GB
    /// against 7.66 GB for one, measured in #130). A failed load leaves no
    /// reranker resident; the next request for the previous one reloads it.
    ///
    /// Callers hold the generation lock, and use the returned engine for THIS
    /// request rather than re-reading the slot — see `ensureEmbedderLoaded`.
    private func ensureRerankerLoaded(_ target: LocalModel) async throws -> RerankEngine {
        // Same as `ensureEmbedderLoaded`: an engine resident now is gone
        // before the admission, by this call or by the pool's release
        // meanwhile, and the drains key on that (the catch's also on a model
        // having loaded anywhere in the process).
        let hadResident = rerankEngine != nil
        if let current = rerankEngine, await current.loadedModel?.id == target.id {
            // Same as `ensureEmbedderLoaded`: in use in one step, or the pool
            // has let it go and the swap below admits afresh, draining what
            // `current` held either way.
            if await auxiliaryResidency?.beginUse(.reranker, target.id) ?? true {
                return current
            }
        }
        if rerankEngine != nil {
            let previousID = rerankResidentID
            clearRerankSlot()
            if let previousID { await auxiliaryResidency?.forget(.reranker, previousID) }
        }
        if hadResident {
            EngineMemory.releaseCachedBuffers()
        }
        rerankToken &+= 1
        let token = rerankToken
        let newEngine = RerankEngine()
        do {
            if let residency = auxiliaryResidency {
                try await residency.admit(
                    .reranker, target,
                    load: { try await newEngine.load(target) },
                    release: { [weak self] in await self?.dropReranker(token: token) })
            } else {
                try await newEngine.load(target)
            }
        } catch {
            // Same rule as `ensureEmbedderLoaded`: drain only when Metal is
            // known to be up.
            if hadResident || EngineMemory.hasLoadedAModel {
                EngineMemory.releaseCachedBuffers()
            }
            throw ModelSwapError.loadFailed(id: target.id, reason: error.localizedDescription)
        }
        guard rerankToken == token else {
            // Same as `ensureEmbedderLoaded`: the pool keeps nothing for an
            // engine that is not installed.
            await auxiliaryResidency?.forget(.reranker, target.id)
            return newEngine
        }
        rerankEngine = newEngine
        rerankResidentID = target.id
        return newEngine
    }

    /// Same as `clearEmbedderSlot`, for the reranker.
    private func clearRerankSlot() {
        rerankEngine = nil
        rerankResidentID = nil
        rerankToken &+= 1
    }

    /// Same as `dropEmbedder`, for the reranker.
    private func dropReranker(token: UInt64) {
        guard token == rerankToken else { return }
        clearRerankSlot()
        EngineMemory.releaseCachedBuffers()
    }

    /// Let go of both auxiliary engines: the server is stopping, so the pool
    /// must keep no budget for them and a release could reach nothing.
    private func releaseAuxiliaryEngines() async {
        let rerankID = rerankResidentID
        let embedderID = embedderResidentID
        let hadResident = rerankEngine != nil || embeddingEngine != nil
        clearRerankSlot()
        clearEmbedderSlot()
        if let rerankID { await auxiliaryResidency?.forget(.reranker, rerankID) }
        if let embedderID { await auxiliaryResidency?.forget(.embedder, embedderID) }
        if hadResident { EngineMemory.releaseCachedBuffers() }
    }

    /// `POST /v1/embeddings` — OpenAI-compatible text embeddings. Cold-swaps
    /// the embedder to `req.model`, embeds the `input` (string or array), and
    /// returns `{ object:"list", data:[{object:"embedding", embedding, index}],
    /// model, usage }`.
    private func handleEmbeddings(
        request: Request,
        context: BasicRequestContext
    ) async throws -> Response {
        let buffer = try await request.body.collect(upTo: context.maxUploadSize)
        guard let data = buffer.getData(at: buffer.readerIndex, length: buffer.readableBytes) else {
            return errorResponse(
                status: .badRequest,
                message: "Empty body",
                code: "invalid_request_error"
            )
        }

        let req: EmbeddingsRequest
        do {
            req = try JSONDecoder().decode(EmbeddingsRequest.self, from: data)
        } catch {
            return errorResponse(
                status: .badRequest,
                message: "Invalid JSON: \(error.localizedDescription)",
                code: "invalid_request_error"
            )
        }

        // Lookup and kind gate BEFORE the lock, so an unknown or wrong-kind
        // model is answered at once even while a generation runs. Same
        // resolution order as the generation cold-swap (id, then alias).
        guard let target = await resolveModel(req.model) else {
            return errorResponse(
                status: .notFound,
                message: "Model not found: \(req.model). Download an embedder (e.g. `bge-small-en-v1.5`) and check `macmlx list`.",
                code: "model_not_found"
            )
        }
        // P3-8: a chat/VLM model resolves fine but the embedder would produce
        // meaningless vectors — reject it up front with a clear 400 rather than
        // embedding against the wrong model. `.embedder` is set by
        // `ModelLibraryManager.upgradeFormat` after the file-listing scan.
        guard target.format == .embedder else {
            return errorResponse(
                status: .badRequest,
                message: "Model \(req.model) is not an embedding model (kind: \(target.format.rawValue)). "
                    + "Use an embedder (e.g. `bge-small-en-v1.5`) for /v1/embeddings and /v1/rerank.",
                code: "model_not_embedder"
            )
        }

        // Serialise MLX compute with generation — both touch global MLX
        // allocator state that isn't safe to share concurrently. The acquire
        // throws only on cancellation (v0.5.3 cancellation-aware waiters);
        // a throw means the lock is NOT held, so no release on that path.
        // The cold swap runs under the lock too (SRV-2, as for the chat
        // model): swaps serialize with each other and with generation, and a
        // request that arrives during a swap waits here instead of loading
        // its own copy or holding on to the engine being replaced.
        do {
            try await acquireGenerationLock()
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: "Cancelled while waiting for the generation lock",
                code: "cancelled"
            )
        }
        let (outcome, orphaned) = await embedWithEmbedder(target) { embedder in
            try await embedder.embed(req.input.values)
        }
        if orphaned { EngineMemory.releaseCachedBuffers() }
        releaseGenerationLock()
        let vectors: [[Float]]
        switch outcome {
        case .success(let value):
            vectors = value
        case .failure(let error as ModelSwapError):
            return loadFailureResponse(error, id: req.model)
        case .failure(let error):
            return errorResponse(
                status: .internalServerError,
                message: "Embedding failed: \(error.localizedDescription)",
                code: "embedding_failed"
            )
        }

        let dataArray: [[String: Any]] = vectors.enumerated().map { index, vector in
            [
                "object": "embedding",
                "embedding": vector.map { Double($0) },
                "index": index,
            ]
        }
        // Token usage isn't tracked for embeddings in this MVP (a precise
        // count would need to be threaded out of `EmbeddingEngine.embed`).
        return try jsonResponseAny([
            "object": "list",
            "data": dataArray,
            "model": req.model,
            "usage": [
                "prompt_tokens": 0,
                "total_tokens": 0,
            ] as [String: Any],
        ])
    }

    /// `POST /v1/rerank` — ranks `documents` against `query`, routed by the
    /// resolved model's kind:
    /// - `.reranker` → `RerankEngine` (mlx-swift-lm's `MLXRerankers`), which
    ///   scores each `[query, document]` pair jointly: an encoder cross-encoder
    ///   with a classification head, a Qwen3 yes/no reranker, or Jina
    ///   reranker v3.
    /// - `.embedder` → the bi-encoder cosine fallback (embed independently,
    ///   compare vectors — the documented approximation, kept for no-regression).
    /// - anything else → 400; unknown id → 404.
    ///
    /// Returns `{ results:[{index, relevance_score[, document]}], model }`,
    /// ordered by descending relevance. `relevance_score` is the reranker's
    /// own score as `MLXRerankers` defines it — a normalized relevance in
    /// 0...1 for encoder (sigmoid of the single logit) and Qwen3 rerankers, a
    /// cosine similarity for Jina v3 — and raw cosine for the fallback.
    private func handleRerank(
        request: Request,
        context: BasicRequestContext
    ) async throws -> Response {
        let buffer = try await request.body.collect(upTo: context.maxUploadSize)
        guard let data = buffer.getData(at: buffer.readerIndex, length: buffer.readableBytes) else {
            return errorResponse(
                status: .badRequest,
                message: "Empty body",
                code: "invalid_request_error"
            )
        }

        let req: RerankRequest
        do {
            req = try JSONDecoder().decode(RerankRequest.self, from: data)
        } catch {
            return errorResponse(
                status: .badRequest,
                message: "Invalid JSON: \(error.localizedDescription)",
                code: "invalid_request_error"
            )
        }

        // A blank query or document is the caller's mistake: `MLXRerankers`
        // refuses either outright, and the v0.9.0 cross-encoder scored an
        // empty document as `[CLS] q [SEP] [SEP]`, which was never a useful
        // number. Reject it here, BEFORE resolving the model, so a bad request
        // cannot trigger a multi-gigabyte cold load and the client gets a 400
        // it will not retry rather than a 500 it will.
        if let problem = Self.rerankInputProblem(query: req.query, documents: req.documents) {
            return errorResponse(status: .badRequest, message: problem, code: "invalid_request_error")
        }

        // Route by model kind. Resolve once here so the reranker branch can be
        // chosen BEFORE the embedder kind-gate (which would otherwise 400 a
        // reranker as "not an embedder").
        guard let target = await resolveModel(req.model) else {
            return errorResponse(
                status: .notFound,
                message: "Model not found: \(req.model). Download a reranker "
                    + "(e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`) or an embedder "
                    + "(e.g. `bge-small-en-v1.5`) and check `macmlx list`.",
                code: "model_not_found"
            )
        }
        if target.format == .reranker {
            return try await rerankWithCrossEncoder(req: req, target: target)
        }
        guard target.format == .embedder else {
            return errorResponse(
                status: .badRequest,
                message: "Model \(req.model) is not a reranker or embedding model "
                    + "(kind: \(target.format.rawValue)). Use a cross-encoder reranker "
                    + "(e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`) or an embedder for /v1/rerank.",
                code: "model_not_embedder"
            )
        }

        // `.embedder` → bi-encoder cosine fallback (documented approximation).
        // `target` is already resolved and known to be `.embedder`, so under
        // the lock this only loads (or reports a load failure). Same lock
        // discipline as /v1/embeddings: throw = not held = no release.
        do {
            try await acquireGenerationLock()
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: "Cancelled while waiting for the generation lock",
                code: "cancelled"
            )
        }
        let (outcome, orphaned) = await embedWithEmbedder(target) { embedder in
            try await embedder.embed([req.query] + req.documents)
        }
        if orphaned { EngineMemory.releaseCachedBuffers() }
        releaseGenerationLock()
        let embeddings: [[Float]]
        switch outcome {
        case .success(let value):
            embeddings = value
        case .failure(let error as ModelSwapError):
            return loadFailureResponse(error, id: req.model)
        case .failure(let error):
            return errorResponse(
                status: .internalServerError,
                message: "Embedding failed: \(error.localizedDescription)",
                code: "embedding_failed"
            )
        }

        guard let queryVector = embeddings.first else {
            return errorResponse(
                status: .internalServerError,
                message: "Embedder returned no vectors",
                code: "embedding_failed"
            )
        }
        let documentVectors = Array(embeddings.dropFirst())
        let ranked = rerankByCosine(
            query: queryVector,
            documents: documentVectors,
            topN: req.top_n
        )
        // Cosine similarity is already the exposed relevance score (unchanged
        // from the MVP) — identity transform, plus optional echoed documents.
        let results = Self.rerankResults(
            ranked: ranked, documents: req.documents,
            returnDocuments: req.return_documents == true,
            scoreTransform: { Double($0) }
        )
        return try jsonResponseAny([
            "results": Self.rerankResultsJSON(results),
            "model": req.model,
        ])
    }

    /// The reranker branch of `/v1/rerank` — cold-swaps the `.reranker`
    /// model resident, scores every `[query, doc]` pair jointly through
    /// `RerankEngine`, then ranks by the returned scores, which are already
    /// the exposed `relevance_score`. Mirrors the cosine branch's lock discipline
    /// (acquire → score → release; a throw on acquire means the lock is not
    /// held, so no release on that path).
    private func rerankWithCrossEncoder(
        req: RerankRequest, target: LocalModel
    ) async throws -> Response {
        // Lock first, swap second (SRV-2): see the embeddings handler.
        do {
            try await acquireGenerationLock()
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: "Cancelled while waiting for the generation lock",
                code: "cancelled"
            )
        }
        let (outcome, orphaned) = await scoreWithReranker(target) { reranker in
            try await reranker.score(query: req.query, documents: req.documents)
        }
        // The helper's frame was the last holder of an orphaned engine: what
        // it freed is in MLX's cache now, and nothing else would drain it.
        if orphaned { EngineMemory.releaseCachedBuffers() }
        releaseGenerationLock()
        let scores: [Double]
        switch outcome {
        case .success(let value):
            scores = value
        case .failure(let error as ModelSwapError):
            return loadFailureResponse(error, id: target.id)
        case .failure(let error as RerankRequestError):
            // The input, not the server: a listwise model given more
            // documents than it takes, or an input the model refuses.
            return errorResponse(
                status: .badRequest,
                message: error.localizedDescription,
                code: "invalid_request_error"
            )
        case .failure(let error):
            return errorResponse(
                status: .internalServerError,
                message: "Rerank failed: \(error.localizedDescription)",
                code: "rerank_failed"
            )
        }

        let ranked = rankAndTruncate(scores: scores, topN: req.top_n)
        let results = Self.rerankResults(
            ranked: ranked, documents: req.documents,
            returnDocuments: req.return_documents == true,
            scoreTransform: { $0 }
        )
        return try jsonResponseAny([
            "results": Self.rerankResultsJSON(results),
            "model": req.model,
        ])
    }

    /// Why a `/v1/rerank` body cannot be scored, or `nil` when it can: a
    /// query or document that is empty or whitespace-only. The blank test is
    /// the very expression `MLXRerankers` validates with
    /// (`trimmingCharacters(in: .whitespacesAndNewlines).isEmpty`), so
    /// whatever upstream would refuse after a load is refused here before
    /// one. Pure and `nonisolated static` so it is unit-testable without a
    /// server.
    nonisolated static func rerankInputProblem(query: String, documents: [String]) -> String? {
        func isBlank(_ text: String) -> Bool {
            text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        if isBlank(query) {
            return "query must not be empty"
        }
        if let index = documents.firstIndex(where: isBlank) {
            return "documents[\(index)] must not be empty"
        }
        return nil
    }

    /// A single `/v1/rerank` result: rank-ordered document `index`, its
    /// exposed `relevanceScore`, and (when requested) the echoed `document`.
    typealias RerankResult = (index: Int, relevanceScore: Double, document: String?)

    /// Assemble ranked rerank results — index + exposed relevance score +
    /// optional echoed document. Kept a `nonisolated static` PURE function
    /// (typed tuples, no `Any`, no live server / loaded model) so the
    /// ordering, score transform, and `return_documents` wiring are
    /// unit-testable in isolation. `scoreTransform` maps each raw score to the
    /// API `relevance_score` (`Double(_)` for the cosine path's `Float`,
    /// identity for the reranker's `Double`). Out-of-range indices simply omit
    /// the document.
    nonisolated static func rerankResults<Score>(
        ranked: [(index: Int, score: Score)],
        documents: [String],
        returnDocuments: Bool,
        scoreTransform: (Score) -> Double
    ) -> [RerankResult] {
        ranked.map { entry in
            let document =
                (returnDocuments && entry.index >= 0 && entry.index < documents.count)
                ? documents[entry.index] : nil
            return (
                index: entry.index, relevanceScore: scoreTransform(entry.score), document: document
            )
        }
    }

    /// Serialize typed ``RerankResult``s into the endpoint's JSON array shape
    /// (`jsonResponseAny` takes `[String: Any]`). Omits `document` when nil.
    nonisolated static func rerankResultsJSON(_ results: [RerankResult]) -> [[String: Any]] {
        results.map { result in
            var item: [String: Any] = [
                "index": result.index,
                "relevance_score": result.relevanceScore,
            ]
            if let document = result.document {
                item["document"] = document
            }
            return item
        }
    }

    /// The 500 for an auxiliary engine whose load failed, shared by the
    /// embeddings handler and both branches of `/v1/rerank`.
    private func loadFailureResponse(_ error: any Error, id: String) -> Response {
        if case .loadFailed(let failedID, let reason) = error as? ModelSwapError {
            return errorResponse(
                status: .internalServerError,
                message: "Failed to load \(failedID): \(reason)",
                code: "load_failed"
            )
        }
        return errorResponse(
            status: .internalServerError,
            message: "Failed to load \(id): \(error.localizedDescription)",
            code: "load_failed"
        )
    }

    // MARK: - Audio: transcriptions + speech (v0.9 W1a)

    /// Ceiling on an uploaded audio body, matching OpenAI's own 25 MB limit.
    /// Applied at `collect(upTo:)` — the request is never read past it — and
    /// again inside `MultipartFormParser` as a second line of defence. The
    /// route-wide `context.maxUploadSize` (2 MB) is far too small for audio,
    /// which is why these two handlers pass an explicit bound instead.
    private static let audioUploadLimitBytes = 25 * 1024 * 1024

    /// Ceiling on `/v1/audio/speech` `input`, matching OpenAI's 4096
    /// characters. A synthesis request body needs no more than that, and
    /// bounding it keeps a single request from monopolising the engine.
    private static let speechInputCharacterLimit = 4096

    /// Lazily create the shared audio backend. The cold-swap gate is the one
    /// the embedder/reranker use: each handler holds the generation lock
    /// across the load *and* the inference, so a swap never runs beside a
    /// generation and no other request can replace the model in between; the
    /// backend runs the request on the model its own load produced, so the
    /// reply can never come from a model another request swapped in; and a
    /// swap drains MLX's buffer cache between the two models (#130). One
    /// difference: audio models are fetched from the Hub on first use, and
    /// that fetch (`prepareSTT` / `prepareTTS`) runs BEFORE the lock — a first
    /// download can take minutes, and nothing else should queue behind it.
    private func ensureAudioBackend() -> any AudioBackend {
        if let audioBackend { return audioBackend }
        let backend = AudioEngine()
        audioBackend = backend
        return backend
    }

    /// Test seam: substitute the audio backend before the first audio request.
    func useAudioBackend(_ backend: any AudioBackend) {
        audioBackend = backend
    }

    /// `POST /v1/audio/transcriptions` — OpenAI-compatible speech-to-text.
    ///
    /// `multipart/form-data` with a required `file` and `model`, plus optional
    /// `response_format` (`json` | `text` | `verbose_json`), `language`, and
    /// `temperature`.
    ///
    /// Two deliberate divergences from OpenAI, both surfaced as explicit 400s
    /// rather than quiet substitutions:
    /// - `srt` / `vtt` are rejected — macMLX emits no subtitle container.
    /// - `prompt` is rejected — the upstream `STTGenerateParameters` has no
    ///   field to carry it, so accepting it would mean silently discarding it.
    ///
    /// `model` is a Hugging Face repo id, not a `macmlx list` entry — see
    /// `AudioEngine` for why audio models resolve differently.
    private func handleAudioTranscriptions(
        request: Request,
        context: BasicRequestContext
    ) async throws -> Response {
        let buffer: ByteBuffer
        do {
            buffer = try await request.body.collect(upTo: Self.audioUploadLimitBytes)
        } catch {
            // ONLY the ceiling is a 413 — see `isUploadTooLarge`. A cancelled
            // task or a client that hung up mid-upload rethrows, taking the
            // same path as every other `collect(upTo:)` in this file, which
            // leaves those to Hummingbird's own error handling.
            guard Self.isUploadTooLarge(error) else { throw error }
            return errorResponse(
                status: .contentTooLarge,
                message: "Audio upload exceeds the \(Self.audioUploadLimitBytes)-byte limit.",
                code: "file_too_large"
            )
        }
        guard let data = buffer.getData(at: buffer.readerIndex, length: buffer.readableBytes),
              !data.isEmpty
        else {
            return errorResponse(
                status: .badRequest, message: "Empty body", code: "invalid_request_error")
        }

        let form: MultipartFormParser.Form
        switch Self.parseAudioForm(body: data, contentType: request.headers[.contentType]) {
        case .success(let parsed):
            form = parsed
        case .failure(let error):
            let tooLarge = Self.isBodyTooLarge(error)
            return errorResponse(
                status: tooLarge ? .contentTooLarge : .badRequest,
                message: error.localizedDescription,
                code: tooLarge ? "file_too_large" : "invalid_request_error")
        }

        guard let filePart = form.file("file"), !filePart.body.isEmpty else {
            return errorResponse(
                status: .badRequest,
                message: "Missing required multipart field `file` (an audio file part).",
                code: "invalid_request_error")
        }
        guard let model = form.value("model")?.trimmingCharacters(in: .whitespacesAndNewlines),
              !model.isEmpty
        else {
            return errorResponse(
                status: .badRequest,
                message: "Missing required multipart field `model` (a Hugging Face repo id, "
                    + "e.g. `openai/whisper-tiny`).",
                code: "invalid_request_error")
        }

        let rawFormat = form.value("response_format")
        guard let format = AudioTranscriptionFormat.parse(rawFormat) else {
            return errorResponse(
                status: .badRequest,
                message: Self.unsupportedTranscriptionFormatMessage(rawFormat),
                code: "unsupported_response_format")
        }

        if let prompt = form.value("prompt"), !prompt.isEmpty {
            return errorResponse(
                status: .badRequest,
                message: "`prompt` is not supported: the MLX speech-to-text models macMLX "
                    + "drives take no prompt/context conditioning, so the value would be "
                    + "discarded. Omit the field.",
                code: "unsupported_parameter")
        }

        var temperature: Float?
        if let raw = form.value("temperature"), !raw.isEmpty {
            guard let parsed = Float(raw), parsed >= 0, parsed <= 1, parsed.isFinite else {
                return errorResponse(
                    status: .badRequest,
                    message: "`temperature` must be a number between 0 and 1 (got '\(raw)').",
                    code: "invalid_request_error")
            }
            temperature = parsed
        }
        let language = form.value("language").flatMap { $0.isEmpty ? nil : $0 }

        // A malformed id is a client mistake the engine rejects without loading
        // anything; answer it here, before staging the upload and before
        // queuing for the generation lock — like the lookup errors on
        // `/v1/embeddings`.
        do {
            try AudioEngine.validateSTTModelID(model)
        } catch {
            let failure = Self.audioFailure(error, model: model, operation: "Transcription")
            return errorResponse(
                status: failure.status, message: failure.message, code: failure.code)
        }

        // Fetch the model's files now, OUTSIDE the lock: a first download can
        // take minutes and nothing else should queue behind it, and a repo the
        // Hub cannot deliver (typo, gated, offline) fails here without the
        // lock ever being touched. Only the load itself runs under it.
        let backend = ensureAudioBackend()
        do {
            try await backend.prepareSTT(model: model)
        } catch {
            let failure = Self.audioFailure(error, model: model, operation: "Transcription")
            return errorResponse(
                status: failure.status, message: failure.message, code: failure.code)
        }

        // AVFoundation reads from a file, so the upload has to land on disk.
        // The extension is a decode hint; keep the client's when it is a plain
        // token, drop it otherwise rather than inventing one.
        let audioURL = FileManager.default.temporaryDirectory.appending(
            path: "macmlx-http-audio-\(UUID().uuidString)"
                + Self.sanitizedExtension(of: filePart.filename))
        do {
            try filePart.body.write(to: audioURL)
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: "Could not stage the uploaded audio: \(error.localizedDescription)",
                code: "audio_failed")
        }
        defer { try? FileManager.default.removeItem(at: audioURL) }

        // Same lock discipline as /v1/embeddings. The lock is taken BEFORE the
        // load: a cold swap never runs beside a generation, and no other
        // request can swap the model between this load and this forward pass.
        // A throw on acquire means the lock is NOT held, so that path must not
        // release.
        do {
            try await acquireGenerationLock()
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: "Cancelled while waiting for the generation lock",
                code: "cancelled")
        }
        let transcription: AudioEngine.Transcription
        do {
            transcription = try await backend.transcribe(
                model: model, audioURL: audioURL, language: language, temperature: temperature)
            releaseGenerationLock()
        } catch {
            releaseGenerationLock()
            let failure = Self.audioFailure(error, model: model, operation: "Transcription")
            return errorResponse(
                status: failure.status, message: failure.message, code: failure.code)
        }

        if format == .text {
            var headers = HTTPFields()
            headers[.contentType] = "text/plain; charset=utf-8"
            return Response(
                status: .ok,
                headers: headers,
                body: .init(byteBuffer: ByteBuffer(bytes: Array(transcription.text.utf8)))
            )
        }
        return try jsonResponseAny(Self.transcriptionJSON(transcription, format: format))
    }

    /// `POST /v1/audio/speech` — OpenAI-compatible text-to-speech. JSON in,
    /// raw audio bytes out.
    ///
    /// Required `model` / `input` / `voice`; optional `response_format` and
    /// `speed`. Only `wav` and `pcm` are served, and `speed` must be `1.0` —
    /// see ``SpeechAudioFormat`` for why every other value is a 400 instead of
    /// a silently substituted format or a silently ignored knob.
    private func handleAudioSpeech(
        request: Request,
        context: BasicRequestContext
    ) async throws -> Response {
        let buffer = try await request.body.collect(upTo: context.maxUploadSize)
        guard let data = buffer.getData(at: buffer.readerIndex, length: buffer.readableBytes) else {
            return errorResponse(
                status: .badRequest, message: "Empty body", code: "invalid_request_error")
        }

        let req: SpeechRequest
        do {
            req = try JSONDecoder().decode(SpeechRequest.self, from: data)
        } catch {
            return errorResponse(
                status: .badRequest,
                message: "Invalid JSON: \(error.localizedDescription)",
                code: "invalid_request_error")
        }

        guard let model = req.model?.trimmingCharacters(in: .whitespacesAndNewlines),
              !model.isEmpty
        else {
            return errorResponse(
                status: .badRequest,
                message: "Missing required field `model` (a Hugging Face repo id, e.g. "
                    + "`mlx-community/Kokoro-82M-4bit`).",
                code: "invalid_request_error")
        }
        guard let input = req.input, !input.isEmpty else {
            return errorResponse(
                status: .badRequest,
                message: "Missing required field `input` (the text to speak).",
                code: "invalid_request_error")
        }
        guard input.count <= Self.speechInputCharacterLimit else {
            return errorResponse(
                status: .badRequest,
                message: "`input` is \(input.count) characters; the limit is "
                    + "\(Self.speechInputCharacterLimit).",
                code: "invalid_request_error")
        }
        guard let voice = req.voice?.trimmingCharacters(in: .whitespacesAndNewlines),
              !voice.isEmpty
        else {
            return errorResponse(
                status: .badRequest,
                message: "Missing required field `voice` (a voice id the requested model "
                    + "defines, e.g. `af_heart` for Kokoro).",
                code: "invalid_request_error")
        }

        guard let format = SpeechAudioFormat.parse(req.response_format) else {
            return errorResponse(
                status: .badRequest,
                message: Self.unsupportedSpeechFormatMessage(req.response_format),
                code: "unsupported_response_format")
        }
        if let speed = req.speed {
            guard speed.isFinite, SpeechAudioFormat.speedRange.contains(speed) else {
                return errorResponse(
                    status: .badRequest,
                    message: "`speed` must be between \(SpeechAudioFormat.speedRange.lowerBound) "
                        + "and \(SpeechAudioFormat.speedRange.upperBound) (got \(speed)).",
                    code: "invalid_request_error")
            }
            guard speed == SpeechAudioFormat.supportedSpeed else {
                return errorResponse(
                    status: .badRequest,
                    message: "`speed` \(speed) is not supported: macMLX has no playback-rate "
                        + "control wired into synthesis yet, so the value would be discarded. "
                        + "Omit the field or send \(SpeechAudioFormat.supportedSpeed).",
                    code: "unsupported_parameter")
            }
        }

        do {
            try AudioEngine.validateTTSModelID(model)
        } catch {
            let failure = Self.audioFailure(error, model: model, operation: "Speech synthesis")
            return errorResponse(
                status: failure.status, message: failure.message, code: failure.code)
        }

        // Fetch outside the lock, then lock before the load, as on
        // /v1/audio/transcriptions.
        let backend = ensureAudioBackend()
        do {
            try await backend.prepareTTS(model: model)
        } catch {
            let failure = Self.audioFailure(error, model: model, operation: "Speech synthesis")
            return errorResponse(
                status: failure.status, message: failure.message, code: failure.code)
        }

        do {
            try await acquireGenerationLock()
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: "Cancelled while waiting for the generation lock",
                code: "cancelled")
        }
        let speech: AudioEngine.Speech
        do {
            speech = try await backend.synthesize(
                model: model, text: input, voice: voice, language: nil)
            releaseGenerationLock()
        } catch {
            releaseGenerationLock()
            let failure = Self.audioFailure(error, model: model, operation: "Speech synthesis")
            return errorResponse(
                status: failure.status, message: failure.message, code: failure.code)
        }

        let bytes: Data
        switch format {
        case .wav:
            guard let encoded = WAVEncoder.encode(
                samples: speech.samples, sampleRate: speech.sampleRate)
            else {
                return errorResponse(
                    status: .internalServerError,
                    message: "Could not encode WAV at \(speech.sampleRate) Hz.",
                    code: "audio_failed")
            }
            bytes = encoded
        case .pcm:
            // Headerless PCM carries no sample rate, and OpenAI defines the
            // format as 24 kHz. Serving a model's 22.05 kHz output under that
            // name would play back at the wrong pitch, so refuse instead.
            guard speech.sampleRate == SpeechAudioFormat.pcmSampleRate else {
                return errorResponse(
                    status: .badRequest,
                    message: "`pcm` is defined as headerless \(SpeechAudioFormat.pcmSampleRate) Hz "
                        + "audio, but \(model) synthesizes at \(speech.sampleRate) Hz. Request "
                        + "`wav`, which carries the real sample rate in its header.",
                    code: "unsupported_response_format")
            }
            bytes = WAVEncoder.pcm16LittleEndian(samples: speech.samples)
        }

        var headers = HTTPFields()
        headers[.contentType] = format.contentType
        return Response(
            status: .ok,
            headers: headers,
            body: .init(byteBuffer: ByteBuffer(bytes: bytes))
        )
    }

    // MARK: Audio helpers (pure, testable)

    /// Serialize a transcription into its `json` / `verbose_json` body.
    ///
    /// `verbose_json` carries only the fields macMLX can actually determine:
    /// `task`, `duration` (measured from the decoded sample count), `text`,
    /// and `segments` of `{id, start, end, text}`. `language` appears only
    /// when the model reported one — an unknown language is omitted rather
    /// than guessed. OpenAI's per-segment statistics (`seek`, `tokens`,
    /// `avg_logprob`, `compression_ratio`, `no_speech_prob`) are NOT emitted:
    /// the upstream models do not expose them, and inventing them would be
    /// worse than their absence.
    ///
    /// `nonisolated static` and pure so the wire shape is unit-testable with
    /// no server and no model. `.text` is handled by the caller (it is not
    /// JSON) and maps to the plain `json` body here if ever passed.
    nonisolated static func transcriptionJSON(
        _ transcription: AudioEngine.Transcription,
        format: AudioTranscriptionFormat
    ) -> [String: Any] {
        guard format == .verboseJSON else {
            return ["text": transcription.text]
        }
        var body: [String: Any] = [
            "task": "transcribe",
            "duration": transcription.duration,
            "text": transcription.text,
            "segments": transcription.segments.map { segment in
                [
                    "id": segment.id,
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text,
                ] as [String: Any]
            },
        ]
        if let language = transcription.language {
            body["language"] = language
        }
        return body
    }

    /// The 400 message for a transcription `response_format` macMLX won't
    /// serve — specific when the value is a real OpenAI format we don't
    /// implement, generic when it isn't a format at all.
    nonisolated static func unsupportedTranscriptionFormatMessage(_ raw: String?) -> String {
        let supported = AudioTranscriptionFormat.allCases.map(\.rawValue).joined(separator: ", ")
        if AudioTranscriptionFormat.isRecognizedButUnsupported(raw) {
            return "`response_format` '\(raw ?? "")' is not supported: macMLX does not emit "
                + "subtitle containers. Supported: \(supported)."
        }
        return "`response_format` '\(raw ?? "")' is not a known transcription format. "
            + "Supported: \(supported)."
    }

    /// The 400 message for a speech `response_format` macMLX won't serve.
    /// Names the compressed formats explicitly so callers understand this is a
    /// missing encoder, not a typo — and so nobody mistakes the refusal for
    /// macMLX quietly downgrading them to WAV.
    nonisolated static func unsupportedSpeechFormatMessage(_ raw: String?) -> String {
        let supported = SpeechAudioFormat.allCases.map(\.rawValue).joined(separator: ", ")
        if SpeechAudioFormat.isRecognizedButUnsupported(raw) {
            return "`response_format` '\(raw ?? "")' is not supported: macMLX ships no "
                + "\(SpeechAudioFormat.recognizedButUnsupported.joined(separator: "/")) encoder "
                + "and will not return other bytes under that content type. Supported: "
                + "\(supported) (default: \(SpeechAudioFormat.default.rawValue))."
        }
        return "`response_format` '\(raw ?? "")' is not a known speech format. Supported: "
            + "\(supported) (default: \(SpeechAudioFormat.default.rawValue))."
    }

    /// Run ``MultipartFormParser`` against an upload, surfacing the outcome as
    /// a `Result` rather than a thrown error.
    ///
    /// The indirection is a COMPILER WORKAROUND, not a style preference:
    /// catching `MultipartFormParser`'s typed-throws error directly inside the
    /// actor-isolated `async` handler crashed the Swift 6.2 frontend in
    /// `SILGenCleanup` ("Found ownership error?!" from the linear-lifetime
    /// checker). Doing the `do`/`catch` in a small synchronous `nonisolated`
    /// function and handing back a `Result` compiles cleanly. Revisit once the
    /// toolchain is upgraded.
    nonisolated static func parseAudioForm(
        body: Data,
        contentType: String?
    ) -> Result<MultipartFormParser.Form, MultipartFormParser.ParseError> {
        do {
            return .success(try MultipartFormParser.parse(
                body: body, contentType: contentType, maxBytes: audioUploadLimitBytes))
        } catch {
            return .failure(error)
        }
    }

    /// Whether a multipart failure was the size ceiling (413) rather than a
    /// malformed body (400). Also kept out of the async handler — see
    /// ``parseAudioForm(body:contentType:)``.
    nonisolated static func isBodyTooLarge(_ error: MultipartFormParser.ParseError) -> Bool {
        switch error {
        case .bodyTooLarge: return true
        default: return false
        }
    }

    /// Whether a `request.body.collect(upTo:)` failure was the size ceiling
    /// being hit — the one condition that is genuinely a 413.
    ///
    /// The type is read off the dependencies rather than assumed. `Request.body`
    /// is a `RequestBody`, an `AsyncSequence` with `Element == ByteBuffer`
    /// (hummingbird 2.29.0, `HummingbirdCore/Request/RequestBody.swift:17,59`),
    /// so `collect(upTo:)` resolves to SwiftNIO's
    /// `extension AsyncSequence where Element == ByteBuffer` overload
    /// (swift-nio 2.101.2, `NIOCore/AsyncAwaitSupport.swift:480`), whose only
    /// thrown error is `NIOTooManyBytesError`. Hummingbird itself agrees on the
    /// mapping: it conforms that error to `HTTPResponseError` with status
    /// `.contentTooLarge` in
    /// `Hummingbird/Error/NIOCore+HTTPResponseError.swift:13-14`.
    ///
    /// Everything else that can surface from the iteration — a cancelled task,
    /// a client that hung up mid-upload, a transport failure — is a different
    /// problem, and answering "your file is too large" to those points whoever
    /// is debugging in exactly the wrong direction.
    ///
    /// `nonisolated static` and pure so the classification is unit-testable
    /// without a server or a real oversized upload.
    nonisolated static func isUploadTooLarge(_ error: any Error) -> Bool {
        error is NIOTooManyBytesError
    }

    /// Map a failure from the audio backend onto a wire status, message, and
    /// error code. `operation` names the request in the message
    /// ("Transcription", "Speech synthesis").
    ///
    /// `AudioEngine` validates the requested repo id locally, before any
    /// network call, and raises ``EngineError/invalidAudioModelID(reason:)``
    /// when it is malformed. That is a client mistake, not a server fault: no
    /// retry can ever make `not-a-repo-id` resolve. Reporting it as 500 hides a
    /// typo behind "internal error" AND invites client SDKs, which retry 5xx by
    /// default, to replay a request that is guaranteed to fail forever — so it
    /// becomes a 400 whose message is the engine's hint verbatim (it already
    /// names the id and the expected `owner/name` shape). A fetch or load that
    /// really did fail server-side — an unreachable Hub, missing weights, an
    /// architecture upstream cannot build — is 500 `load_failed`; a request
    /// whose task was cancelled while the backend ran is 500 `cancelled`, the
    /// code a cancellation while waiting for the lock already uses; and
    /// anything the forward pass throws is 500 `audio_failed`. The backend's
    /// error cases tell the phases apart.
    ///
    /// `nonisolated static` and pure so both handlers share one classification
    /// and it is unit-testable with no server and no checkpoint.
    nonisolated static func audioFailure(
        _ error: any Error,
        model: String,
        operation: String
    ) -> (status: HTTPResponse.Status, message: String, code: String) {
        if error is CancellationError {
            return (.internalServerError, "\(operation) cancelled", "cancelled")
        }
        if let engineError = error as? EngineError {
            switch engineError {
            case .invalidAudioModelID:
                return (.badRequest, error.localizedDescription, "invalid_request_error")
            case .modelLoadFailed:
                return (
                    .internalServerError,
                    "Failed to load \(model): \(error.localizedDescription)",
                    "load_failed"
                )
            default:
                break
            }
        }
        return (
            .internalServerError,
            "\(operation) failed: \(error.localizedDescription)",
            "audio_failed"
        )
    }

    /// A safe `.ext` for the staged upload, or `""`.
    ///
    /// The client-supplied filename is untrusted: it can contain path
    /// separators, NUL, `..`, or anything else. Only a short alphanumeric
    /// token is kept, and it is used solely as a decode hint — never as the
    /// file name, which is always a fresh UUID.
    nonisolated static func sanitizedExtension(of filename: String?) -> String {
        guard let filename else { return "" }
        let candidate = URL(filePath: filename).pathExtension.lowercased()
        guard !candidate.isEmpty, candidate.count <= 8,
              candidate.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber) })
        else { return "" }
        return ".\(candidate)"
    }

    // MARK: JSON helpers

    private func jsonResponse(_ dict: [String: String]) throws -> Response {
        let data = try JSONSerialization.data(withJSONObject: dict)
        var headers = HTTPFields()
        headers[.contentType] = "application/json; charset=utf-8"
        return Response(
            status: .ok,
            headers: headers,
            body: .init(byteBuffer: ByteBuffer(bytes: data))
        )
    }

    func jsonResponseAny(_ dict: [String: Any]) throws -> Response {
        let data = try JSONSerialization.data(withJSONObject: dict)
        var headers = HTTPFields()
        headers[.contentType] = "application/json; charset=utf-8"
        return Response(
            status: .ok,
            headers: headers,
            body: .init(byteBuffer: ByteBuffer(bytes: data))
        )
    }

    func errorResponse(
        status: HTTPResponse.Status,
        message: String,
        code: String
    ) -> Response {
        let body: [String: Any] = [
            "error": [
                "message": message,
                "type": "invalid_request_error",
                "code": code,
            ] as [String: Any]
        ]
        let data = (try? JSONSerialization.data(withJSONObject: body)) ?? Data()
        var headers = HTTPFields()
        headers[.contentType] = "application/json; charset=utf-8"
        return Response(
            status: status,
            headers: headers,
            body: .init(byteBuffer: ByteBuffer(bytes: data))
        )
    }

    /// Anthropic-shaped error envelope for a non-streaming `/v1/messages` HTTP
    /// error response: `{"type":"error","error":{"type":<type>,"message":<message>}}`.
    /// Mirrors the shape of the SSE in-band `event: error` frames
    /// `anthropicStreamingResponse` already emits — NOT the OpenAI
    /// `{"error":{"message",...}}` envelope `errorResponse` produces. Claude
    /// Code (the v0.6 benchmark target) speaks Anthropic's protocol natively
    /// and expects this shape from `/v1/messages`, including its request-level
    /// 400s. `type` is one of Anthropic's error-type strings
    /// (`invalid_request_error`, `api_error`, …); callers choose the one
    /// matching `status`.
    func anthropicErrorResponse(
        status: HTTPResponse.Status,
        message: String,
        type: String
    ) -> Response {
        let body: [String: Any] = [
            "type": "error",
            "error": [
                "type": type,
                "message": message,
            ] as [String: Any],
        ]
        let data = (try? JSONSerialization.data(withJSONObject: body)) ?? Data()
        var headers = HTTPFields()
        headers[.contentType] = "application/json; charset=utf-8"
        return Response(
            status: status,
            headers: headers,
            body: .init(byteBuffer: ByteBuffer(bytes: data))
        )
    }
}

// MARK: - Stall watchdog (SRV-4)

/// Outcome of racing a generation stream's `next()` against the stall
/// deadline. `.stalled` means `stallTimeout` elapsed with no new chunk —
/// an inter-chunk GAP, not total duration, so a long generation that keeps
/// producing tokens is never killed.
enum GenerationStep {
    case chunk(GenerateChunk)
    case finished
    case stalled
}

/// Reference-type wrapper around a generation stream's iterator so it can
/// be driven from inside a `TaskGroup` child task — an `inout` local
/// iterator can't cross that boundary, and `AsyncThrowingStream.AsyncIterator`
/// is a struct. `@unchecked Sendable`: by construction only one `next()`
/// call is ever in flight on a given box at a time (`nextGenerationStep`
/// awaits it to completion — including via cancellation — before another
/// caller could invoke `next()` again).
final class ChunkIteratorBox: @unchecked Sendable {
    private var iterator: AsyncThrowingStream<GenerateChunk, Error>.AsyncIterator
    init(_ stream: AsyncThrowingStream<GenerateChunk, Error>) {
        self.iterator = stream.makeAsyncIterator()
    }
    func next() async throws -> GenerateChunk? {
        try await iterator.next()
    }
}

/// Advance `box` by one chunk, racing it against `stallTimeout` seconds of
/// silence (SRV-4 / issue #29). Free function (not an actor method) so it
/// can run inside the `ResponseBody` writer closure, which executes outside
/// actor isolation — mirrors `writeAnthropicSSE` below. `stallTimeout <= 0`
/// disables the watchdog (waits with no timeout — pre-SRV-4 behaviour).
///
/// On `.stalled`, the still-pending `box.next()` child task is cancelled
/// via `group.cancelAll()`. Cancelling the task that's awaiting an
/// `AsyncThrowingStream`'s `next()` causes that stream to treat the
/// iteration as terminated and invoke its `onTermination` handler — which
/// is how `MLXSwiftEngine.generate` (POOL-2) learns to stop the underlying
/// generation instead of burning GPU on an abandoned request.
func nextGenerationStep(
    _ box: ChunkIteratorBox,
    stallTimeout: TimeInterval
) async throws -> GenerationStep {
    // A4: clamp before the nanosecond conversion. `stallTimeout` traces
    // back to `SettingsManager.generationStallTimeoutSeconds` (a
    // user/settings-configurable `Int`) — an absurd or corrupted value
    // would make `stallTimeout * 1_000_000_000` exceed `UInt64.max`, and
    // `UInt64(_:)` on an out-of-range `Double` traps instead of clamping.
    // Floor at 0 (still "disabled" via the guard below); cap at 24h — a
    // generous ceiling no legitimate stall timeout should ever need.
    let clampedTimeout = min(max(stallTimeout, 0), 86_400)
    guard clampedTimeout > 0 else {
        if let chunk = try await box.next() { return .chunk(chunk) }
        return .finished
    }
    return try await withThrowingTaskGroup(of: GenerationStep.self) { group in
        group.addTask {
            if let chunk = try await box.next() { return .chunk(chunk) }
            return .finished
        }
        group.addTask {
            try await Task.sleep(nanoseconds: UInt64(clampedTimeout * 1_000_000_000))
            return .stalled
        }
        guard let first = try await group.next() else { return .finished }
        group.cancelAll()
        return first
    }
}

// MARK: - OpenAI tool-call serialization helpers

/// Serialise a detected tool call's arguments object into the JSON-ENCODED
/// STRING OpenAI puts in `function.arguments` (e.g. `"{\"city\":\"SF\"}"`),
/// NOT a nested JSON object. `toSendable()` unwraps each `JSONValue` to the
/// Foundation types `JSONSerialization` accepts. An arguments map that somehow
/// fails to serialise degrades to `"{}"` rather than failing the whole
/// response. Free function (not actor-isolated) so it runs inside the
/// `ResponseBody` streaming closure — mirrors `writeAnthropicSSE`.
func openAIToolArgumentsJSON(_ arguments: [String: JSONValue]) -> String {
    let sendable = arguments.mapValues { $0.toSendable() }
    guard let data = try? JSONSerialization.data(withJSONObject: sendable) else {
        return "{}"
    }
    return String(decoding: data, as: UTF8.self)
}

/// One OpenAI `tool_calls[]` object for a non-streaming `message`:
/// `{"id","type":"function","function":{"name","arguments":<JSON string>}}`.
private func openAIToolCallObject(_ call: ToolCallRequest) -> [String: Any] {
    [
        "id": call.id,
        "type": "function",
        "function": [
            "name": call.name,
            "arguments": openAIToolArgumentsJSON(call.arguments),
        ] as [String: Any],
    ]
}

/// One OpenAI streaming `delta.tool_calls[]` object — the non-streaming object
/// plus the required `index`. We emit each call complete in a single delta
/// (name + full arguments at once), not OpenAI's per-fragment argument
/// streaming; a documented simplification that external agent loops, which
/// reassemble tool calls by `index`, handle transparently.
private func openAIToolCallDelta(index: Int, call: ToolCallRequest) -> [String: Any] {
    var object = openAIToolCallObject(call)
    object["index"] = index
    return object
}

/// One Anthropic `content[]` `tool_use` block: `{type,id,name,input}`. Unlike
/// OpenAI's `function.arguments` (a JSON-encoded STRING), Anthropic's `input` is
/// a DECODED JSON object — `toSendable()` unwraps each `JSONValue` to the
/// Foundation types `JSONSerialization` accepts. Free function (not
/// actor-isolated) so it also runs inside the streaming `ResponseBody` closure —
/// mirrors `openAIToolCallObject`.
private func anthropicToolUseBlock(_ call: ToolCallRequest) -> [String: Any] {
    [
        "type": "tool_use",
        "id": call.id,
        "name": call.name,
        "input": call.arguments.mapValues { $0.toSendable() },
    ]
}

// MARK: - Usage serialization (OpenAI and Anthropic shapes)

/// The OpenAI `usage` object for one completion. `prompt_tokens_details.
/// cached_tokens` is present whenever the engine reported a prompt-cache figure
/// (`TokenUsage.cachedPromptTokens`): the MLX engine reports its reuse count
/// whenever generation produced a completion record — 0 on a miss and on the
/// paths that never consult the cache (VLM, speculative, adapter bypass,
/// batched rows) — so the key is absent only when no figure exists (the
/// engine's no-record fallback, a stub, or a caller the figure is withheld
/// from; see `exposeCacheFigures(_:)`). The count is clamped to the
/// prompt length; OpenAI's `prompt_tokens` INCLUDES the cached tokens, so no
/// subtraction happens here. The `speculative_decoding` extension mirrors
/// mlx-lm's Python server and is present only when the draft path ran. A nil
/// `usage` yields zeros, as the non-streaming responders always have.
private func openAIUsageObject(
    _ usage: TokenUsage?,
    speculativeDecoding: SpeculativeDecodingUsage? = nil
) -> [String: Any] {
    let promptTokens = usage?.promptTokens ?? 0
    let completionTokens = usage?.completionTokens ?? 0
    var object: [String: Any] = [
        "prompt_tokens": promptTokens,
        "completion_tokens": completionTokens,
        "total_tokens": promptTokens + completionTokens,
    ]
    if let cached = usage?.cachedPromptTokens {
        object["prompt_tokens_details"] = ["cached_tokens": min(max(cached, 0), promptTokens)] as [String: Any]
    }
    if let speculativeDecoding {
        object["speculative_decoding"] = [
            "proposed_tokens": speculativeDecoding.proposedTokens,
            "accepted_tokens": speculativeDecoding.acceptedTokens,
        ] as [String: Any]
    }
    return object
}

/// The Anthropic `usage` object. Anthropic defines `input_tokens` as the
/// UNCACHED remainder — the prompt is `input_tokens + cache_creation_input_tokens
/// + cache_read_input_tokens`, and clients such as Claude Code sum them for the
/// context meter — so when a cache figure is known it is taken OUT of
/// `input_tokens` and reported as `cache_read_input_tokens`. Without a figure
/// the object is what it always was: the full prompt in `input_tokens` and no
/// cache key. `inputTokens` here is the full prompt length.
private func anthropicUsageObject(
    inputTokens: Int,
    outputTokens: Int,
    cacheReadInputTokens: Int?
) -> [String: Any] {
    guard let cacheReadInputTokens else {
        return ["input_tokens": inputTokens, "output_tokens": outputTokens]
    }
    let cached = min(max(cacheReadInputTokens, 0), inputTokens)
    return [
        "input_tokens": inputTokens - cached,
        "output_tokens": outputTokens,
        "cache_read_input_tokens": cached,
    ]
}

/// B1: the usage-only chunk OpenAI sends before `[DONE]` when the request set
/// `stream_options.include_usage` — same envelope as every other chunk, an
/// EMPTY `choices` array, and the whole request's `usage`.
private func writeUsageChunk(
    _ writer: inout any ResponseBodyWriter,
    id: String,
    created: Int,
    model: String,
    usage: [String: Any]
) async throws {
    let payload: [String: Any] = [
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [] as [[String: Any]],
        "usage": usage,
    ]
    let jsonData = try JSONSerialization.data(withJSONObject: payload)
    var buf = ByteBuffer()
    buf.writeString("data: \(String(decoding: jsonData, as: UTF8.self))\n\n")
    try await writer.write(buf)
}

extension TokenUsage {
    /// The same usage with the prompt-cache figure dropped unless `expose` is
    /// true — the counts a caller may not learn the cache's shape from.
    fileprivate func exposingCacheFigure(_ expose: Bool) -> TokenUsage {
        expose ? self : TokenUsage(promptTokens: promptTokens, completionTokens: completionTokens)
    }
}

extension HummingbirdServer {
    /// Whether a request may learn how much of its prompt the prompt cache
    /// served. The figure is an exact longest-common-prefix oracle against
    /// every cached prompt — including the GUI's chats, which share the engine
    /// — and the server answers cross-origin browser requests with no
    /// credentials by default. A browser always sends `Origin` on a
    /// cross-origin request, so the figure is withheld from any request that
    /// carries one; native clients (Apple's Foundation Models client, Xcode,
    /// Claude Code, curl) send none and are served in full.
    static func exposeCacheFigures(_ request: Request) -> Bool {
        request.headers[.origin] == nil
    }

    /// Whether `GET /v1/models` and `/api/tags` list the whole model library
    /// rather than only the loaded model. By the same reasoning as
    /// `exposeCacheFigures`, a page in a browser, which always sends `Origin`
    /// and gets an answer by default, does not learn which models are
    /// downloaded; it sees the loaded model, as before the library was listed.
    static func listsModelLibrary(_ request: Request) -> Bool {
        request.headers[.origin] == nil
    }
}

// MARK: - OpenAI logprobs serialization (Track E)

/// One OpenAI `choices[].logprobs` object:
/// `{"content":[{token,logprob,bytes,top_logprobs:[{token,logprob,bytes}]}]}`.
/// `content` is empty when logprobs were requested but no tokens were generated.
/// Free function (not actor-isolated) so it also runs inside the streaming
/// `ResponseBody` closure — mirrors `openAIToolCallObject`.
private func openAILogprobs(_ tokens: [TokenLogprob]) -> [String: Any] {
    let content: [[String: Any]] = tokens.map { token in
        [
            "token": token.token,
            "logprob": token.logprob,
            "bytes": token.bytes ?? [],
            "top_logprobs": token.topLogprobs.map { alternative -> [String: Any] in
                [
                    "token": alternative.token,
                    "logprob": alternative.logprob,
                    "bytes": alternative.bytes ?? [],
                ]
            },
        ]
    }
    return ["content": content]
}

// MARK: - Anthropic SSE helpers

/// Serialise one Anthropic SSE frame: `event: <name>\ndata: <json>\n\n`.
/// Free function (not an actor method) so it can run inside the
/// `ResponseBody` writer closure, which executes outside actor isolation.
private func writeAnthropicSSE(
    _ writer: inout any ResponseBodyWriter,
    event: String,
    payload: [String: Any]
) async throws {
    let jsonData = try JSONSerialization.data(withJSONObject: payload)
    let jsonStr = String(decoding: jsonData, as: UTF8.self)
    var buf = ByteBuffer()
    buf.writeString("event: \(event)\ndata: \(jsonStr)\n\n")
    try await writer.write(buf)
}

/// The `thinking` block a non-streaming reply starts with, or nil when
/// `reply` is `.none` or the model did not reason. Anthropic signs its
/// thinking so it can verify a replayed block; macMLX's signature instead
/// carries the reasoning (`ReasoningCarrier`), so a replayed block gives it
/// back even when its text was omitted (`.omitted`: empty `thinking`, as
/// Anthropic returns for `display: "omitted"`).
private func anthropicThinkingBlock(_ reasoning: String, reply: AnthropicThinkingReply) -> [String: Any]? {
    guard !reasoning.isEmpty else { return nil }
    switch reply {
    case .none:
        return nil
    case .shown:
        return ["type": "thinking", "thinking": reasoning, "signature": ReasoningCarrier.encode(reasoning)]
    case .omitted:
        return ["type": "thinking", "thinking": "", "signature": ReasoningCarrier.encode(reasoning)]
    }
}

/// Map macMLX's `FinishReason` onto Anthropic's `stop_reason` vocabulary.
/// Only an explicit length cap maps to `max_tokens`; everything else
/// (normal stop, engine error, or absent) reads as `end_turn`, since the
/// Anthropic message envelope has no dedicated error stop reason.
private func anthropicStopReason(_ reason: FinishReason?) -> String {
    switch reason {
    case .length: return "max_tokens"
    case .toolCalls: return "tool_use"
    case .stop, .error, .none: return "end_turn"
    }
}

// MARK: - Bearer auth middleware

/// Constant-time equality over two strings' UTF-8 bytes (SRV-6). Unlike
/// `String.==`, which returns the moment it hits a differing byte — leaking,
/// via response timing, how many leading bytes of a guessed token matched the
/// real key — this compares EVERY byte of equal-length inputs by
/// OR-accumulating their XOR, so the running time depends only on the length,
/// never on WHERE the first difference is. A length mismatch is allowed to
/// short-circuit: leaking the expected key's length is acceptable; leaking a
/// matched-prefix position is the content side channel being closed. Left at
/// the default `internal` access so it's unit-testable via `@testable import`.
func constantTimeEquals(_ a: String, _ b: String) -> Bool {
    let lhs = Array(a.utf8)
    let rhs = Array(b.utf8)
    guard lhs.count == rhs.count else { return false }
    var diff: UInt8 = 0
    for i in 0..<lhs.count {
        diff |= lhs[i] ^ rhs[i]
    }
    return diff == 0
}

/// Gates the HTTP surface behind a bearer token when the server is
/// configured with an API key (OpenAI convention:
/// `Authorization: Bearer <key>`). The `/health` and `/v1/health`
/// liveness probes stay open so orchestrators can check readiness
/// without the key; everything else gets 401 + a JSON error body
/// shaped like the server's other errors.
private struct BearerAuthMiddleware: RouterMiddleware {
    typealias Context = BasicRequestContext
    let apiKey: String

    func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        let path = request.uri.path
        if path == "/health" || path == "/v1/health" {
            return try await next(request, context)
        }
        // SRV-6: constant-time compare so we don't leak, via response timing,
        // how many leading bytes of a guessed token matched the real key.
        guard let provided = request.headers[.authorization],
              constantTimeEquals(provided, "Bearer \(apiKey)") else {
            return Self.unauthorized()
        }
        return try await next(request, context)
    }

    private static func unauthorized() -> Response {
        let body: [String: Any] = [
            "error": [
                "message": "Missing or invalid API key.",
                "type": "invalid_request_error",
                "code": "invalid_api_key",
            ] as [String: Any]
        ]
        let data = (try? JSONSerialization.data(withJSONObject: body)) ?? Data()
        var headers = HTTPFields()
        headers[.contentType] = "application/json; charset=utf-8"
        return Response(
            status: .unauthorized,
            headers: headers,
            body: .init(byteBuffer: ByteBuffer(bytes: data))
        )
    }
}

// MARK: - Request logging middleware

/// Logs every incoming HTTP request at .debug level. 404 responses
/// are re-logged at .warning with the path, so a client hitting
/// an unmapped route (e.g. a mistyped `/v2/chat` the server doesn't
/// expose) produces a visible Logs-tab entry for debugging.
private struct RequestLoggingMiddleware: RouterMiddleware {
    typealias Context = BasicRequestContext
    func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        let method = request.method.rawValue
        let path = request.uri.path
        await LogManager.shared.debug(
            "→ \(method) \(path)",
            category: .http
        )
        do {
            let response = try await next(request, context)
            if response.status == .notFound {
                await LogManager.shared.warning(
                    "404 \(method) \(path) — unhandled route",
                    category: .http
                )
            }
            return response
        } catch let httpError as HTTPError where httpError.status == .notFound {
            await LogManager.shared.warning(
                "404 \(method) \(path) — unhandled route (thrown)",
                category: .http
            )
            throw httpError
        }
    }
}
