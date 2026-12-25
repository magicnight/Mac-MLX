import Foundation
import protocol MLXLMCommon.Tokenizer
import Testing

@testable import MacMLXCore

/// What a chat template is given for `reasoning_effort`, loaded from a model
/// directory as a real checkpoint is. The templates copy the lines that read
/// the effort from the three kinds that exist.
@Suite("ReasoningEffortRendering", .timeLimit(.minutes(1)))
struct ReasoningEffortRenderingTests {

    enum Kind: String, CaseIterable {
        /// Qwen4: four words, anything else raises, and so does a conflict.
        case closedList = """
            {%- set enable_thinking = enable_thinking | default(none) -%}
            {%- set reasoning_effort = reasoning_effort | default(none) -%}
            {%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
                {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
            {%- endif -%}
            {%- if enable_thinking is none -%}
                {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
            {%- elif enable_thinking -%}
                {%- if reasoning_effort == 'off' -%}{{- raise_exception('Conflict') -}}{%- endif -%}
                {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
            {%- else -%}
                {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
                    {{- raise_exception('Conflict') -}}
                {%- endif -%}
                {%- set effort = 'off' -%}
            {%- endif -%}
            {{- effort -}}
            """
        /// gpt-oss: any text, and no switch.
        case openText = """
            {%- if reasoning_effort is not defined %}{%- set reasoning_effort = "medium" %}{%- endif %}
            {{- reasoning_effort -}}
            """
        /// Qwen 3.x: the switch only.
        case switchOnly = """
            {%- if enable_thinking is defined and enable_thinking is false -%}off{%- else -%}default{%- endif -%}
            """
    }

    private func render(
        _ template: String, _ context: [String: JSONValue], override: String? = nil
    ) async throws -> String {
        let fixture = try #require(
            Bundle.module.url(
                forResource: "ascii_bytelevel_chat_tokenizer", withExtension: nil, subdirectory: "Fixtures"))
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-effort-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.copyItem(at: fixture, to: directory)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(template.utf8).write(to: directory.appendingPathComponent("chat_template.jinja"))
        if let override {
            try Data(override.utf8).write(
                to: directory.appendingPathComponent(ChatTemplateOverride.userOverrideFilename))
        }
        let tokenizer = try await HuggingFaceTokenizerLoader().load(from: directory)
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "Hi"]], tools: nil,
            additionalContext: MLXSwiftEngine.templateContext(kwargs: context, tools: nil))
        return tokenizer.decode(tokenIds: ids, skipSpecialTokens: false)
    }

    /// The table in the design: a level a request carries, per kind.
    @Test(arguments: [
        ("none", "off", "low", "off"),
        ("minimal", "off", "low", "off"),
        ("low", "low", "low", "default"),
        ("medium", "high", "medium", "default"),
        ("high", "high", "high", "default"),
        ("xhigh", "xhigh", "high", "default"),
        ("max", "xhigh", "high", "default"),
    ])
    func aLevelBecomesTheNearestOneTheTemplateHas(
        level: String, closedList: String, openText: String, switchOnly: String
    ) async throws {
        var context: [String: JSONValue] = ["reasoning_effort": .string(level)]
        // As the endpoints send these two.
        if ["none", "minimal"].contains(level) { context["enable_thinking"] = .bool(false) }
        #expect(try await render(Kind.closedList.rawValue, context) == closedList)
        #expect(try await render(Kind.openText.rawValue, context) == openText)
        #expect(try await render(Kind.switchOnly.rawValue, context) == switchOnly)
    }

    /// A configured effort and a request that switches thinking off: off wins.
    /// gpt-oss does not read the switch, so its effort stays.
    @Test(arguments: ["low", "high", "xhigh"])
    func thinkingOffWinsOverAnEffort(level: String) async throws {
        let context: [String: JSONValue] = ["reasoning_effort": .string(level), "enable_thinking": .bool(false)]
        #expect(try await render(Kind.closedList.rawValue, context) == "off")
        #expect(try await render(Kind.openText.rawValue, context) == (level == "low" ? "low" : "high"))
    }

    @Test
    func thinkingOnKeepsTheEffort() async throws {
        let context: [String: JSONValue] = ["reasoning_effort": .string("low"), "enable_thinking": .bool(true)]
        #expect(try await render(Kind.closedList.rawValue, context) == "low")
    }

    @Test
    func withoutAnEffortTheTemplatesDefaultStands() async throws {
        #expect(try await render(Kind.closedList.rawValue, [:]) == "high")
        #expect(try await render(Kind.openText.rawValue, [:]) == "medium")
        #expect(try await render(Kind.closedList.rawValue, ["reasoning_effort": .null]) == "high")
    }

    /// One quoted word is accepted beside the three common ones.
    @Test
    func aSingleQuotedWordIsKept() async throws {
        let template = "{%- if reasoning_effort == 'max' -%}deepest{%- else -%}{{- reasoning_effort -}}{%- endif -%}"
        #expect(try await render(template, ["reasoning_effort": .string("max")]) == "deepest")
        #expect(try await render(template, ["reasoning_effort": .string("medium")]) == "medium")
    }

    @Test
    func doubleQuotedWordsCount() async throws {
        let template = Kind.closedList.rawValue.replacing("'", with: "\"")
        #expect(try await render(template, ["reasoning_effort": .string("max")]) == "xhigh")
        #expect(try await render(template, ["reasoning_effort": .string("medium")]) == "high")
    }

    /// An override replaces the checkpoint's template, words included.
    @Test
    func theWordsAreThoseOfTheOverride() async throws {
        let context: [String: JSONValue] = ["reasoning_effort": .string("max")]
        #expect(try await render(
            Kind.openText.rawValue, context, override: Kind.closedList.rawValue) == "xhigh")
    }

    /// A per-model value that is no level is the user's own.
    @Test
    func textThatIsNoLevelIsPassedOn() async throws {
        #expect(try await render(Kind.openText.rawValue, ["reasoning_effort": .string("thorough")]) == "thorough")
        await #expect(throws: EngineError.self) {
            _ = try await render(Kind.closedList.rawValue, ["reasoning_effort": .string("thorough")])
        }
    }
}
