import Foundation
import Jinja
import MLXLLM
import MLXLMCommon
import Testing

@testable import MacMLXCore

import enum MacMLXCore.JSONValue

/// What the model sees of a past turn whose text begins with its reasoning:
/// the request goes through `MLXSwiftEngine.userInput` and
/// `TokenizerBridge.applyChatTemplate`, as in the engine, and the prompt is
/// decoded back to text. No model, no Metal.
///
/// The templates below keep the assistant branch of the real ones, with
/// their whitespace handling, and drop the rest.
@Suite("ReasoningReplay")
struct ReasoningReplayTests {

    /// Qwen 3.5 and 3.6: trims the content, splits it on the tag itself when
    /// no reasoning is passed, and renders reasoning after the last query.
    private let splitting = """
        {%- set ns = namespace(last=-1) %}
        {%- for message in messages %}{%- if message.role == 'user' %}{%- set ns.last = loop.index0 %}{%- endif %}{%- endfor %}
        {%- for message in messages %}
        {%- set content = message.content|trim %}
        {%- if message.role == 'assistant' %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
        {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
        {%- if '</think>' in content %}
        {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}
        {%- set content = content.split('</think>')[-1].lstrip('\\n') %}
        {%- endif %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if loop.index0 > ns.last %}
        {{- '[assistant]<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
        {%- else %}
        {{- '[assistant]' + content }}
        {%- endif %}
        {%- if message.tool_calls %}{{- '[call]' }}{%- endif %}
        {%- else %}
        {{- '[' + message.role + ']' + content }}
        {%- endif %}
        {%- endfor %}
        {{- '[assistant]<think>\\n' }}
        """

    /// Qwen4: reasoning only from its own key, always rendered.
    private let keyOnly = """
        {%- for message in messages %}
        {%- if message.role == 'assistant' %}
        {%- set reasoning = (message.reasoning_content or '')|trim %}
        {{- '[assistant]<think>' + reasoning + '</think>' + message.content|trim }}
        {%- if message.tool_calls %}{{- '[call]' }}{%- endif %}
        {%- else %}
        {{- '[' + message.role + ']' + message.content }}
        {%- endif %}
        {%- endfor %}
        {{- '[assistant]<think>' }}
        """

    /// Gemma 4: knows the key, does not split `</think>`, and has no use for
    /// past reasoning outside a tool loop.
    private let dropping = """
        {%- for message in messages %}
        {%- if message.role == 'assistant' and message.reasoning_content and message.tool_calls %}
        {{- '[thought]' + message.reasoning_content }}
        {%- endif %}
        {{- '[' + message.role + ']' + message.content|trim }}
        {%- if message.tool_calls %}{{- '[call]' }}{%- endif %}
        {%- endfor %}
        {{- '[assistant]' }}
        """

    /// Hunyuan V1: content as it is, and no notion of the key.
    private let ignoring = """
        {%- for message in messages %}
        {{- '[' + message.role + ']' + message.content }}
        {%- if message.tool_calls %}{{- '[call]' }}{%- endif %}
        {%- endfor %}
        {{- '[assistant]' }}
        """

    private let call = ToolCallRequest(id: "c1", name: "f", arguments: [:])

    /// The tokenizer the loader builds for a checkpoint with `template`.
    private func load(_ template: String) async throws -> TokenizerBridge {
        let fixture = try #require(
            Bundle.module.url(
                forResource: "ascii_bytelevel_chat_tokenizer", withExtension: nil, subdirectory: "Fixtures"))
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-replay-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.copyItem(at: fixture, to: dir)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(template.utf8).write(to: dir.appendingPathComponent("chat_template.jinja"))
        return try #require(try await HuggingFaceTokenizerLoader().load(from: dir) as? TokenizerBridge)
    }

    /// The prompt for `turn` as a past turn: followed by a new question, or,
    /// with `inToolLoop`, by the result of the tool it called.
    private func prompt(
        _ template: String, _ turn: String, inToolLoop: Bool = false, reasoning: String? = nil
    ) async throws -> String {
        let tokenizer = try await load(template)
        var messages = [
            ChatMessage(role: .user, content: "Q1"),
            ChatMessage(
                role: .assistant, content: turn, toolCalls: inToolLoop ? [call] : nil, reasoning: reasoning),
        ]
        messages.append(
            inToolLoop
                ? ChatMessage(role: .tool, content: "R", toolCallID: "c1") : ChatMessage(role: .user, content: "Q2"))
        let generator = DefaultMessageGenerator()
        let input = MLXSwiftEngine.userInput(
            for: GenerateRequest(model: "m", messages: messages), isVLM: false, messageGenerator: generator,
            templateReadsReasoning: tokenizer.templateReadsReasoning, logsDroppedInputs: false)
        let ids = try tokenizer.applyChatTemplate(
            messages: generator.generate(from: input), tools: nil, additionalContext: nil)
        return tokenizer.decode(tokenIds: ids, skipSpecialTokens: false)
    }

    private let finished = "<think>\nPLAN\n</think>\n\nANSWER"
    private let cutOff = "<think>\nPLAN"

    // MARK: Finished turns

    @Test
    func aTemplateThatSplitsRendersAFinishedTurnAsBefore() async throws {
        // The unmarked text is what was replayed before; the template splits it.
        let before = "\nPLAN\n</think>\n\nANSWER"
        let chat = try await prompt(splitting, finished)
        #expect(chat == "[user]Q1[assistant]ANSWER[user]Q2[assistant]<think>\n")
        #expect(try await prompt(splitting, before) == chat)
        let loop = try await prompt(splitting, finished, inToolLoop: true)
        #expect(loop == "[user]Q1[assistant]<think>\nPLAN\n</think>\n\nANSWER[call][tool]R[assistant]<think>\n")
        #expect(try await prompt(splitting, before, inToolLoop: true) == loop)
    }

    @Test
    func aTemplateThatReadsOnlyTheKeyGetsTheReasoningInIt() async throws {
        #expect(
            try await prompt(keyOnly, finished)
                == "[user]Q1[assistant]<think>PLAN</think>ANSWER[user]Q2[assistant]<think>")
    }

    /// A conversation that moves from a thinking model to one that does not
    /// know `</think>`.
    @Test
    func aTemplateThatDropsPastReasoningGetsTheAnswerAlone() async throws {
        #expect(try await prompt(dropping, finished) == "[user]Q1[assistant]ANSWER[user]Q2[assistant]")
        #expect(
            try await prompt(dropping, finished, inToolLoop: true)
                == "[user]Q1[thought]PLAN[assistant]ANSWER[call][tool]R[assistant]")
    }

    // MARK: Cut-off turns

    @Test
    func unfinishedReasoningIsNeverTheAnswer() async throws {
        #expect(try await prompt(splitting, cutOff) == "[user]Q1[assistant][user]Q2[assistant]<think>\n")
        #expect(try await prompt(keyOnly, cutOff) == "[user]Q1[assistant]<think>PLAN</think>[user]Q2[assistant]<think>")
        #expect(try await prompt(dropping, cutOff) == "[user]Q1[assistant][user]Q2[assistant]")
        #expect(
            try await prompt(splitting, cutOff, inToolLoop: true)
                == "[user]Q1[assistant]<think>\nPLAN\n</think>\n\n[call][tool]R[assistant]<think>\n")
    }

    // MARK: Templates and loads that cannot take it apart

    /// Splitting would lose the reasoning, so the text stays whole; an open
    /// block is closed.
    @Test
    func aTemplateWithoutTheKeyKeepsTheText() async throws {
        #expect(
            try await prompt(ignoring, finished, inToolLoop: true)
                == "[user]Q1[assistant]\(finished)[call][tool]R[assistant]")
        #expect(
            try await prompt(ignoring, cutOff) == "[user]Q1[assistant]\(cutOff)\n</think>\n\n[user]Q2[assistant]")
    }

    @Test
    func aLoadWithoutAGeneratorKeepsTheText() throws {
        for isVLM in [true, false] {
            let input = MLXSwiftEngine.userInput(
                for: GenerateRequest(
                    model: "m",
                    messages: [
                        ChatMessage(role: .assistant, content: finished),
                        ChatMessage(role: .assistant, content: cutOff),
                    ]),
                isVLM: isVLM, messageGenerator: nil, templateReadsReasoning: true, logsDroppedInputs: false)
            guard case .chat(let messages) = input.prompt else {
                Issue.record("expected a .chat prompt")
                return
            }
            #expect(messages.map(\.content) == [finished, cutOff + "\n</think>\n\n"])
        }
    }

    // MARK: What is left alone

    @Test
    func reasoningTheClientSentWins() async throws {
        #expect(
            try await prompt(keyOnly, finished, reasoning: "OWN")
                == "[user]Q1[assistant]<think>OWN</think>\(finished)[user]Q2[assistant]<think>")
    }

    @Test
    func anAnswerAboutTheTagIsNotCut() async throws {
        let answer = "Start with <think> and end with </think>."
        #expect(try await prompt(dropping, answer) == "[user]Q1[assistant]\(answer)[user]Q2[assistant]")
    }

    @Test
    func onlyAssistantTurnsAreSplit() throws {
        let input = MLXSwiftEngine.userInput(
            for: GenerateRequest(model: "m", messages: [ChatMessage(role: .user, content: finished)]),
            isVLM: false, messageGenerator: DefaultMessageGenerator(), templateReadsReasoning: true,
            logsDroppedInputs: false)
        guard case .chat(let messages) = input.prompt else {
            Issue.record("expected a .chat prompt")
            return
        }
        #expect(messages.map(\.content) == [finished])
    }

    // MARK: Known differences on templates that split

    /// Each keeps text the template used to cut, except the indentation,
    /// which such a template trims from content sent alone.
    @Test
    func theDifferencesFromTheTemplatesOwnSplit() async throws {
        #expect(
            try await prompt(splitting, "<think>a</think>One </think> two")
                == "[user]Q1[assistant]One </think> two[user]Q2[assistant]<think>\n")
        #expect(
            try await prompt(splitting, "<think>A <think> b</think>c", inToolLoop: true)
                == "[user]Q1[assistant]<think>\nA <think> b\n</think>\n\nc[call][tool]R[assistant]<think>\n")
        #expect(
            try await prompt(splitting, "<think>a</think>\n    code")
                == "[user]Q1[assistant]code[user]Q2[assistant]<think>\n")
    }
}
