import Testing

@testable import MacMLXCore

@Suite("LeadingThinkBlock")
struct LeadingThinkBlockTests {

    private func expect(
        _ text: String, reasoning: String, answer: String, isClosed: Bool = true,
        sourceLocation: SourceLocation = #_sourceLocation
    ) {
        let block = LeadingThinkBlock(text)
        #expect(block?.reasoning == reasoning, sourceLocation: sourceLocation)
        #expect(block?.answer == answer, sourceLocation: sourceLocation)
        #expect(block?.isClosed == isClosed, sourceLocation: sourceLocation)
    }

    @Test
    func aFinishedTurnSplitsWithoutTheNewlinesAroundTheTags() {
        expect("<think>\nPlan it.\n</think>\n\nThe answer.", reasoning: "Plan it.", answer: "The answer.")
        expect("\n<think>a</think>b", reasoning: "a", answer: "b")
    }

    @Test
    func aTurnCutOffWhileThinkingIsAllReasoning() {
        expect("<think>\nPlan i", reasoning: "Plan i", answer: "", isClosed: false)
        expect("<think>", reasoning: "", answer: "", isClosed: false)
    }

    /// Only newlines go: an indented first line keeps its indentation.
    @Test
    func theAnswersOwnIndentationStays() {
        expect("<think>a</think>\n    code\nmore\n", reasoning: "a", answer: "    code\nmore\n")
    }

    /// An answer may be about the tags.
    @Test
    func tagsInsideTheAnswerStay() {
        expect(
            "<think>a</think>Write <think>, then </think>.", reasoning: "a", answer: "Write <think>, then </think>.")
    }

    @Test
    func aRepeatedOpenerIsDropped() {
        expect("<think><think>\na</think>b", reasoning: "a", answer: "b")
        expect("<think>\n<think>\na", reasoning: "a", answer: "", isClosed: false)
        // Further in it is the model writing about the tag.
        expect("<think>The <think> tag.</think>b", reasoning: "The <think> tag.", answer: "b")
    }

    @Test
    func textThatDoesNotBeginWithTheTagHasNoBlock() {
        for text in ["", "Hello", "Use <think> first.</think>", "a</think>b", "<thinking>a</thinking>"] {
            #expect(LeadingThinkBlock(text) == nil, "\(text)")
        }
    }

    @Test
    func onlyAnOpenBlockIsClosed() {
        #expect(LeadingThinkBlock.closingIfOpen("<think>a") == "<think>a\n</think>\n\n")
        for text in ["<think>a</think>b", "plain", "", "Use <think> first."] {
            #expect(LeadingThinkBlock.closingIfOpen(text) == text)
        }
    }
}
