import Foundation
import Testing

import enum MLXLMCommon.ToolCallFormat

@testable import MacMLXCore

/// `<parameter=days>3</parameter>` (Qwen 3.5, Qwen3-Coder) says nothing
/// about types, so every argument reached the client as a string and a client
/// that validates against its own schema rejected the call. The declared
/// schema gives the type.
@Suite("Tool argument typing")
struct ToolArgumentTypingTests {

    private struct Request: Decodable { let tools: [JSONValue] }

    private func tools(_ properties: String) throws -> [JSONValue] {
        try JSONKeyOrder.decode(
            Request.self,
            from: Data(
                #"{"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":\#(properties)}}}]}"#
                    .utf8)
        ).tools
    }

    private func typed(_ text: String, as schema: String) throws -> JSONValue? {
        let call = ToolCallRequest(id: "call_1", name: "f", arguments: ["a": .string(text)])
        return ToolArgumentTyping.typed(call, tools: try tools(#"{"a":\#(schema)}"#)).arguments["a"]
    }

    @Test
    func theDeclaredTypeIsApplied() throws {
        #expect(try typed("3", as: #"{"type":"integer"}"#) == .int(3))
        #expect(try typed("-7", as: #"{"type":"number"}"#) == .int(-7))
        #expect(try typed("2.5", as: #"{"type":"number"}"#) == .double(2.5))
        #expect(try typed("true", as: #"{"type":"boolean"}"#) == .bool(true))
        #expect(try typed("False", as: #"{"type":"boolean"}"#) == .bool(false))
        #expect(try typed("[\"x\", 1]", as: #"{"type":"array"}"#) == .array([.string("x"), .int(1)]))
        #expect(try typed("{\"k\": [2]}", as: #"{"type":"object"}"#) == .object(["k": .array([.int(2)])]))
        #expect(try typed("null", as: #"{"type":["integer","null"]}"#) == .null)
        #expect(try typed("4", as: #"{"anyOf":[{"type":"integer"},{"type":"null"}]}"#) == .int(4))
    }

    /// Whatever may be a string stays one: "007" is an id, not a number.
    @Test(arguments: [
        #"{"type":"string"}"#, #"{"type":["string","integer"]}"#, #"{"anyOf":[{"type":"integer"},{"type":"string"}]}"#,
        #"{}"#, ##"{"$ref":"#/$defs/x"}"##, ##"{"anyOf":[{"type":"integer"},{"$ref":"#/$defs/x"}]}"##,
    ])
    func aPossibleStringIsLeftAlone(schema: String) throws {
        #expect(try typed("3", as: schema) == .string("3"))
    }

    /// A value that is not of the declared type is the client's to reject.
    @Test
    func aMismatchKeepsTheText() throws {
        #expect(try typed("three", as: #"{"type":"integer"}"#) == .string("three"))
        #expect(try typed("2.5", as: #"{"type":"integer"}"#) == .string("2.5"))
        #expect(try typed("1", as: #"{"type":"boolean"}"#) == .string("1"))
        #expect(try typed("[1", as: #"{"type":"array"}"#) == .string("[1"))
        #expect(try typed("null", as: #"{"type":"integer"}"#) == .string("null"))
        #expect(try typed("007", as: #"{"type":"integer"}"#) == .string("007"))
    }

    @Test
    func anUndeclaredFunctionOrParameterIsUntouched() throws {
        let declared = try tools(#"{"a":{"type":"integer"}}"#)
        let otherName = ToolCallRequest(id: "1", name: "g", arguments: ["a": .string("3")])
        #expect(ToolArgumentTyping.typed(otherName, tools: declared) == otherName)
        let otherKey = ToolCallRequest(id: "1", name: "f", arguments: ["b": .string("3")])
        #expect(ToolArgumentTyping.typed(otherKey, tools: declared) == otherKey)
        #expect(ToolArgumentTyping.typed(otherKey, tools: nil) == otherKey)
    }

    /// The path a generation takes, from streamed text to the call.
    @Test
    func aStreamedXMLCallArrivesTyped() throws {
        let (display, calls) = MLXSwiftEngine.processToolCallStream(
            format: .xmlFunction,
            pieces: ["<tool_call>\n<function=f>\n<parameter=days>\n3\n</parameter>\n",
                     "<parameter=city>\n75001\n</parameter>\n</function>\n</tool_call>"],
            tools: try tools(#"{"days":{"type":"integer"},"city":{"type":"string"}}"#))
        #expect(display == "")
        #expect(calls.first?.arguments == ["days": .int(3), "city": .string("75001")])
    }

    /// The shapes Pydantic and most MCP servers generate.
    @Test
    func aLocalReferenceIsFollowed() throws {
        func value(_ text: String, _ schema: String) throws -> JSONValue? {
            let tool = try JSONKeyOrder.decode(JSONValue.self, from: Data(##"""
                {"type":"function","function":{"name":"f","parameters":{"type":"object",
                 "properties":{"p":\##(schema)},
                 "$defs":{"Filter":{"type":"object"},"Level":{"enum":[1,2,3]},"Color":{"enum":["1","2"]},
                          "a/b":{"type":"integer"},"Loop":{"anyOf":[{"$ref":"#/$defs/Loop"},{"type":"null"}]},
                          "Any":{}}}}}
                """##.utf8))
            let call = ToolCallRequest(id: "1", name: "f", arguments: ["p": .string(text)])
            return ToolArgumentTyping.typed(call, tools: [tool]).arguments["p"]
        }
        let filter = JSONValue.object(["city": .string("Paris")])
        #expect(try value(#"{"city":"Paris"}"#, ##"{"$ref":"#/$defs/Filter"}"##) == filter)
        #expect(try value(#"{"city":"Paris"}"#, ##"{"allOf":[{"$ref":"#/$defs/Filter"}],"default":{}}"##) == filter)
        #expect(try value("null", ##"{"anyOf":[{"$ref":"#/$defs/Filter"},{"type":"null"}]}"##) == .null)
        #expect(try value("2", ##"{"$ref":"#/$defs/Level"}"##) == .int(2))
        #expect(try value("3", #"{"const":3}"#) == .int(3))
        #expect(try value("3", ##"{"$ref":"#/$defs/a~1b"}"##) == .int(3))
        // Might be a string, or never resolves.
        #expect(try value("1", ##"{"$ref":"#/$defs/Color"}"##) == .string("1"))
        #expect(try value("null", ##"{"$ref":"#/$defs/Loop"}"##) == .string("null"))
        #expect(try value("1", ##"{"$ref":"#/$defs/Any"}"##) == .string("1"))
        #expect(try value("1", ##"{"$ref":"other.json#/$defs/Level"}"##) == .string("1"))
    }

    /// Pointers other than `#/$defs/Name`: to a schema met earlier in the
    /// document, through an array, and from the root itself.
    @Test
    func aReferenceMayPointAnywhereInTheDocument() throws {
        func value(_ parameters: String) throws -> JSONValue? {
            let tool = try JSONKeyOrder.decode(
                JSONValue.self,
                from: Data(#"{"type":"function","function":{"name":"f","parameters":\#(parameters)}}"#.utf8))
            let call = ToolCallRequest(id: "1", name: "f", arguments: ["p": .string("3")])
            return ToolArgumentTyping.typed(call, tools: [tool]).arguments["p"]
        }
        let first = #""q":{"anyOf":[{"type":"integer"},{"type":"string"}]}"#
        #expect(try value(##"{"properties":{\##(first),"p":{"$ref":"#/properties/q/anyOf/0"}}}"##) == .int(3))
        #expect(try value(##"{"properties":{\##(first),"p":{"$ref":"#/properties/q/anyOf/2"}}}"##) == .string("3"))
        #expect(try value(##"{"properties":{\##(first),"p":{"$ref":"#/properties/q/anyOf/-1"}}}"##) == .string("3"))
        #expect(
            try value(##"{"$ref":"#/definitions/X","definitions":{"X":{"properties":{"p":{"type":"integer"}}}}}"##)
                == .int(3))
        #expect(try value(##"{"$ref":"#/definitions/X","definitions":{}}"##) == .string("3"))
    }

    /// Definitions that multiply at each step, within the depth limit: 10^4
    /// branches here, and nothing bounds the next request.
    @Test
    func aSchemaThatFansOutIsGivenUpOn() throws {
        var definitions = JSONObject()
        for level in 0..<4 {
            let next = JSONValue.object(["$ref": .string("#/$defs/d\(level + 1)")])
            definitions["d\(level)"] = .object(["anyOf": .array(Array(repeating: next, count: 10))])
        }
        definitions["d4"] = .object(["type": .string("integer")])
        let tool = JSONValue.object(["function": .object([
            "name": .string("f"),
            "parameters": .object([
                "properties": .object(["p": .object(["$ref": .string("#/$defs/d0")])]),
                "$defs": .object(definitions),
            ]),
        ])])
        let call = ToolCallRequest(id: "1", name: "f", arguments: ["p": .string("1")])
        #expect(ToolArgumentTyping.typed(call, tools: [tool]).arguments["p"] == .string("1"))
    }
}
