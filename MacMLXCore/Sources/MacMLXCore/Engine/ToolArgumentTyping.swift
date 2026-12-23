import Foundation

/// Gives a parsed tool call's text arguments the types the request declared.
///
/// The XML dialects (Qwen 3.5, Qwen3-Coder) write
/// `<parameter=days>3</parameter>`, so the parser can only return text, and
/// `"days": "3"` fails a client that validates against its own schema. A text
/// whose parameter cannot be a string is read as JSON and replaced when the
/// result is of a declared type. Everything else is returned as the model
/// wrote it: a parameter that may be a string, a schema that is not
/// understood, a value of the wrong type (the client's to reject), and a
/// function the request did not declare.
enum ToolArgumentTyping {
    /// Schemas visited per argument before the declaration is given up on. A
    /// request's definitions can double at every step.
    private static let maximumSchemasVisited = 256

    /// Schemas followed one inside another. Definitions can refer to each
    /// other in a loop, and this runs on a cooperative thread, whose 512 KB
    /// stack a debug build ran out of before 256 levels.
    private static let maximumDepth = 16

    static func typed(_ call: ToolCallRequest, tools: [JSONValue]?) -> ToolCallRequest {
        guard let parameters = parameters(ofToolNamed: call.name, in: tools ?? []),
            case .object(let properties)? = properties(of: parameters)
        else { return call }
        var arguments = call.arguments
        for (name, argument) in call.arguments {
            var budget = maximumSchemasVisited
            guard case .string(let text) = argument, let schema = properties[name],
                let types = declaredTypes(schema, in: parameters, budget: &budget), !types.contains("string"),
                let typed = value(of: text, types: types)
            else { continue }
            arguments[name] = typed
        }
        return ToolCallRequest(id: call.id, name: call.name, arguments: arguments)
    }

    private static func parameters(ofToolNamed name: String, in tools: [JSONValue]) -> JSONObject? {
        for case .object(let tool) in tools {
            guard case .object(let function)? = tool["function"], function["name"] == .string(name) else { continue }
            guard case .object(let parameters)? = function["parameters"] else { return nil }
            return parameters
        }
        return nil
    }

    /// The declared properties, which some generators put behind a reference
    /// at the root.
    private static func properties(of parameters: JSONObject) -> JSONValue? {
        if let properties = parameters["properties"] { return properties }
        guard case .string(let reference)? = parameters["$ref"],
            case .object(let target)? = resolve(reference, in: parameters)
        else { return nil }
        return target["properties"]
    }

    /// Every type the schema admits, or nil when that is not known: it might
    /// admit a string. `root` is the document its local references point into.
    private static func declaredTypes(
        _ schema: JSONValue, in root: JSONObject, budget: inout Int, depth: Int = 0
    ) -> Set<String>? {
        guard budget > 0, depth < maximumDepth, case .object(let object) = schema else { return nil }
        budget -= 1
        switch object["type"] {
        case .string(let type)?:
            return [type]
        case .array(let list)?:
            let types = list.compactMap { if case .string(let type) = $0 { type } else { nil } }
            return types.count == list.count && !types.isEmpty ? Set(types) : nil
        default:
            break
        }
        if let constant = object["const"] { return types(of: constant) }
        if case .array(let values)? = object["enum"], !values.isEmpty {
            return values.reduce(into: Set<String>()) { $0.formUnion(types(of: $1)) }
        }
        if case .string(let reference)? = object["$ref"] {
            return resolve(reference, in: root).flatMap { declaredTypes($0, in: root, budget: &budget, depth: depth + 1) }
        }
        if case .array(let parts)? = object["allOf"] {
            // Every part holds, so one that rules a string out is enough.
            for part in parts {
                if let types = declaredTypes(part, in: root, budget: &budget, depth: depth + 1),
                    !types.contains("string")
                {
                    return types
                }
            }
            return nil
        }
        guard case .array(let branches)? = object["anyOf"] ?? object["oneOf"], !branches.isEmpty else { return nil }
        var union: Set<String> = []
        for branch in branches {
            guard let types = declaredTypes(branch, in: root, budget: &budget, depth: depth + 1) else { return nil }
            union.formUnion(types)
        }
        return union
    }

    /// The schema a pointer into this document names, such as `#/$defs/Name`.
    /// Any other reference is not followed.
    private static func resolve(_ reference: String, in root: JSONObject) -> JSONValue? {
        guard reference.hasPrefix("#/") else { return nil }
        var node = JSONValue.object(root)
        for token in reference.dropFirst(2).split(separator: "/", omittingEmptySubsequences: false) {
            let key = token.replacingOccurrences(of: "~1", with: "/").replacingOccurrences(of: "~0", with: "~")
            switch node {
            case .object(let object):
                guard let next = object[key] else { return nil }
                node = next
            case .array(let list):
                guard let index = Int(key), list.indices.contains(index) else { return nil }
                node = list[index]
            default:
                return nil
            }
        }
        return node
    }

    /// The JSON Schema types a value is of.
    private static func types(of value: JSONValue) -> Set<String> {
        switch value {
        case .string: ["string"]
        case .int: ["integer", "number"]
        case .double: ["number"]
        case .bool: ["boolean"]
        case .null: ["null"]
        case .array: ["array"]
        case .object: ["object"]
        }
    }

    /// `text` as JSON when that is of one of `types`. The models also write
    /// Python's spelling of the three literals.
    private static func value(of text: String, types declared: Set<String>) -> JSONValue? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let json = ["True": "true", "False": "false", "None": "null"][trimmed] ?? trimmed
        guard let value = try? JSONKeyOrder.decode(JSONValue.self, from: Data(json.utf8)) else { return nil }
        if case .string = value { return nil }
        return types(of: value).isDisjoint(with: declared) ? nil : value
    }
}
