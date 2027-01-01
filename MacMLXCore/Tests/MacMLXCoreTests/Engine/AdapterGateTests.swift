// Copyright © 2026 macMLX. English comments only.

import Testing

@testable import MacMLXCore

/// The gate on its own: who runs side by side, who waits, and in what order.
@Suite("AdapterGate", .timeLimit(.minutes(1)))
struct AdapterGateTests {
    private let gate = AdapterGate()

    /// Polls for something that must happen; the suite's time limit ends it.
    private func waitForWaiters(_ count: Int) async throws {
        while gate.waiterCount != count { try await Task.sleep(for: .milliseconds(1)) }
    }

    /// Enter in a task of its own and return once it is queued.
    private func queued(_ adapter: String?, position: Int) async throws -> Task<AdapterGate.Hold, Error> {
        let gate = gate
        let task = Task { try await gate.enter(adapter: adapter) }
        try await waitForWaiters(position)
        return task
    }

    /// Put `adapter` on with nobody else around, and return the running hold.
    private func put(_ adapter: String) async throws -> AdapterGate.Hold {
        let hold = try await gate.enter(adapter: adapter)
        #expect(hold.mustChange)
        gate.note(adapter: adapter)
        #expect(gate.finishChange(hold))
        return hold
    }

    @Test
    func repliesOnTheSameAdapterRunSideBySide() async throws {
        let first = try await put("red")
        let second = try await gate.enter(adapter: "red")
        #expect(!second.mustChange)
        let third = try #require(gate.join(adapter: "red"))
        #expect([first, second, third].allSatisfy(gate.isCurrent))
        #expect(gate.join(adapter: nil) == nil)
        #expect(gate.beginChange(to: "red") == nil, "on already")
        #expect(gate.beginChange(to: "blue") == nil, "in use")
    }

    @Test
    func aChangeWaitsForEveryRunningReply() async throws {
        let first = try await gate.enter(adapter: nil)
        let second = try await gate.enter(adapter: nil)
        let change = try await queued("red", position: 1)
        gate.leave(first)
        #expect(gate.waiterCount == 1)
        gate.leave(second)
        #expect(try await change.value.mustChange)
    }

    /// Replies that could run now still queue behind a change, and the ones
    /// behind it that want the new adapter run with it.
    @Test
    func theQueueIsServedInOrder() async throws {
        let running = try await gate.enter(adapter: nil)
        let change = try await queued("red", position: 1)
        let sameAsNew = try await queued("red", position: 2)
        let back = try await queued(nil, position: 3)
        let late = try await queued("red", position: 4)
        #expect(gate.join(adapter: nil) == nil, "a batch may not overtake either")

        gate.leave(running)
        let changing = try await change.value
        #expect(changing.mustChange)
        #expect(gate.waiterCount == 3, "nobody runs during a change")
        gate.note(adapter: "red")
        #expect(gate.finishChange(changing))
        let joined = try await sameAsNew.value
        #expect(!joined.mustChange)
        #expect(gate.waiterCount == 2)

        gate.leave(changing)
        #expect(gate.waiterCount == 2)
        gate.leave(joined)
        let second = try await back.value
        #expect(second.mustChange)
        gate.leave(second)
        // That change was given up, so "red" is still on.
        #expect(try await !late.value.mustChange)
    }

    @Test
    func aCancelledWaiterLeavesTheQueue() async throws {
        let running = try await gate.enter(adapter: nil)
        let change = try await queued("red", position: 1)
        let behind = try await queued(nil, position: 2)
        change.cancel()
        await #expect(throws: CancellationError.self) { try await change.value }
        // Nothing holds the next one up any more.
        #expect(try await !behind.value.mustChange)
        #expect(gate.isCurrent(running))
    }

    @Test
    func aTaskCancelledBeforeItEntersNeverQueues() async throws {
        let gate = gate
        let running = try await gate.enter(adapter: nil)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await gate.enter(adapter: "red")
        }
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(gate.waiterCount == 0)
        gate.leave(running)
    }

    @Test
    func aFailedChangeLetsTheNextOneIn() async throws {
        let changing = try await gate.enter(adapter: "red")
        let next = try await queued("blue", position: 1)
        gate.leave(changing)
        #expect(try await next.value.mustChange)
        #expect(gate.adapter == nil)
    }

    /// Replies on the old copy of the model hold nobody up, and giving their
    /// hold back later does not count against the new one.
    @Test
    func replacingTheModelForgetsTheOldHolds() async throws {
        let old = try await put("red")
        let change = try await queued("blue", position: 1)
        gate.modelReplaced()
        let changing = try await change.value
        #expect(changing.mustChange)
        #expect(gate.adapter == nil)
        #expect(!gate.isCurrent(old))
        gate.leave(old)
        #expect(gate.isCurrent(changing))

        gate.modelReplaced()
        #expect(!gate.finishChange(changing), "its model is gone")
        #expect(gate.beginChange(to: "green") != nil)
    }

    @Test
    func waitingForAChangeEndsWithIt() async throws {
        await gate.waitForChange()
        let changing = try #require(gate.beginChange(to: "red"))
        let gate = gate
        let waited = Task { await gate.waitForChange() }
        gate.leave(changing)
        await waited.value
    }
}
