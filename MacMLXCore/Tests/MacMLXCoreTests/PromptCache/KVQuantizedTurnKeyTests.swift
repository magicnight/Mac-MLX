// Copyright © 2026 macMLX. English comments only.

import MLX
import MLXLMCommon
import Testing

@testable import MacMLXCore

/// What a `kv_bits` turn stores in the prompt cache
/// (``MLXSwiftEngine/turnKeyAfterKVQuantization(fullKey:caches:)``), and the
/// guard that keeps a quantized cache out of it
/// (``MLXSwiftEngine/containsCompressedCache(_:)``). MLX-free: only offsets
/// and cache types decide. The behaviour on real weights is
/// `KVBitsPromptCacheSmokeTests`.
///
/// mlx-swift-lm 3.33.0 quantizes by replacing the iterator's `KVCacheSimple`
/// elements with new `QuantizedKVCache` objects, so the engine's own array
/// keeps the `KVCacheSimple` layers as they were when they were replaced: a
/// full-precision snapshot of the first `offset` positions.
@Suite("kv_bits turn key")
struct KVQuantizedTurnKeyTests {

    private static let fullKey = Array(0..<10)

    private static func simple(_ offset: Int) -> KVCacheSimple {
        let cache = KVCacheSimple()
        cache.offset = offset
        return cache
    }

    private static func rotating(_ offset: Int) -> RotatingKVCache {
        let cache = RotatingKVCache(maxSize: 512)
        cache.offset = offset
        return cache
    }

    @Test("A cache nothing was converted in keeps the whole key")
    func keepsTheWholeKeyWhenNothingConverted() {
        let caches: [any KVCache] = [Self.simple(10), Self.simple(10)]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: caches)
            == Self.fullKey)
        // A layer that never converts is as it is on a plain turn.
        let mixed: [any KVCache] = [Self.simple(10), Self.rotating(10)]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: mixed)
            == Self.fullKey)
    }

    @Test("Layers replaced at one position store the positions they hold")
    func storesThePrefixTheReplacedLayersHold() {
        let caches: [any KVCache] = [Self.simple(6), Self.simple(6)]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: caches)
            == Array(0..<6))
    }

    @Test("Layers that stopped at different positions store nothing")
    func storesNothingWhenLayersDisagree() {
        let caches: [any KVCache] = [Self.simple(6), Self.simple(7)]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: caches)
            == nil)
    }

    /// A layer of another kind that grew past the replaced ones and cannot
    /// rewind exactly (here a sliding window holding no rows it could rewind,
    /// and a recurrent layer, which never can) leaves nothing to store.
    @Test("A layer that kept growing and cannot rewind stores nothing")
    func storesNothingWhenALayerKeptGrowing() {
        let rotating: [any KVCache] = [Self.simple(6), Self.rotating(10)]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: rotating)
            == nil)
        let recurrent: [any KVCache] = [MambaCache(), Self.simple(6)]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: recurrent)
            == nil)
        // A recurrent layer that did grow to the end of the turn cannot
        // rewind at all.
        let grownRecurrent = MambaCache()
        grownRecurrent.offset = 10
        let grown: [any KVCache] = [grownRecurrent, Self.simple(6)]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: grown)
            == nil)
        #expect(grownRecurrent.offset == 10)
    }

    /// Upstream replaces the leaves of a `CacheList` inside the list, so the
    /// engine's array sees the quantized leaves and the turn stores nothing.
    @Test("A CacheList is read through its leaves")
    func readsCacheListsThroughTheirLeaves() {
        let converted: [any KVCache] = [
            CacheList(Self.simple(6), QuantizedKVCache(groupSize: 64, bits: 4)),
        ]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: converted)
            == nil)
        let untouched: [any KVCache] = [CacheList(Self.simple(10), Self.simple(10))]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: untouched)
            == Self.fullKey)
        let hybrid: [any KVCache] = [CacheList(MambaCache(), Self.simple(6))]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: hybrid)
            == nil)
    }

    @Test("A cache that holds no position stores nothing")
    func storesNothingForAnEmptyCache() {
        let caches: [any KVCache] = [Self.simple(0), Self.simple(0)]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: caches)
            == nil)
    }

    @Test("A quantized layer is never stored")
    func neverStoresAQuantizedLayer() {
        let quantized: [any KVCache] = [
            Self.simple(10), QuantizedKVCache(groupSize: 64, bits: 4),
        ]
        #expect(MLXSwiftEngine.containsCompressedCache(quantized))
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: quantized)
            == nil)
        let nested: [any KVCache] = [CacheList(Self.simple(10), QuantizedKVCache(groupSize: 64, bits: 8))]
        #expect(MLXSwiftEngine.containsCompressedCache(nested))
        #expect(!MLXSwiftEngine.containsCompressedCache([Self.simple(10), Self.rotating(10)]))
        #expect(!MLXSwiftEngine.containsCompressedCache([CacheList(MambaCache(), Self.simple(3))]))
    }
}

/// The rewind half of ``MLXSwiftEngine/turnKeyAfterKVQuantization(fullKey:caches:)``
/// on caches that hold real rows: a sliding-window layer that grew past the
/// replaced layers is rewound to them when it can be rewound exactly, and
/// nothing is rewound when any layer cannot be.
@Suite(
    "kv_bits turn key, rewinding grown layers",
    .serialized, .enabled(if: mlxMetallibIsAvailable, "needs the MLX Metal library"))
@MLXTestActor
struct KVQuantizedTurnRewindTests {

    private static let fullKey = Array(0..<10)

    private static func simple(_ offset: Int) -> KVCacheSimple {
        let cache = KVCacheSimple()
        cache.offset = offset
        return cache
    }

    /// A sliding window of `maxSize` rows that has been fed `positions`, one
    /// at a time as decoding feeds it, so it wraps once `positions` passes
    /// `maxSize` (a multi-row update keeps every row until the next step).
    private static func window(maxSize: Int, positions: Int) -> RotatingKVCache {
        let cache = RotatingKVCache(maxSize: maxSize)
        let row = MLXArray.zeros([1, 2, 1, 8])
        for _ in 0..<positions { _ = cache.update(keys: row, values: row) }
        return cache
    }

    @Test("A sliding window that has not wrapped is rewound to the replaced layers")
    func rewindsAWindowThatHasNotWrapped() {
        let window = Self.window(maxSize: 512, positions: 10)
        let caches: [any KVCache] = [Self.simple(6), window]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: caches)
            == Array(0..<6))
        #expect(window.offset == 6)
    }

    @Test("A wrapped window stores nothing and nothing is rewound")
    func leavesEverythingWhenAWindowHasWrapped() {
        let open = Self.window(maxSize: 512, positions: 10)
        let wrapped = Self.window(maxSize: 4, positions: 10)
        let caches: [any KVCache] = [Self.simple(6), open, wrapped]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: caches)
            == nil)
        #expect(open.offset == 10, "no layer is rewound unless all can be")
        #expect(wrapped.offset == 10)
    }

    /// LFM2's convolution layers (`RewindableConvolutionCache`) grow past
    /// the replaced attention layers and keep a bounded history: rewound to
    /// them they hold the state a cache fed only their positions holds.
    @Test("A convolution layer within its rewind window is rewound to the replaced layers")
    func rewindsAConvolutionLayerWithinItsWindow() throws {
        let convolution = Self.convolution(rows: 10)
        let caches: [any KVCache] = [Self.simple(6), convolution]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: caches)
            == Array(0..<6))
        #expect(convolution.offset == 6)
        let state = try #require(convolution[0])
        let expected = try #require(Self.convolution(rows: 6)[0])
        #expect(MLX.arrayEqual(state, expected).item(Bool.self))
    }

    @Test("A convolution layer grown past its rewind window stores nothing")
    func leavesAConvolutionLayerBeyondItsWindow() {
        let convolution = Self.convolution(rows: 80)
        let caches: [any KVCache] = [Self.simple(6), convolution]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Array(0..<80), caches: caches)
            == nil)
        #expect(convolution.offset == 80)
    }

    /// A convolution cache of state length 3 fed `rows` rows one at a time,
    /// each row's values its position, the state the last 3 rows.
    private static func convolution(rows: Int) -> RewindableConvolutionCache {
        let cache = RewindableConvolutionCache(stateLength: 3)
        var timeline = MLXArray.zeros([1, 3, 2])
        for position in 0..<rows {
            let row = MLXArray([Float(position + 1), Float(position + 1)]).reshaped([1, 1, 2])
            let initial = timeline[0..., (timeline.dim(1) - 3)..., 0...]
            timeline = concatenated([timeline, row], axis: 1)
            cache.record(
                input: row, initialState: initial,
                currentState: timeline[0..., (timeline.dim(1) - 3)..., 0...])
        }
        return cache
    }
}
