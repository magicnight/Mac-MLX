// Copyright © 2026 macMLX. English comments only.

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

    @Test("A layer that kept growing past the replaced ones stores nothing")
    func storesNothingWhenALayerKeptGrowing() {
        let rotating: [any KVCache] = [Self.simple(6), Self.rotating(10)]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: rotating)
            == nil)
        let recurrent: [any KVCache] = [MambaCache(), Self.simple(6)]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: recurrent)
            == nil)
    }

    @Test("A CacheList is read through its leaves")
    func readsCacheListsThroughTheirLeaves() {
        let dense: [any KVCache] = [CacheList(Self.simple(6), Self.simple(6))]
        #expect(MLXSwiftEngine.turnKeyAfterKVQuantization(fullKey: Self.fullKey, caches: dense)
            == Array(0..<6))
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
