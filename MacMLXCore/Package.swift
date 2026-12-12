// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MacMLXCore",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "MacMLXCore", targets: ["MacMLXCore"]),
    ],
    dependencies: [
        // mlx-swift, from upstream. The floor is 0.33.1, the first release whose
        // core (v0.32.5) contains the two fixes a fork was kept for until
        // 2026-12, each checked by ancestry against the vendored commit:
        //   - ml-explore/mlx#4775: affine quantize started its maximum at 0,
        //     so an all-negative group got the range [min, 0].
        //     AffineQuantizeSignedGroupTests.
        //   - ml-explore/mlx#4903 (the fix for #4832): the JIT source for the
        //     NAX attention kernel at head dimension 256 or 512 failed to
        //     build and ended the process; Gemma 4's prefill reaches it on the
        //     M5 GPU. SDPASplitDKernelJITTests.
        // mlx-swift-lm and mlx-audio-swift both accept 0.33.0, which has
        // neither, so the floor is what keeps a resolve off it.
        //
        // The guards for the fixes earlier bases carried stay as regression
        // tests: QuantizedMatmulParityTests (#3497, #3631, #3922, #4009,
        // #4251), ConvChannelPaddingRaceTests (#4660),
        // SDPAVectorGQABatchParityTests (#4431), NAXSplitKGemmParityTests
        // (#3810), NAXAttentionAndAddMMParityTests (#3361, and the addmm
        // property that #3422 must keep) and SteelGemmSafeLoadParityTests
        // (#3560).
        //
        // Declared here and in no other root. The CLI and the app get this
        // requirement through their dependency on this package, and only
        // because the MacMLXCore target below links MLX and MLXNN: with
        // another package as the root, SwiftPM drops a dependency no target in
        // use references, and its floor with it (probed with a floor no
        // release satisfies; the CLI resolved until the target listed MLX).
        // The three lockfiles are held together by
        // scripts/check-lockfile-parity.py, and CLIMLXSwiftPinTests and
        // AppMLXSwiftPinTests fail if the target stops linking mlx-swift or a
        // root declares it itself. A fork changes that: it shares the identity
        // `mlx-swift` with upstream, the root's declaration decides, and every
        // root has to declare it (.claude/distribution.md).
        .package(url: "https://github.com/ml-explore/mlx-swift.git", .upToNextMinor(from: "0.33.1")),
        // Minor-pinned: a minor bump of mlx-swift-lm raises its mlx-swift floor.
        // Move both together, never one.
        .package(url: "https://github.com/ml-explore/mlx-swift-lm.git", .upToNextMinor(from: "3.33.0")),
        // 2.26.0 fixed three denial-of-service advisories (GHSA-wqpw-qq6j-p4x2,
        // GHSA-62cf-93wq-244m, GHSA-97r6-mq85-c3rv); 2.28.0 also raises its
        // swift-nio-ssl and swift-nio-http2 floors past their July advisories.
        // 2.28.1 stops `consumeWithInboundCloseHandler` spinning on a stream
        // that is already closed. 2.29.0 makes `LocalFileSystem` stop following
        // symbolic links by default; the server serves no files from disk, so
        // that does not reach it.
        .package(url: "https://github.com/hummingbird-project/hummingbird.git", from: "2.29.0"),
        .package(url: "https://github.com/kean/Pulse.git", from: "5.2.3"),
        // Use the 1.x series: avoids 0.1.24's pin on swift-argument-parser 1.4.x
        // which conflicts with our CLI's argparse 1.8.x requirement.
        // 1.4.0 follows Transformers 5.7.0 on decoding: cleanup of tokenization
        // spaces is off unless the tokenizer config asks for it, and BPE
        // tokenizers skip it unless the config forces it, so `x != y` no longer
        // decodes as `x!= y`. The release also changes encoding in places (code
        // point matching in Split, Replace and BPE merges, `ignore_merges`,
        // `fuse_unk`), so do not assume ids are stable across it: GLM-OCR's
        // moved on CRLF text, the other local checkpoints' did not. Its manifest requires swift-jinja
        // 2.4.2 ..< 4.0.0, and Transformers is linked into the MacMLXCore
        // LIBRARY, so that requirement reaches every root that depends on this
        // package — the CLI and the app included. The swift-jinja declaration
        // further down is narrower (3.2.1) and, linked into the library too,
        // reaches them as well; the committed lockfiles and the parity check
        // hold them at Core's exact pin.
        .package(url: "https://github.com/huggingface/swift-transformers.git", from: "1.4.0"),
        // MCP client pool (v0.5+). Pinned per-minor — SDK is still
        // pre-1.0. macmlx-cli already pulls the same package for the
        // v0.4.0 server-side MCP feature, but Core needs its own
        // declaration so GUI / HummingbirdServer can speak MCP too.
        .package(url: "https://github.com/modelcontextprotocol/swift-sdk.git", from: "0.12.0"),
        // swift-jinja is what swift-transformers renders chat templates with.
        // The parser/filter fixes we reported upstream — huggingface/swift-jinja
        // #62 (integer-keyed object literals, Seed-OSS), #63 (literal `}}`,
        // Command R7B) and #64 (`strip(arg)` argument handling, Hunyuan
        // `<answer>`) — are in 2.4.0; 2.4.0 also changed `Value.object`'s keys
        // and broke swift-transformers, and 2.4.1 restored String-keyed source
        // compatibility, and 2.4.2 is the floor swift-transformers 1.4.0
        // declares. Every checkpoint chat template now renders natively, with
        // no built-in override.
        //
        // 3.x renders much closer to Python's Jinja2, which is what the
        // checkpoints' templates were written for. Against transformers 5.23.0
        // on 19 local templates and 20 renders each, 2.5.1 differed on 140 and
        // 3.2.1 on 66; the 66 were all tool schemas in a different key order,
        // which is not the template engine's doing (the request decoded into
        // unordered Swift dictionaries and swift-jinja's `Value(any:)` sorts a
        // dictionary's keys; Python keeps the client's order) and is fixed on
        // our side, see `JSONObject`. What 3.x fixed: stray
        // spaces in Gemma 4's tool declarations, `true` for `True` in MiniCPM3,
        // Seed-OSS and Qwen 3.5 tool text, and a trailing newline the reranker
        // templates should not end with. What 3.x costs: a macro may call
        // itself at most 16 deep (`maximumCallDepth`, which swift-transformers
        // does not expose), so Gemma 4's and MiniCPM3's recursive schema macros
        // throw on a tool schema nested about 15 levels.
        //
        // 3.4.0 parses a block tag's name used as a variable
        // (huggingface/swift-jinja#118): Qwen4's template loops with
        // `{% for call in ... %}`, which 3.2.1 refused to parse. It also moved
        // a few behaviours to Jinja2's (a `set` inside a `for` no longer
        // carries into the next iteration, integer `//` and `%` round down,
        // `round` sends ties to the even digit); ten conversations, with and
        // without the generation prompt, through the ten local checkpoints'
        // templates rendered the same text on 3.2.1 and 3.4.0.
        //
        // This declaration links Jinja into the render-parity TEST target, so
        // the tests render through the exact engine production uses, and into
        // the LIBRARY, which hands the chat template its tools as a
        // `Jinja.Value` (`JSONValue.toJinjaValue()`): the one shape
        // swift-transformers passes through with the key order intact, where
        // it sorts the keys of a Swift dictionary. Being a library requirement,
        // this floor reaches every root that depends on this package, the CLI
        // and the app included. Moving it still means moving the pin in all
        // three lockfiles; the app's does not move on its own (see "Moving a
        // dependency").
        .package(url: "https://github.com/huggingface/swift-jinja.git", from: "3.4.0"),
        // `Jinja.Value.object` is an `OrderedDictionary`, so building one takes
        // OrderedCollections. swift-jinja already brings the package in (from
        // 1.0.0); 1.1.0 is where its `OrderedDictionary` settled.
        .package(url: "https://github.com/apple/swift-collections.git", from: "1.1.0"),
        // Audio (v0.9 W1a): MIT, Swift-native STT and TTS on top of MLX.
        // Upstream moved from Blaizzy/mlx-audio-swift to
        // Neywa-Labs/mlx-audio-swift. v0.2.1 depends on mlx-swift
        // (`.upToNextMajor(from: "0.33.0")`; the 0.33.1 floor above is the
        // tighter one), swift-transformers, swift-huggingface
        // 1.x and facebook/zstd, the one package it adds to this graph, and
        // no longer on mlx-swift-lm. It declares
        // swift-tools-version 6.3 while this manifest is 6.0; that is legal,
        // since only the toolchain in use has to parse it, and its debug-only
        // `-warn-concurrency` flag is allowed because it is pinned by revision.
        //
        // The fork is upstream v0.2.1 plus seven commits on its branch
        // `v0.2.1-macmlx`, all of them about where audio models land and
        // where their requests go. v0.2.1 has its own answer to what the
        // fork's earlier cache commits did (#135, #149): a cached snapshot is
        // complete when it holds the files the Hub listed for its commit
        // (`.mlx-audio-snapshot.json`) that a loader's patterns match, and the
        // listing is the model's full sibling list. Of those commits the fork
        // keeps the two for Chatterbox and OmniVoice and redoes the codec one,
        // whose Whisper half is in the `HF_ENDPOINT` commit. What it carries,
        // because v0.2.1 does not have it:
        //
        //   - the caller's `HubCache` passed through Chatterbox (its model and
        //     its S3 tokenizer) and OmniVoice, which fetched into
        //     `HubCache.default`; through the repo-id loads of the Qwen3 and
        //     Llama voices and Echo, which fetched their codec (SNAC, Fish's
        //     DAC) there; and to twelve local-directory TTS loads, which passed
        //     their loader no cache;
        //   - Pocket TTS's `hf://` voices, named per request and downloaded at
        //     generate time, fetched through the cache the model was loaded
        //     with rather than `HubCache.default`;
        //   - VibeVoice ASR's fallback tokenizer (Qwen2.5-7B's, for a repository
        //     without one) fetched through the caller's cache, not
        //     swift-transformers' `HubApi.shared`, which writes to
        //     ~/Documents/huggingface and `HubCache.default`;
        //   - the clients built with a token sent to `HF_ENDPOINT`, as the one
        //     built without a token is, through `ModelUtils.hubHost`.
        //
        // Earlier heads are tagged `v0.1.3-macmlx-1`, `v0.1.5-macmlx-1` and
        // `v0.1.5-macmlx-2` on the fork. Drop the fork once a release passes
        // the cache through those loaders and sends its token clients to
        // `HF_ENDPOINT` too. Pinned by revision so it can never drift.
        .package(
            url: "https://github.com/magicnight/mlx-audio-swift.git",
            revision: "55763973d7e4492a06d48bc1573228c302f4e1b9"),
        // Already resolved transitively (the mlx-audio-swift fork requires
        // `.upToNextMajor(from: "1.0.1")`). Declared directly with the same
        // floor purely because `AudioEngine` has to name `HubCache` to
        // redirect audio model downloads into `~/.mac-mlx/`, and Swift does
        // not re-export it through MLXAudioSTT/TTS. swift-transformers 1.4.0
        // accepts 0.8.1 up to 2.0.0, so the fork's requirement is the one
        // that moved the package to 1.x; every root's lockfile holds it at
        // 1.0.1. Of the breaking changes of 1.0 (`HTTPClientError`, `Provider`,
        // `Capability` and `Bucket.Region` become structs) macMLX meets one:
        // `AudioEngine` matches a 404 by `HTTPClientError`'s `code` and
        // `statusCode`, the 1.0 form.
        .package(url: "https://github.com/huggingface/swift-huggingface.git", from: "1.0.1"),
    ],
    targets: [
        // Runtime bridge to Apple's private IOReport framework (silicon metrics,
        // v0.7 W1). Pure C, no link-time dependency on the private framework — it
        // dlopen/dlsym-resolves the symbols so consumers need no linker flags and the
        // app degrades gracefully if IOReport ever disappears. See the target header.
        .target(
            name: "CIOReport"
        ),
        .target(
            name: "MacMLXCore",
            dependencies: [
                "CIOReport",
                // Imported directly throughout the sources, and what carries
                // the mlx-swift floor to the CLI and the app (see the
                // declaration above).
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXEmbedders", package: "mlx-swift-lm"),
                .product(name: "MLXRerankers", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Transformers", package: "swift-transformers"),
                .product(name: "Jinja", package: "swift-jinja"),
                .product(name: "OrderedCollections", package: "swift-collections"),
                .product(name: "Pulse", package: "Pulse"),
                .product(name: "Hummingbird", package: "hummingbird"),
                .product(name: "MCP", package: "swift-sdk"),
                // Audio (v0.9 W1a) — see the package note above.
                .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
                .product(name: "MLXAudioSTT", package: "mlx-audio-swift"),
                .product(name: "MLXAudioTTS", package: "mlx-audio-swift"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
            ]
        ),
        .testTarget(
            name: "MacMLXCoreTests",
            dependencies: [
                "MacMLXCore",
                // Render checkpoint chat templates through swift-jinja (the same
                // engine swift-transformers uses) to prove, ungated, that they
                // match the Python reference render. See the
                // *ChatTemplateParityTests.
                .product(name: "Jinja", package: "swift-jinja"),
            ],
            resources: [
                // Numerical-parity fixtures captured from the Python
                // mlx-lm reference (weights + inputs + expected output).
                .copy("Fixtures"),
            ]
        ),
    ]
)
