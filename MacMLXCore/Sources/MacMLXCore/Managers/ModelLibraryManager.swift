import Foundation

/// Scans the local filesystem for MLX model directories and maintains a cached list.
public actor ModelLibraryManager {

    // MARK: - Properties

    private let fileManager: FileManager

    /// Most recent scan result. `nil` if `scan(_:)` has not been called yet.
    public private(set) var lastScan: [LocalModel] = []

    // MARK: - Init

    public init(fileManager: FileManager = .default) {
        self.fileManager = fileManager
    }

    // MARK: - Public API

    /// Scan `directory` for subdirectories that look like MLX models.
    ///
    /// - Each top-level subdirectory is inspected by calling `ModelFormat.detect(in:)`.
    /// - MLX models are returned as `LocalModel` values sorted by `displayName`.
    /// - GGUF and unknown directories are silently skipped (with a `print` notice for GGUF).
    /// - Hidden directories (names starting with `.`) are always skipped.
    ///
    /// - Parameter directory: The root directory to scan.
    /// - Returns: Sorted array of discovered `LocalModel` values.
    @discardableResult
    public func scan(_ directory: URL) async throws -> [LocalModel] {
        let contents = try fileManager.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        )

        var results: [LocalModel] = []

        for itemURL in contents {
            guard try isDirectory(itemURL) else { continue }

            let dirName = itemURL.lastPathComponent
            guard !dirName.hasPrefix(".") else { continue }

            let fileURLs = (try? fileManager.contentsOfDirectory(
                at: itemURL,
                includingPropertiesForKeys: [.fileSizeKey],
                options: [.skipsHiddenFiles]
            )) ?? []

            let fileNames = fileURLs.map { $0.lastPathComponent }
            let format = ModelFormat.detect(in: fileNames)

            switch format {
            case .mlx:
                // Peek `config.json` — upgrade `.mlx` to `.reranker`,
                // `.mlxVLM` (vision-language) or `.embedder` (text
                // embedding) when its contents (and, for Qwen3 rerankers,
                // the directory name) say so.
                let upgradedFormat = upgradeFormat(directory: itemURL, modelName: dirName)
                let model = buildLocalModel(
                    dirName: dirName,
                    dirURL: itemURL,
                    fileURLs: fileURLs,
                    format: upgradedFormat
                )
                results.append(model)

            case .mlxVLM, .embedder, .reranker:
                // `ModelFormat.detect(in:)` never returns these directly
                // — they're set by `upgradeFormat` above. Reachable only
                // via tests that hand-craft a format. Fall through to the
                // same path as `.mlx`.
                let model = buildLocalModel(
                    dirName: dirName,
                    dirURL: itemURL,
                    fileURLs: fileURLs,
                    format: format
                )
                results.append(model)

            case .audioSTT, .audioTTS:
                // Unreachable from this scan: audio models live in their own
                // cache layout and are discovered by `scanAudioModels(root:)`,
                // and `ModelFormat.detect(in:)` never returns these. Listed
                // explicitly so adding an audio format can't silently acquire
                // managed-directory discovery it was never designed for.
                break

            case .gguf:
                print("[ModelLibraryManager] Skipping GGUF directory: \(dirName)")

            case .unknown:
                break
            }
        }

        let sorted = results.sorted { $0.displayName.localizedCompare($1.displayName) == .orderedAscending }
        lastScan = sorted
        return sorted
    }

    /// Scans one or more Hugging Face Hub cache roots (conventionally
    /// `~/.cache/huggingface/hub`, i.e. `HF_HOME`/hub) for MLX-format model
    /// snapshots, WITHOUT copying anything — discovered entries reference
    /// the snapshot directory in place (`LocalModel.directory` points
    /// straight into the cache; `LocalModel.isExternalReference` is `true`).
    ///
    /// HF's on-disk cache layout is `<root>/models--<org>--<name>/snapshots/<revision>/`,
    /// with the actual weight files typically symlinked into a shared,
    /// content-addressed `blobs/` directory one level up. A single repo
    /// commonly has MULTIPLE cached snapshot revisions on disk at once
    /// (e.g. after a `git pull`-style re-download) — exactly one becomes a
    /// `LocalModel` per repo (see `currentSnapshotDirectory`), never one per
    /// revision, since duplicate `id`s in the same array is undefined
    /// behavior for SwiftUI's `List`/`ForEach(id:)`.
    ///
    /// Best-effort at every level: a root directory that doesn't exist or
    /// can't be read is silently skipped (rather than aborting the whole
    /// multi-root scan) since callers commonly keep the default HF path
    /// configured even for users who've never used `transformers` /
    /// `huggingface_hub`. Likewise, one unreadable `models--*` entry or
    /// snapshot revision is skipped rather than failing the entire scan —
    /// the same tolerance `scan(_:)` already shows for unreadable model
    /// subdirectories.
    ///
    /// - Parameter directories: Cache root directories to scan (user-
    ///   editable list in Settings; the default seed is the standard
    ///   `~/.cache/huggingface/hub` path).
    /// - Returns: Discovered models, sorted by `displayName`.
    @discardableResult
    public func scanHuggingFaceCache(directories: [URL]) async -> [LocalModel] {
        var results: [LocalModel] = []

        for root in directories {
            guard let modelDirs = try? fileManager.contentsOfDirectory(
                at: root,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) else { continue }

            for modelDir in modelDirs {
                let folderName = modelDir.lastPathComponent
                guard folderName.hasPrefix("models--"),
                      (try? isDirectory(modelDir)) == true,
                      let repoID = Self.repoID(fromCacheFolderName: folderName)
                else { continue }

                let snapshotsDir = modelDir.appendingPathComponent("snapshots")
                guard let snapshots = try? fileManager.contentsOfDirectory(
                    at: snapshotsDir,
                    includingPropertiesForKeys: [.isDirectoryKey],
                    options: [.skipsHiddenFiles]
                ) else { continue }

                let snapshotDirs = snapshots.filter { (try? isDirectory($0)) == true }
                guard let snapshotDir = currentSnapshotDirectory(
                    modelDir: modelDir, snapshotDirs: snapshotDirs
                ) else { continue }

                let fileURLs = (try? fileManager.contentsOfDirectory(
                    at: snapshotDir,
                    includingPropertiesForKeys: [.fileSizeKey],
                    options: [.skipsHiddenFiles]
                )) ?? []
                let fileNames = fileURLs.map { $0.lastPathComponent }
                guard ModelFormat.detect(in: fileNames) == .mlx else { continue }

                let upgradedFormat = upgradeFormat(directory: snapshotDir, modelName: repoID)
                let model = buildLocalModel(
                    dirName: repoID,
                    dirURL: snapshotDir,
                    fileURLs: fileURLs,
                    format: upgradedFormat,
                    isExternalReference: true
                )
                results.append(model)
            }
        }

        // De-duplicate by id (first configured root wins): a model resolvable under
        // two overlapping cache roots would otherwise yield two entries with the same
        // id, breaking SwiftUI List identity downstream.
        var seenIDs = Set<String>()
        let deduped = results.filter { seenIDs.insert($0.id).inserted }
        return deduped.sorted { $0.displayName.localizedCompare($1.displayName) == .orderedAscending }
    }

    /// Scans the `mlx-audio-swift` download cache for speech models.
    ///
    /// A third scan alongside ``scan(_:)`` and ``scanHuggingFaceCache(directories:)``
    /// rather than an option on either, because the layout is a third one:
    /// `<root>/mlx-audio/<owner>_<repo>/`, flat, with no `snapshots/<sha>`
    /// indirection and no guarantee of the `tokenizer.json` that
    /// `ModelFormat.detect(in:)` insists on (mlx-audio downloads match
    /// `*.safetensors`, `*.json`, `*.txt`, `*.wav`, and several speech
    /// families ship no `tokenizer.json` at all). Running the managed-directory
    /// scan over this root would therefore find nothing.
    ///
    /// Usability is judged by the criterion `ModelUtils.resolveOrDownloadModel`
    /// applies with the `safetensors` extension, which every loader asks for
    /// but Phonon2's for an archive or a container, before it consults its
    /// snapshot manifest: at least one
    /// non-empty `.safetensors`, plus a `config.json` that parses. Matching it
    /// is the point — listing a directory upstream would consider incomplete
    /// would offer the user a model that re-downloads the moment they touch
    /// it. A snapshot whose manifest (`.mlx-audio-snapshot.json`, the Hub's
    /// file list at the commit it was fetched from) lacks files a loader's
    /// patterns match is still listed: the load fetches those files at that
    /// commit. One with no manifest, from before the pinned revision, needs
    /// the network once, for a listing of the commit it was fetched from,
    /// when the loader asks for more than the default patterns. Not listed:
    /// a repository that ships no `config.json`, which upstream accepts on its
    /// manifest alone, since classification reads the config, and a Phonon2
    /// checkpoint kept in a `.zst` archive or a container.
    ///
    /// Discovered ids are REPO IDS (`openai/whisper-tiny`), recovered from the
    /// folder name, not directory paths: ``AudioEngine/loadSTT(_:)`` accepts
    /// only a repo id, so an id of any other shape would be unloadable.
    /// `isExternalReference` stays `false` — unlike an HF-cache entry this
    /// directory is inside macMLX's own data root, so deleting it is the
    /// app's business and costs at most a re-download.
    ///
    /// Best-effort at every level, like the sibling scans: a missing root, an
    /// unreadable entry, an unparseable config, or a `model_type` neither
    /// upstream loader dispatches on all skip that one entry rather than
    /// failing the scan. Skipping an unrecognised type is the honest gate —
    /// a badge is only shown for a model that can actually load.
    ///
    /// - Parameter root: The `HubCache` root ``AudioEngine`` is pinned to
    ///   (`AudioEngine.modelCacheDirectory`). The `mlx-audio` subdirectory is
    ///   appended here.
    /// - Returns: Discovered audio models, sorted by `displayName`.
    @discardableResult
    public func scanAudioModels(root: URL) async -> [LocalModel] {
        let audioRoot = root.appendingPathComponent(AudioModelRegistry.cacheSubdirectory)
        guard let entries = try? fileManager.contentsOfDirectory(
            at: audioRoot,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else { return [] }

        var results: [LocalModel] = []

        for entry in entries {
            guard (try? isDirectory(entry)) == true,
                  let repoID = AudioModelRegistry.repoID(fromCacheFolderName: entry.lastPathComponent)
            else { continue }

            let fileURLs = (try? fileManager.contentsOfDirectory(
                at: entry,
                includingPropertiesForKeys: [.fileSizeKey],
                options: [.skipsHiddenFiles]
            )) ?? []

            guard hasUsableWeights(fileURLs),
                  let config = readConfig(in: entry),
                  let format = AudioModelRegistry.format(forConfig: config)
            else { continue }

            results.append(buildLocalModel(
                dirName: repoID,
                dirURL: entry,
                fileURLs: fileURLs,
                format: format
            ))
        }

        return results.sorted {
            $0.displayName.localizedCompare($1.displayName) == .orderedAscending
        }
    }

    /// Whether at least one non-empty `.safetensors` is present — upstream's
    /// own "is this cache entry complete" test. A zero-byte weight file is the
    /// signature of an interrupted download, which upstream reacts to by
    /// clearing the directory and starting over.
    private func hasUsableWeights(_ fileURLs: [URL]) -> Bool {
        fileURLs.contains { url in
            guard url.pathExtension.lowercased() == "safetensors" else { return false }
            let resolved = url.resolvingSymlinksInPath()
            let size = (try? resolved.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
            return size > 0
        }
    }

    /// Decode a directory's `config.json`, or `nil` when absent/malformed.
    private func readConfig(in directory: URL) -> [String: Any]? {
        let configURL = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        return json
    }

    /// Deletes `model`'s on-disk directory.
    ///
    /// This is the Core-side guardrail against deleting HF-cache external
    /// references: `LocalModelRow` hides the destructive action for these
    /// and `ModelLibraryViewModel.deleteModel` guards too, but both are
    /// GUI-layer defenses that any other call site (present or future)
    /// could bypass — this actor-level check is the one guard every caller
    /// necessarily goes through.
    ///
    /// - Throws: `ModelLibraryError.cannotDeleteExternalReference` if
    ///   `model.isExternalReference` — its `directory` points straight into
    ///   the user's shared Hugging Face cache, not an app-owned copy, and
    ///   deleting it would remove files other tools (`transformers`,
    ///   `huggingface-cli`) may still rely on.
    /// - Throws: whatever `FileManager.removeItem` throws on I/O failure.
    public func delete(_ model: LocalModel) throws {
        guard !model.isExternalReference else {
            throw ModelLibraryError.cannotDeleteExternalReference(id: model.id)
        }
        try fileManager.removeItem(at: model.directory)
    }

    /// Reverses HF Hub's cache-folder naming (`models--<org>--<name>` for
    /// repo id `<org>/<name>`) back into a slash-form repo id.
    ///
    /// Splits on the FIRST `--` occurrence after the `models--` prefix —
    /// correct because HF repo namespaces (the org/user segment) never
    /// contain `--`, only the remainder (the repo name, which commonly has
    /// single `-` separators) could in principle. Returns `nil` for
    /// anything not shaped like `models--<org>--<name>` (missing prefix,
    /// or no separator between org and name).
    static func repoID(fromCacheFolderName name: String) -> String? {
        guard name.hasPrefix("models--") else { return nil }
        let remainder = name.dropFirst("models--".count)
        guard let sepRange = remainder.range(of: "--") else { return nil }
        let org = remainder[remainder.startIndex..<sepRange.lowerBound]
        let rest = remainder[sepRange.upperBound...]
        guard !org.isEmpty, !rest.isEmpty else { return nil }
        return "\(org)/\(rest)"
    }

    // MARK: - Private Helpers

    private func isDirectory(_ url: URL) throws -> Bool {
        let values = try url.resourceValues(forKeys: [.isDirectoryKey])
        return values.isDirectory == true
    }

    /// Resolves the single "current" snapshot directory for a cached repo,
    /// so `scanHuggingFaceCache` surfaces exactly one `LocalModel` per repo
    /// even when multiple revisions are cached side-by-side on disk.
    ///
    /// Prefers `<modelDir>/refs/main`'s content — a commit hash HF Hub
    /// writes to record which revision is currently checked out — to
    /// locate `snapshots/<hash>` directly. Falls back to the
    /// most-recently-modified snapshot directory when `refs/main` is
    /// absent/unreadable, or names a hash with no matching directory on
    /// disk (e.g. stale after manual cache surgery). Returns `nil` only
    /// when `snapshotDirs` is empty.
    private func currentSnapshotDirectory(modelDir: URL, snapshotDirs: [URL]) -> URL? {
        guard !snapshotDirs.isEmpty else { return nil }

        let refsMainURL = modelDir.appendingPathComponent("refs").appendingPathComponent("main")
        if let data = try? Data(contentsOf: refsMainURL),
           let hash = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
           !hash.isEmpty,
           let pinned = snapshotDirs.first(where: { $0.lastPathComponent == hash }) {
            return pinned
        }

        return snapshotDirs.max { modificationDate($0) < modificationDate($1) }
    }

    private func modificationDate(_ url: URL) -> Date {
        (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
            ?? .distantPast
    }

    private func buildLocalModel(
        dirName: String,
        dirURL: URL,
        fileURLs: [URL],
        format: ModelFormat = .mlx,
        isExternalReference: Bool = false
    ) -> LocalModel {
        // Sum all .safetensors files for reported size. Resolve symlinks
        // first: `URLResourceValues.fileSize` does NOT follow a symlink on
        // its own — querying it directly on a symlink URL returns the
        // link's own (near-zero) size, not the linked-to file's. Real HF
        // Hub cache layouts store weight files as symlinks into a shared
        // `blobs/` directory, so without this every HF-cache-discovered
        // model would report a bogus, tiny size instead of its real one.
        // A no-op for the common `scan(_:)` case of plain (non-symlinked)
        // files — resolving a regular file's path still names the same file.
        let sizeBytes: Int64 = fileURLs
            .filter { $0.pathExtension.lowercased() == "safetensors" }
            .compactMap { url -> Int64? in
                let resolved = url.resolvingSymlinksInPath()
                guard let values = try? resolved.resourceValues(forKeys: [.fileSizeKey]),
                      let size = values.fileSize else { return nil }
                return Int64(size)
            }
            .reduce(0, +)

        // Single config.json peek, reused for quantization + architecture.
        let configInfo = ModelConfigInfo.read(from: dirURL, fileManager: fileManager)
        let quantization = inferQuantization(dirName: dirName, configInfo: configInfo)
        let parameterCount = Self.inferParameterCount(from: dirName)

        return LocalModel(
            id: dirName,
            displayName: dirName,
            directory: dirURL,
            sizeBytes: sizeBytes,
            format: format,
            quantization: quantization,
            parameterCount: parameterCount,
            architecture: configInfo?.modelType,
            isExternalReference: isExternalReference
        )
    }

    /// `model_type` values loaded through mlx-swift-lm's `VLMModelFactory`.
    ///
    /// Source of truth: `VLMTypeRegistry.shared` in `Libraries/MLXVLM/
    /// VLMModelFactory.swift` at the pinned revision, less
    /// `vlmTypesServedAsText`, `fullPathVLMTypes` and `vlmTypesNotServed`.
    /// Every key of that registry is in exactly one of the four sets.
    /// `ModelLibraryManagerVLMTests` keeps a copy of the
    /// registry's keys, checks the copy against the checked-out
    /// `VLMModelFactory.swift` (under `swift test`) and both sets against the
    /// copy and the registries, so a bump that adds, drops or renames a key
    /// fails there until the copy and these sets are refreshed. Stored
    /// lowercased — comparisons are case-insensitive against `config.json`.
    static let knownVLMTypes: Set<String> = [
        "paligemma",
        "qwen2_vl",
        "qwen2_5_vl",
        "qwen3_vl",
        "qwen3_vl_moe",
        "idefics3",
        "gemma3",
        "smolvlm",
        "fastvlm",
        "llava_qwen2",
        "pixtral",
        "mistral3",
        "lfm2_vl",
        "lfm2-vl",
        "glm_ocr",
        "muse_glimmer",
    ]

    /// `model_type` values the VLM factory can load but macMLX loads as
    /// text, through `LLMModelFactory`, which registers them too. A
    /// checkpoint loaded on the stock VLM path loses the prompt cache, tool
    /// calls, replayed reasoning and history snapshots, and these are what
    /// macMLX serves agents with. Their images are dropped until each family
    /// passes the full-path parity gate and moves to `fullPathVLMTypes`
    /// (none of these has a local checkpoint to run it on). Qwen 3.8 uses
    /// the Qwen 3.5 classes under its own keys, and
    /// `prism_hadamard_qwen35` is a Hadamard-rotated ternary Qwen 3.5; the
    /// Qwen 3.5 run does not cover a key it never loaded.
    static let vlmTypesServedAsText: Set<String> = [
        "gemma4_unified",
        "qwen3_5_moe",
        "qwen3_8",
        "qwen3_8_moe",
        "prism_hadamard_qwen35",
    ]

    /// `model_type` values the VLM factory can load and macMLX does not
    /// serve. `diffusion_gemma` generates a block of tokens at a time
    /// (`BlockDiffusionLanguageModel`) and its next-token entry point is a
    /// `fatalError`, while the engine drives `TokenIterator` itself, prefills
    /// history through it and batches by next-token logits. The text factory
    /// does not register the type, so a checkpoint is listed as `.mlx` and
    /// its load fails there with an unsupported-type error rather than
    /// reaching that trap.
    static let vlmTypesNotServed: Set<String> = [
        "diffusion_gemma",
    ]

    /// `model_type` values loaded through the VLM factory and served on the
    /// text generation path (``FullPathVLM/servedFamilies``), so images work
    /// without losing what text requests have. Only a checkpoint that carries
    /// the vision tower (``VisionCheckpoint``) and the shape the family's
    /// parity run covered (``FullPathVLM/Family/parityRunCovers(_:)``) is
    /// `.mlxVLM`; any other stays `.mlx` and loads as text, as it always has.
    static var fullPathVLMTypes: Set<String> {
        Set(FullPathVLM.servedFamilies.map(\.rawValue))
    }

    /// `model_type` values that map to MLXEmbedders' encoder registry and
    /// are unambiguously text-embedding models.
    ///
    /// Source of truth: `Libraries/MLXEmbedders/ModelFactory.swift`
    /// `EmbedderTypeRegistry`. Deliberately ONLY the encoder-only families:
    /// the registry also maps decoder families (`qwen3`, `lfm2`, `gemma3`,
    /// `gemma3_text`, `gemma3n`) to embedder variants, but those share their
    /// `model_type` with generative LLM/VLM checkpoints — `model_type` alone
    /// can't tell a Qwen3 *embedder* from a Qwen3 *chat* model — so listing
    /// them here would mis-tag ordinary chat models as embedders and break
    /// generation. They stay `.mlx` / `.mlxVLM`; precise decoder-embedder
    /// detection (e.g. inspecting `1_Pooling/`) is a follow-up. Stored
    /// lowercased — comparisons are case-insensitive against config.json.
    private static let knownEmbedderTypes: Set<String> = [
        "bert",
        "roberta",
        "xlm-roberta",
        "distilbert",
        "nomic_bert",
    ]

    /// Peek `config.json` and upgrade `.mlx` to a more specific format:
    /// `.reranker` for a reranker checkpoint, `.mlxVLM` for a known
    /// vision-language family (a `fullPathVLMTypes` one only with its vision
    /// tower), or `.embedder` for a known text-embedding
    /// family. Vision-language wins when a `model_type` appears in both
    /// registries (e.g. `gemma3`). Returns `.mlx` when nothing matches.
    ///
    /// `modelName` is the managed directory name or the Hub repo id — the
    /// identifier a user sees — and is consulted only by the Qwen3 reranker
    /// rule below, whose config is indistinguishable from a chat model's.
    ///
    /// Best-effort: any read or parse failure (missing file, malformed
    /// JSON, missing `model_type` key) falls back to `.mlx` — the scan
    /// must not blow up because of one unparseable config.
    private func upgradeFormat(directory: URL, modelName: String) -> ModelFormat {
        let configURL = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return .mlx
        }
        // A sequence-classification head is decided FIRST and never falls
        // through: a cross-encoder reranker (ms-marco-MiniLM, bge-reranker)
        // has `model_type` `bert` or `xlm-roberta`, EXACTLY the encoders
        // `knownEmbedderTypes` below would tag `.embedder`, and a
        // classification head is never a sentence embedder whatever its
        // label count. See `sequenceClassificationFormat(json:)`.
        if let format = Self.sequenceClassificationFormat(json: json) {
            return format
        }
        // Jina reranker v3 declares itself through its architecture. Its
        // `model_type` is `qwen3`, so without this rule it would be served
        // as a chat model and answer with nonsense. v3.5 interleaves
        // sliding-window layers (`layer_types` / `use_sliding_window`),
        // which upstream's Qwen3 model does not read — it would run every
        // layer as full attention and score long listwise prompts wrongly
        // without an error — so that shape is left alone.
        if let architectures = json["architectures"] as? [String],
           architectures.contains("JinaForRanking"),
           !Self.declaresSlidingWindowLayers(json) {
            return .reranker
        }
        guard let modelType = (json["model_type"] as? String)?.lowercased() else {
            return .mlx
        }
        // Qwen3 causal rerankers (`Qwen/Qwen3-Reranker-*` and their
        // mlx-community conversions) ship a `config.json` byte-identical to a
        // Qwen3 chat model's — `model_type` `qwen3`, `Qwen3ForCausalLM` — so
        // the only signal is the name. `MLXRerankers` scores this family
        // with the official prompt and yes/no logit margin, which is why the
        // rule is NARROWER than upstream's own "name contains rerank": other
        // Qwen3-based rerankers (zerank-2, ctxl-rerank-v2) carry the same
        // config but a different protocol — a single true token, no `no`
        // token — and would be scored silently wrong. So the repo name
        // (not the org) must read `Qwen3-Reranker`, and when the checkpoint
        // ships Sentence-Transformers' `1_LogitScore/config.json` it must
        // declare both the true and the false token.
        if modelType == "qwen3",
           (json["architectures"] as? [String])?.contains("Qwen3ForCausalLM") == true,
           Self.isQwen3RerankerName(modelName),
           Self.logitScoreDeclaresBothTokens(directory: directory) {
            return .reranker
        }
        if let family = FullPathVLM.Family(rawValue: modelType),
           FullPathVLM.servedFamilies.contains(family) {
            return family.parityRunCovers(json)
                && VisionCheckpoint.isComplete(
                    directory: directory, config: json, family: family, fileManager: fileManager)
                ? .mlxVLM : .mlx
        }
        if Self.knownVLMTypes.contains(modelType) {
            return .mlxVLM
        }
        if Self.knownEmbedderTypes.contains(modelType) {
            return .embedder
        }
        return .mlx
    }

    /// `model_type` values whose `*ForSequenceClassification` head the
    /// `MLXRerankers` factory can load: upstream builds its encoder reranker
    /// only through `createBertCompatibleModel`, which `EmbedderTypeRegistry`
    /// registers for exactly these three (`distilbert` and `nomic_bert` get the
    /// plain encoder and no head; everything else is unknown to it).
    static let encoderRerankerTypes: Set<String> = ["bert", "roberta", "xlm-roberta"]

    /// The label names upstream treats as the positive class of a multi-label
    /// encoder head (`BertConfiguration.positiveClassIndex`), compared after
    /// lowercasing and dropping everything but letters and digits. Split in two
    /// here, NARROWER than upstream: `entailment`, `relevant`, `relevance`,
    /// `true` and `yes` name relevance whatever the label count, but `positive`
    /// and `LABEL_1` only plausibly do on a two-label head. On a 3- or 5-way
    /// head they are sentiment classes — `negative / neutral / positive`, or
    /// transformers' default `LABEL_0…LABEL_n` naming — and upstream would
    /// happily serve P(positive sentiment) as a relevance score
    /// (`mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis`
    /// is such a checkpoint, with safetensors and a tokenizer.json, so the
    /// library would scan it).
    static let positiveClassLabels: Set<String> = ["entailment", "relevant", "relevance", "true", "yes"]
    static let binaryOnlyPositiveClassLabels: Set<String> = ["label1", "positive"]

    /// Classify a `config.json` that carries a `*ForSequenceClassification`
    /// architecture, or return `nil` when it carries none and the ordinary
    /// `model_type` rules should decide.
    ///
    /// Mirrors what `MLXRerankers` will do with the checkpoint, so the
    /// library never promises a reranker the factory refuses and never
    /// serves a classifier as an embedder:
    /// - `model_type` outside ``encoderRerankerTypes`` (electra, a
    ///   `Qwen3ForSequenceClassification` conversion, a config with no
    ///   `model_type` at all): `.mlx`. Upstream has no encoder for the head,
    ///   and a classifier is not an embedder either, so it must not reach
    ///   `/v1/embeddings` through `knownEmbedderTypes`.
    /// - one label (`num_labels`, else the highest `id2label` key plus one,
    ///   else 1 — upstream's own default): `.reranker`, the single relevance
    ///   logit.
    /// - several labels, one of them a positive class in
    ///   ``positiveClassLabels`` (a 3-way NLI head with `entailment`), or two
    ///   labels one of which is in ``binaryOnlyPositiveClassLabels``:
    ///   `.reranker`; upstream scores the softmax probability of that class.
    /// - several labels and no such class (a 3- or 5-way sentiment head,
    ///   whether its labels are `negative / neutral / positive` or
    ///   `LABEL_0…LABEL_4`): `.mlx`. Upstream would score the first two as
    ///   P(positive sentiment) and reject the third as ambiguous; neither is a
    ///   relevance score, and an embedder the head never was.
    ///
    /// The residual ambiguity is the two-label case: a `NEGATIVE / POSITIVE`
    /// sentiment head is indistinguishable from a binary relevance head by its
    /// config alone and is served as P(POSITIVE), the same as upstream.
    static func sequenceClassificationFormat(json: [String: Any]) -> ModelFormat? {
        guard let architectures = json["architectures"] as? [String],
              architectures.contains(where: { $0.contains("ForSequenceClassification") })
        else {
            return nil
        }
        guard let modelType = (json["model_type"] as? String)?.lowercased(),
              encoderRerankerTypes.contains(modelType)
        else {
            return .mlx
        }
        // Labels as upstream decodes them: `id2label` first, `label2id`
        // filling the gaps.
        var idToLabel: [Int: String] = [:]
        for (key, value) in json["id2label"] as? [String: Any] ?? [:] {
            if let id = Int(key), let label = value as? String {
                idToLabel[id] = label
            }
        }
        for (label, value) in json["label2id"] as? [String: Any] ?? [:] {
            if let id = value as? Int, idToLabel[id] == nil {
                idToLabel[id] = label
            }
        }
        let numLabels = (json["num_labels"] as? Int) ?? Swift.max((idToLabel.keys.max() ?? -1) + 1, 1)
        if numLabels == 1 {
            return .reranker
        }
        let normalized = idToLabel.values.map { $0.lowercased().filter { $0.isLetter || $0.isNumber } }
        let hasPositiveClass = normalized.contains { positiveClassLabels.contains($0) }
            || (numLabels == 2 && normalized.contains { binaryOnlyPositiveClassLabels.contains($0) })
        return hasPositiveClass ? .reranker : .mlx
    }

    /// Whether `modelName` (a managed directory name or a Hub repo id) names
    /// the official Qwen3-Reranker family: the repo part, with separators
    /// removed and case folded, contains `qwen3reranker`. `Qwen3-Reranker-4B`,
    /// `mlx-community/Qwen3-Reranker-0.6B-4bit` and `qwen3_reranker_8b` match;
    /// `zerank-2-reranker`, `ctxl-rerank-v2-…` and `rerank-lab/Qwen3-8B` do not.
    static func isQwen3RerankerName(_ modelName: String) -> Bool {
        let repoPart = modelName.split(separator: "/").last.map(String.init) ?? modelName
        let folded = repoPart.lowercased().filter { !"-_ ".contains($0) }
        return folded.contains("qwen3reranker")
    }

    /// Sentence-Transformers rerankers describe their scoring head in
    /// `1_LogitScore/config.json`. The official Qwen3-Reranker declares
    /// `true_token_id` AND `false_token_id` (yes/no); a checkpoint whose
    /// `false_token_id` is null uses a single-logit protocol `MLXRerankers`
    /// cannot score. Returns `true` when the file is absent (mlx-community
    /// conversions do not ship it) and `false` when it is present but does
    /// not declare both tokens or cannot be parsed.
    static func logitScoreDeclaresBothTokens(directory: URL) -> Bool {
        let url = directory.appendingPathComponent("1_LogitScore").appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return true }
        guard let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return false }
        return json["true_token_id"] is Int && json["false_token_id"] is Int
    }

    /// Whether a config declares sliding-window attention layers, either
    /// through `use_sliding_window` or a `layer_types` entry of
    /// `sliding_attention` (the Jina reranker v3.5 shape).
    static func declaresSlidingWindowLayers(_ json: [String: Any]) -> Bool {
        if json["use_sliding_window"] as? Bool == true { return true }
        if let layerTypes = json["layer_types"] as? [String],
           layerTypes.contains("sliding_attention") {
            return true
        }
        return false
    }

    /// Extracts a quantization string from a directory name.
    ///
    /// Matches a trailing `-(\d+bit)` suffix, e.g. `Qwen3-8B-4bit` → `"4bit"`.
    private func extractQuantization(from name: String) -> String? {
        let pattern = #"-(\d+bit)$"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: .caseInsensitive) else {
            return nil
        }
        let range = NSRange(name.startIndex..., in: name)
        guard let match = regex.firstMatch(in: name, options: [], range: range),
              let captureRange = Range(match.range(at: 1), in: name) else {
            return nil
        }
        return String(name[captureRange])
    }

    /// Infers a display quantization label ("4bit", "8bit", "bf16", …).
    ///
    /// Prefers `config.json`'s explicit `quantization.bits` — the most
    /// accurate source, since it reflects what's actually baked into the
    /// safetensors — falling back to the directory-name suffix convention
    /// (`extractQuantization`) when `config.json` has no `quantization`
    /// block (e.g. an unquantized bf16/fp16 export) or is missing /
    /// malformed. A final name-only pass catches the unquantized case via
    /// its own `-bf16`/`-fp16` naming convention.
    private func inferQuantization(dirName: String, configInfo: ModelConfigInfo?) -> String? {
        if let bits = configInfo?.quantizationBits {
            return "\(bits)bit"
        }
        if let fromName = extractQuantization(from: dirName) {
            return fromName
        }
        return Self.inferUnquantizedDtype(from: dirName)
    }

    /// Name-only heuristic for the common "no quantization block" case:
    /// mlx-community tags full-precision exports with a `-bf16` / `-fp16`
    /// suffix the same way quantized ones use `-4bit` / `-8bit`.
    private static func inferUnquantizedDtype(from name: String) -> String? {
        let lower = name.lowercased()
        if lower.hasSuffix("-bf16") { return "bf16" }
        if lower.hasSuffix("-fp16") || lower.hasSuffix("-f16") { return "fp16" }
        return nil
    }

    /// Infers a human parameter-count label ("8B", "0.5B", "70B", …) from
    /// the mlx-community naming convention
    /// (`<Family>-<Size>[BM](-<quant>)?`, e.g. `Qwen3-8B-4bit`,
    /// `Qwen2.5-0.5B-Instruct-bf16`).
    ///
    /// Name-only, unlike quantization: real parameter counts aren't a
    /// standard `config.json` field (computing one from architecture dims
    /// would need per-family formulas), so this heuristic is the only
    /// practical source. Best-effort — returns `nil` for an
    /// unconventional or user-renamed directory.
    static func inferParameterCount(from name: String) -> String? {
        let pattern = #"(?:^|[-_])(\d+(?:\.\d+)?[BM])(?:[-_]|$)"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: .caseInsensitive) else {
            return nil
        }
        let range = NSRange(name.startIndex..., in: name)
        guard let match = regex.firstMatch(in: name, options: [], range: range),
              let captureRange = Range(match.range(at: 1), in: name) else {
            return nil
        }
        return String(name[captureRange]).uppercased()
    }
}

/// Errors thrown by `ModelLibraryManager.delete(_:)`.
public enum ModelLibraryError: LocalizedError, Equatable, Sendable {
    /// Attempted to delete a `LocalModel` whose `isExternalReference` is
    /// `true` — an HF-cache-discovered entry whose `directory` points
    /// straight into the user's shared Hugging Face cache rather than an
    /// app-owned copy.
    case cannotDeleteExternalReference(id: String)

    public var errorDescription: String? {
        switch self {
        case .cannotDeleteExternalReference(let id):
            return "'\(id)' is referenced from your Hugging Face cache and can't be deleted "
                + "from macMLX. Manage it via Finder or huggingface-cli instead."
        }
    }
}
