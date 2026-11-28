import Foundation

/// Classifies an on-disk `mlx-audio-swift` checkpoint as speech-to-text or
/// text-to-speech, using the same signals the upstream loaders use.
///
/// This is the audio analogue of `ModelLibraryManager.upgradeFormat`, but it
/// lives in its own type because audio models are discovered from a DIFFERENT
/// on-disk layout than every other model macMLX knows about (see
/// ``cacheSubdirectory``) and are classified against a registry that belongs
/// to a third-party package rather than to mlx-swift-lm.
///
/// **Honest gate.** A `model_type` that appears in neither registry is
/// classified `nil` and the directory is not surfaced at all — the same
/// discipline `LocalModel.isOCR` applies (only badge what can actually load).
/// The one guess upstream makes is deliberately NOT reproduced here: both
/// loaders fall back to inferring a type from the *repo name* when
/// `config.json` yields nothing (`STT.inferModelType`, `TTS.inferModelType`).
/// That fallback is a last resort at load time, where the user has already
/// named the model; using it for classification would let a directory whose
/// config says nothing recognisable acquire a badge on the strength of its
/// name alone. Config-driven only.
///
/// - Note: The key sets are the two dispatch tables of upstream v0.2.1, which
///   the pinned fork revision carries unchanged: the STT table's 49 keys
///   less `qwen2` (48) and the TTS table's 81. They share one key,
///   `vibevoice`: `STT.loadModel` hands it to VibeVoice ASR and
///   `TTS.loadModel` to VibeVoice TTS, so the type alone cannot say which a
///   checkpoint is, and ``format(forModelType:)`` classifies it `nil`
///   rather than guess. ``typesBothLoadersTake`` is what a test pins, so a
///   refresh of the sets that adds another shared key fails a test instead
///   of silently mis-routing. Two upstream rules read more of `config.json`
///   than its type, and ``format(forConfig:)`` mirrors both: a `qwen2`
///   config with `audio_channels` and `speech_vocab_size` is MiMo ASR, and a
///   config with `flow_lm` and `mimi` and no type key is Pocket TTS. Not
///   mirrored: the rules that read the repo name, by the discipline above,
///   and the TTS loader's second look at a Qwen or Llama checkpoint, which
///   can make it TADA or OuteTTS from its architectures, tokenizer names or
///   tokenizer files. A `qwen3`, `qwen` or `llama` checkpoint is listed as
///   speech either way; a `qwen2` one that loads as Spark-TTS, TADA or
///   OuteTTS loads by repo id and is not listed.
public enum AudioModelRegistry {

    /// Directory `mlx-audio-swift` nests its downloads under, inside whatever
    /// `HubCache.cacheDirectory` it was handed.
    ///
    /// Source of truth: `ModelUtils.resolveOrDownloadModel`, which builds
    /// `cache.cacheDirectory / "mlx-audio" / <repoID with "/" replaced by "_">`.
    /// Note this is NOT the Hugging Face `models--<org>--<name>/snapshots/<sha>/`
    /// layout `ModelLibraryManager.scanHuggingFaceCache` handles, and NOT the
    /// managed `<modelDirectory>/<id>` layout `scan(_:)` handles — hence a
    /// third scan rather than a tweak to either.
    public static let cacheSubdirectory = "mlx-audio"

    /// `model_type` values `STT.loadModel` dispatches on.
    ///
    /// Source of truth: the `switch resolved` in
    /// `Sources/MLXAudioSTT/MLXAudioSTT.swift`. Refresh when bumping the
    /// mlx-audio-swift dependency. Stored lowercased — compared
    /// case-insensitively against `config.json`. Every key of the switch is
    /// here except `qwen2`, which the loader takes only with MiMo's audio
    /// fields in the config (see ``format(forConfig:)``).
    static let sttModelTypes: Set<String> = [
        "canary",
        "cohere",
        "cohere_asr",
        "fire_red",
        "firered",
        "fireredasr2",
        "fun_asr_nano",
        "glm",
        "glmasr",
        "granite_speech",
        "granite_speech5_ctc",
        "granite_speech_nar",
        "granite_speech_plus",
        "higgs_audio_3",
        "lasr",
        "lasr_ctc",
        "mega_asr",
        "mimo",
        "mimo_audio",
        "mimo_v2.5_asr",
        "mimo_v2_asr",
        "ming_v3_asr",
        "mms",
        "moonshine",
        "moss_music",
        "moss_transcribe_diarize",
        "nemo_speechlm",
        "nemotron",
        "nemotron3_5_transcribe",
        "nemotron_asr",
        "nemotron_transcribe",
        "parakeet",
        "parakeet_tdt",
        "parakeet_tdt_five_value",
        "phonon2",
        "phonon_2",
        "qwen2_audio",
        "qwen3_asr",
        "sensevoice",
        "sov_transcribe",
        "sovereignai_transcribe",
        "vibevoice",
        "vibevoice_asr",
        "voxtral",
        "voxtral_realtime",
        "wav2vec",
        "wav2vec2",
        "whisper",
    ]

    /// `model_type` values `TTS.loadModel` dispatches on.
    ///
    /// Source of truth: the `switch resolvedType` in
    /// `Sources/MLXAudioTTS/TTSModel.swift`. Same refresh discipline as
    /// ``sttModelTypes``.
    ///
    /// Several keys here are GENERIC decoder families (`qwen3`, `qwen`,
    /// `llama`, `llama3`) that a plain chat checkpoint also declares. That is
    /// safe ONLY because this registry is consulted for directories inside
    /// the mlx-audio cache — a location written exclusively by
    /// `ModelUtils.resolveOrDownloadModel`, i.e. only ever as the result of
    /// someone asking mlx-audio to load an audio model. A chat model in the
    /// managed model directory never reaches this code. Do not reuse this set
    /// to classify arbitrary directories.
    static let ttsModelTypes: Set<String> = [
        "arktts",
        "audio8",
        "audiodit",
        "bailingmm",
        "bark",
        "breeze",
        "breeze_tts",
        "chatterbox",
        "chatterbox_tts",
        "chatterbox_turbo",
        "confucius4",
        "confucius4_tts",
        "csm",
        "dense",
        "dia",
        "echo",
        "echo_tts",
        "fish_qwen3_omni",
        "fish_speech",
        "higgs_audio",
        "higgs_audio_v2",
        "higgs_audio_v3",
        "higgs_multimodal_qwen3",
        "index_tts",
        "indextts",
        "irodori",
        "irodori_tts",
        "kitten",
        "kitten_tts",
        "kokoro",
        "kokoro_tts",
        "kugelaudio",
        "lingv3_tts",
        "llama",
        "llama3",
        "llama3_tts",
        "llama_tts",
        "longcat_audiodit",
        "maya2",
        "maya3",
        "melo_tts",
        "melotts",
        "ming_dense",
        "ming_omni_tts",
        "ming_tiny",
        "moss_tts",
        "moss_tts_delay",
        "moss_tts_local",
        "moss_tts_nano",
        "omnivoice",
        "orpheus",
        "orpheus_tts",
        "oute_tts",
        "outetts",
        "phonon",
        "pocket_tts",
        "qwen",
        "qwen3",
        "qwen3_tts",
        "rumik",
        "rumik_oss",
        "sesame",
        "soprano",
        "soprano_tts",
        "spark",
        "spark_tts",
        "stable_audio_3",
        "tada",
        "tada_tts",
        "vibevoice",
        "vibevoice_streaming",
        "vox_cpm",
        "vox_cpm2",
        "voxcpm",
        "voxcpm1",
        "voxcpm1.5",
        "voxcpm2",
        "voxtral_tts",
        "zonos2",
        "zonos3",
        "zonos3_mini",
    ]

    /// The keys both loaders dispatch on. A checkpoint of such a type loads
    /// through either endpoint as a different architecture, so classifying it
    /// would be a guess. Exposed for the test that pins the set across
    /// dependency bumps.
    static var typesBothLoadersTake: Set<String> {
        sttModelTypes.intersection(ttsModelTypes)
    }

    /// The ``ModelFormat`` a resolved `model_type` maps to, or `nil` when
    /// neither loader would accept it, or both would.
    public static func format(forModelType modelType: String?) -> ModelFormat? {
        guard let modelType else { return nil }
        let normalized = modelType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty, !typesBothLoadersTake.contains(normalized) else { return nil }
        if sttModelTypes.contains(normalized) { return .audioSTT }
        if ttsModelTypes.contains(normalized) { return .audioTTS }
        return nil
    }

    /// The ``ModelFormat`` of a decoded `config.json`: its type by
    /// ``modelType(fromConfig:)``, through ``format(forModelType:)``, except
    /// for the one type `STT.loadModel` takes only on a further look at the
    /// config. A `qwen2` config with both `audio_channels` and
    /// `speech_vocab_size` is a MiMo ASR checkpoint that kept its backbone's
    /// type; without them the loader refuses it, and so does this.
    public static func format(forConfig config: [String: Any]) -> ModelFormat? {
        let modelType = modelType(fromConfig: config)
        let normalized = modelType?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if normalized == "qwen2" {
            let isMiMoASR = config["audio_channels"] != nil && config["speech_vocab_size"] != nil
            return isMiMoASR ? .audioSTT : nil
        }
        return format(forModelType: modelType)
    }

    /// Pull the effective `model_type` out of a decoded `config.json`.
    ///
    /// Mirrors `ModelUtils.resolveModelType`'s order exactly — `model_type`,
    /// then `architecture`, then `model_version`, then `pocket_tts` for a
    /// config with both `flow_lm` and `mimi` sections — because a
    /// disagreement between what we classify and what the loader dispatches
    /// on is precisely the bug this whole path exists to avoid. Upstream's
    /// last fallback (guess from the repo name) is intentionally omitted;
    /// see the type-level note.
    public static func modelType(fromConfig config: [String: Any]) -> String? {
        (config["model_type"] as? String)
            ?? (config["architecture"] as? String)
            ?? (config["model_version"] as? String)
            ?? (config["flow_lm"] != nil && config["mimi"] != nil ? "pocket_tts" : nil)
    }

    /// Reverse the cache folder naming (`<owner>_<repo>` for repo id
    /// `<owner>/<repo>`) back into the repo id the loaders take.
    ///
    /// This matters more than it looks: ``AudioEngine/loadSTT(_:)`` accepts
    /// ONLY an `owner/name` repo id — it has no bare-local-directory path —
    /// so the recovered repo id, not the directory path, is what a discovered
    /// audio model must carry as its `LocalModel.id` for the GUI to be able
    /// to load it.
    ///
    /// Splits on the FIRST `_`, because `resolveOrDownloadModel` replaces only
    /// the single `/` separator and a Hugging Face *owner* may not contain
    /// `_` while a repo *name* very often does (`mlx-community/Kokoro-82M-4bit`
    /// is unaffected, but e.g. `openai/whisper_large_v3` round-trips correctly
    /// only under first-separator semantics). Returns `nil` for a folder with
    /// no separator, or an empty half — neither can name a real repo.
    public static func repoID(fromCacheFolderName name: String) -> String? {
        guard let separator = name.firstIndex(of: "_") else { return nil }
        let owner = name[name.startIndex..<separator]
        let repo = name[name.index(after: separator)...]
        guard !owner.isEmpty, !repo.isEmpty else { return nil }
        return "\(owner)/\(repo)"
    }
}
