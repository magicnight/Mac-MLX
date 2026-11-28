import Testing
import Foundation
@testable import MacMLXCore

/// Pure classification tests for ``AudioModelRegistry`` — no filesystem, no
/// model, no network. Each one pins a property the audio badge's honesty
/// depends on.
@Suite("AudioModelRegistry")
struct AudioModelRegistryTests {

    // MARK: - The one type both loaders take

    /// ``AudioModelRegistry/format(forModelType:)`` is a lookup, not a
    /// priority order, so a type in both upstream dispatch tables has to be
    /// left unclassified: either endpoint would load it, each as a different
    /// architecture. Upstream v0.2.1 has one such type. A dependency bump
    /// that adds another fails here instead of making the STT-first check a
    /// coin toss for that family.
    @Test
    func vibeVoiceIsTheOnlyTypeBothLoadersTake() {
        #expect(AudioModelRegistry.typesBothLoadersTake == ["vibevoice"])
    }

    @Test
    func aTypeBothLoadersTakeIsNotClassified() {
        #expect(AudioModelRegistry.format(forModelType: "vibevoice") == nil)
        #expect(AudioModelRegistry.format(forModelType: " VibeVoice ") == nil)
        // The suffixed types each belong to one loader.
        #expect(AudioModelRegistry.format(forModelType: "vibevoice_asr") == .audioSTT)
        #expect(AudioModelRegistry.format(forModelType: "vibevoice_streaming") == .audioTTS)
    }

    // MARK: - format(forModelType:)

    @Test(arguments: [
        "whisper", "parakeet", "qwen3_asr", "moonshine", "granite_speech", "mimo_v2_asr",
        "fun_asr_nano", "qwen2_audio",
    ])
    func knownSTTTypesClassifyAsSTT(_ modelType: String) {
        #expect(AudioModelRegistry.format(forModelType: modelType) == .audioSTT)
    }

    @Test(arguments: [
        "kokoro", "csm", "chatterbox", "kitten_tts", "orpheus", "breeze", "spark_tts", "bark",
        "dia", "outetts", "pocket_tts", "voxtral_tts",
    ])
    func knownTTSTypesClassifyAsTTS(_ modelType: String) {
        #expect(AudioModelRegistry.format(forModelType: modelType) == .audioTTS)
    }

    /// Spark-TTS's config says `qwen2` (its loader decodes a Qwen2
    /// configuration) and upstream resolves it to Spark by the repo name
    /// alone; classification is config-driven, so a Spark checkpoint stays
    /// unlisted and a bare `qwen2` is never badged as speech.
    @Test
    func qwen2StaysUnclassified() {
        #expect(AudioModelRegistry.format(forModelType: "qwen2") == nil)
        #expect(AudioModelRegistry.format(forConfig: ["model_type": "qwen2"]) == nil)
    }

    /// The one `qwen2` the STT loader takes: a MiMo ASR checkpoint, which
    /// kept its backbone's type and carries both audio fields. It needs both,
    /// as the loader does.
    @Test
    func aQwen2ConfigWithMiMoAudioFieldsIsSTT() {
        let mimo: [String: Any] = [
            "model_type": "qwen2", "audio_channels": 8, "speech_vocab_size": 1025,
        ]
        #expect(AudioModelRegistry.format(forConfig: mimo) == .audioSTT)
        #expect(AudioModelRegistry.format(forConfig: [
            "model_type": "qwen2", "audio_channels": 8,
        ]) == nil)
        #expect(AudioModelRegistry.format(forConfig: [
            "model_type": "qwen2", "speech_vocab_size": 1025,
        ]) == nil)
    }

    /// Outside `qwen2`, the config's type decides, as through
    /// ``AudioModelRegistry/format(forModelType:)``.
    @Test
    func formatForConfigFollowsTheTypeOtherwise() {
        #expect(AudioModelRegistry.format(forConfig: ["model_type": "whisper"]) == .audioSTT)
        #expect(AudioModelRegistry.format(forConfig: ["architecture": "kokoro"]) == .audioTTS)
        #expect(AudioModelRegistry.format(forConfig: ["model_type": "vibevoice"]) == nil)
        #expect(AudioModelRegistry.format(forConfig: ["hidden_size": 384]) == nil)
    }

    /// The honest gate. An audio checkpoint whose family neither loader
    /// dispatches on cannot be loaded, so it must not be classified — the
    /// caller drops it rather than badging a model that would fail on click.
    @Test
    func unknownTypeClassifiesAsNil() {
        #expect(AudioModelRegistry.format(forModelType: "some_future_asr") == nil)
    }

    /// `qwen3_asr` (STT) and `qwen3` (TTS) are distinct keys that differ only
    /// by suffix. Exact-match lookup must not let one collapse into the other.
    @Test
    func qwen3ASRAndQwen3AreNotConfused() {
        #expect(AudioModelRegistry.format(forModelType: "qwen3_asr") == .audioSTT)
        #expect(AudioModelRegistry.format(forModelType: "qwen3") == .audioTTS)
    }

    /// Upstream lowercases before dispatching, so a `config.json` carrying
    /// `"Whisper"` still loads. Classification has to agree or the badge
    /// disappears for a model that works.
    @Test
    func classificationIsCaseAndWhitespaceInsensitive() {
        #expect(AudioModelRegistry.format(forModelType: "WHISPER") == .audioSTT)
        #expect(AudioModelRegistry.format(forModelType: "  Kokoro \n") == .audioTTS)
    }

    @Test
    func nilAndEmptyTypesClassifyAsNil() {
        #expect(AudioModelRegistry.format(forModelType: nil) == nil)
        #expect(AudioModelRegistry.format(forModelType: "") == nil)
        #expect(AudioModelRegistry.format(forModelType: "   ") == nil)
    }

    // MARK: - modelType(fromConfig:)

    /// Key order must match `ModelUtils.resolveModelType` exactly: disagreeing
    /// with the loader about which key wins is the one bug this path exists to
    /// prevent.
    @Test
    func modelTypeKeyWinsOverArchitectureAndVersion() {
        let config: [String: Any] = [
            "model_type": "whisper",
            "architecture": "kokoro",
            "model_version": "csm",
        ]
        #expect(AudioModelRegistry.modelType(fromConfig: config) == "whisper")
    }

    @Test
    func architectureIsUsedWhenModelTypeAbsent() {
        let config: [String: Any] = ["architecture": "kokoro", "model_version": "csm"]
        #expect(AudioModelRegistry.modelType(fromConfig: config) == "kokoro")
    }

    @Test
    func modelVersionIsTheLastResortKey() {
        let config: [String: Any] = ["model_version": "csm"]
        #expect(AudioModelRegistry.modelType(fromConfig: config) == "csm")
    }

    /// Pocket TTS configs carry no type key; upstream recognises them by
    /// their two sections, after the three keys.
    @Test
    func flowLMAndMimiSectionsMeanPocketTTS() {
        let pocket: [String: Any] = ["flow_lm": ["dim": 1024], "mimi": ["sample_rate": 24000]]
        #expect(AudioModelRegistry.modelType(fromConfig: pocket) == "pocket_tts")
        #expect(AudioModelRegistry.modelType(fromConfig: ["flow_lm": ["dim": 1024]]) == nil)
        var typed = pocket
        typed["model_type"] = "kokoro"
        #expect(AudioModelRegistry.modelType(fromConfig: typed) == "kokoro")
    }

    /// Upstream's last fallback — guess the type from the repo name — is
    /// deliberately not reproduced. A config carrying none of the keys
    /// yields nothing, so the directory goes unbadged rather than being
    /// classified on the strength of its folder name.
    @Test
    func configWithNoRecognisedKeyYieldsNil() {
        #expect(AudioModelRegistry.modelType(fromConfig: ["hidden_size": 384]) == nil)
        #expect(AudioModelRegistry.modelType(fromConfig: [:]) == nil)
    }

    /// A non-string value under a recognised key is not a type. Bridging it to
    /// a description ("42") would invent a model family.
    @Test
    func nonStringModelTypeYieldsNil() {
        #expect(AudioModelRegistry.modelType(fromConfig: ["model_type": 42]) == nil)
    }

    // MARK: - repoID(fromCacheFolderName:)

    @Test
    func folderNameRoundTripsToRepoID() {
        #expect(
            AudioModelRegistry.repoID(fromCacheFolderName: "openai_whisper-tiny")
                == "openai/whisper-tiny")
        #expect(
            AudioModelRegistry.repoID(fromCacheFolderName: "mlx-community_Kokoro-82M-4bit")
                == "mlx-community/Kokoro-82M-4bit")
    }

    /// `resolveOrDownloadModel` replaces only the single `/`, so the FIRST `_`
    /// is the separator and every later one belongs to the repo name. Splitting
    /// on the last would produce an unloadable id.
    @Test
    func onlyTheFirstUnderscoreSeparatesOwnerFromRepo() {
        #expect(
            AudioModelRegistry.repoID(fromCacheFolderName: "openai_whisper_large_v3")
                == "openai/whisper_large_v3")
    }

    @Test
    func malformedFolderNamesYieldNil() {
        // No separator at all — cannot name a repo.
        #expect(AudioModelRegistry.repoID(fromCacheFolderName: "whisper") == nil)
        // Empty owner or empty repo half.
        #expect(AudioModelRegistry.repoID(fromCacheFolderName: "_whisper") == nil)
        #expect(AudioModelRegistry.repoID(fromCacheFolderName: "openai_") == nil)
        #expect(AudioModelRegistry.repoID(fromCacheFolderName: "") == nil)
    }

    /// A recovered repo id has to satisfy ``AudioEngine``'s own validator, or
    /// the GUI would surface a model whose load fails with
    /// `invalidAudioModelID`.
    @Test
    func recoveredRepoIDIsAcceptedByAudioEngine() throws {
        let repoID = try #require(
            AudioModelRegistry.repoID(fromCacheFolderName: "openai_whisper-tiny"))
        #expect(AudioEngine.isHubRepoID(repoID))
    }
}
