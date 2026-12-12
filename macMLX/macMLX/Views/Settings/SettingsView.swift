// SettingsView.swift
// macMLX
//
// Settings form with General, Engine, and Server sections.
// Replaces the Stage 4 Task 7 stub.

import SwiftUI
import MacMLXCore

struct SettingsView: View {

    @Environment(AppState.self) private var appState
    @State private var showOnboarding = false

    // Local copies of settings for binding — flushed on each change
    @State private var modelDirectory: URL = .init(filePath: "")
    @State private var selectedEngine: EngineID = .mlxSwift
    @State private var serverPort: Int = 8000
    @State private var autoStartServer: Bool = false
    @State private var hfEndpoint: String = "https://huggingface.co"
    @State private var kvCacheHotMB: Int = 512
    @State private var kvCacheColdGB: Int = 20
    @State private var kvCacheColdEnabled: Bool = true
    @State private var allowOversizedModels: Bool = false
    @State private var maxResidentMemoryGB: Int = 8
    @State private var scanHuggingFaceCache: Bool = false
    @State private var huggingFaceCacheDirectories: [URL] = []

    var body: some View {
        Form {
            generalSection
            EnginePickerSection(
                selectedEngine: $selectedEngine,
                onEngineChange: { engine in
                    Task {
                        await appState.updateSettings { $0.preferredEngine = engine }
                        appState.coordinator.switchTo(engine)
                    }
                }
            )
            ServerSection(
                serverPort: $serverPort,
                autoStartServer: $autoStartServer
            )
            .onChange(of: serverPort) { _, newValue in
                Task { await appState.updateSettings { $0.serverPort = newValue } }
            }
            .onChange(of: autoStartServer) { _, newValue in
                Task {
                    await appState.updateSettings { $0.autoStartServer = newValue }
                    if newValue {
                        await appState.startServer()
                    } else {
                        await appState.stopServer()
                    }
                }
            }

            KVCacheSection(
                hotMB: $kvCacheHotMB,
                coldGB: $kvCacheColdGB,
                coldEnabled: $kvCacheColdEnabled,
                onClearCache: {
                    Task {
                        await appState.coordinator.clearPromptCache()
                    }
                }
            )
            // Persist each KV control. The coordinator push happens in exactly ONE
            // place — the `currentSettings` onChange below — so the budget the pool
            // factory sees is always rebuilt from the full, consistent settings.
            // (Two KV controls changed in quick succession can't push a
            // half-updated budget, e.g. cold spill still on while the toggle is off.)
            // The push reaches the NEXT engine minted; resident engines take a
            // reload — a live re-push to resident stores is a Wave 2 follow-up.
            .onChange(of: kvCacheHotMB) { _, newValue in
                Task { await appState.updateSettings { $0.kvCacheHotMB = newValue } }
            }
            .onChange(of: kvCacheColdGB) { _, newValue in
                Task { await appState.updateSettings { $0.kvCacheColdGB = newValue } }
            }
            .onChange(of: kvCacheColdEnabled) { _, newValue in
                Task { await appState.updateSettings { $0.kvCacheColdEnabled = newValue } }
            }

            ModelPoolSection(
                maxResidentGB: $maxResidentMemoryGB, allowOversizedModels: $allowOversizedModels
            )
                .onChange(of: allowOversizedModels) { _, newValue in
                    Task { await appState.updateSettings { $0.allowOversizedModels = newValue } }
                }
                .onChange(of: maxResidentMemoryGB) { _, newValue in
                    Task {
                        await appState.updateSettings { $0.maxResidentMemoryGB = newValue }
                        await appState.coordinator.setPoolBudget(
                            bytes: Int64(newValue) * 1_000_000_000
                        )
                    }
                }

            downloadsSection

            HuggingFaceCacheSection(
                enabled: $scanHuggingFaceCache,
                directories: $huggingFaceCacheDirectories
            )
            .onChange(of: scanHuggingFaceCache) { _, newValue in
                Task { await appState.updateSettings { $0.scanHuggingFaceCache = newValue } }
            }
            .onChange(of: huggingFaceCacheDirectories) { _, newValue in
                Task { await appState.updateSettings { $0.huggingFaceCacheDirectories = newValue } }
            }

            rerunSetupSection
        }
        .formStyle(.grouped)
        .navigationTitle("Settings")
        .onAppear { syncFromSettings() }
        .onChange(of: appState.currentSettings) { _, newSettings in
            syncFromSettings()
            // Single consistent push point: rebuild the whole prompt-cache budget
            // from the FULL current settings on any change, so the pool factory
            // never receives a partial combination of KV fields.
            appState.coordinator.updatePromptCacheConfig(
                PromptCacheConfig(from: newSettings))
            appState.coordinator.updateMemoryFitPolicy(MemoryFitPolicy(from: newSettings))
        }
        .sheet(isPresented: $showOnboarding) {
            OnboardingWindow {
                showOnboarding = false
            }
            .environment(appState)
        }
    }

    // MARK: - General section

    private var generalSection: some View {
        Section("General") {
            HStack {
                Text("Model Directory")
                Spacer()
                Text(modelDirectory.path(percentEncoded: false)
                    .replacingOccurrences(
                        of: FileManager.default.homeDirectoryForCurrentUser.path,
                        with: "~"
                    ))
                    .font(.system(.caption, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)

                Button("Browse…") { showModelDirectoryPicker() }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
        }
    }

    // MARK: - Downloads section (#21)

    private var downloadsSection: some View {
        Section("Downloads") {
            VStack(alignment: .leading, spacing: 4) {
                Text("Hugging Face Endpoint")
                TextField("https://huggingface.co", text: $hfEndpoint)
                    .textFieldStyle(.roundedBorder)
                    .autocorrectionDisabled()
                    .onSubmit {
                        Task { await appState.setHFEndpoint(hfEndpoint) }
                    }
                    .font(.system(.body, design: .monospaced))

                HStack {
                    Text("Use a mirror (e.g. https://hf-mirror.com) for faster access in restricted regions. Press Return to apply.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)

                    Spacer()

                    Button("Reset") {
                        hfEndpoint = "https://huggingface.co"
                        Task { await appState.setHFEndpoint(hfEndpoint) }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(hfEndpoint == "https://huggingface.co")
                }
            }
        }
    }

    // MARK: - Re-run setup section

    private var rerunSetupSection: some View {
        Section {
            Button("Re-run Setup Wizard…") {
                // Reset onboarding flag so the wizard shows fresh
                Task {
                    await appState.updateSettings { $0.onboardingComplete = false }
                    showOnboarding = true
                }
            }
            .foregroundStyle(Color.accentColor)
        } footer: {
            Text("Opens the first-launch setup wizard. All current settings are preserved.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    // MARK: - Helpers

    private func syncFromSettings() {
        let s = appState.currentSettings
        modelDirectory = s.modelDirectory
        selectedEngine = s.preferredEngine
        serverPort = s.serverPort
        autoStartServer = s.autoStartServer
        hfEndpoint = s.hfEndpoint
        kvCacheHotMB = s.kvCacheHotMB
        kvCacheColdGB = s.kvCacheColdGB
        kvCacheColdEnabled = s.kvCacheColdEnabled
        maxResidentMemoryGB = s.maxResidentMemoryGB
        allowOversizedModels = s.allowOversizedModels
        scanHuggingFaceCache = s.scanHuggingFaceCache
        huggingFaceCacheDirectories = s.huggingFaceCacheDirectories
    }

    private func showModelDirectoryPicker() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.title = "Choose Model Directory"
        if panel.runModal() == .OK, let url = panel.url {
            modelDirectory = url
            Task { await appState.updateSettings { $0.modelDirectory = url } }
        }
    }
}

#Preview {
    SettingsView()
        .environment(AppState())
        .frame(width: 600, height: 500)
}
