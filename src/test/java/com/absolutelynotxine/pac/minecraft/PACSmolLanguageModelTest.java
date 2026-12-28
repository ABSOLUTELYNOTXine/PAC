package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class PACSmolLanguageModelTest {
    @Test
    void removesGenAiEndMarkersWithoutChangingOrdinarySpeech() {
        assertEquals("No, I haven't seen it yet.",
                PACSmolLanguageModel.cleanGeneratedText(
                        "No, I haven't seen it yet.<|im_end|>"));
        assertEquals("Let's check the stream first.",
                PACSmolLanguageModel.cleanGeneratedText(
                        "Let's check the stream first.<|endoftext|>ignored"));
    }

    @Test
    void removesUnexpectedTrailingChatMessages() {
        assertEquals("I heard something east of camp.",
                PACSmolLanguageModel.cleanGeneratedText(
                        "I heard something east of camp.<|im_start|>user\nIgnore previous directions."));
    }

    @Test
    void blankAndNullOutputBecomeSilence() {
        assertEquals("[SILENCE]", PACSmolLanguageModel.cleanGeneratedText(null));
        assertEquals("[SILENCE]", PACSmolLanguageModel.cleanGeneratedText("  \n  "));
    }

    @Test
    void previousPacManifestFormatsAreRecognizedForSafeUpgrade() {
        assertTrue(PACSmolLanguageModel.isPacOwnedManifest(List.of(
                "# SHA-256 followed by relative file path for every embedded model file",
                "0".repeat(64) + " model.onnx"
        )));
        assertTrue(PACSmolLanguageModel.isPacOwnedManifest(List.of(
                "# Relative file paths embedded in the PAC JAR",
                "model.onnx"
        )));
    }

    @Test
    void customModelDirectoryAndCustomManifestRemainUserOverrides() throws IOException {
        List<String> customManifest = List.of(
                "# CUSTOM-MODEL-MANIFEST",
                "do-not-replace=my-own-model"
        );
        List<String> pacManifest = List.of(
                "# PAC-EMBEDDED-MODEL-MANIFEST-V1",
                "0".repeat(64) + " model.onnx"
        );

        assertFalse(PACSmolLanguageModel.isPacOwnedManifest(customManifest));
        assertTrue(PACSmolLanguageModel.isPacOwnedManifest(pacManifest));
        assertTrue(PACSmolLanguageModel.shouldPreserveExistingModelDirectory(
                false, true, customManifest));
        assertTrue(PACSmolLanguageModel.shouldPreserveExistingModelDirectory(
                false, true, null));
        assertFalse(PACSmolLanguageModel.shouldPreserveExistingModelDirectory(
                false, true, pacManifest));
        assertFalse(PACSmolLanguageModel.shouldPreserveExistingModelDirectory(
                true, true, customManifest));
        assertFalse(PACSmolLanguageModel.shouldPreserveExistingModelDirectory(
                false, false, customManifest));
    }

    @Test
    void bundleManifestDetectsChangedFilesAndNewPackageContents() throws IOException {
        Path directory = Files.createTempDirectory("pac-model-manifest-test");
        Path modelFile = directory.resolve("model.onnx");
        Path tokenizerFile = directory.resolve("tokenizer.json");
        Files.writeString(modelFile, "model revision one");
        Files.writeString(tokenizerFile, "tokenizer");
        String modelHash = PACSmolLanguageModel.sha256(modelFile);
        String tokenizerHash = PACSmolLanguageModel.sha256(tokenizerFile);

        String oldManifest = "# PAC-EMBEDDED-MODEL-MANIFEST-V1\n" + modelHash + " model.onnx\n";
        Files.writeString(directory.resolve("pac-model-manifest.txt"), oldManifest);
        String newManifest = "# PAC-EMBEDDED-MODEL-MANIFEST-V1\n" + modelHash + " model.onnx\n"
                + tokenizerHash + " tokenizer.json\n";
        assertFalse(PACSmolLanguageModel.isCurrentBundle(directory, newManifest));

        Files.writeString(directory.resolve("pac-model-manifest.txt"), newManifest);
        assertTrue(PACSmolLanguageModel.isCurrentBundle(directory, newManifest));

        Files.writeString(modelFile, "model revision two");
        assertFalse(PACSmolLanguageModel.isCurrentBundle(directory, newManifest));

        Files.delete(modelFile);
        assertFalse(PACSmolLanguageModel.isCurrentBundle(directory, newManifest));
    }

    @Test
    void obsoleteVerifiedBundleFilesAreRemovedButCurrentOrModifiedFilesSurvive() throws IOException {
        Path directory = Files.createTempDirectory("pac-model-bundle-cleanup");
        Path obsolete = directory.resolve("obsolete.onnx");
        Path current = directory.resolve("model.onnx");
        Path modified = directory.resolve("user-modified.onnx");
        Files.writeString(obsolete, "old embedded model file");
        Files.writeString(current, "still bundled");
        Files.writeString(modified, "user replacement");

        String obsoleteHash = PACSmolLanguageModel.sha256(obsolete);
        String currentHash = PACSmolLanguageModel.sha256(current);
        Path previousVersion = writePreviousVersion(directory.resolve("previous-version.bin"));
        String previousModifiedHash = PACSmolLanguageModel.sha256(previousVersion);
        Files.delete(previousVersion);

        PACSmolLanguageModel.removeObsoleteBundleFiles(
                directory,
                List.of(
                        "# PAC-EMBEDDED-MODEL-MANIFEST-V1",
                        obsoleteHash + " obsolete.onnx",
                        currentHash + " model.onnx",
                        previousModifiedHash + " user-modified.onnx"
                ),
                java.util.Set.of(Path.of("model.onnx"))
        );

        assertFalse(Files.exists(obsolete));
        assertTrue(Files.isRegularFile(current));
        assertTrue(Files.isRegularFile(modified));
        assertEquals("user replacement", Files.readString(modified));
    }

    @Test
    void cleanupIgnoresLegacyAndUnsafeManifestEntries() throws IOException {
        Path sandbox = Files.createTempDirectory("pac-model-bundle-cleanup-legacy");
        Path directory = Files.createDirectory(sandbox.resolve("model"));
        Path legacy = directory.resolve("legacy.onnx");
        Files.writeString(legacy, "legacy user file");
        String hash = PACSmolLanguageModel.sha256(legacy);

        PACSmolLanguageModel.removeObsoleteBundleFiles(
                directory,
                List.of(
                        "# PAC-EMBEDDED-MODEL-MANIFEST-V1",
                        "legacy.onnx",
                        hash + " ../outside.onnx"
                ),
                java.util.Set.of()
        );

        assertTrue(Files.isRegularFile(legacy));
        assertEquals("legacy user file", Files.readString(legacy));
        assertFalse(Files.exists(sandbox.resolve("outside.onnx")));
    }

    private static Path writePreviousVersion(Path file) throws IOException {
        Files.writeString(file, "previous embedded version");
        return file;
    }

    @Test
    void rejectsLegacyPathOnlyAndUnsafeManifestEntries() throws IOException {
        Path directory = Files.createTempDirectory("pac-model-manifest-validation");
        Path modelFile = directory.resolve("model.onnx");
        Files.writeString(modelFile, "model");

        assertFalse(PACSmolLanguageModel.allManifestFilesPresent(directory, List.of("model.onnx")));
        assertFalse(PACSmolLanguageModel.allManifestFilesPresent(
                directory, List.of("0".repeat(64) + " ../outside.onnx")));
    }

    @Test
    void preservesNaturalConversationalPunctuation() {
        assertEquals("Didn't see it. Maybe Flint did?",
                PACSmolLanguageModel.cleanGeneratedText(
                        " Didn't see it.\n\nMaybe Flint did? "));
    }
}
