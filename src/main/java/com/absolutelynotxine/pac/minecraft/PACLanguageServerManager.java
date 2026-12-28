package com.absolutelynotxine.pac.minecraft;

import net.minecraftforge.fml.loading.FMLPaths;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Starts the user's local llama.cpp server only when PAC needs it.
 * The model remains local; this class never contacts a hosted inference service.
 */
public final class PACLanguageServerManager {
    private static final Logger LOGGER = LogManager.getLogger();
    private static final Object LOCK = new Object();
    private static final ExecutorService STARTER = Executors.newSingleThreadExecutor(runnable -> {
        Thread thread = new Thread(runnable, "PAC-Language-Server-Starter");
        thread.setDaemon(true);
        return thread;
    });
    private static final HttpClient HEALTH_CLIENT = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(2))
            .build();
    private static final long START_TIMEOUT_MILLIS = 180_000L;
    private static final long FAILURE_COOLDOWN_MILLIS = 60_000L;

    private static volatile Process process;
    private static volatile CompletableFuture<String> pending;
    private static volatile String lastFailure;
    private static volatile long retryAfterMillis;

    static {
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            Process current = process;
            if (current == null || !current.isAlive()) return;
            current.toHandle().descendants().forEach(ProcessHandle::destroy);
            current.destroy();
        }, "PAC-Language-Server-Shutdown"));
    }

    private PACLanguageServerManager() {
    }

    public static CompletableFuture<String> start(String endpoint, boolean force) {
        if (!isLoopbackEndpoint(endpoint)) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("PAC can start a language server only for a loopback endpoint."));
        }
        if (isHealthy(endpoint)) {
            lastFailure = null;
            retryAfterMillis = 0L;
            return CompletableFuture.completedFuture("PAC local language server is already ready.");
        }
        synchronized (LOCK) {
            if (pending != null && !pending.isDone()) return pending;
            if (!force && lastFailure != null && System.currentTimeMillis() < retryAfterMillis) {
                return CompletableFuture.failedFuture(new IllegalStateException(lastFailure));
            }
            lastFailure = null;
            pending = CompletableFuture.supplyAsync(() -> startBlocking(endpoint), STARTER);
            pending.whenComplete((ignored, failure) -> {
                if (failure != null) {
                    lastFailure = rootMessage(failure);
                    retryAfterMillis = System.currentTimeMillis() + FAILURE_COOLDOWN_MILLIS;
                    LOGGER.error("PAC local language server could not start: {}", lastFailure);
                } else {
                    lastFailure = null;
                    retryAfterMillis = 0L;
                }
            });
            return pending;
        }
    }

    public static String status(String endpoint) {
        if (isHealthy(endpoint)) return "ready";
        CompletableFuture<String> current = pending;
        if (current != null && !current.isDone()) return "starting";
        if (lastFailure != null) return "unavailable: " + lastFailure;
        Process currentProcess = process;
        if (currentProcess != null && !currentProcess.isAlive()) return "stopped";
        return "not running";
    }

    static URI healthUri(String endpoint) {
        URI source = URI.create(endpoint);
        try {
            return new URI(source.getScheme(), null, source.getHost(), source.getPort(),
                    "/health", null, null);
        } catch (Exception exception) {
            throw new IllegalArgumentException("Invalid PAC language endpoint.", exception);
        }
    }

    private static String startBlocking(String endpoint) {
        if (!System.getProperty("os.name", "").toLowerCase(java.util.Locale.ROOT).contains("win")) {
            throw new IllegalStateException(
                    "Automatic PAC language startup currently requires Windows PowerShell. Start llama.cpp manually on the configured loopback port.");
        }
        Path directory = FMLPaths.CONFIGDIR.get().resolve("pac");
        Path script = directory.resolve("run-language-model.ps1");
        Path log = directory.resolve("llama-server.log");
        try {
            Files.createDirectories(directory);
            try (InputStream resource = PACLanguageServerManager.class
                    .getResourceAsStream("/pac/run-language-model.ps1")) {
                if (resource == null) {
                    throw new IllegalStateException("The bundled PAC llama.cpp startup script is missing.");
                }
                Files.copy(resource, script, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            }

            ProcessBuilder builder = new ProcessBuilder(
                    "powershell.exe", "-NoLogo", "-NoProfile",
                    "-ExecutionPolicy", "Bypass", "-File", script.toString()
            );
            URI endpointUri = URI.create(endpoint);
            int endpointPort = endpointUri.getPort() > 0
                    ? endpointUri.getPort() : ("https".equalsIgnoreCase(endpointUri.getScheme()) ? 443 : 80);
            builder.environment().put("PAC_LANGUAGE_HOST", "127.0.0.1");
            builder.environment().put("PAC_LANGUAGE_PORT", Integer.toString(endpointPort));
            builder.directory(directory.toFile());
            builder.redirectErrorStream(true);
            builder.redirectOutput(ProcessBuilder.Redirect.appendTo(log.toFile()));
            process = builder.start();

            long deadline = System.currentTimeMillis() + START_TIMEOUT_MILLIS;
            while (System.currentTimeMillis() < deadline) {
                if (isHealthy(endpoint)) {
                    return "PAC local language server is ready at " + endpoint + ".";
                }
                Process child = process;
                if (child == null || !child.isAlive()) {
                    throw new IllegalStateException("llama.cpp exited before its health check passed. "
                            + "See " + log + ". " + readLogTail(log));
                }
                Thread.sleep(1_000L);
            }
            throw new IllegalStateException("Timed out waiting for llama.cpp. It may still be downloading the model. "
                    + "See " + log + ". " + readLogTail(log));
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("PAC language server startup was interrupted.", exception);
        } catch (IOException exception) {
            throw new IllegalStateException(
                    "Could not launch Windows PowerShell or write the PAC startup script. "
                            + "Install llama.cpp with 'winget install llama.cpp' and start it manually if needed.",
                    exception);
        }
    }

    private static boolean isHealthy(String endpoint) {
        try {
            HttpRequest request = HttpRequest.newBuilder(healthUri(endpoint))
                    .timeout(Duration.ofSeconds(2))
                    .GET()
                    .build();
            HttpResponse<Void> response = HEALTH_CLIENT.send(
                    request, HttpResponse.BodyHandlers.discarding());
            return response.statusCode() == 200;
        } catch (Exception ignored) {
            return false;
        }
    }

    private static boolean isLoopbackEndpoint(String value) {
        try {
            URI uri = URI.create(value);
            String host = uri.getHost();
            return ("http".equalsIgnoreCase(uri.getScheme())
                    || "https".equalsIgnoreCase(uri.getScheme()))
                    && host != null && (host.equalsIgnoreCase("localhost")
                    || host.equals("127.0.0.1") || host.equals("::1"));
        } catch (IllegalArgumentException exception) {
            return false;
        }
    }

    private static String readLogTail(Path log) {
        try {
            if (!Files.isRegularFile(log)) return "";
            String content = Files.readString(log, StandardCharsets.UTF_8);
            return content.length() <= 1_500 ? content : content.substring(content.length() - 1_500);
        } catch (IOException ignored) {
            return "";
        }
    }

    private static String rootMessage(Throwable failure) {
        Throwable current = failure;
        while (current.getCause() != null && current.getCause() != current) current = current.getCause();
        String message = current.getMessage();
        return message == null || message.isBlank() ? current.getClass().getSimpleName() : message;
    }
}
