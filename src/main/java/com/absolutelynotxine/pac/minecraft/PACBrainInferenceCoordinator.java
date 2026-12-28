package com.absolutelynotxine.pac.minecraft;

import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Submits one PACBrain observation/action step for each loaded subject on each
 * server tick when the previous inference has completed. The native model runs
 * on the shared bounded CPU worker; a result is committed only while its
 * original subject is still alive in the same dimension.
 *
 * Loading a model opts into continuous recurrent-state updates. The current
 * Java controller remains the owner of movement and interactions; PACBrain's
 * predictions are not yet a learned action-selection policy.
 */
public final class PACBrainInferenceCoordinator {
    private static final Logger LOGGER = LogManager.getLogger();
    private static final long FAILURE_LOG_INTERVAL_TICKS = 200L;
    private static final ConcurrentMap<UUID, Long> LAST_FAILURE_LOG = new ConcurrentHashMap<>();

    private PACBrainInferenceCoordinator() {
    }

    public static void tick(PACSubjectEntity subject, ServerLevel level) {
        if (subject == null || level == null) return;

        PACBrainOnnxRuntime runtime = PACBrainOnnxRuntime.getInstance();
        UUID subjectId = subject.getUUID();
        boolean modelLoaded = runtime.isLoaded();
        boolean serverThread = level.getServer().isSameThread();
        boolean subjectAlive = subject.isAlive() && !subject.isRemoved();
        boolean subjectInFlight = runtime.isSubjectInFlight(subjectId);
        if (modelLoaded && serverThread && subjectAlive && subjectInFlight) {
            runtime.recordSkippedInferenceTick();
        }
        if (!PACBrainInferencePolicy.shouldSubmit(
                modelLoaded, serverThread, subjectAlive, subjectInFlight)) {
            return;
        }

        final float[] observation;
        final float[] action;
        try {
            // Capture the current body state with the action that produced it.
            observation = PACMinecraftObservationAdapter.capture(subject, level);
            action = PACMinecraftObservationAdapter.captureAction(subject);
        } catch (RuntimeException failure) {
            logFailure(subjectId, level.getGameTime(), failure);
            return;
        }

        MinecraftServer server = level.getServer();
        try {
            runtime.runStepAsync(
                    subjectId, observation, action, subject.brainState().snapshot()
            ).whenComplete((result, failure) -> {
                if (failure != null) {
                    server.execute(() -> logFailure(subjectId, level.getGameTime(), failure));
                    return;
                }
                if (result == null) return;

                server.execute(() -> {
                    if (!PACBrainInferencePolicy.shouldCommit(
                            subject.isAlive() && !subject.isRemoved(),
                            subject.level() == level,
                            level.getEntity(subjectId) == subject)) {
                        result.discard();
                        return;
                    }
                    try {
                        result.commitTo(subject);
                        LAST_FAILURE_LOG.remove(subjectId);
                    } catch (RuntimeException stale) {
                        result.discard();
                        logFailure(subjectId, level.getGameTime(), stale);
                    }
                });
            });
        } catch (RuntimeException failure) {
            logFailure(subjectId, level.getGameTime(), failure);
        }
    }

    private static void logFailure(UUID subjectId, long gameTime, Throwable failure) {
        AtomicBoolean shouldLog = new AtomicBoolean(false);
        LAST_FAILURE_LOG.compute(subjectId, (ignored, previous) -> {
            if (previous == null || gameTime - previous >= FAILURE_LOG_INTERVAL_TICKS) {
                shouldLog.set(true);
                return gameTime;
            }
            return previous;
        });
        if (shouldLog.get()) {
            LOGGER.warn("PACBrain inference failed for subject {}: {}",
                    subjectId, rootMessage(failure));
        }
    }

    private static String rootMessage(Throwable throwable) {
        Throwable current = throwable;
        while (current.getCause() != null && current.getCause() != current) {
            current = current.getCause();
        }
        String message = current.getMessage();
        return message == null || message.isBlank()
                ? current.getClass().getSimpleName() : message;
    }
}
