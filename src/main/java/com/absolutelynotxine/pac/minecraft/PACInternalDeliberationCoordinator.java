package com.absolutelynotxine.pac.minecraft;

import net.minecraft.server.level.ServerLevel;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.util.UUID;

/**
 * Schedules private intention reviews during quiet periods.
 *
 * A review never creates speech or issues motor commands. It only applies a
 * structured decision to one of the subject's already-persisted visible goals.
 */
public final class PACInternalDeliberationCoordinator {
    private static final Logger LOGGER = LogManager.getLogger();
    private static final long REVIEW_INTERVAL_TICKS = 1_200L;

    private PACInternalDeliberationCoordinator() {
    }

    public static void tick(PACSubjectEntity subject, ServerLevel level) {
        if (!isEligible(subject, level)) return;

        long now = level.getGameTime();
        if (!isReviewSlot(subject.getUUID(), now, REVIEW_INTERVAL_TICKS)) return;
        if (!subject.mind().tryBeginInternalIntentionReview(now, REVIEW_INTERVAL_TICKS)) return;

        UUID subjectId = subject.getUUID();
        PACLanguageRuntime.generateInternalReviewTurn(subject).whenComplete((turn, failure) ->
                level.getServer().execute(() -> {
                    if (failure != null) {
                        LOGGER.debug("PAC private intention review failed for subject {}: {}",
                                subjectId, rootMessage(failure));
                        return;
                    }
                    if (turn == null || subject.isRemoved() || !subject.isAlive()
                            || subject.level() != level) {
                        return;
                    }

                    // This path deliberately ignores action and reply. Internal
                    // deliberation can only revise this subject's own stored goals.
                    PACSpeechNetwork.applyIntentionReview(subject, null, turn, level);
                })
        );
    }

    static boolean isEligible(PACSubjectEntity subject, ServerLevel level) {
        return subject != null
                && level != null
                && !level.isClientSide
                && subject.level() == level
                && subject.isAlive()
                && !subject.isRemoved()
                && canReviewWhenQuiet(
                        subject.isAlive(),
                        subject.visiblePlayerId() != null || subject.visibleSubjectId() != null,
                        subject.hasPendingConversationContact(),
                        PACLanguageRuntime.isSubjectBusy(subject.getUUID()),
                        subject.mind().reasoningCore().hasReviewableIntentions());
    }

    static boolean canReviewWhenQuiet(
            boolean alive,
            boolean visibleContact,
            boolean pendingConversation,
            boolean languageBusy,
            boolean hasReviewableIntention
    ) {
        return alive && !visibleContact && !pendingConversation
                && !languageBusy && hasReviewableIntention;
    }

    static boolean isReviewSlot(UUID subjectId, long simulationTick, long intervalTicks) {
        if (subjectId == null || intervalTicks < 1L || simulationTick < 0L) return false;
        long phase = Integer.toUnsignedLong(subjectId.hashCode()) % intervalTicks;
        return Math.floorMod(simulationTick, intervalTicks) == phase;
    }

    private static String rootMessage(Throwable throwable) {
        Throwable current = throwable;
        while (current.getCause() != null && current.getCause() != current) {
            current = current.getCause();
        }
        String message = current.getMessage();
        return current.getClass().getSimpleName()
                + (message == null || message.isBlank() ? "" : ": " + message);
    }
}
