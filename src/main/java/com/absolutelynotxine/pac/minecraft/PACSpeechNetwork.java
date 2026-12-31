package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import com.absolutelynotxine.pac.core.Experience;
import com.absolutelynotxine.pac.core.PACMind;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.text.Normalizer;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

/** Local voice transport with explicit addressee resolution and contact gating. */
public final class PACSpeechNetwork {
    public static final double RANGE = 50.0D;
    public static final double PLAYER_PERCEPTION_RANGE = 48.0D;
    public static final int MAX_PENDING_MESSAGES = 32;
    public static final long MAX_PENDING_MESSAGE_AGE_TICKS = 1200L;
    private static final long RESPONSE_COOLDOWN_TICKS = 50L;
    private static final String SUBJECT_KEY = "pac_subject";
    private static final String TERMINAL_KEY = "pac_terminal_death";
    private static final String INBOX_KEY = "pac_speech_inbox";
    private static final String LAST_REPLY_TICK_KEY = "pac_last_reply_tick";
    private static final Logger LOGGER = LogManager.getLogger();
    private static final ConcurrentHashMap<java.util.UUID, Long> LAST_LANGUAGE_FAILURE_LOG = new ConcurrentHashMap<>();

    private PACSpeechNetwork() {
    }

    public static int speak(ServerLevel level, LivingEntity speaker, PACMind mind, SpeechMessage message) {
        if (level == null || speaker == null || mind == null || message == null
                || !isActiveSubject(speaker)
                || !speaker.getUUID().equals(mind.subjectId())
                || !speaker.getUUID().equals(message.speakerId())) {
            return 0;
        }
        double warmth = switch (message.act()) {
            case GREETING, OFFER -> 0.65D;
            case FAREWELL -> 0.55D;
            case WARNING, DISAGREEMENT -> 0.35D;
            default -> 0.50D;
        };
        int recipientsReached = speak(level, speaker, message);
        if (recipientsReached <= 0) return 0;
        mind.experience(new Experience(
                message.createdAt(),
                Experience.Kind.COMMUNICATION,
                "SPOKE " + message.act().name() + ": " + message.content(),
                message.recipientId(),
                Map.of(
                        "personal_relevance", 0.7D,
                        "novelty", 0.1D,
                        "warmth", warmth,
                        "reliability", 0.5D
                )
        ));
        return recipientsReached;
    }

    public static int speak(ServerLevel level, LivingEntity speaker, SpeechMessage message) {
        if (level == null || speaker == null || message == null || level.isClientSide
                || !isActiveSubject(speaker) || !speaker.getUUID().equals(message.speakerId())) {
            return 0;
        }

        int subjectsReached = 0;
        AABB searchArea = speaker.getBoundingBox().inflate(RANGE);
        for (LivingEntity listener : level.getEntitiesOfClass(
                LivingEntity.class, searchArea, PACSpeechNetwork::isActiveSubject)) {
            if (listener == speaker
                    || listener.position().distanceToSqr(speaker.position()) > RANGE * RANGE) {
                continue;
            }
            // Directed speech is private. A recipient UUID means only that
            // exact player/subject may receive the utterance.
            if (message.recipientId() != null
                    && !listener.getUUID().equals(message.recipientId())) {
                continue;
            }
            double distanceSquared = listener.position().distanceToSqr(speaker.position());
            int occluders = LocalSpeech.countOccludingBlocks(
                    level, speaker.getEyePosition(), listener.getEyePosition()
            );
            if (!LocalSpeech.canHear(distanceSquared, occluders, false)) continue;
            if (enqueue(listener, message)) subjectsReached++;
        }

        int playersReached = 0;
        if (message.recipientId() == null) {
            playersReached = LocalSpeech.deliver(
                    level,
                    speaker.position(),
                    message.speakerName(),
                    net.minecraft.network.chat.Component.literal(message.content())
            );
        } else {
            ServerPlayer recipient = level.getServer().getPlayerList().getPlayer(message.recipientId());
            if (recipient != null) {
                playersReached = LocalSpeech.deliverTo(
                        level,
                        recipient,
                        speaker.position(),
                        message.speakerName(),
                        net.minecraft.network.chat.Component.literal(message.content())
                );
            }
        }
        int recipientsReached = subjectsReached + playersReached;
        if (recipientsReached > 0 && speaker instanceof PACSubjectEntity subject) {
            subject.conversationState().recordMessage(message);
        }
        return recipientsReached;
    }

    /**
     * A player utterance is routed to one subject that can hear it. An explicit
     * name wins; otherwise the nearest audible subject is selected. Hearing only
     * queues the message: close visual contact is still required before reply.
     */
    public static int receivePlayerChat(ServerPlayer player, String rawText) {
        if (player == null || player.isSpectator() || player.isCreative()
                || rawText == null || rawText.isBlank()
                || !(player.level() instanceof ServerLevel level)) {
            return 0;
        }
        String content = rawText.strip();
        if (content.length() > SpeechMessage.MAX_CONTENT_LENGTH) {
            content = content.substring(0, SpeechMessage.MAX_CONTENT_LENGTH);
        }

        AABB searchArea = player.getBoundingBox().inflate(PLAYER_PERCEPTION_RANGE);
        List<PACSubjectEntity> candidates = level.getEntitiesOfClass(
                PACSubjectEntity.class,
                searchArea,
                candidate -> {
                    if (!isActiveSubject(candidate)) return false;
                    double distance = candidate.distanceToSqr(player);
                    if (distance > PLAYER_PERCEPTION_RANGE * PLAYER_PERCEPTION_RANGE) return false;
                    int occluders = LocalSpeech.countOccludingBlocks(
                            level, player.getEyePosition(), candidate.getEyePosition()
                    );
                    return LocalSpeech.canHear(distance, occluders, false);
                }
        );
        if (candidates.isEmpty()) return 0;

        PACSubjectEntity recipient = resolveNamedSubject(content, candidates);
        if (recipient == null) {
            recipient = candidates.stream()
                    .min(Comparator.comparingDouble(player::distanceToSqr))
                    .orElse(null);
        }
        if (recipient == null) return 0;

        SpeechMessage message = SpeechMessage.create(
                player.getUUID(),
                player.getName().getString(),
                recipient.getUUID(),
                classifyPlayerUtterance(content),
                content,
                level.getGameTime()
        );
        return enqueue(recipient, message) ? 1 : 0;
    }

    private static PACSubjectEntity resolveNamedSubject(
            String content,
            List<PACSubjectEntity> candidates
    ) {
        String normalized = normalize(content);
        PACSubjectEntity latestMention = null;
        int latestIndex = -1;
        for (PACSubjectEntity candidate : candidates) {
            String name = normalize(candidate.getDisplayName().getString());
            if (name.isBlank()) continue;
            int index = lastWholeWordIndex(normalized, name);
            if (index > latestIndex) {
                latestIndex = index;
                latestMention = index >= 0 ? candidate : latestMention;
            }
        }
        return latestMention;
    }

    private static int lastWholeWordIndex(String text, String word) {
        int index = text.lastIndexOf(word);
        while (index >= 0) {
            int end = index + word.length();
            boolean leftBoundary = index == 0 || !isWordCharacter(text.charAt(index - 1));
            boolean rightBoundary = end == text.length() || !isWordCharacter(text.charAt(end));
            if (leftBoundary && rightBoundary) return index;
            index = text.lastIndexOf(word, index - 1);
        }
        return -1;
    }

    /**
     * Leaves messages pending until the addressee has reached a close,
     * unobstructed, face-to-face contact. A deferred message is not re-heard,
     * so relationship and memory scores are not inflated on every tick.
     */
    public static int drainInbox(PACSubjectEntity subject, PACMind mind) {
        if (subject == null || mind == null || !isActiveSubject(subject)
                || !subject.getUUID().equals(mind.subjectId())) {
            return 0;
        }

        CompoundTag data = subject.getPersistentData();
        ListTag inbox = data.getList(INBOX_KEY, Tag.TAG_COMPOUND);
        if (inbox.isEmpty()) return 0;

        data.remove(INBOX_KEY);
        ListTag remaining = new ListTag();
        int consumed = 0;
        for (int index = 0; index < inbox.size(); index++) {
            SpeechMessage heard = SpeechMessage.load(inbox.getCompound(index));
            if (!heard.isAddressedTo(subject.getUUID())
                    || heard.speakerId().equals(subject.getUUID())) {
                continue;
            }
            if (!(subject.level() instanceof ServerLevel level)) continue;
            if (isMessageExpired(level.getGameTime(), heard.createdAt())) continue;

            // A sincere apology can de-escalate as soon as it is heard; it does
            // not require the speaker to be face-to-face before the warning stops.
            if (heard.act() == SpeechAct.APOLOGY) {
                subject.acceptApology(heard.speakerId());
            }

            if (!canRespondTo(subject, heard, level)) {
                ServerPlayer player = level.getServer().getPlayerList().getPlayer(heard.speakerId());
                if (player != null && !player.isSpectator()) {
                    subject.requestConversationContact(player);
                } else {
                    PACSubjectEntity peer = findPeer(subject, heard.speakerId(), level);
                    if (peer != null) {
                        subject.getLookControl().setLookAt(peer, 7.0F, 4.0F);
                        peer.getLookControl().setLookAt(subject, 7.0F, 4.0F);
                    }
                }
                remaining.add(heard.save());
                continue;
            }

            long now = level.getGameTime();
            long lastReply = data.getLong(LAST_REPLY_TICK_KEY);
            if (data.contains(LAST_REPLY_TICK_KEY)
                    && now - lastReply < RESPONSE_COOLDOWN_TICKS) {
                remaining.add(heard.save());
                continue;
            }
            // Keep the utterance pending while this same subject is completing
            // another local generation request (for example, an initiative).
            if (PACLanguageRuntime.isSubjectBusy(subject.getUUID())) {
                remaining.add(heard.save());
                continue;
            }

            subject.confirmConversationContact(heard.speakerId());
            if (heard.act() == SpeechAct.OFFER) {
                ServerPlayer offeringPlayer = level.getServer().getPlayerList().getPlayer(heard.speakerId());
                if (offeringPlayer != null && !offeringPlayer.isSpectator()) {
                    subject.acceptOfferedItem(offeringPlayer);
                }
            }
            consumed++;
            data.putLong(LAST_REPLY_TICK_KEY, now);
            requestLanguageReply(subject, heard, level, now);
        }
        if (!remaining.isEmpty()) data.put(INBOX_KEY, remaining);
        return consumed;
    }

    static void rememberUnmappedIntent(
            PACSubjectEntity subject,
            java.util.UUID contextSubjectId,
            PACLanguageRuntime.LanguageTurn turn,
            ServerLevel level
    ) {
        if (subject == null || turn == null || !turn.hasUnmappedIntent()
                || subject.isRemoved() || !subject.isAlive()
                || level == null || subject.level() != level) {
            return;
        }
        String proposedIntent = turn.unmappedIntent();
        subject.mind().experience(new Experience(
                level.getGameTime(),
                Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:" + proposedIntent,
                contextSubjectId,
                Map.of(
                        "personal_relevance", 0.75D,
                        "novelty", 0.85D,
                        "proposal_only", 1.0D,
                        "executed", 0.0D
                )
        ));
        LOGGER.info(
                "PAC subject {} proposed unimplemented intent '{}'; preserved without execution.",
                subject.getUUID(), proposedIntent);
    }

    static boolean applyIntentionReview(
            PACSubjectEntity subject,
            java.util.UUID contextSubjectId,
            PACLanguageRuntime.LanguageTurn turn,
            ServerLevel level
    ) {
        if (subject == null || turn == null || level == null
                || subject.isRemoved() || !subject.isAlive() || subject.level() != level
                || !turn.hasIntentionReview()) {
            return false;
        }
        PACLanguageRuntime.IntentionReview review = turn.intentionReview();
        boolean applied = subject.mind().reasoningCore().reviewProposedIntention(
                review.reviewedIntent(),
                review.decision(),
                review.revisedIntent(),
                contextSubjectId,
                level.getGameTime()
        );
        if (applied) {
            LOGGER.info("PAC subject {} reviewed its own intention '{}' as {}.",
                    subject.getUUID(), review.reviewedIntent(), review.decision());
        }
        return applied;
    }

    private static void requestLanguageReply(
            PACSubjectEntity subject,
            SpeechMessage heard,
            ServerLevel level,
            long requestedAt
    ) {
        java.util.UUID subjectId = subject.getUUID();
        PACLanguageRuntime.generateTurn(subject, heard).whenComplete((turn, failure) ->
                level.getServer().execute(() -> {
                    if (failure != null) {
                        long now = level.getGameTime();
                        if (!subject.isRemoved() && subject.isAlive() && subject.level() == level
                                && !isMessageExpired(now, heard.createdAt())) {
                            // Preserve the utterance when the local model disconnects.
                            // The ordinary response cooldown bounds retries.
                            enqueueRetry(subject, heard);
                        }
                        long last = LAST_LANGUAGE_FAILURE_LOG.getOrDefault(subjectId, Long.MIN_VALUE);
                        if (last == Long.MIN_VALUE || requestedAt - last >= 200L) {
                            LAST_LANGUAGE_FAILURE_LOG.put(subjectId, requestedAt);
                            LOGGER.warn("PAC local language generation failed for subject {}: {}",
                                    subjectId, rootMessage(failure), failure);
                        }
                        return;
                    }
                    if (turn == null || subject.isRemoved() || !subject.isAlive()
                            || subject.level() != level) {
                        return;
                    }

                    rememberUnmappedIntent(subject, heard.speakerId(), turn, level);
                    applyIntentionReview(subject, heard.speakerId(), turn, level);

                    boolean contactStillExists;
                    ServerPlayer player = level.getServer().getPlayerList().getPlayer(heard.speakerId());
                    if (player != null) {
                        contactStillExists = !player.isSpectator() && hasMutualContact(subject, player);
                    } else {
                        PACSubjectEntity peer = findPeer(subject, heard.speakerId(), level);
                        contactStillExists = peer != null && hasMutualContact(subject, peer);
                    }
                    if (!contactStillExists) return;

                    // A language output is a proposal, not authority. The subject's
                    // motor controller validates it against current perception and contact.
                    // Apply a validated action even when the model deliberately chose silence:
                    // [SILENCE] suppresses speech, not the action field that came first.
                    if (turn.hasAction()) {
                        subject.applyLanguageIntent(
                                heard.speakerId(), turn.action(), turn.visibleItemTargetId());
                    }
                    if (!turn.shouldSpeak()) {
                        return;
                    }
                    SpeechMessage response = SpeechMessage.create(
                            subjectId,
                            subject.getDisplayName().getString(),
                            heard.speakerId(),
                            SpeechAct.STATEMENT,
                            turn.reply(),
                            level.getGameTime()
                    );
                    int delivered = speak(level, subject, subject.mind(), response);
                    if (delivered > 0) {
                        shareGroundedSocialReport(subject, heard.speakerId(), turn, level);
                    }
                })
        );
    }

    /**
     * A personal grievance spreads only when the subject deliberately mentions
     * the person in a face-to-face conversation with another tribe member.
     * The receiving subject stores it as second-hand evidence, not as a direct
     * encounter. Each later retelling therefore remains lower-confidence.
     */
    static void shareGroundedSocialReport(
            PACSubjectEntity speaker,
            java.util.UUID listenerId,
            PACLanguageRuntime.LanguageTurn turn,
            ServerLevel level
    ) {
        if (speaker == null || listenerId == null || turn == null
                || !turn.negativeSocialReport() || turn.reportPerson().isBlank()) return;
        PACSubjectEntity listener = findPeer(speaker, listenerId, level);
        if (listener == null || listener == speaker
                || PACTribeData.get(level.getServer()).memberIndex(listenerId) < 0
                || lastWholeWordIndex(normalize(turn.reply()), normalize(turn.reportPerson())) < 0) {
            return;
        }

        String reportedName = turn.reportPerson().strip();
        LivingEntity reportedPerson = resolveReportedPerson(speaker, listener, reportedName, level);
        if (reportedPerson == null) return;

        String memoryName = reportedPerson.getDisplayName().getString();
        boolean groundedInDirectExperience = speaker.mind().hasExperienceConceptPrefix(
                Experience.Kind.THREAT, "was_hit_by:" + memoryName);
        boolean groundedInPriorReport = speaker.mind().hasExperienceConceptPrefix(
                Experience.Kind.REFLECTION, "social_report_about:" + memoryName);
        double hostility = speaker.mind().socialHostilityToward(reportedPerson.getUUID());
        if (!canRetellSocialReport(groundedInDirectExperience, groundedInPriorReport, hostility)) {
            return;
        }

        // A direct encounter starts with stronger evidence. Retelling a rumour
        // deliberately lowers its confidence at every additional hop.
        double reportReliability = nextSocialReportReliability(
                groundedInDirectExperience,
                speaker.mind().latestSocialReportReliability(memoryName)
        );
        listener.mind().receiveSocialReport(
                reportedPerson.getUUID(), memoryName, hostility, reportReliability,
                speaker.getUUID(), level.getGameTime()
        );
    }

    private static LivingEntity resolveReportedPerson(
            PACSubjectEntity speaker,
            PACSubjectEntity listener,
            String reportedName,
            ServerLevel level) {
        if (speaker == null || listener == null || level == null
                || reportedName == null || reportedName.isBlank()) {
            return null;
        }

        List<LivingEntity> matches = new java.util.ArrayList<>();
        for (ServerPlayer player : level.getServer().getPlayerList().getPlayers()) {
            if (!player.isSpectator()
                    && (player.getName().getString().equalsIgnoreCase(reportedName)
                    || player.getDisplayName().getString().equalsIgnoreCase(reportedName))) {
                matches.add(player);
            }
        }

        AABB searchArea = speaker.getBoundingBox().inflate(RANGE);
        for (PACSubjectEntity candidate : level.getEntitiesOfClass(
                PACSubjectEntity.class,
                searchArea,
                other -> other != speaker && other != listener
                        && isActiveSubject(other)
                        && PACTribeData.get(level.getServer()).memberIndex(other.getUUID()) >= 0
                        && other.getDisplayName().getString().equalsIgnoreCase(reportedName))) {
            matches.add(candidate);
        }

        // Never guess when a player and a tribe member share a display name.
        if (matches.size() != 1) return null;
        LivingEntity reported = matches.get(0);
        return reported.getUUID().equals(speaker.getUUID())
                || reported.getUUID().equals(listener.getUUID()) ? null : reported;
    }

    static double nextSocialReportReliability(boolean directExperience, double priorReliability) {
        if (directExperience) return 0.85D;
        double boundedPrior = Double.isFinite(priorReliability)
                ? Math.max(0.0D, Math.min(1.0D, priorReliability)) : 0.0D;
        return Math.max(0.08D, Math.min(0.55D, boundedPrior * 0.65D));
    }

    static boolean canRetellSocialReport(
            boolean directExperience, boolean priorReport, double hostility) {
        if ((!directExperience && !priorReport) || !Double.isFinite(hostility)) return false;
        // Second-hand reports are weaker, but can still travel a limited number
        // of hops. Their reported hostility and confidence both decay each time.
        double minimumHostility = directExperience ? 0.25D : 0.01D;
        return hostility >= minimumHostility;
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

    /** Small intent triage; not a general language-understanding model. */
    static SpeechAct classifyPlayerUtterance(String content) {
        if (content == null || content.isBlank()) return SpeechAct.STATEMENT;
        String normalized = normalize(content);

        if (containsAny(normalized,
                "сейчас я тебя убью", "я тебя убью", "я убью тебя",
                "сейчас убью тебя", "нападу на тебя", "сейчас я на тебя нападу",
                "я на тебя нападу", "напасть на тебя", "я собираюсь напасть",
                "kill you", "i will kill you", "attack you",
                "i will attack", "i am going to attack", "i'm going to attack")) {
            return SpeechAct.WARNING;
        }
        if (containsAny(normalized,
                "sorry", "i'm sorry", "im sorry", "my bad", "i apologize",
                "please forgive me", "forgive me", "i didn't mean to", "i did not mean to",
                "it was an accident", "that was accidental", "not on purpose",
                "прости", "извини", "мне жаль", "не специально", "это случайно")) {
            return SpeechAct.APOLOGY;
        }
        if (containsAny(normalized, "держи", "на держи", "вот держи",
                "это тебе", "держи подарок", "вот тебе",
                "take this", "take it", "here you go", "this is for you",
                "i brought you a gift", "i got you something")) {
            return SpeechAct.OFFER;
        }
        if (containsAny(normalized,
                "come here", "come over here", "come to me", "come over",
                "подойди", "иди сюда", "ко мне")) {
            return SpeechAct.REQUEST;
        }
        if (containsAny(normalized, "привет", "здравств", "доброе утро",
                "добрый день", "добрый вечер", "hello", "hey", "hi")) {
            return SpeechAct.GREETING;
        }
        if (normalized.endsWith("?")) return SpeechAct.QUESTION;
        return SpeechAct.STATEMENT;
    }

    static boolean isMessageExpired(long nowTicks, long createdAtTicks) {
        return nowTicks >= createdAtTicks
                && nowTicks - createdAtTicks > MAX_PENDING_MESSAGE_AGE_TICKS;
    }

    private static boolean canRespondTo(
            PACSubjectEntity subject,
            SpeechMessage heard,
            ServerLevel level
    ) {
        if (!subject.getUUID().equals(heard.recipientId())) return false;
        ServerPlayer player = level.getServer().getPlayerList().getPlayer(heard.speakerId());
        if (player != null) {
            return hasMutualContact(subject, player);
        }
        PACSubjectEntity peer = findPeer(subject, heard.speakerId(), level);
        return peer != null && hasMutualContact(subject, peer);
    }

    static boolean hasMutualContact(LivingEntity first, LivingEntity second) {
        if (first == null || second == null || first.level() != second.level()
                || !PACSocialContact.inRange(first.distanceToSqr(second))) {
            return false;
        }
        if (first instanceof ServerPlayer player
                && !PACSocialContact.isEligibleConversationPlayer(
                        true, player.isAlive(), player.isSpectator(), player.isCreative())) {
            return false;
        }
        if (second instanceof ServerPlayer player
                && !PACSocialContact.isEligibleConversationPlayer(
                        true, player.isAlive(), player.isSpectator(), player.isCreative())) {
            return false;
        }
        boolean clearSight = PACPerspective.hasClearLineOfSight(
                first.level(), first, second.getEyePosition()
        ) && PACPerspective.hasClearLineOfSight(
                second.level(), second, first.getEyePosition()
        );
        Vec3 firstToSecond = second.getEyePosition().subtract(first.getEyePosition()).normalize();
        Vec3 secondToFirst = first.getEyePosition().subtract(second.getEyePosition()).normalize();
        return PACSocialContact.canSpeak(
                first.distanceToSqr(second),
                PACPerspective.lookDirection(first).normalize().dot(firstToSecond),
                clearSight
        ) && PACSocialContact.isFacing(
                PACPerspective.lookDirection(second).normalize().dot(secondToFirst)
        );
    }

    private static PACSubjectEntity findPeer(
            PACSubjectEntity subject,
            java.util.UUID peerId,
            ServerLevel level
    ) {
        AABB area = subject.getBoundingBox().inflate(PACSocialContact.MAX_DISTANCE + 1.0D);
        for (PACSubjectEntity candidate : level.getEntitiesOfClass(
                PACSubjectEntity.class,
                area,
                other -> other.getUUID().equals(peerId) && isActiveSubject(other)
        )) {
            return candidate;
        }
        return null;
    }

    private static String normalize(String value) {
        return value == null ? ""
                : Normalizer.normalize(value, Normalizer.Form.NFKC).toLowerCase(Locale.ROOT).strip();
    }

    private static boolean containsAny(String value, String... candidates) {
        for (String candidate : candidates) {
            boolean shortAsciiWord = candidate.length() <= 3
                    && candidate.chars().allMatch(ch -> ch < 128);
            if (shortAsciiWord ? containsWord(value, candidate) : value.contains(candidate)) {
                return true;
            }
        }
        return false;
    }

    private static boolean containsWord(String value, String word) {
        int start = value.indexOf(word);
        while (start >= 0) {
            int end = start + word.length();
            boolean leftBoundary = start == 0 || !isWordCharacter(value.charAt(start - 1));
            boolean rightBoundary = end == value.length() || !isWordCharacter(value.charAt(end));
            if (leftBoundary && rightBoundary) return true;
            start = value.indexOf(word, start + 1);
        }
        return false;
    }

    private static boolean isWordCharacter(char value) {
        return Character.isLetterOrDigit(value) || value == '_';
    }

    private static boolean isActiveSubject(LivingEntity entity) {
        CompoundTag data = entity.getPersistentData();
        boolean terminalLivingWorldDeath = data.getBoolean(TERMINAL_KEY);
        boolean inLimbo = entity.level().dimension().equals(PACDimensions.LIMBO);
        return entity.isAlive()
                && data.getBoolean(SUBJECT_KEY)
                && (!terminalLivingWorldDeath || inLimbo);
    }

    private static boolean enqueue(LivingEntity listener, SpeechMessage message) {
        return enqueue(listener, message, true);
    }

    private static void enqueueRetry(LivingEntity listener, SpeechMessage message) {
        // The message was already heard on first delivery. Requeue it for a
        // failed local generation without creating another social experience.
        enqueue(listener, message, false);
    }

    private static boolean enqueue(
            LivingEntity listener, SpeechMessage message, boolean recordHearing) {
        if (listener == null || message == null) return false;
        CompoundTag data = listener.getPersistentData();
        ListTag inbox = data.getList(INBOX_KEY, Tag.TAG_COMPOUND);
        if (containsMessageId(inbox, message.messageId())) return false;
        if (recordHearing && listener instanceof PACSubjectEntity subject) {
            // An in-flight message may already have left the NBT inbox while
            // inference is running. Consult the persistent per-subject ledger
            // as well, but allow enqueueRetry() to requeue that same message.
            if (subject.conversationState().hasRecordedMessageId(message.messageId())) return false;
            subject.mind().hear(message);
        }
        while (inbox.size() >= MAX_PENDING_MESSAGES) inbox.remove(0);
        inbox.add(message.save());
        data.put(INBOX_KEY, inbox);
        return true;
    }

    static boolean containsMessageId(ListTag inbox, java.util.UUID messageId) {
        if (inbox == null || messageId == null) return false;
        for (int index = 0; index < inbox.size(); index++) {
            CompoundTag queued = inbox.getCompound(index);
            if (queued.hasUUID("messageId")
                    && messageId.equals(queued.getUUID("messageId"))) {
                return true;
            }
        }
        return false;
    }
}
