package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import com.absolutelynotxine.pac.core.AffectState;
import com.absolutelynotxine.pac.core.Relationship;

import java.text.Normalizer;
import java.util.Locale;

/**
 * Small, memory-grounded dialogue faculty.
 *
 * It recognises a limited set of English and Russian input phrases, but every
 * PAC-authored response is English. This remains a lexical prototype, not a
 * general language model or a claim of semantic understanding.
 */
public final class PACDialogueEngine {
    private PACDialogueEngine() {
    }

    public static Reply respond(PACSubjectEntity subject, SpeechMessage heard) {
        if (subject == null || heard == null || heard.speakerId().equals(subject.getUUID())) {
            return null;
        }

        String source = heard.content();
        String normalized = normalize(source);
        Intent intent = classifyIntent(normalized, heard.act());
        String name = subject.getDisplayName().getString();
        Relationship relationship = subject.mind().relationshipWith(heard.speakerId());
        AffectState affect = subject.mind().snapshot().affect();

        return switch (intent) {
            case GREETING -> new Reply(SpeechAct.GREETING,
                    relationship.familiarity() > 0.35D
                            ? "Hello again, " + heard.speakerName() + ". I remember you."
                            : "Hello, " + heard.speakerName() + ".");
            case CURRENT_ACTION -> new Reply(
                    SpeechAct.STATEMENT, subject.describeCurrentAction(false));
            case CURRENT_DESTINATION -> new Reply(
                    SpeechAct.STATEMENT, subject.describeCurrentDestination(false));
            case WARNING -> new Reply(SpeechAct.STATEMENT,
                    "I heard a threat. I will remember it, but I cannot judge intent from words alone.");
            case OFFER -> new Reply(SpeechAct.STATEMENT,
                    "I heard your offer. I will look for an item I can see and reach.");
            case NAME -> new Reply(SpeechAct.EXPLANATION,
                    "My name is " + name + ".");
            case IDENTITY -> new Reply(SpeechAct.EXPLANATION,
                    "I am a PAC subject. I observe my surroundings, keep personal memories and learn from outcomes. My abilities are still limited.");
            case WELLBEING -> new Reply(SpeechAct.STATEMENT,
                    describeAffect(affect) + " How are you?");
            case INVENTORY -> {
                String contents = subject.describeInventory();
                yield new Reply(SpeechAct.STATEMENT,
                        contents.equals("empty")
                                ? "My inventory is empty right now."
                                : "I am carrying: " + contents + ".");
            }
            case ENVIRONMENT -> {
                var observations = subject.mind().recentlyObservedSurfaceContexts(
                        subject.level().getGameTime(), 2400L, 3
                );
                if (observations.isEmpty()) {
                    yield new Reply(SpeechAct.STATEMENT,
                            "I do not have enough recent visual memories to answer yet.");
                }
                String visible = observations.stream()
                        .map(PACDialogueEngine::describeSurface)
                        .distinct()
                        .collect(java.util.stream.Collectors.joining(", "));
                yield new Reply(SpeechAct.STATEMENT,
                        "From my recent observations, I saw " + visible + ".");
            }
            case PREVIOUS_MESSAGE -> {
                String previous = subject.mind().lastCommunicationFrom(heard.speakerId(), source);
                String answer;
                if (previous == null) {
                    answer = "I cannot find an earlier message from you in my memory yet.";
                } else if (containsCyrillic(previous)) {
                    answer = "I remember an earlier message from you, but I cannot restate it reliably in English yet.";
                } else {
                    answer = "Earlier, you said: \"" + shorten(previous, 96) + "\".";
                }
                yield new Reply(SpeechAct.EXPLANATION, answer);
            }
            case REMEMBER -> {
                String previous = subject.mind().lastCommunicationFrom(heard.speakerId(), source);
                String answer;
                if (relationship.familiarity() >= 0.35D) {
                    answer = previous == null || containsCyrillic(previous)
                            ? "Yes. I remember that we have spoken before."
                            : "Yes. Earlier, you said: \"" + shorten(previous, 80) + "\".";
                } else {
                    answer = "Our shared history is still small. I am only beginning to recognise you.";
                }
                yield new Reply(SpeechAct.QUESTION, answer);
            }
            case GRATITUDE -> new Reply(SpeechAct.STATEMENT, "You are welcome.");
            case FAREWELL -> new Reply(SpeechAct.FAREWELL,
                    "See you, " + heard.speakerName() + ".");
            case QUESTION -> new Reply(SpeechAct.QUESTION,
                    "I heard your question, but I cannot work out its meaning reliably yet.");
            case STATEMENT -> {
                if (containsCyrillic(source)) {
                    yield new Reply(SpeechAct.STATEMENT,
                            "I heard you, but I cannot translate that message reliably yet.");
                }
                yield new Reply(SpeechAct.STATEMENT,
                        "I heard: \"" + shorten(source, 110) + "\". I am not sure I understood it yet.");
            }
        };
    }

    /** Exposed as a pure function so the language triage can be regression-tested. */
    public static Intent classifyIntent(String source, SpeechAct act) {
        String normalized = normalize(source);
        if (normalized.isBlank()) return Intent.STATEMENT;

        // Safety-relevant and transactional intent takes precedence over a
        // greeting token elsewhere in the same sentence.
        if (act == SpeechAct.WARNING || containsAny(normalized,
                "сейчас я тебя убью", "я тебя убью", "я убью тебя",
                "нападу на тебя", "сейчас я на тебя нападу", "я на тебя нападу",
                "kill you", "attack you", "i will attack")) {
            return Intent.WARNING;
        }
        if (act == SpeechAct.OFFER || containsAny(normalized,
                "держи", "на держи", "вот держи", "take this", "here you go")) {
            return Intent.OFFER;
        }
        if (containsAny(normalized, "привет", "здравств", "доброе утро",
                "добрый день", "добрый вечер", "hello", "hi", "hey")) {
            return Intent.GREETING;
        }
        if (containsAny(normalized, "что ты делаешь", "что сейчас делаешь",
                "чем занимаешься", "what are you doing", "what are you doing right now")) {
            return Intent.CURRENT_ACTION;
        }
        if (containsAny(normalized, "куда ты идешь", "куда ты идёшь", "куда идешь",
                "куда идёшь", "куда направляешься", "where are you going",
                "where are you heading")) {
            return Intent.CURRENT_DESTINATION;
        }
        if (containsAny(normalized, "как тебя зовут", "твое имя", "твоё имя",
                "what is your name", "what's your name", "your name")) {
            return Intent.NAME;
        }
        if (containsAny(normalized, "кто ты", "что ты такое", "расскажи о себе",
                "who are you", "what are you", "tell me about yourself")) {
            return Intent.IDENTITY;
        }
        if (containsAny(normalized, "как дела", "как ты", "ты в порядке",
                "how are you", "how do you feel", "are you okay")) {
            return Intent.WELLBEING;
        }
        if (containsAny(normalized, "покажи инвентарь", "у тебя есть инвентарь",
                "что у тебя в инвентаре", "что ты несешь", "what is in your inventory",
                "show me your inventory", "do you have an inventory", "what are you carrying")) {
            return Intent.INVENTORY;
        }
        if (containsAny(normalized, "что ты видишь", "что видишь", "что вокруг",
                "что перед тобой", "что находится вокруг", "what do you see",
                "what can you see", "what is around you", "what's around you")) {
            return Intent.ENVIRONMENT;
        }
        if (containsAny(normalized, "что я говорил", "что я тебе говорил", "что я просил",
                "what did i say", "what did i ask")) {
            return Intent.PREVIOUS_MESSAGE;
        }
        if (containsAny(normalized, "помнишь меня", "ты меня помнишь",
                "remember me", "do you remember me")) {
            return Intent.REMEMBER;
        }
        if (containsAny(normalized, "спасибо", "благодарю", "thanks", "thank you")) {
            return Intent.GRATITUDE;
        }
        if (containsAny(normalized, "пока", "до встречи", "увидимся",
                "goodbye", "bye", "see you")) {
            return Intent.FAREWELL;
        }
        if (normalized.endsWith("?") || containsAny(normalized,
                "почему", "зачем", "когда", "где", "сколько", "можешь ли", "можешь",
                "what", "why", "when", "where", "how", "can you", "could you")) {
            return Intent.QUESTION;
        }
        return Intent.STATEMENT;
    }

    private static String normalize(String value) {
        return value == null ? "" : Normalizer.normalize(value, Normalizer.Form.NFKC)
                .toLowerCase(Locale.ROOT).strip();
    }

    private static String describeSurface(String context) {
        return switch (context) {
            case "natural_soil" -> "natural soil";
            case "sand" -> "sand";
            case "gravel" -> "gravel";
            case "stone" -> "stone";
            default -> "solid ground";
        };
    }

    private static String describeAffect(AffectState affect) {
        if (affect.griefLoad() > 0.55D) return "I feel weighed down by recent losses.";
        if (affect.uncertainty() > 0.65D) return "I am uncertain about many things and trying to understand them.";
        if (affect.socialBelonging() < 0.35D) return "I have not had much social contact lately.";
        if (affect.arousal() > 0.65D) return "I feel alert and focused on what is happening.";
        return "I feel calm and I am still exploring my surroundings.";
    }

    private static String shorten(String value, int maximumLength) {
        if (value.length() <= maximumLength) return value;
        return value.substring(0, maximumLength - 3).stripTrailing() + "...";
    }

    private static boolean containsCyrillic(String value) {
        return value.codePoints().anyMatch(codePoint ->
                Character.UnicodeBlock.of(codePoint) == Character.UnicodeBlock.CYRILLIC);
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

    public enum Intent {
        GREETING,
        CURRENT_ACTION,
        CURRENT_DESTINATION,
        WARNING,
        OFFER,
        NAME,
        IDENTITY,
        WELLBEING,
        INVENTORY,
        ENVIRONMENT,
        PREVIOUS_MESSAGE,
        REMEMBER,
        GRATITUDE,
        FAREWELL,
        QUESTION,
        STATEMENT
    }

    public record Reply(SpeechAct act, String content) {
    }
}
