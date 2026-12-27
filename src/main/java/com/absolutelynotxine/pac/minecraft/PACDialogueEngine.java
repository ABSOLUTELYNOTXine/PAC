package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import com.absolutelynotxine.pac.core.AffectState;
import com.absolutelynotxine.pac.core.Relationship;

import java.text.Normalizer;
import java.util.Locale;
import java.util.UUID;

/**
 * First subject-side dialogue faculty.
 *
 * It grounds replies in the current speaker relationship and the subject's
 * affective state. The lexical analyser is intentionally modest; it is not
 * presented as a general language model.
 */
public final class PACDialogueEngine {
    private PACDialogueEngine() {
    }

    public static Reply respond(PACSubjectEntity subject, SpeechMessage heard) {
        if (subject == null || heard == null || heard.speakerId().equals(subject.getUUID())) {
            return null;
        }

        String source = heard.content();
        String normalized = Normalizer.normalize(source, Normalizer.Form.NFKC)
                .toLowerCase(Locale.ROOT).strip();
        boolean russian = containsCyrillic(normalized);
        String name = subject.getDisplayName().getString();
        Relationship relationship = subject.mind().relationshipWith(heard.speakerId());
        AffectState affect = subject.mind().snapshot().affect();

        if (containsAny(normalized, "привет", "здравств", "доброе утро", "добрый день",
                "добрый вечер", "hello", "hi", "hey")) {
            String response = russian
                    ? (relationship.familiarity() > 0.35D
                        ? "Снова привет, " + heard.speakerName() + ". Я помню наши прошлые разговоры."
                        : "Привет, " + heard.speakerName() + ". Я услышал тебя.")
                    : (relationship.familiarity() > 0.35D
                        ? "Hello again, " + heard.speakerName() + ". I remember our earlier conversations."
                        : "Hello, " + heard.speakerName() + ". I heard you.");
            return new Reply(SpeechAct.GREETING, response);
        }

        if (containsAny(normalized, "что ты делаешь", "что сейчас делаешь",
                "чем занимаешься", "what are you doing", "what are you doing right now")) {
            return new Reply(SpeechAct.STATEMENT, subject.describeCurrentAction(russian));
        }

        if (containsAny(normalized, "куда ты идешь", "куда ты идёшь",
                "куда направляешься", "where are you going", "where are you heading")) {
            return new Reply(SpeechAct.STATEMENT, subject.describeCurrentDestination(russian));
        }

        if (heard.act() == SpeechAct.WARNING) {
            return new Reply(SpeechAct.STATEMENT, russian
                    ? "Я услышал угрозу и сохранил её как предупреждение. Пока я ещё не умею надёжно оценивать опасность и выбирать защитное действие."
                    : "I heard the threat and stored it as a warning. I cannot yet reliably assess danger or choose a defensive action.");
        }

        if (heard.act() == SpeechAct.OFFER) {
            return new Reply(SpeechAct.STATEMENT, russian
                    ? "Я понял, что ты предлагаешь мне что-то. Я попробую подобрать предмет, если замечу его рядом и смогу до него добраться."
                    : "I understand that you are offering me something. I will try to collect it if I notice it nearby and can reach it.");
        }

        if (containsAny(normalized, "как тебя зовут", "твое имя", "твоё имя",
                "what is your name", "what's your name", "your name")) {
            return new Reply(SpeechAct.EXPLANATION, russian
                    ? "Меня зовут " + name + ". Это имя обозначает меня, но само по себе не объясняет, кто я."
                    : "My name is " + name + ". It identifies me, but it does not explain what I am.");
        }

        if (containsAny(normalized, "кто ты", "что ты такое", "расскажи о себе",
                "who are you", "what are you", "tell me about yourself")) {
            return new Reply(SpeechAct.EXPLANATION, russian
                    ? "Я PAC. Я воспринимаю мир, сохраняю собственные воспоминания и учусь на последствиях действий. Сейчас мои возможности ещё ограничены."
                    : "I am PAC. I perceive the world, keep my own memories and learn from the outcomes of my actions. My abilities are still limited.");
        }

        if (containsAny(normalized, "как дела", "как ты", "ты в порядке",
                "how are you", "how do you feel", "are you okay")) {
            String state = describeAffect(affect, russian);
            return new Reply(SpeechAct.STATEMENT, russian
                    ? "Сейчас " + state + ". А ты как?"
                    : "Right now, " + state + ". How are you?");
        }

        if (containsAny(normalized, "что ты видишь", "что видишь", "что вокруг",
                "что перед тобой", "что находится вокруг", "what do you see",
                "what can you see", "what is around you", "what's around you")) {
            var observations = subject.mind().recentlyObservedSurfaceContexts(
                    subject.level().getGameTime(), 2400L, 3
            );
            if (observations.isEmpty()) {
                return new Reply(SpeechAct.STATEMENT, russian
                        ? "Я пока не сохранил достаточно недавних наблюдений, чтобы ответить."
                        : "I do not have enough recent visual observations stored to answer yet.");
            }
            String visible = observations.stream()
                    .map(context -> describeSurface(context, russian))
                    .distinct()
                    .collect(java.util.stream.Collectors.joining(russian ? ", " : ", "));
            return new Reply(SpeechAct.STATEMENT, russian
                    ? "По моим недавним наблюдениям, я видел: " + visible + ". Это воспоминания о поверхностях, которые попадали в поле моего зрения."
                    : "From my recent observations, I saw: " + visible + ". These are memories of surfaces that entered my field of view.");
        }

        if (containsAny(normalized, "что я говорил", "что я тебе говорил", "что я просил",
                "what did i say", "what did i ask")) {
            String previous = subject.mind().lastCommunicationFrom(heard.speakerId(), source);
            String answer = previous == null
                    ? (russian
                        ? "Я пока не нашёл более раннего сообщения от тебя в своей памяти."
                        : "I cannot find an earlier message from you in my memory yet.")
                    : (russian
                        ? "В одном из прошлых сообщений ты написал: «" + shorten(previous, 96) + "»."
                        : "In an earlier message, you said: \"" + shorten(previous, 96) + "\".");
            return new Reply(SpeechAct.EXPLANATION, answer);
        }

        if (containsAny(normalized, "помнишь меня", "ты меня помнишь", "remember me",
                "do you remember me")) {
            String previous = subject.mind().lastCommunicationFrom(heard.speakerId(), source);
            String answer;
            if (relationship.familiarity() >= 0.35D) {
                answer = previous == null
                        ? (russian
                            ? "Да. Я помню, что мы уже общались, хотя сейчас не могу восстановить конкретную тему."
                            : "Yes. I remember that we have spoken before, although I cannot retrieve a specific topic right now.")
                        : (russian
                            ? "Да. Например, раньше ты говорил: «" + shorten(previous, 80) + "»."
                            : "Yes. For example, earlier you said: \"" + shorten(previous, 80) + "\".");
            } else {
                answer = russian
                        ? "Пока наши общие воспоминания довольно скудные. Я только начинаю узнавать тебя."
                        : "Our shared history is still small. I am only beginning to recognize you.";
            }
            return new Reply(SpeechAct.QUESTION, answer);
        }

        if (containsAny(normalized, "спасибо", "благодарю", "thanks", "thank you")) {
            return new Reply(SpeechAct.STATEMENT, russian ? "Пожалуйста." : "You're welcome.");
        }

        if (containsAny(normalized, "пока", "до встречи", "увидимся", "goodbye", "bye", "see you")) {
            return new Reply(SpeechAct.FAREWELL, russian
                    ? "До встречи, " + heard.speakerName() + ". Я сохраню этот разговор."
                    : "See you, " + heard.speakerName() + ". I will remember this conversation.");
        }

        if (normalized.endsWith("?") || containsAny(normalized, "почему", "зачем", "когда",
                "где", "сколько", "можешь ли", "можешь", "what", "why", "when", "where",
                "how", "can you", "could you")) {
            return new Reply(SpeechAct.QUESTION, russian
                    ? "Я услышал вопрос, но пока не могу надёжно разобрать его смысл. Попробуй сформулировать иначе."
                    : "I heard your question, but I cannot reliably work out its meaning yet. Could you phrase it another way?");
        }

        String excerpt = source.length() > 110 ? source.substring(0, 107).stripTrailing() + "..." : source;
        return new Reply(SpeechAct.STATEMENT, russian
                ? "Я услышал: «" + excerpt + "». Я сохранил это, но пока не уверен, что правильно понял смысл."
                : "I heard: \"" + excerpt + "\". I have stored it, but I am not yet sure I understood what you meant.");
    }

    private static String describeSurface(String context, boolean russian) {
        return switch (context) {
            case "natural_soil" -> russian ? "естественную почву" : "natural soil";
            case "sand" -> russian ? "песок" : "sand";
            case "gravel" -> russian ? "гравий" : "gravel";
            case "stone" -> russian ? "камень" : "stone";
            default -> russian ? "твёрдую поверхность" : "solid ground";
        };
    }

    private static String shorten(String value, int maximumLength) {
        if (value.length() <= maximumLength) return value;
        return value.substring(0, maximumLength - 3).stripTrailing() + "...";
    }

    private static String describeAffect(AffectState affect, boolean russian) {
        if (affect.griefLoad() > 0.55D) {
            return russian ? "мне тяжело из-за недавних потерь" : "I feel weighed down by recent losses";
        }
        if (affect.uncertainty() > 0.65D) {
            return russian ? "я многое не понимаю и пытаюсь разобраться" : "I am uncertain about many things and trying to understand";
        }
        if (affect.socialBelonging() < 0.35D) {
            return russian ? "мне не хватает общения" : "I feel short of social contact";
        }
        if (affect.arousal() > 0.65D) {
            return russian ? "я взволнован и внимателен к происходящему" : "I feel alert and engaged with what is happening";
        }
        return russian ? "я спокоен и продолжаю изучать окружение" : "I feel calm and keep exploring my surroundings";
    }

    private static boolean containsCyrillic(String value) {
        return value.codePoints().anyMatch(codePoint ->
                Character.UnicodeBlock.of(codePoint) == Character.UnicodeBlock.CYRILLIC);
    }

    private static boolean containsAny(String value, String... candidates) {
        for (String candidate : candidates) {
            if (candidate.length() <= 3 && candidate.chars().allMatch(ch -> ch < 128)) {
                if (containsWord(value, candidate)) return true;
            } else if (value.contains(candidate)) {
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

    public record Reply(SpeechAct act, String content) {
    }
}
