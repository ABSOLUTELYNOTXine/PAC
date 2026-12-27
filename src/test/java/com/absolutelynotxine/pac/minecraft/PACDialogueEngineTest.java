package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACDialogueEngineTest {
    @Test
    void recognisesActionAndDestinationQuestionsInRussianAndEnglish() {
        assertEquals(PACDialogueEngine.Intent.CURRENT_ACTION,
                PACDialogueEngine.classifyIntent("что ты делаешь", SpeechAct.STATEMENT));
        assertEquals(PACDialogueEngine.Intent.CURRENT_ACTION,
                PACDialogueEngine.classifyIntent("What are you doing?", SpeechAct.QUESTION));
        assertEquals(PACDialogueEngine.Intent.CURRENT_DESTINATION,
                PACDialogueEngine.classifyIntent("куда ты идёшь?", SpeechAct.QUESTION));
        assertEquals(PACDialogueEngine.Intent.CURRENT_DESTINATION,
                PACDialogueEngine.classifyIntent("Where are you going?", SpeechAct.QUESTION));
    }

    @Test
    void warningAndOfferActsReachTheirSpecificResponsePaths() {
        assertEquals(PACDialogueEngine.Intent.WARNING,
                PACDialogueEngine.classifyIntent("сейчас я на тебя нападу", SpeechAct.WARNING));
        assertEquals(PACDialogueEngine.Intent.WARNING,
                PACDialogueEngine.classifyIntent("I will attack you", SpeechAct.STATEMENT));
        assertEquals(PACDialogueEngine.Intent.OFFER,
                PACDialogueEngine.classifyIntent("держи", SpeechAct.OFFER));
    }

    @Test
    void warningsTakePriorityOverGreetingsInTheSameSentence() {
        assertEquals(PACDialogueEngine.Intent.WARNING,
                PACDialogueEngine.classifyIntent("hello, I will attack you", SpeechAct.WARNING));
        assertEquals(PACDialogueEngine.Intent.OFFER,
                PACDialogueEngine.classifyIntent("hi, take this", SpeechAct.OFFER));
    }

    @Test
    void inventoryAndSocialPromptsAreRecognised() {
        assertEquals(PACDialogueEngine.Intent.INVENTORY,
                PACDialogueEngine.classifyIntent("what is in your inventory?", SpeechAct.QUESTION));
        assertEquals(PACDialogueEngine.Intent.INVENTORY,
                PACDialogueEngine.classifyIntent("что у тебя в инвентаре", SpeechAct.STATEMENT));
        assertEquals(PACDialogueEngine.Intent.GREETING,
                PACDialogueEngine.classifyIntent("hi", SpeechAct.GREETING));
    }

    @Test
    void shortEnglishGreetingTokensDoNotMatchInsideOtherWords() {
        assertEquals(PACDialogueEngine.Intent.STATEMENT,
                PACDialogueEngine.classifyIntent("this is a stone", SpeechAct.STATEMENT));
    }
}
