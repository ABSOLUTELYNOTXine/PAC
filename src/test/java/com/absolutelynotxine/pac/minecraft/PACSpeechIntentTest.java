package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACSpeechIntentTest {
    @Test
    void threatsAreStoredAsWarnings() {
        assertEquals(SpeechAct.WARNING,
                PACSpeechNetwork.classifyPlayerUtterance("сейчас я тебя убью"));
        assertEquals(SpeechAct.WARNING,
                PACSpeechNetwork.classifyPlayerUtterance("сейчас я на тебя нападу"));
        assertEquals(SpeechAct.WARNING,
                PACSpeechNetwork.classifyPlayerUtterance("I will attack you"));
        assertEquals(SpeechAct.WARNING,
                PACSpeechNetwork.classifyPlayerUtterance("I am going to attack you"));
    }

    @Test
    void offeredItemsAndGreetingsHaveTheirOwnSpeechActs() {
        assertEquals(SpeechAct.OFFER, PACSpeechNetwork.classifyPlayerUtterance("держи"));
        assertEquals(SpeechAct.OFFER, PACSpeechNetwork.classifyPlayerUtterance("take this"));
        assertEquals(SpeechAct.OFFER, PACSpeechNetwork.classifyPlayerUtterance("this is for you"));
        assertEquals(SpeechAct.REQUEST, PACSpeechNetwork.classifyPlayerUtterance("come here ash"));
        assertEquals(SpeechAct.REQUEST, PACSpeechNetwork.classifyPlayerUtterance("подойди"));
        assertEquals(SpeechAct.GREETING, PACSpeechNetwork.classifyPlayerUtterance("привет"));
        assertEquals(SpeechAct.GREETING, PACSpeechNetwork.classifyPlayerUtterance("hi"));
        assertEquals(SpeechAct.QUESTION, PACSpeechNetwork.classifyPlayerUtterance("куда ты идёшь?"));
        assertEquals(SpeechAct.STATEMENT, PACSpeechNetwork.classifyPlayerUtterance("камень"));
    }

    @Test
    void shortEnglishGreetingWordsDoNotMatchInsideOtherWords() {
        assertEquals(SpeechAct.STATEMENT,
                PACSpeechNetwork.classifyPlayerUtterance("this is a stone"));
        assertEquals(SpeechAct.STATEMENT,
                PACSpeechNetwork.classifyPlayerUtterance("the history is incomplete"));
    }
}
