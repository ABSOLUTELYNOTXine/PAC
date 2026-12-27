package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACMindConversationMemoryTest {
    @Test
    void retrievesEarlierMessagesOnlyFromTheMatchingSpeakerAndPersistsThem() {
        UUID player = UUID.randomUUID();
        UUID otherPlayer = UUID.randomUUID();
        PACMind mind = new PACMind(UUID.randomUUID());

        mind.experience(new Experience(
                10L, Experience.Kind.COMMUNICATION,
                "STATEMENT from PlayerOne: I wanted to explore the cave.",
                player, Map.of("personal_relevance", 0.4D)
        ));
        mind.experience(new Experience(
                20L, Experience.Kind.COMMUNICATION,
                "STATEMENT from OtherPlayer: I found a village.",
                otherPlayer, Map.of("personal_relevance", 0.4D)
        ));
        mind.experience(new Experience(
                30L, Experience.Kind.COMMUNICATION,
                "QUESTION from PlayerOne: Do you remember me?",
                player, Map.of("personal_relevance", 0.4D)
        ));

        String recalled = mind.lastCommunicationFrom(player, "Do you remember me?");
        assertEquals("I wanted to explore the cave.", recalled);
        assertNull(mind.lastCommunicationFrom(UUID.randomUUID(), "Do you remember me?"));

        CompoundTag save = mind.save();
        PACMind restored = PACMind.load(save);
        assertEquals("I wanted to explore the cave.",
                restored.lastCommunicationFrom(player, "Do you remember me?"));
    }
}
