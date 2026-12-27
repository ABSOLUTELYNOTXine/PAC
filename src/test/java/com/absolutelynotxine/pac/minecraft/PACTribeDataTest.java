package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;

import java.util.HashSet;
import java.util.Set;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACTribeDataTest {
    @Test
    void initialTribeMembersReceiveDistinctStableNames() {
        PACTribeData tribe = new PACTribeData();
        Set<String> assigned = new HashSet<>();
        UUID[] members = new UUID[PACTribeData.INITIAL_TRIBE_SIZE];

        for (int index = 0; index < PACTribeData.INITIAL_TRIBE_SIZE; index++) {
            String name = tribe.nextDisplayName();
            assertNotNull(name);
            assertTrue(assigned.add(name), "Each initial subject must have a unique name");

            members[index] = UUID.randomUUID();
            assertTrue(tribe.addMember(members[index]));
            assertEquals(name, tribe.displayName(members[index]));
        }

        assertEquals(PACTribeData.INITIAL_TRIBE_SIZE, assigned.size());
        assertNull(tribe.nextDisplayName());

        PACTribeData restored = PACTribeData.load(tribe.save(new CompoundTag()));
        for (int index = 0; index < members.length; index++) {
            assertEquals(tribe.displayName(members[index]), restored.displayName(members[index]));
        }
    }

    @Test
    void unregisteredSubjectsDoNotReceiveAnotherMembersName() {
        PACTribeData tribe = new PACTribeData();
        assertNull(tribe.displayName(UUID.randomUUID()));
        assertNull(tribe.leaderId());
        assertEquals(-1, tribe.memberIndex(UUID.randomUUID()));
    }

    @Test
    void firstRegisteredMemberRemainsLeaderAndFormationSlotsPersist() {
        PACTribeData tribe = new PACTribeData();
        UUID ash = UUID.randomUUID();
        UUID flint = UUID.randomUUID();
        assertTrue(tribe.addMember(ash));
        assertTrue(tribe.addMember(flint));
        assertEquals(ash, tribe.leaderId());
        assertEquals(0, tribe.memberIndex(ash));
        assertEquals(1, tribe.memberIndex(flint));

        PACTribeData restored = PACTribeData.load(tribe.save(new CompoundTag()));
        assertEquals(ash, restored.leaderId());
        assertEquals(1, restored.memberIndex(flint));
    }
}
