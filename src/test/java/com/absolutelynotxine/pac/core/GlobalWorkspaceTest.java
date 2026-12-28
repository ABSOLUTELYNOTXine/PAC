package com.absolutelynotxine.pac.core;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class GlobalWorkspaceTest {
    @Test
    void salientContentsCompeteForLimitedWorkspace() {
        GlobalWorkspace workspace = new GlobalWorkspace(2);
        workspace.admit("faint_distant_sound", Experience.Kind.PERCEPTION, 0.2, 1);
        workspace.admit("unknown_large_creature", Experience.Kind.THREAT, 0.95, 2);
        workspace.admit("old_routine", Experience.Kind.ACTION_OUTCOME, 0.1, 3);
        assertEquals(2, workspace.snapshot().size());
        assertEquals("unknown_large_creature", workspace.snapshot().get(0).concept());
    }

    @Test
    void workspaceContentDecaysWithoutExplicitClear() {
        GlobalWorkspace workspace = new GlobalWorkspace();
        workspace.admit("new_material", Experience.Kind.DISCOVERY, 0.9, 1);
        workspace.advance(120.0);
        assertTrue(workspace.snapshot().isEmpty());
    }
}
