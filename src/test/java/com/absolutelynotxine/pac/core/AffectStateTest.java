package com.absolutelynotxine.pac.core;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class AffectStateTest {
    @Test
    void significantLossPersistsInsteadOfSwitchingToAMode() {
        AffectState afterLoss = AffectState.neutral().afterSocialLoss(1.0, 1.0, 1.0);
        AffectState later = afterLoss.advance(60.0);
        assertTrue(afterLoss.griefLoad() > 0.5);
        assertTrue(later.griefLoad() > 0.0);
        assertTrue(later.griefLoad() < afterLoss.griefLoad());
        assertTrue(later.valence() < 0.0);
    }

    @Test
    void weakRelationshipProducesSmallerLossSignal() {
        AffectState closeLoss = AffectState.neutral().afterSocialLoss(1.0, 1.0, 1.0);
        AffectState distantLoss = AffectState.neutral().afterSocialLoss(0.0, 0.1, 0.0);
        assertTrue(closeLoss.griefLoad() > distantLoss.griefLoad());
    }

    @Test
    void supportiveContactDoesNotEraseGrief() {
        AffectState afterLoss = AffectState.neutral().afterSocialLoss(0.9, 0.9, 0.8);
        AffectState supported = afterLoss.afterSupportiveContact(1.0);
        assertTrue(supported.socialBelonging() > afterLoss.socialBelonging());
        assertTrue(supported.griefLoad() > 0.0);
        assertTrue(supported.griefLoad() < afterLoss.griefLoad());
    }

    @Test
    void prolongedIsolationGraduallyReducesSocialBelonging() {
        AffectState isolated = AffectState.neutral().advance(21_600.0);
        assertEquals(0.25, isolated.socialBelonging(), 1.0e-9);
        assertTrue(isolated.socialBelonging() < AffectState.neutral().socialBelonging());
    }
}
