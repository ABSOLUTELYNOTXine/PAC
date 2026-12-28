package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertTrue;

final class PACMenuRegistrationContractTest {
    @Test
    void menuDeferredRegisterMustBeAttachedToForgeModEventBus() throws Exception {
        String source = Files.readString(Path.of("src/main/java/com/absolutelynotxine/pac/PACMod.java"));
        assertTrue(source.contains("PACMenus.MENUS.register(modBus)"),
                "PACMenus must register its DeferredRegister before client screen lookup.");
    }
}
