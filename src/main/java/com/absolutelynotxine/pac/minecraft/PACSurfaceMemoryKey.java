package com.absolutelynotxine.pac.minecraft;

/**
 * Pure dimension-qualified key helpers for surface-memory entries.
 * Kept separate from the entity class so these rules can be tested without
 * initializing Minecraft entity and block registries.
 */
final class PACSurfaceMemoryKey {
    private PACSurfaceMemoryKey() {
    }

    static String resolveSavedDimension(String storedDimension, String currentDimension) {
        if (currentDimension == null || currentDimension.isBlank()) {
            throw new IllegalArgumentException("current surface-memory dimension must not be blank");
        }
        return storedDimension == null || storedDimension.isBlank()
                ? currentDimension.strip() : storedDimension.strip();
    }

    static String create(String dimensionId, long position) {
        if (dimensionId == null || dimensionId.isBlank()) {
            throw new IllegalArgumentException("surface memory dimension must not be blank");
        }
        return dimensionId.strip() + "|" + Long.toUnsignedString(position);
    }
}
