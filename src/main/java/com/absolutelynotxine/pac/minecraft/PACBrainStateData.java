package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;

/**
 * Versioned, per-entity persistence for PACBrain recurrent and associative state.
 *
 * The inference coordinator schedules model steps and commits validated outputs
 * here. This class owns defensive snapshots, schema validation and NBT storage;
 * it does not select Minecraft movement or interaction actions.
 */
public final class PACBrainStateData {
    public static final int STATE_SCHEMA_VERSION = 1;
    public static final int OBSERVATION_SCHEMA_VERSION = 2;
    public static final int HIDDEN_SIZE = 128;
    public static final int MEMORY_SLOTS = 32;
    private static final int MEMORY_VALUES = HIDDEN_SIZE * MEMORY_SLOTS;

    private float[] selfState = new float[HIDDEN_SIZE];
    private float[] worldState = new float[HIDDEN_SIZE];
    private float[] recurrentState = new float[HIDDEN_SIZE];
    private float[] memoryKeys = new float[MEMORY_VALUES];
    private float[] memoryValues = new float[MEMORY_VALUES];
    private byte[] memoryValid = new byte[MEMORY_SLOTS];
    private int memoryCursor;
    private boolean initialized;
    private float attentionSalience;
    private float[] workspaceWeights = new float[4];
    private boolean diagnosticsAvailable;

    public synchronized boolean isInitialized() {
        return initialized;
    }

    public synchronized int memoryCursor() {
        return memoryCursor;
    }

    public synchronized int occupiedMemorySlots() {
        int occupied = 0;
        for (byte value : memoryValid) {
            if (value == 1) occupied++;
        }
        return occupied;
    }

    public synchronized boolean hasDiagnostics() {
        return diagnosticsAvailable;
    }

    public synchronized float attentionSalience() {
        return attentionSalience;
    }

    public synchronized float[] workspaceWeights() {
        return workspaceWeights.clone();
    }

    public synchronized float[] selfState() {
        return selfState.clone();
    }

    public synchronized float[] worldState() {
        return worldState.clone();
    }

    public synchronized float[] recurrentState() {
        return recurrentState.clone();
    }

    public synchronized float[] memoryKeys() {
        return memoryKeys.clone();
    }

    public synchronized float[] memoryValues() {
        return memoryValues.clone();
    }

    public synchronized byte[] memoryValid() {
        return memoryValid.clone();
    }

    /** Takes one atomic, defensive snapshot for asynchronous model inference. */
    public synchronized Snapshot snapshot() {
        return new Snapshot(
                selfState, worldState, recurrentState,
                memoryKeys, memoryValues, memoryValid, memoryCursor, initialized
        );
    }

    /**
     * Replaces the state returned by one successful ONNX inference step.
     * All tensors use batch size one and row-major [memorySlot, hidden] layout.
     */
    public synchronized void replace(
            float[] nextSelfState,
            float[] nextWorldState,
            float[] nextRecurrentState,
            float[] nextMemoryKeys,
            float[] nextMemoryValues,
            byte[] nextMemoryValid,
            int nextMemoryCursor
    ) {
        requireLength("selfState", nextSelfState, HIDDEN_SIZE);
        requireLength("worldState", nextWorldState, HIDDEN_SIZE);
        requireLength("recurrentState", nextRecurrentState, HIDDEN_SIZE);
        requireLength("memoryKeys", nextMemoryKeys, MEMORY_VALUES);
        requireLength("memoryValues", nextMemoryValues, MEMORY_VALUES);
        requireLength("memoryValid", nextMemoryValid, MEMORY_SLOTS);
        requireFinite("selfState", nextSelfState);
        requireFinite("worldState", nextWorldState);
        requireFinite("recurrentState", nextRecurrentState);
        requireFinite("memoryKeys", nextMemoryKeys);
        requireFinite("memoryValues", nextMemoryValues);
        requireMask(nextMemoryValid);
        if (nextMemoryCursor < 0 || nextMemoryCursor >= MEMORY_SLOTS) {
            throw new IllegalArgumentException("memory cursor is outside the ring");
        }

        selfState = nextSelfState.clone();
        worldState = nextWorldState.clone();
        recurrentState = nextRecurrentState.clone();
        memoryKeys = nextMemoryKeys.clone();
        memoryValues = nextMemoryValues.clone();
        memoryValid = nextMemoryValid.clone();
        memoryCursor = nextMemoryCursor;
        initialized = true;
        // A plain state replacement has no matching output diagnostics.
        attentionSalience = 0.0F;
        workspaceWeights = new float[4];
        diagnosticsAvailable = false;
    }

    /**
     * Commits a successful inference step and its diagnostics atomically.
     * Workspace order is self, vision, reticle, feedback.
     */
    public synchronized void commitInference(
            float[] nextSelfState,
            float[] nextWorldState,
            float[] nextRecurrentState,
            float[] nextMemoryKeys,
            float[] nextMemoryValues,
            byte[] nextMemoryValid,
            int nextMemoryCursor,
            float nextAttentionSalience,
            float[] nextWorkspaceWeights
    ) {
        validateDiagnostics(nextAttentionSalience, nextWorkspaceWeights);
        replace(nextSelfState, nextWorldState, nextRecurrentState,
                nextMemoryKeys, nextMemoryValues, nextMemoryValid, nextMemoryCursor);
        attentionSalience = nextAttentionSalience;
        workspaceWeights = nextWorkspaceWeights.clone();
        diagnosticsAvailable = true;
    }

    public synchronized CompoundTag save() {
        CompoundTag tag = new CompoundTag();
        tag.putInt("state_schema_version", STATE_SCHEMA_VERSION);
        tag.putInt("observation_schema_version", OBSERVATION_SCHEMA_VERSION);
        tag.putInt("hidden_size", HIDDEN_SIZE);
        tag.putInt("memory_slots", MEMORY_SLOTS);
        tag.putBoolean("initialized", initialized);
        if (initialized) {
            tag.putIntArray("self_state", toIntBits(selfState));
            tag.putIntArray("world_state", toIntBits(worldState));
            tag.putIntArray("recurrent_state", toIntBits(recurrentState));
            tag.putIntArray("memory_keys", toIntBits(memoryKeys));
            tag.putIntArray("memory_values", toIntBits(memoryValues));
            tag.putByteArray("memory_valid", memoryValid);
            tag.putInt("memory_cursor", memoryCursor);
            tag.putBoolean("diagnostics_available", diagnosticsAvailable);
            if (diagnosticsAvailable) {
                tag.putInt("attention_salience_bits",
                        Float.floatToRawIntBits(attentionSalience));
                tag.putIntArray("workspace_weights_bits", toIntBits(workspaceWeights));
            }
        }
        return tag;
    }

    /**
     * Loads only a complete, finite state matching the exported model contract.
     * Invalid or older state is discarded rather than partially restored.
     *
     * @return true when an empty or compatible state was loaded
     */
    public synchronized boolean load(CompoundTag tag) {
        reset();
        if (tag == null
                || tag.getInt("state_schema_version") != STATE_SCHEMA_VERSION
                || tag.getInt("observation_schema_version") != OBSERVATION_SCHEMA_VERSION
                || tag.getInt("hidden_size") != HIDDEN_SIZE
                || tag.getInt("memory_slots") != MEMORY_SLOTS) {
            return false;
        }
        if (!tag.getBoolean("initialized")) {
            return true;
        }

        float[] loadedSelf = fromIntBits(tag.getIntArray("self_state"));
        float[] loadedWorld = fromIntBits(tag.getIntArray("world_state"));
        float[] loadedRecurrent = fromIntBits(tag.getIntArray("recurrent_state"));
        float[] loadedKeys = fromIntBits(tag.getIntArray("memory_keys"));
        float[] loadedValues = fromIntBits(tag.getIntArray("memory_values"));
        byte[] loadedValid = tag.getByteArray("memory_valid");
        int loadedCursor = tag.getInt("memory_cursor");

        if (!hasLength(loadedSelf, HIDDEN_SIZE)
                || !hasLength(loadedWorld, HIDDEN_SIZE)
                || !hasLength(loadedRecurrent, HIDDEN_SIZE)
                || !hasLength(loadedKeys, MEMORY_VALUES)
                || !hasLength(loadedValues, MEMORY_VALUES)
                || !hasLength(loadedValid, MEMORY_SLOTS)
                || !areFinite(loadedSelf)
                || !areFinite(loadedWorld)
                || !areFinite(loadedRecurrent)
                || !areFinite(loadedKeys)
                || !areFinite(loadedValues)
                || !isValidMask(loadedValid)
                || loadedCursor < 0 || loadedCursor >= MEMORY_SLOTS) {
            return false;
        }

        selfState = loadedSelf;
        worldState = loadedWorld;
        recurrentState = loadedRecurrent;
        memoryKeys = loadedKeys;
        memoryValues = loadedValues;
        memoryValid = loadedValid;
        memoryCursor = loadedCursor;
        initialized = true;

        // Diagnostics were added after state schema v1 and are optional for
        // older saves. Corrupt diagnostics never discard valid recurrent state.
        if (tag.getBoolean("diagnostics_available")) {
            float loadedSalience = Float.intBitsToFloat(tag.getInt("attention_salience_bits"));
            float[] loadedWorkspace = fromIntBits(tag.getIntArray("workspace_weights_bits"));
            if (isValidDiagnostics(loadedSalience, loadedWorkspace)) {
                attentionSalience = loadedSalience;
                workspaceWeights = loadedWorkspace;
                diagnosticsAvailable = true;
            }
        }
        return true;
    }



    public static final class Snapshot {
        private final float[] selfState;
        private final float[] worldState;
        private final float[] recurrentState;
        private final float[] memoryKeys;
        private final float[] memoryValues;
        private final byte[] memoryValid;
        private final int memoryCursor;
        private final boolean initialized;

        private Snapshot(float[] selfState, float[] worldState, float[] recurrentState,
                         float[] memoryKeys, float[] memoryValues, byte[] memoryValid,
                         int memoryCursor, boolean initialized) {
            this.selfState = selfState.clone();
            this.worldState = worldState.clone();
            this.recurrentState = recurrentState.clone();
            this.memoryKeys = memoryKeys.clone();
            this.memoryValues = memoryValues.clone();
            this.memoryValid = memoryValid.clone();
            this.memoryCursor = memoryCursor;
            this.initialized = initialized;
        }

        public float[] selfState() { return selfState.clone(); }
        public float[] worldState() { return worldState.clone(); }
        public float[] recurrentState() { return recurrentState.clone(); }
        public float[] memoryKeys() { return memoryKeys.clone(); }
        public float[] memoryValues() { return memoryValues.clone(); }
        public byte[] memoryValid() { return memoryValid.clone(); }
        public int memoryCursor() { return memoryCursor; }
        public boolean initialized() { return initialized; }
    }

    private static int[] toIntBits(float[] values) {
        int[] encoded = new int[values.length];
        for (int index = 0; index < values.length; index++) {
            encoded[index] = Float.floatToRawIntBits(values[index]);
        }
        return encoded;
    }

    private static float[] fromIntBits(int[] encoded) {
        if (encoded == null) return null;
        float[] decoded = new float[encoded.length];
        for (int index = 0; index < encoded.length; index++) {
            decoded[index] = Float.intBitsToFloat(encoded[index]);
        }
        return decoded;
    }

    private void reset() {
        selfState = new float[HIDDEN_SIZE];
        worldState = new float[HIDDEN_SIZE];
        recurrentState = new float[HIDDEN_SIZE];
        memoryKeys = new float[MEMORY_VALUES];
        memoryValues = new float[MEMORY_VALUES];
        memoryValid = new byte[MEMORY_SLOTS];
        memoryCursor = 0;
        initialized = false;
        attentionSalience = 0.0F;
        workspaceWeights = new float[4];
        diagnosticsAvailable = false;
    }

    private static void validateDiagnostics(float salience, float[] workspace) {
        if (!isValidDiagnostics(salience, workspace)) {
            throw new IllegalArgumentException(
                    "PACBrain diagnostics must be finite salience and four normalized workspace weights");
        }
    }

    private static boolean isValidDiagnostics(float salience, float[] workspace) {
        if (!Float.isFinite(salience) || salience < 0.0F || salience > 1.0F
                || workspace == null || workspace.length != 4) {
            return false;
        }
        float sum = 0.0F;
        for (float weight : workspace) {
            if (!Float.isFinite(weight) || weight < 0.0F || weight > 1.0F) return false;
            sum += weight;
        }
        return sum >= 0.95F && sum <= 1.05F;
    }

    private static void requireLength(String name, float[] values, int expected) {
        if (!hasLength(values, expected)) {
            throw new IllegalArgumentException(name + " must contain " + expected + " values");
        }
    }

    private static void requireLength(String name, byte[] values, int expected) {
        if (!hasLength(values, expected)) {
            throw new IllegalArgumentException(name + " must contain " + expected + " values");
        }
    }

    private static boolean hasLength(float[] values, int expected) {
        return values != null && values.length == expected;
    }

    private static boolean hasLength(byte[] values, int expected) {
        return values != null && values.length == expected;
    }

    private static void requireFinite(String name, float[] values) {
        if (!areFinite(values)) {
            throw new IllegalArgumentException(name + " must contain only finite values");
        }
    }

    private static boolean areFinite(float[] values) {
        if (values == null) return false;
        for (float value : values) {
            if (!Float.isFinite(value)) return false;
        }
        return true;
    }

    private static void requireMask(byte[] values) {
        if (!isValidMask(values)) {
            throw new IllegalArgumentException("memoryValid entries must be zero or one");
        }
    }

    private static boolean isValidMask(byte[] values) {
        if (values == null) return false;
        for (byte value : values) {
            if (value != 0 && value != 1) return false;
        }
        return true;
    }
}
