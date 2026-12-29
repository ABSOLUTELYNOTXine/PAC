package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;

import java.util.Arrays;

/**
 * Private recurrent language context for one PAC subject.
 *
 * The shared model contains only common initial weights. This hidden state is
 * saved inside that subject's entity NBT and is never shared with tribe members.
 */
public final class PACLanguageStateData {
    private static final int SCHEMA_VERSION = 1;
    private static final int MAX_LAYERS = 4;
    private static final int MAX_HIDDEN = 1024;
    private static final int MAX_STATE_VALUES = MAX_LAYERS * MAX_HIDDEN;

    private int layers;
    private int hiddenSize;
    private float[][] state;

    /** Returns a defensive [layers][1][hidden] snapshot, or null if not initialized. */
    public synchronized float[][][] snapshot() {
        if (!isValid()) return null;
        float[][][] copy = new float[layers][1][hiddenSize];
        for (int layer = 0; layer < layers; layer++) {
            System.arraycopy(state[layer], 0, copy[layer][0], 0, hiddenSize);
        }
        return copy;
    }

    /** Accepts only finite state with dimensions matching the loaded PAC model. */
    public synchronized boolean update(float[][][] recurrentState) {
        if (recurrentState == null || recurrentState.length < 1
                || recurrentState.length > MAX_LAYERS
                || recurrentState[0] == null || recurrentState[0].length != 1
                || recurrentState[0][0] == null) {
            return false;
        }
        int expectedHidden = recurrentState[0][0].length;
        if (expectedHidden < 32 || expectedHidden > MAX_HIDDEN) return false;

        float[][] replacement = new float[recurrentState.length][expectedHidden];
        for (int layer = 0; layer < recurrentState.length; layer++) {
            if (recurrentState[layer] == null || recurrentState[layer].length != 1
                    || recurrentState[layer][0] == null
                    || recurrentState[layer][0].length != expectedHidden) {
                return false;
            }
            for (int index = 0; index < expectedHidden; index++) {
                float value = recurrentState[layer][0][index];
                if (!Float.isFinite(value)) return false;
                replacement[layer][index] = value;
            }
        }
        layers = replacement.length;
        hiddenSize = expectedHidden;
        state = replacement;
        return true;
    }

    /** Incompatible prior state is discarded as a whole, never partially reused. */
    public synchronized void save(CompoundTag tag) {
        if (tag == null) return;
        if (!isValid()) {
            tag.remove("pac_language_state");
            return;
        }
        CompoundTag saved = new CompoundTag();
        saved.putInt("schema", SCHEMA_VERSION);
        saved.putInt("layers", layers);
        saved.putInt("hidden", hiddenSize);
        int[] bits = new int[layers * hiddenSize];
        int cursor = 0;
        for (int layer = 0; layer < layers; layer++) {
            for (int index = 0; index < hiddenSize; index++) {
                bits[cursor++] = Float.floatToRawIntBits(state[layer][index]);
            }
        }
        saved.putIntArray("state", bits);
        tag.put("pac_language_state", saved);
    }

    public synchronized void load(CompoundTag tag) {
        reset();
        if (tag == null || tag.getInt("schema") != SCHEMA_VERSION) return;
        int loadedLayers = tag.getInt("layers");
        int loadedHidden = tag.getInt("hidden");
        if (loadedLayers < 1 || loadedLayers > MAX_LAYERS
                || loadedHidden < 32 || loadedHidden > MAX_HIDDEN
                || (long) loadedLayers * loadedHidden > MAX_STATE_VALUES) {
            return;
        }
        int[] bits = tag.getIntArray("state");
        if (bits.length != loadedLayers * loadedHidden) return;

        float[][] replacement = new float[loadedLayers][loadedHidden];
        int cursor = 0;
        for (int layer = 0; layer < loadedLayers; layer++) {
            for (int index = 0; index < loadedHidden; index++) {
                float value = Float.intBitsToFloat(bits[cursor++]);
                if (!Float.isFinite(value)) {
                    reset();
                    return;
                }
                replacement[layer][index] = value;
            }
        }
        layers = loadedLayers;
        hiddenSize = loadedHidden;
        state = replacement;
    }

    public synchronized void reset() {
        layers = 0;
        hiddenSize = 0;
        state = null;
    }

    public synchronized boolean isInitialized() {
        return isValid();
    }

    private boolean isValid() {
        if (state == null || layers < 1 || layers > MAX_LAYERS
                || hiddenSize < 32 || hiddenSize > MAX_HIDDEN
                || state.length != layers) return false;
        for (float[] layer : state) {
            if (layer == null || layer.length != hiddenSize) return false;
            for (float value : layer) if (!Float.isFinite(value)) return false;
        }
        return true;
    }
}
