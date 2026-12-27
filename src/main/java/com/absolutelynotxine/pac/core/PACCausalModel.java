package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;

import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Small intervention-conditioned outcome model.
 *
 * The subject records outcomes after actions it actually issued, rather than
 * treating passive co-occurrence as proof that one event caused another.
 * Predictions are empirical and deliberately expose their confidence.
 */
public final class PACCausalModel {
    public static final int MAX_ENTRIES = 64;
    private static final double PRIOR_EFFECT = 0.0D;
    private static final double CONFIDENCE_PRIOR = 4.0D;
    private final Map<String, Entry> entries = new LinkedHashMap<>();

    public synchronized Prediction predict(String action, String context) {
        Entry entry = entries.get(key(action, context));
        if (entry == null) {
            return new Prediction(PRIOR_EFFECT, 0.0D, 0.0D, 0);
        }
        double confidence = entry.samples / (entry.samples + CONFIDENCE_PRIOR);
        return new Prediction(entry.meanEffect, confidence, entry.meanAbsoluteError, entry.samples);
    }

    /**
     * Adds one observed action/outcome pair. Effects are normalized to [-1, 1].
     * Returns the absolute error of the prediction made before the intervention.
     */
    public synchronized double observe(String action, String context,
                                        double predictedEffect, double observedEffect,
                                        long occurredAt) {
        String key = key(action, context);
        double prediction = clamp(predictedEffect);
        double observation = clamp(observedEffect);
        Entry previous = entries.get(key);
        int samples = previous == null ? 1 : previous.samples + 1;
        double previousMean = previous == null ? 0.0D : previous.meanEffect;
        double previousError = previous == null ? 0.0D : previous.meanAbsoluteError;
        double absoluteError = Math.abs(observation - prediction);
        double meanEffect = previousMean + (observation - previousMean) / samples;
        double meanAbsoluteError = previousError + (absoluteError - previousError) / samples;
        entries.put(key, new Entry(samples, meanEffect, meanAbsoluteError, occurredAt));
        trim();
        return absoluteError;
    }

    public synchronized int size() {
        return entries.size();
    }

    public synchronized CompoundTag save() {
        CompoundTag root = new CompoundTag();
        ListTag list = new ListTag();
        entries.forEach((key, entry) -> {
            CompoundTag item = new CompoundTag();
            item.putString("key", key);
            item.putInt("samples", entry.samples);
            item.putDouble("meanEffect", entry.meanEffect);
            item.putDouble("meanAbsoluteError", entry.meanAbsoluteError);
            item.putLong("lastObservedAt", entry.lastObservedAt);
            list.add(item);
        });
        root.put("entries", list);
        return root;
    }

    public static PACCausalModel load(CompoundTag root) {
        PACCausalModel model = new PACCausalModel();
        ListTag list = root.getList("entries", Tag.TAG_COMPOUND);
        for (int index = 0; index < list.size(); index++) {
            CompoundTag item = list.getCompound(index);
            String key = item.getString("key");
            int samples = item.getInt("samples");
            if (key.isBlank() || samples < 1) {
                continue;
            }
            model.entries.put(key, new Entry(
                    samples,
                    clamp(item.getDouble("meanEffect")),
                    Math.max(0.0D, item.getDouble("meanAbsoluteError")),
                    item.getLong("lastObservedAt")
            ));
            model.trim();
        }
        return model;
    }

    private void trim() {
        while (entries.size() > MAX_ENTRIES) {
            Iterator<String> iterator = entries.keySet().iterator();
            if (!iterator.hasNext()) return;
            iterator.next();
            iterator.remove();
        }
    }

    private static String key(String action, String context) {
        if (action == null || action.isBlank() || context == null || context.isBlank()) {
            throw new IllegalArgumentException("action and context must not be blank");
        }
        return action.strip() + "\u001f" + context.strip();
    }

    private static double clamp(double value) {
        if (!Double.isFinite(value)) return PRIOR_EFFECT;
        return Math.max(-1.0D, Math.min(1.0D, value));
    }

    private record Entry(int samples, double meanEffect,
                         double meanAbsoluteError, long lastObservedAt) {
    }

    public record Prediction(double expectedEffect, double confidence,
                             double meanAbsoluteError, int samples) {
    }
}
