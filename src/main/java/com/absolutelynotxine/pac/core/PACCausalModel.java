package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;

import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Intervention-conditioned outcome model with explicit no-action controls.
 *
 * Action outcomes are compared with control outcomes observed in the same
 * context. This reduces the mistake of treating every correlated improvement
 * as an effect of the action. It remains a bounded empirical model, not a
 * complete structural causal model.
 */
public final class PACCausalModel {
    public static final int MAX_ENTRIES = 64;
    private static final double PRIOR_EFFECT = 0.0D;
    private static final double CONFIDENCE_PRIOR = 4.0D;
    private static final String CONTROL_ACTION = "__pac_no_action__";
    private static final String SEPARATOR = "\u001f";

    private final Map<String, Entry> entries = new LinkedHashMap<>();

    public synchronized Prediction predict(String action, String context) {
        String actionKey = key(action, context);
        Entry actionEntry = entries.get(actionKey);
        Entry controlEntry = entries.get(controlKey(context));

        int actionSamples = actionEntry == null ? 0 : actionEntry.samples;
        int controlSamples = controlEntry == null ? 0 : controlEntry.samples;
        double controlMean = controlEntry == null ? PRIOR_EFFECT : controlEntry.meanEffect;

        // An unseen action starts at the observed no-action baseline, not at an
        // arbitrary zero that would make an already difficult context look harmful.
        double actionMean = actionEntry == null ? controlMean : actionEntry.meanEffect;
        double confidence = 0.0D;
        if (actionSamples > 0 && controlSamples > 0) {
            double actionConfidence = actionSamples / (actionSamples + CONFIDENCE_PRIOR);
            double controlConfidence = controlSamples / (controlSamples + CONFIDENCE_PRIOR);
            confidence = Math.min(actionConfidence, controlConfidence);
        }

        return new Prediction(
                clamp(actionMean - controlMean),
                confidence,
                actionEntry == null ? 0.0D : actionEntry.meanAbsoluteError,
                actionSamples,
                controlMean,
                controlSamples
        );
    }

    /**
     * Learns the outcome of an action after comparing it with the latest
     * control estimate for the same context.
     * Returns absolute error against the predicted net action effect.
     */
    public synchronized double observe(String action, String context,
                                        double predictedEffect, double observedActionOutcome,
                                        long occurredAt) {
        String actionKey = key(action, context);
        Entry control = entries.get(controlKey(context));
        double controlMean = control == null ? PRIOR_EFFECT : control.meanEffect;
        double observedNetEffect = clamp(clamp(observedActionOutcome) - controlMean);
        double absoluteError = Math.abs(observedNetEffect - clamp(predictedEffect));
        update(actionKey, clamp(observedActionOutcome), absoluteError, occurredAt);
        return absoluteError;
    }

    /**
     * Records a randomized no-action control trial in the same context.
     * The returned error measures how surprising the control outcome was.
     */
    public synchronized double observeControl(String context, double observedOutcome,
                                              long occurredAt) {
        String key = controlKey(context);
        Entry previous = entries.get(key);
        double prediction = previous == null ? PRIOR_EFFECT : previous.meanEffect;
        double observation = clamp(observedOutcome);
        double absoluteError = Math.abs(observation - prediction);
        update(key, observation, absoluteError, occurredAt);
        return absoluteError;
    }

    public synchronized double predictControlEffect(String context) {
        Entry control = entries.get(controlKey(context));
        return control == null ? PRIOR_EFFECT : control.meanEffect;
    }

    public synchronized int controlSamples(String context) {
        Entry control = entries.get(controlKey(context));
        return control == null ? 0 : control.samples;
    }

    /** Number of action/context pairs; control records are not counted as actions. */
    public synchronized int size() {
        return (int) entries.keySet().stream().filter(key -> !isControlKey(key)).count();
    }

    public synchronized int controlContextCount() {
        return (int) entries.keySet().stream().filter(PACCausalModel::isControlKey).count();
    }

    public synchronized CompoundTag save() {
        CompoundTag root = new CompoundTag();
        ListTag list = new ListTag();
        entries.forEach((key, entry) -> {
            CompoundTag item = new CompoundTag();
            item.putString("key", key);
            item.putBoolean("control", isControlKey(key));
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

    private void update(String key, double observation, double absoluteError, long occurredAt) {
        Entry previous = entries.get(key);
        int samples = previous == null ? 1 : previous.samples + 1;
        double previousMean = previous == null ? 0.0D : previous.meanEffect;
        double previousError = previous == null ? 0.0D : previous.meanAbsoluteError;
        double meanEffect = previousMean + (observation - previousMean) / samples;
        double meanAbsoluteError = previousError + (absoluteError - previousError) / samples;

        // Refresh insertion order so the bounded map evicts the least recently
        // updated context, not merely the oldest context ever discovered.
        entries.remove(key);
        entries.put(key, new Entry(samples, meanEffect, meanAbsoluteError, occurredAt));
        trim();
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
        return action.strip() + SEPARATOR + context.strip();
    }

    private static String controlKey(String context) {
        if (context == null || context.isBlank()) {
            throw new IllegalArgumentException("context must not be blank");
        }
        return CONTROL_ACTION + SEPARATOR + context.strip();
    }

    private static boolean isControlKey(String key) {
        return key.startsWith(CONTROL_ACTION + SEPARATOR);
    }

    private static double clamp(double value) {
        if (!Double.isFinite(value)) return PRIOR_EFFECT;
        return Math.max(-1.0D, Math.min(1.0D, value));
    }

    private record Entry(int samples, double meanEffect,
                         double meanAbsoluteError, long lastObservedAt) {
    }

    public record Prediction(double expectedEffect, double confidence,
                             double meanAbsoluteError, int samples,
                             double controlMeanEffect, int controlSamples) {
    }
}
