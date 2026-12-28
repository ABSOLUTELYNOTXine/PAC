package com.absolutelynotxine.pac.minecraft;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import net.minecraftforge.fml.loading.FMLPaths;

import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Shared ONNX Runtime service for PACBrain.
 *
 * PACBrainInferenceCoordinator captures immutable sensory/action arrays and
 * each subject's private recurrent state on the server thread. Native inference
 * runs on one bounded worker. Results return to the server thread and commit
 * only to the originating live subject UUID.
 *
 * Recurrent state is updated continuously while a model is loaded. The model
 * does not currently select or apply movement/actions; the Java behavior
 * controller remains the sole owner of the embodied motor system.
 */
public final class PACBrainOnnxRuntime {
    public static final int OBSERVATION_SIZE = 128;
    public static final int ACTION_SIZE = 12;
    private static final int MAX_PENDING_SUBJECTS = 32;

    private static final Set<String> REQUIRED_INPUTS = Set.of(
            "observation", "action", "self_state", "world_state",
            "recurrent_state", "memory_keys", "memory_values",
            "memory_valid", "memory_cursor"
    );
    private static final Set<String> REQUIRED_OUTPUTS = Set.of(
            "predicted_observation", "predicted_log_variance", "attention_salience",
            "workspace_weights", "modality_surprise", "next_self_state",
            "next_world_state", "next_recurrent_state", "next_memory_keys",
            "next_memory_values", "next_memory_valid", "next_memory_cursor"
    );

    private static final class Holder {
        private static final PACBrainOnnxRuntime INSTANCE = new PACBrainOnnxRuntime();
    }

    private final ThreadPoolExecutor worker;
    private final AtomicBoolean loadPending = new AtomicBoolean(false);
    private final AtomicBoolean unloadPending = new AtomicBoolean(false);
    private final AtomicLong completedInferenceSteps = new AtomicLong();
    private final AtomicLong lastInferenceNanos = new AtomicLong();
    private final AtomicLong skippedInferenceTicks = new AtomicLong();
    private final Set<UUID> subjectsInFlight = ConcurrentHashMap.newKeySet();

    private volatile OrtEnvironment environment;
    private volatile OrtSession session;
    private volatile OrtSession.SessionOptions sessionOptions;
    private volatile Path loadedModelPath;
    private volatile String lastFailure;
    private volatile boolean closed;

    private PACBrainOnnxRuntime() {
        ThreadFactory factory = task -> {
            Thread thread = new Thread(task, "PACBrain-ONNX");
            thread.setDaemon(true);
            return thread;
        };
        worker = new ThreadPoolExecutor(
                1, 1, 0L, TimeUnit.MILLISECONDS,
                new ArrayBlockingQueue<>(MAX_PENDING_SUBJECTS),
                factory,
                new ThreadPoolExecutor.AbortPolicy()
        );
    }

    public static PACBrainOnnxRuntime getInstance() {
        return Holder.INSTANCE;
    }

    /** Default external model path; the model itself is not embedded in the mod jar. */
    public static Path defaultModelPath() {
        return FMLPaths.CONFIGDIR.get().resolve("pac").resolve("pac_brain_step.onnx");
    }

    public String statusLine() {
        if (closed) return "PACBrain runtime is shut down.";
        if (loadPending.get()) return "PACBrain runtime is loading a model; inference scheduling is paused.";
        if (unloadPending.get()) return "PACBrain runtime is unloading the native session; inference scheduling is paused.";
        if (session != null) {
            return "PACBrain ONNX ready: " + loadedModelPath
                    + " | CPU | schema v2 | completed steps: " + completedInferenceSteps.get()
                    + " | last step: " + (lastInferenceNanos.get() / 1_000_000.0D) + " ms"
                    + " | in-flight: " + subjectsInFlight.size()
                    + " | queued: " + worker.getQueue().size()
                    + " | skipped ticks: " + skippedInferenceTicks.get()
                    + " | automatic per-subject inference active; Java still controls movement.";
        }
        if (lastFailure != null) return "PACBrain runtime unavailable: " + lastFailure;
        return "PACBrain model not loaded. Expected: " + defaultModelPath()
                + " | inference is not yet connected to entity decisions.";
    }

    public boolean isLoaded() {
        return session != null && !closed
                && !loadPending.get() && !unloadPending.get();
    }

    public boolean isSubjectInFlight(UUID subjectId) {
        return subjectId != null && subjectsInFlight.contains(subjectId);
    }

    /** Records a server tick skipped because this subject's previous step is still active. */
    public void recordSkippedInferenceTick() {
        skippedInferenceTicks.incrementAndGet();
    }

    public CompletableFuture<String> loadConfiguredModelAsync() {
        return loadAsync(defaultModelPath());
    }

    public CompletableFuture<String> loadAsync(Path modelPath) {
        if (modelPath == null) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("model path must not be null"));
        }
        if (closed) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("PACBrain runtime is shut down"));
        }
        if (unloadPending.get()) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("PACBrain runtime is currently unloading"));
        }
        if (!loadPending.compareAndSet(false, true)) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("a PACBrain model load is already pending"));
        }

        CompletableFuture<String> future = enqueue(() -> loadBlocking(modelPath));
        future.whenComplete((ignored, failure) -> {
            loadPending.set(false);
            if (failure != null) {
                lastFailure = rootMessage(failure);
            }
        });
        return future;
    }

    /**
     * Queues one recurrent inference step for a subject. At most one request per
     * UUID may be queued/running, preventing two outputs from racing to replace
     * the same private memory state.
     */
    public CompletableFuture<StepResult> runStepAsync(
            UUID subjectId,
            float[] observation,
            float[] action,
            PACBrainStateData.Snapshot state
    ) {
        if (subjectId == null || state == null) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("subject UUID and brain state are required"));
        }
        if (!isLoaded()) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("PACBrain ONNX model is not loaded"));
        }

        final float[] observationCopy = copyFinite(
                "observation", observation, OBSERVATION_SIZE);
        final float[] actionCopy = copyFinite("action", action, ACTION_SIZE);
        // Snapshot is immutable and already owns defensive copies of every tensor.
        final PACBrainStateData.Snapshot stateCopy = state;

        if (!subjectsInFlight.add(subjectId)) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("a PACBrain inference step is already pending for " + subjectId));
        }

        CompletableFuture<StepResult> future = enqueue(
                () -> runStepBlocking(subjectId, observationCopy, actionCopy, stateCopy));
        future.whenComplete((result, failure) -> {
            // A successful result retains the per-subject gate until its state is
            // committed (or discarded) on the Minecraft server thread.
            if (failure != null) subjectsInFlight.remove(subjectId);
        });
        return future;
    }

    /** Unloads the current native session while keeping the worker reusable. */
    public CompletableFuture<String> unloadAsync() {
        if (closed) {
            return CompletableFuture.completedFuture("PACBrain runtime is shut down.");
        }
        if (!unloadPending.compareAndSet(false, true)) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("a PACBrain unload is already pending"));
        }
        CompletableFuture<String> future = enqueue(() -> {
            closeLoadedSession();
            lastFailure = null;
            return "PACBrain ONNX model unloaded.";
        });
        future.whenComplete((ignored, failure) -> unloadPending.set(false));
        return future;
    }

    /**
     * Stops the worker and closes native resources. Intended for process shutdown,
     * not ordinary world changes.
     */
    public void shutdown() {
        if (closed) return;
        closed = true;
        try {
            worker.execute(() -> {
                closeLoadedSession();
                worker.shutdown();
            });
        } catch (RejectedExecutionException rejected) {
            // The bounded queue is already full; interrupt queued work and stop
            // at process shutdown rather than leaking new requests indefinitely.
            worker.shutdownNow();
        }
    }

    private String loadBlocking(Path modelPath) throws Exception {
        Path absolutePath = modelPath.toAbsolutePath().normalize();
        if (!Files.isRegularFile(absolutePath)) {
            throw new IllegalStateException("ONNX model file does not exist: " + absolutePath);
        }

        OrtEnvironment env = environment;
        if (env == null) {
            env = OrtEnvironment.getEnvironment();
            environment = env;
        }

        OrtSession.SessionOptions candidateOptions = new OrtSession.SessionOptions();
        OrtSession candidateSession = null;
        boolean committed = false;
        try {
            // Keep ORT from creating a large native thread pool on the Minecraft client.
            candidateOptions.setIntraOpNumThreads(1);
            candidateOptions.setInterOpNumThreads(1);
            candidateOptions.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.EXTENDED_OPT);
            candidateSession = env.createSession(absolutePath.toString(), candidateOptions);

            if (!candidateSession.getInputNames().containsAll(REQUIRED_INPUTS)) {
                throw new IllegalStateException(
                        "ONNX inputs do not match PACBrain schema v2: " + candidateSession.getInputNames());
            }
            if (!candidateSession.getOutputNames().containsAll(REQUIRED_OUTPUTS)) {
                throw new IllegalStateException(
                        "ONNX outputs do not match the PACBrain step contract: "
                                + candidateSession.getOutputNames());
            }
            validateModelContract(candidateSession);

            OrtSession previousSession = session;
            OrtSession.SessionOptions previousOptions = sessionOptions;
            session = candidateSession;
            sessionOptions = candidateOptions;
            loadedModelPath = absolutePath;
            lastFailure = null;
            completedInferenceSteps.set(0L);
            lastInferenceNanos.set(0L);
            skippedInferenceTicks.set(0L);
            committed = true;

            closeQuietly(previousSession);
            closeQuietly(previousOptions);
            return "PACBrain ONNX model loaded: " + absolutePath
                    + " | continuous per-subject recurrent inference is active; Java still controls movement.";
        } finally {
            if (!committed) {
                closeQuietly(candidateSession);
                closeQuietly(candidateOptions);
            }
        }
    }


    private static void validateModelContract(OrtSession candidateSession) throws OrtException {
        Map<String, String> metadata = candidateSession.getMetadata().getCustomMetadata();
        requireMetadata(metadata, "pac.model_family", "PACBrain");
        requireMetadata(metadata, "pac.inference_contract_version", "1");
        requireMetadata(metadata, "pac.observation_schema_version",
                Integer.toString(PACBrainStateData.OBSERVATION_SCHEMA_VERSION));
        requireMetadata(metadata, "pac.observation_size", Integer.toString(OBSERVATION_SIZE));
        requireMetadata(metadata, "pac.action_size", Integer.toString(ACTION_SIZE));
        requireMetadata(metadata, "pac.hidden_size", Integer.toString(PACBrainStateData.HIDDEN_SIZE));
        requireMetadata(metadata, "pac.memory_slots", Integer.toString(PACBrainStateData.MEMORY_SLOTS));

        Map<String, NodeInfo> inputs = candidateSession.getInputInfo();
        Map<String, NodeInfo> outputs = candidateSession.getOutputInfo();

        requireTensor(inputs, "observation", OnnxJavaType.FLOAT, 1, OBSERVATION_SIZE);
        requireTensor(inputs, "action", OnnxJavaType.FLOAT, 1, ACTION_SIZE);
        requireTensor(inputs, "self_state", OnnxJavaType.FLOAT, 1, PACBrainStateData.HIDDEN_SIZE);
        requireTensor(inputs, "world_state", OnnxJavaType.FLOAT, 1, PACBrainStateData.HIDDEN_SIZE);
        requireTensor(inputs, "recurrent_state", OnnxJavaType.FLOAT, 1, PACBrainStateData.HIDDEN_SIZE);
        requireTensor(inputs, "memory_keys", OnnxJavaType.FLOAT, 1,
                PACBrainStateData.MEMORY_SLOTS, PACBrainStateData.HIDDEN_SIZE);
        requireTensor(inputs, "memory_values", OnnxJavaType.FLOAT, 1,
                PACBrainStateData.MEMORY_SLOTS, PACBrainStateData.HIDDEN_SIZE);
        requireTensor(inputs, "memory_valid", OnnxJavaType.BOOL, 1,
                PACBrainStateData.MEMORY_SLOTS);
        requireTensor(inputs, "memory_cursor", OnnxJavaType.INT64, 1);

        requireTensor(outputs, "predicted_observation", OnnxJavaType.FLOAT, 1, OBSERVATION_SIZE);
        // Both uncertainty and salience heads are scalar values per sample.
        requireTensor(outputs, "predicted_log_variance", OnnxJavaType.FLOAT, 1, 1);
        requireTensor(outputs, "attention_salience", OnnxJavaType.FLOAT, 1, 1);
        requireTensor(outputs, "workspace_weights", OnnxJavaType.FLOAT, 1, 4);
        requireTensor(outputs, "modality_surprise", OnnxJavaType.FLOAT, 1, 4);
        requireTensor(outputs, "next_self_state", OnnxJavaType.FLOAT, 1,
                PACBrainStateData.HIDDEN_SIZE);
        requireTensor(outputs, "next_world_state", OnnxJavaType.FLOAT, 1,
                PACBrainStateData.HIDDEN_SIZE);
        requireTensor(outputs, "next_recurrent_state", OnnxJavaType.FLOAT, 1,
                PACBrainStateData.HIDDEN_SIZE);
        requireTensor(outputs, "next_memory_keys", OnnxJavaType.FLOAT, 1,
                PACBrainStateData.MEMORY_SLOTS, PACBrainStateData.HIDDEN_SIZE);
        requireTensor(outputs, "next_memory_values", OnnxJavaType.FLOAT, 1,
                PACBrainStateData.MEMORY_SLOTS, PACBrainStateData.HIDDEN_SIZE);
        requireTensor(outputs, "next_memory_valid", OnnxJavaType.BOOL, 1,
                PACBrainStateData.MEMORY_SLOTS);
        requireTensor(outputs, "next_memory_cursor", OnnxJavaType.INT64, 1);
    }

    private static void requireMetadata(
            Map<String, String> metadata,
            String key,
            String expected
    ) {
        String actual = metadata.get(key);
        if (!expected.equals(actual)) {
            throw new IllegalStateException(
                    "ONNX metadata " + key + " must be '" + expected
                            + "', found '" + (actual == null ? "<missing>" : actual) + "'");
        }
    }

    private static void requireTensor(
            Map<String, NodeInfo> nodes,
            String name,
            OnnxJavaType expectedType,
            long... expectedShape
    ) {
        NodeInfo node = nodes.get(name);
        if (node == null || !(node.getInfo() instanceof TensorInfo tensor)) {
            throw new IllegalStateException("ONNX node " + name + " is missing or is not a tensor");
        }
        if (tensor.type != expectedType || !Arrays.equals(tensor.getShape(), expectedShape)) {
            throw new IllegalStateException(
                    "ONNX node " + name + " must be " + expectedType
                            + " with shape " + Arrays.toString(expectedShape)
                            + ", found " + tensor.type + " " + Arrays.toString(tensor.getShape()));
        }
    }

    private StepResult runStepBlocking(
            UUID subjectId,
            float[] observation,
            float[] action,
            PACBrainStateData.Snapshot state
    ) throws Exception {
        OrtSession currentSession = session;
        OrtEnvironment env = environment;
        if (currentSession == null || env == null) {
            throw new IllegalStateException("PACBrain session became unavailable before inference");
        }

        float[] self = state.selfState();
        float[] world = state.worldState();
        float[] recurrent = state.recurrentState();
        float[] keys = state.memoryKeys();
        float[] values = state.memoryValues();
        byte[] valid = state.memoryValid();
        validateStateTensors(self, world, recurrent, keys, values, valid, state.memoryCursor());

        long inferenceStartedAt = System.nanoTime();
        try (
                OnnxTensor observationTensor = OnnxTensor.createTensor(env, new float[][]{observation});
                OnnxTensor actionTensor = OnnxTensor.createTensor(env, new float[][]{action});
                OnnxTensor selfTensor = OnnxTensor.createTensor(env, new float[][]{self});
                OnnxTensor worldTensor = OnnxTensor.createTensor(env, new float[][]{world});
                OnnxTensor recurrentTensor = OnnxTensor.createTensor(env, new float[][]{recurrent});
                OnnxTensor keysTensor = OnnxTensor.createTensor(env, new float[][][]{toMatrix(keys)});
                OnnxTensor valuesTensor = OnnxTensor.createTensor(env, new float[][][]{toMatrix(values)});
                OnnxTensor validTensor = OnnxTensor.createTensor(env, new boolean[][]{toBooleanMask(valid)});
                OnnxTensor cursorTensor = OnnxTensor.createTensor(env, new long[]{state.memoryCursor()});
        ) {
            Map<String, OnnxTensor> inputs = new LinkedHashMap<>();
            inputs.put("observation", observationTensor);
            inputs.put("action", actionTensor);
            inputs.put("self_state", selfTensor);
            inputs.put("world_state", worldTensor);
            inputs.put("recurrent_state", recurrentTensor);
            inputs.put("memory_keys", keysTensor);
            inputs.put("memory_values", valuesTensor);
            inputs.put("memory_valid", validTensor);
            inputs.put("memory_cursor", cursorTensor);

            try (OrtSession.Result outputs = currentSession.run(inputs)) {
                float[] predictedObservation = readFloatOutput(
                        outputs, "predicted_observation", OBSERVATION_SIZE);
                float[] predictedLogVariance = readFloatOutput(
                        outputs, "predicted_log_variance", 1);
                float[] salience = readFloatOutput(outputs, "attention_salience", 1);
                float[] workspace = readFloatOutput(outputs, "workspace_weights", 4);
                float[] modality = readFloatOutput(outputs, "modality_surprise", 4);

                float[] nextSelf = readFloatOutput(outputs, "next_self_state", PACBrainStateData.HIDDEN_SIZE);
                float[] nextWorld = readFloatOutput(outputs, "next_world_state", PACBrainStateData.HIDDEN_SIZE);
                float[] nextRecurrent = readFloatOutput(
                        outputs, "next_recurrent_state", PACBrainStateData.HIDDEN_SIZE);
                float[] nextKeys = readFloatOutput(
                        outputs, "next_memory_keys",
                        PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE);
                float[] nextValues = readFloatOutput(
                        outputs, "next_memory_values",
                        PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE);
                byte[] nextValid = readBooleanOutput(outputs, "next_memory_valid");
                int nextCursor = readCursorOutput(outputs);

                lastInferenceNanos.set(System.nanoTime() - inferenceStartedAt);
                completedInferenceSteps.incrementAndGet();
                return new StepResult(
                        this, subjectId,
                        predictedObservation, predictedLogVariance, salience, workspace, modality,
                        nextSelf, nextWorld, nextRecurrent, nextKeys, nextValues, nextValid, nextCursor
                );
            }
        }
    }

    private static float[] readFloatOutput(
            OrtSession.Result outputs,
            String name,
            int expectedLength
    ) throws OrtException {
        OnnxValue value = outputs.get(name).orElseThrow(
                () -> new IllegalStateException("ONNX output is missing: " + name));
        if (!(value instanceof OnnxTensor tensor)) {
            throw new IllegalStateException("ONNX output is not a tensor: " + name);
        }
        FloatBuffer buffer = tensor.getFloatBuffer();
        if (buffer == null || buffer.remaining() != expectedLength) {
            throw new IllegalStateException(
                    "ONNX output " + name + " has an unexpected tensor size");
        }
        float[] result = new float[expectedLength];
        buffer.get(result);
        for (float number : result) {
            if (!Float.isFinite(number)) {
                throw new IllegalStateException("ONNX output " + name + " contains a non-finite value");
            }
        }
        return result;
    }

    private static byte[] readBooleanOutput(OrtSession.Result outputs, String name) throws OrtException {
        OnnxValue value = outputs.get(name).orElseThrow(
                () -> new IllegalStateException("ONNX output is missing: " + name));
        if (!(value instanceof OnnxTensor tensor)) {
            throw new IllegalStateException("ONNX output is not a tensor: " + name);
        }
        Object raw = tensor.getValue();
        if (!(raw instanceof boolean[][] rows)
                || rows.length != 1
                || rows[0].length != PACBrainStateData.MEMORY_SLOTS) {
            throw new IllegalStateException("ONNX output " + name + " has an unexpected boolean shape");
        }
        byte[] result = new byte[rows[0].length];
        for (int index = 0; index < rows[0].length; index++) {
            result[index] = (byte) (rows[0][index] ? 1 : 0);
        }
        return result;
    }

    private static int readCursorOutput(OrtSession.Result outputs) throws OrtException {
        OnnxValue value = outputs.get("next_memory_cursor").orElseThrow(
                () -> new IllegalStateException("ONNX output next_memory_cursor is missing"));
        if (!(value instanceof OnnxTensor tensor)) {
            throw new IllegalStateException("ONNX cursor output is not a tensor");
        }
        LongBuffer buffer = tensor.getLongBuffer();
        if (buffer == null || buffer.remaining() != 1) {
            throw new IllegalStateException("ONNX cursor output has an unexpected shape");
        }
        long cursor = buffer.get();
        if (cursor < 0 || cursor >= PACBrainStateData.MEMORY_SLOTS) {
            throw new IllegalStateException("ONNX returned an invalid memory cursor");
        }
        return (int) cursor;
    }

    private static float[] copyFinite(String name, float[] values, int expectedLength) {
        if (values == null || values.length != expectedLength) {
            throw new IllegalArgumentException(name + " must contain exactly " + expectedLength + " floats");
        }
        float[] copy = values.clone();
        for (float value : copy) {
            if (!Float.isFinite(value)) {
                throw new IllegalArgumentException(name + " contains a non-finite value");
            }
        }
        return copy;
    }

    private static void validateStateTensors(
            float[] self,
            float[] world,
            float[] recurrent,
            float[] keys,
            float[] values,
            byte[] valid,
            int cursor
    ) {
        copyFinite("self state", self, PACBrainStateData.HIDDEN_SIZE);
        copyFinite("world state", world, PACBrainStateData.HIDDEN_SIZE);
        copyFinite("recurrent state", recurrent, PACBrainStateData.HIDDEN_SIZE);
        copyFinite("memory keys", keys,
                PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE);
        copyFinite("memory values", values,
                PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE);
        if (valid.length != PACBrainStateData.MEMORY_SLOTS
                || cursor < 0 || cursor >= PACBrainStateData.MEMORY_SLOTS) {
            throw new IllegalArgumentException("PACBrain memory state has invalid dimensions");
        }
        for (byte bit : valid) {
            if (bit != 0 && bit != 1) {
                throw new IllegalArgumentException("PACBrain memory-valid mask must contain zero or one");
            }
        }
    }

    private static float[][] toMatrix(float[] flat) {
        int rows = PACBrainStateData.MEMORY_SLOTS;
        int columns = PACBrainStateData.HIDDEN_SIZE;
        float[][] matrix = new float[rows][columns];
        for (int row = 0; row < rows; row++) {
            System.arraycopy(flat, row * columns, matrix[row], 0, columns);
        }
        return matrix;
    }

    private static boolean[] toBooleanMask(byte[] flat) {
        boolean[] mask = new boolean[flat.length];
        for (int index = 0; index < flat.length; index++) {
            mask[index] = flat[index] != 0;
        }
        return mask;
    }

    private <T> CompletableFuture<T> enqueue(ThrowingSupplier<T> supplier) {
        CompletableFuture<T> future = new CompletableFuture<>();
        if (closed) {
            future.completeExceptionally(new IllegalStateException("PACBrain runtime is shut down"));
            return future;
        }
        try {
            worker.execute(() -> {
                try {
                    future.complete(supplier.get());
                } catch (Throwable failure) {
                    future.completeExceptionally(failure);
                }
            });
        } catch (RejectedExecutionException rejected) {
            future.completeExceptionally(rejected);
        }
        return future;
    }

    private void closeLoadedSession() {
        OrtSession oldSession = session;
        OrtSession.SessionOptions oldOptions = sessionOptions;
        session = null;
        sessionOptions = null;
        loadedModelPath = null;
        closeQuietly(oldSession);
        closeQuietly(oldOptions);
    }

    private static void closeQuietly(AutoCloseable closeable) {
        if (closeable == null) return;
        try {
            closeable.close();
        } catch (Exception ignored) {
            // Closing an abandoned or already-failed native resource is best effort.
        }
    }

    private static String rootMessage(Throwable throwable) {
        Throwable current = throwable;
        while (current.getCause() != null && current.getCause() != current) {
            current = current.getCause();
        }
        String message = current.getMessage();
        return message == null || message.isBlank()
                ? current.getClass().getSimpleName() : message;
    }

    @FunctionalInterface
    private interface ThrowingSupplier<T> {
        T get() throws Exception;
    }

    public static final class StepResult {
        private final PACBrainOnnxRuntime owner;
        private final UUID subjectId;
        private final AtomicBoolean completed = new AtomicBoolean(false);
        private final float[] predictedObservation;
        private final float[] predictedLogVariance;
        private final float[] attentionSalience;
        private final float[] workspaceWeights;
        private final float[] modalitySurprise;
        private final float[] nextSelfState;
        private final float[] nextWorldState;
        private final float[] nextRecurrentState;
        private final float[] nextMemoryKeys;
        private final float[] nextMemoryValues;
        private final byte[] nextMemoryValid;
        private final int nextMemoryCursor;

        private StepResult(
                PACBrainOnnxRuntime owner,
                UUID subjectId,
                float[] predictedObservation,
                float[] predictedLogVariance,
                float[] attentionSalience,
                float[] workspaceWeights,
                float[] modalitySurprise,
                float[] nextSelfState,
                float[] nextWorldState,
                float[] nextRecurrentState,
                float[] nextMemoryKeys,
                float[] nextMemoryValues,
                byte[] nextMemoryValid,
                int nextMemoryCursor
        ) {
            this.owner = owner;
            this.subjectId = subjectId;
            this.predictedObservation = predictedObservation.clone();
            this.predictedLogVariance = predictedLogVariance.clone();
            this.attentionSalience = attentionSalience.clone();
            this.workspaceWeights = workspaceWeights.clone();
            this.modalitySurprise = modalitySurprise.clone();
            this.nextSelfState = nextSelfState.clone();
            this.nextWorldState = nextWorldState.clone();
            this.nextRecurrentState = nextRecurrentState.clone();
            this.nextMemoryKeys = nextMemoryKeys.clone();
            this.nextMemoryValues = nextMemoryValues.clone();
            this.nextMemoryValid = nextMemoryValid.clone();
            this.nextMemoryCursor = nextMemoryCursor;
        }

        public float[] predictedObservation() { return predictedObservation.clone(); }
        public float[] predictedLogVariance() { return predictedLogVariance.clone(); }
        public float[] attentionSalience() { return attentionSalience.clone(); }
        public float[] workspaceWeights() { return workspaceWeights.clone(); }
        public float[] modalitySurprise() { return modalitySurprise.clone(); }

        /**
         * Commits only to the same live subject that submitted this step.
         * Must be invoked on that subject's Minecraft server thread.
         */
        public void commitTo(PACSubjectEntity subject) {
            try {
                if (subject == null
                        || !subjectId.equals(subject.getUUID())
                        || !subject.isAlive()
                        || subject.isRemoved()
                        || !(subject.level() instanceof net.minecraft.server.level.ServerLevel serverLevel)
                        || !serverLevel.getServer().isSameThread()) {
                    throw new IllegalStateException(
                            "PACBrain result is stale or is not being committed to its owning server subject");
                }
                subject.brainState().commitInference(
                        nextSelfState, nextWorldState, nextRecurrentState,
                        nextMemoryKeys, nextMemoryValues, nextMemoryValid, nextMemoryCursor,
                        attentionSalience[0], workspaceWeights
                );
            } finally {
                releaseSubjectGate();
            }
        }

        /** Call when the subject was removed or the result became stale before it could be committed. */
        public void discard() {
            releaseSubjectGate();
        }

        private void releaseSubjectGate() {
            if (completed.compareAndSet(false, true)) {
                owner.subjectsInFlight.remove(subjectId);
            }
        }
    }

    private static void closeQuietly(OrtSession.SessionOptions options) {
        if (options != null) {
            options.close();
        }
    }

    private static void closeQuietly(OrtSession session) {
        if (session == null) return;
        try {
            session.close();
        } catch (OrtException ignored) {
            // Best-effort shutdown.
        }
    }
}
