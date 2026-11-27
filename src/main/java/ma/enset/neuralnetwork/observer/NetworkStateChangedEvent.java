package ma.enset.neuralnetwork.observer;

import java.time.Instant;

/**
 * Immutable event representing a state change in a {@link ma.enset.neuralnetwork.domain.NeuralNetwork}.
 * Delivered to registered {@link NetworkObserver} instances.
 */
public record NetworkStateChangedEvent(
        String networkId,
        String previousState,
        String newState,
        long timestamp,
        int neuronCount,
        int connectionCount
) {
    public NetworkStateChangedEvent {
        if (networkId == null || networkId.isBlank()) {
            throw new IllegalArgumentException("networkId cannot be null or blank");
        }
        if (previousState == null || newState == null) {
            throw new IllegalArgumentException("States cannot be null");
        }
    }

    public static NetworkStateChangedEvent of(String networkId, String prev, String next, int neurons, int connections) {
        return new NetworkStateChangedEvent(networkId, prev, next, System.currentTimeMillis(), neurons, connections);
    }

    @Override
    public String toString() {
        return String.format(
                "NetworkStateChangedEvent[time=%s, network='%s', transition=%s -> %s, neurons=%d, connections=%d]",
                Instant.ofEpochMilli(timestamp), networkId, previousState, newState, neuronCount, connectionCount
        );
    }
}
