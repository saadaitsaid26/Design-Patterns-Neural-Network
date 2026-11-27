package ma.enset.neuralnetwork.domain;

import ma.enset.neuralnetwork.domain.layer.Layer;
import ma.enset.neuralnetwork.observer.NetworkObserver;
import ma.enset.neuralnetwork.observer.NetworkStateChangedEvent;
import ma.enset.neuralnetwork.security.RequiresRole;
import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.state.ConstructionState;
import ma.enset.neuralnetwork.state.NetworkState;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Function;

/**
 * Aggregate root for the Artificial Neural Network.
 * Coordinates layers, delegates lifecycle operations to the current {@link NetworkState},
 * emits state change notifications to registered {@link NetworkObserver} instances,
 * and enforces security policies via {@link RequiresRole} annotations intercepted by AOP.
 */
public class NeuralNetwork {

    private final String id;
    private final List<Layer> layers = new ArrayList<>();
    private NetworkState currentState;
    private final List<NetworkObserver> observers = new CopyOnWriteArrayList<>();

    public NeuralNetwork(String id) {
        this.id = Objects.requireNonNull(id, "NeuralNetwork id cannot be null");
        if (id.isBlank()) {
            throw new IllegalArgumentException("NeuralNetwork id cannot be blank");
        }
        // Initial state is strictly Construction
        this.currentState = new ConstructionState();
    }

    /**
     * Executes feed-forward prediction.
     * Allowed only in the {@link ma.enset.neuralnetwork.state.TrainedState}.
     * Protected by security aspect: requires role {@link Role#USER} or {@link Role#ADMIN}.
     *
     * @param input the input feature vector
     * @return predicted output vector
     */
    @RequiresRole({Role.USER, Role.ADMIN})
    public double[] predict(double[] input) {
        return currentState.predict(this, input);
    }

    /**
     * Initiates the training workflow.
     * Transitions from Construction (or Trained) through Training to Trained.
     * Protected by security aspect: requires role {@link Role#TRAINER} or {@link Role#ADMIN}.
     */
    @RequiresRole({Role.TRAINER, Role.ADMIN})
    public void train() {
        currentState.train(this);
    }

    /**
     * Functional alias for {@link #train()}, conforming to standard machine-learning nomenclature (fit).
     */
    @RequiresRole({Role.TRAINER, Role.ADMIN})
    public void fit() {
        train();
    }

    /**
     * Adds a layer to the network, delegating validation to the current state.
     *
     * @param layer the layer to add
     */
    public void addLayer(Layer layer) {
        currentState.addLayer(this, layer);
    }

    /**
     * Package-private method invoked by {@link NetworkState} to insert the layer.
     */
    public void internalAddLayer(Layer layer) {
        Objects.requireNonNull(layer, "Layer cannot be null");
        layers.add(layer);
    }

    /**
     * Dynamically decorates a layer at the given position.
     *
     * <p>The factory receives the current layer and must return a layer that wraps
     * or replaces it. This is the integration point for the Decorator pattern:
     * behaviour such as logging, dropout or normalization can be attached at runtime
     * without changing the concrete {@code InputLayer}, {@code HiddenLayer} or
     * {@code OutputLayer} classes.</p>
     *
     * @param index zero-based layer index
     * @param decoratorFactory factory applied to the current layer
     * @throws IndexOutOfBoundsException if the index is invalid
     * @throws NullPointerException if the factory is null or returns null
     */
    public void decorateLayer(int index, Function<Layer, Layer> decoratorFactory) {
        Objects.checkIndex(index, layers.size());
        Objects.requireNonNull(decoratorFactory, "Decorator factory cannot be null");

        Layer current = layers.get(index);
        Layer decorated = Objects.requireNonNull(
                decoratorFactory.apply(current),
                "Decorator factory returned null"
        );
        layers.set(index, decorated);
    }

    /**
     * Transitions the network to a new state and notifies all registered observers.
     *
     * @param newState the target state
     */
    public void transitionTo(NetworkState newState) {
        Objects.requireNonNull(newState, "New state cannot be null");
        if (this.currentState.equals(newState) || this.currentState.getStateName().equals(newState.getStateName())) {
            return;
        }

        String previousStateName = this.currentState.getStateName();
        this.currentState = newState;

        // Emit notification
        NetworkStateChangedEvent event = NetworkStateChangedEvent.of(
                this.id,
                previousStateName,
                newState.getStateName(),
                getNeuronCount(),
                getConnectionCount()
        );
        notifyObservers(event);
    }

    /**
     * Fully connects consecutive layers: each neuron of layer k is connected
     * to all neurons of layer k+1 with a given default or random weight.
     *
     * @param weight the connection weight in [0.0, 1.0]
     */
    public void connectFully(double weight) {
        for (int i = 0; i < layers.size() - 1; i++) {
            Layer currentLayer = layers.get(i);
            Layer nextLayer = layers.get(i + 1);

            for (Neuron src : currentLayer.getNeurons()) {
                for (Neuron dst : nextLayer.getNeurons()) {
                    Connection connection = new Connection(src, dst, weight);
                    src.addOutgoingConnection(connection);
                    dst.addIncomingConnection(connection);
                }
            }
        }
    }

    /**
     * Registers a new observer.
     *
     * @param observer observer to register
     */
    public void addObserver(NetworkObserver observer) {
        Objects.requireNonNull(observer, "Observer cannot be null");
        if (!observers.contains(observer)) {
            observers.add(observer);
        }
    }

    /**
     * Unregisters an observer.
     *
     * @param observer observer to remove
     */
    public void removeObserver(NetworkObserver observer) {
        observers.remove(observer);
    }

    /**
     * Dispatches state change events to all observers.
     *
     * @param event state change event
     */
    public void notifyObservers(NetworkStateChangedEvent event) {
        for (NetworkObserver observer : observers) {
            try {
                observer.onStateChanged(event);
            } catch (Exception e) {
                System.err.printf("[WARN] Error notifying observer %s: %s%n", observer, e.getMessage());
            }
        }
    }

    /**
     * Computes the total number of neurons across all layers.
     *
     * @return total neurons
     */
    public int getNeuronCount() {
        int total = 0;
        for (Layer layer : layers) {
            total += layer.size();
        }
        return total;
    }

    /**
     * Computes the total number of connections across all neurons.
     *
     * @return total connections
     */
    public int getConnectionCount() {
        int total = 0;
        for (Layer layer : layers) {
            for (Neuron neuron : layer.getNeurons()) {
                total += neuron.getOutgoingConnections().size();
            }
        }
        return total;
    }

    public String getId() {
        return id;
    }

    public List<Layer> getLayers() {
        return Collections.unmodifiableList(layers);
    }

    public NetworkState getCurrentState() {
        return currentState;
    }

    public List<NetworkObserver> getObservers() {
        return Collections.unmodifiableList(observers);
    }

    @Override
    public String toString() {
        return String.format(
                "NeuralNetwork[id='%s', state=%s, layers=%d, neurons=%d, connections=%d]",
                id, currentState.getStateName(), layers.size(), getNeuronCount(), getConnectionCount()
        );
    }
}
