package ma.enset.neuralnetwork.decorator;

import ma.enset.neuralnetwork.domain.Neuron;
import ma.enset.neuralnetwork.domain.layer.Layer;

import java.util.List;
import java.util.Objects;

/**
 * Base Decorator (GoF) for the {@link Layer} hierarchy.
 *
 * <p>A decorator wraps an existing layer and delegates the structural operations
 * (neurons, size, name) to it. Concrete subclasses override {@link #computeForward()}
 * to add behaviour before or after the wrapped layer computes its outputs, without
 * modifying the original layer class.</p>
 *
 * <p>Decorators can be stacked, e.g.
 * {@code new LoggingLayerDecorator(new NormalizationLayerDecorator(layer))}.</p>
 */
public abstract class LayerDecorator extends Layer {

    protected final Layer delegate;

    /**
     * @param delegate the layer being decorated
     * @throws NullPointerException if {@code delegate} is null
     */
    protected LayerDecorator(Layer delegate) {
        super(Objects.requireNonNull(delegate, "Decorated layer cannot be null").getName());
        this.delegate = delegate;
    }

    @Override
    public void addNeuron(Neuron neuron) {
        delegate.addNeuron(neuron);
    }

    @Override
    public List<Neuron> getNeurons() {
        return delegate.getNeurons();
    }

    @Override
    public int size() {
        return delegate.size();
    }

    @Override
    public String getName() {
        return delegate.getName();
    }

    /**
     * Default behaviour: simply delegate the forward pass to the wrapped layer.
     * Subclasses add their own behaviour around this call.
     */
    @Override
    public void computeForward() {
        delegate.computeForward();
    }

    /**
     * @return the immediately wrapped layer
     */
    public Layer getDelegate() {
        return delegate;
    }

    /**
     * Unwraps nested decorators and returns the innermost concrete layer.
     *
     * @return the first non-decorator layer in the chain
     */
    public Layer unwrap() {
        Layer current = delegate;
        while (current instanceof LayerDecorator decorator) {
            current = decorator.delegate;
        }
        return current;
    }

    @Override
    public String toString() {
        return String.format("%s[delegate=%s]", getClass().getSimpleName(), delegate);
    }
}
