package ma.enset.neuralnetwork.decorator;

import ma.enset.neuralnetwork.domain.Neuron;
import ma.enset.neuralnetwork.domain.layer.Layer;

import java.util.Objects;
import java.util.Random;

/**
 * Concrete decorator applying dropout to a layer's outputs.
 *
 * <p>Each output is zeroed with probability {@code dropoutRate}; the remaining
 * outputs are scaled by {@code 1 / (1 - dropoutRate)} (inverted dropout), so the
 * expected value of the layer output is preserved.</p>
 *
 * <p>Dropout is a training-time regularisation technique. It is active by default
 * and can be disabled for inference with {@link #setTraining(boolean)}.</p>
 */
public class DropoutLayerDecorator extends LayerDecorator {

    private final double dropoutRate;
    private final Random random;
    private boolean training = true;

    public DropoutLayerDecorator(Layer delegate, double dropoutRate) {
        this(delegate, dropoutRate, new Random());
    }

    public DropoutLayerDecorator(Layer delegate, double dropoutRate, long seed) {
        this(delegate, dropoutRate, new Random(seed));
    }

    private DropoutLayerDecorator(Layer delegate, double dropoutRate, Random random) {
        super(delegate);
        if (Double.isNaN(dropoutRate) || dropoutRate < 0.0 || dropoutRate >= 1.0) {
            throw new IllegalArgumentException("Dropout rate must be in [0.0, 1.0)");
        }
        this.dropoutRate = dropoutRate;
        this.random = Objects.requireNonNull(random, "Random source cannot be null");
    }

    @Override
    public void computeForward() {
        delegate.computeForward();

        if (!training || dropoutRate == 0.0) {
            return;
        }

        double keepScale = 1.0 / (1.0 - dropoutRate);
        for (Neuron neuron : delegate.getNeurons()) {
            if (random.nextDouble() < dropoutRate) {
                neuron.setValue(0.0);
            } else {
                neuron.setValue(neuron.getValue() * keepScale);
            }
        }
    }

    public double getDropoutRate() {
        return dropoutRate;
    }

    public boolean isTraining() {
        return training;
    }

    public void setTraining(boolean training) {
        this.training = training;
    }
}
