package ma.enset.neuralnetwork.strategy;

import ma.enset.neuralnetwork.domain.Neuron;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests du Patron Strategy - Fonctions d'Activation")
class ActivationStrategyTest {

    @Test
    @DisplayName("Sigmoïde : calcul exact et propriétés mathématiques")
    void testSigmoidCalculation() {
        SigmoidActivation sigmoid = new SigmoidActivation();

        // f(0) = 1 / (1 + e^0) = 0.5
        assertThat(sigmoid.activate(0.0)).isEqualTo(0.5);

        // f(x) > 0.5 for x > 0
        assertThat(sigmoid.activate(2.0)).isGreaterThan(0.5).isLessThan(1.0);

        // f(x) < 0.5 for x < 0
        assertThat(sigmoid.activate(-2.0)).isLessThan(0.5).isGreaterThan(0.0);

        // Symmetry: f(-x) = 1 - f(x)
        double fPositive = sigmoid.activate(1.5);
        double fNegative = sigmoid.activate(-1.5);
        assertThat(fPositive + fNegative).isCloseTo(1.0, within(1e-9));
    }

    @Test
    @DisplayName("Sigmoïde : stabilité numérique pour grandes valeurs positives et négatives")
    void testSigmoidNumericalStability() {
        SigmoidActivation sigmoid = new SigmoidActivation();

        // Very large values
        assertThat(sigmoid.activate(100.0)).isEqualTo(1.0);
        assertThat(sigmoid.activate(1000.0)).isEqualTo(1.0);

        // Very small/negative values
        assertThat(sigmoid.activate(-100.0)).isEqualTo(0.0);
        assertThat(sigmoid.activate(-1000.0)).isEqualTo(0.0);

        // Rejection of NaN
        assertThatThrownBy(() -> sigmoid.activate(Double.NaN))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    @DisplayName("Identity : retourne fidèlement la valeur d'entrée")
    void testIdentityActivation() {
        IdentityActivation identity = new IdentityActivation();

        assertThat(identity.activate(0.0)).isEqualTo(0.0);
        assertThat(identity.activate(42.5)).isEqualTo(42.5);
        assertThat(identity.activate(-13.7)).isEqualTo(-13.7);

        assertThatThrownBy(() -> identity.activate(Double.NaN))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    @DisplayName("ReLU : max(0, x)")
    void testReLUActivation() {
        ReLUActivation relu = new ReLUActivation();

        assertThat(relu.activate(-5.0)).isEqualTo(0.0);
        assertThat(relu.activate(0.0)).isEqualTo(0.0);
        assertThat(relu.activate(7.2)).isEqualTo(7.2);
    }

    @Test
    @DisplayName("SoftMax : normalisation vectorielle avec somme égale à 1.0")
    void testSoftmaxVectorActivation() {
        SoftmaxActivation softmax = new SoftmaxActivation();
        double[] logits = {1.0, 2.0, 3.0};
        double[] probs = softmax.activateVector(logits);

        assertThat(probs).hasSize(3);
        // All probabilities between 0 and 1
        for (double p : probs) {
            assertThat(p).isGreaterThan(0.0).isLessThan(1.0);
        }
        // Monotonic with logits: p[0] < p[1] < p[2]
        assertThat(probs[0]).isLessThan(probs[1]);
        assertThat(probs[1]).isLessThan(probs[2]);

        // Sum of probabilities must be exactly 1.0
        double sum = probs[0] + probs[1] + probs[2];
        assertThat(sum).isCloseTo(1.0, within(1e-9));
    }

    @Test
    @DisplayName("Interchangeabilité dynamique de la stratégie sur un Neurone sans le modifier")
    void testStrategyInterchangeabilityOnNeuron() {
        Neuron neuron = new Neuron("N1", new IdentityActivation());
        neuron.setValue(3.0);

        // With Identity
        assertThat(neuron.getActivationFunction().getName()).isEqualTo("Identity");

        // Dynamically change strategy to Sigmoid
        neuron.setActivationFunction(new SigmoidActivation());
        assertThat(neuron.getActivationFunction().getName()).isEqualTo("Sigmoid");

        // Dynamically change strategy to ReLU
        neuron.setActivationFunction(new ReLUActivation());
        assertThat(neuron.getActivationFunction().getName()).isEqualTo("ReLU");
    }
}
