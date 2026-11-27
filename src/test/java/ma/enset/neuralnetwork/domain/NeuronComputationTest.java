package ma.enset.neuralnetwork.domain;

import ma.enset.neuralnetwork.strategy.IdentityActivation;
import ma.enset.neuralnetwork.strategy.SigmoidActivation;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests du Domaine - Calcul Neuronal (Sommation Pondérée & Activation)")
class NeuronComputationTest {

    @Test
    @DisplayName("Calcul exact de la somme pondérée S = sum(Xi * Wi)")
    void testWeightedSumCalculation() {
        Neuron input1 = new Neuron("IN1");
        Neuron input2 = new Neuron("IN2");
        Neuron input3 = new Neuron("IN3");

        input1.setValue(2.0);
        input2.setValue(4.0);
        input3.setValue(6.0);

        Neuron target = new Neuron("H1", new IdentityActivation());

        // Connect with weights: 0.1, 0.5, 0.2
        // Expected S = 2.0 * 0.1 + 4.0 * 0.5 + 6.0 * 0.2 = 0.2 + 2.0 + 1.2 = 3.4
        Connection c1 = new Connection(input1, target, 0.1);
        Connection c2 = new Connection(input2, target, 0.5);
        Connection c3 = new Connection(input3, target, 0.2);

        target.addIncomingConnection(c1);
        target.addIncomingConnection(c2);
        target.addIncomingConnection(c3);

        double s = target.computeWeightedSum();
        assertThat(s).isCloseTo(3.4, within(1e-9));

        // Activate with Identity
        target.activate();
        assertThat(target.getValue()).isCloseTo(3.4, within(1e-9));

        // Activate with Sigmoid: 1 / (1 + exp(-3.4))
        target.setActivationFunction(new SigmoidActivation());
        target.activate();
        double expectedSigmoid = 1.0 / (1.0 + Math.exp(-3.4));
        assertThat(target.getValue()).isCloseTo(expectedSigmoid, within(1e-9));
    }
}
