package ma.enset.neuralnetwork.adapter;

import ma.enset.neuralnetwork.domain.Neuron;
import ma.enset.neuralnetwork.strategy.ActivationFunction;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests du Patron Adapter - Intégration d'une Ancienne Fonction")
class LegacyActivationAdapterTest {

    @Test
    @DisplayName("L'adaptateur délègue correctement à l'ancienne classe sans modification")
    void testAdapterDelegation() {
        LegacySigmoid legacySigmoid = new LegacySigmoid();
        ActivationFunction adapter = new LegacyActivationAdapter(legacySigmoid);

        // Test standard activation through target interface
        double result0 = adapter.activate(0.0);
        assertThat(result0).isEqualTo(0.5);

        double resultPositive = adapter.activate(2.0);
        assertThat(resultPositive).isCloseTo(1.0 / (1.0 + Math.exp(-2.0)), within(1e-9));

        // Name verification
        assertThat(adapter.getName()).contains("LegacySigmoid");
    }

    @Test
    @DisplayName("Un neurone utilise l'adaptateur sans savoir qu'il s'agit d'une classe legacy")
    void testNeuronUsingAdapter() {
        LegacyActivation legacy = new LegacySigmoid();
        ActivationFunction adapter = new LegacyActivationAdapter(legacy);

        Neuron neuron = new Neuron("ADAPTED-N1", adapter);
        assertThat(neuron.getActivationFunction()).isInstanceOf(ActivationFunction.class);

        // Verify transparent activation through Neuron
        neuron.setValue(0.0);
        double s = 1.0;
        double activated = neuron.getActivationFunction().activate(s);
        assertThat(activated).isCloseTo(1.0 / (1.0 + Math.exp(-1.0)), within(1e-9));
    }

    @Test
    @DisplayName("Validation de la nullité dans l'adaptateur")
    void testNullValidation() {
        assertThatThrownBy(() -> new LegacyActivationAdapter(null))
                .isInstanceOf(NullPointerException.class);
    }
}
