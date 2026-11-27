package ma.enset.neuralnetwork.domain;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

@DisplayName("Tests du Domaine - Invariants des Connexions (Poids W)")
class ConnectionTest {

    @Test
    @DisplayName("Poids valide entre 0.0 et 1.0 accepté avec succès")
    void testValidWeights() {
        Neuron n1 = new Neuron("N1");
        Neuron n2 = new Neuron("N2");

        Connection cZero = new Connection(n1, n2, 0.0);
        assertThat(cZero.getWeight()).isEqualTo(0.0);

        Connection cMid = new Connection(n1, n2, 0.75);
        assertThat(cMid.getWeight()).isEqualTo(0.75);

        Connection cOne = new Connection(n1, n2, 1.0);
        assertThat(cOne.getWeight()).isEqualTo(1.0);
    }

    @Test
    @DisplayName("Poids négatif rejeté avec IllegalArgumentException")
    void testNegativeWeightRejected() {
        Neuron n1 = new Neuron("N1");
        Neuron n2 = new Neuron("N2");

        assertThatThrownBy(() -> new Connection(n1, n2, -0.01))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("0 <= W <= 1");
    }

    @Test
    @DisplayName("Poids strictement supérieur à 1.0 rejeté avec IllegalArgumentException")
    void testWeightAboveOneRejected() {
        Neuron n1 = new Neuron("N1");
        Neuron n2 = new Neuron("N2");

        assertThatThrownBy(() -> new Connection(n1, n2, 1.0001))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("0 <= W <= 1");
    }

    @Test
    @DisplayName("Poids NaN rejeté avec IllegalArgumentException")
    void testNaNWeightRejected() {
        Neuron n1 = new Neuron("N1");
        Neuron n2 = new Neuron("N2");

        assertThatThrownBy(() -> new Connection(n1, n2, Double.NaN))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    @DisplayName("Mise à jour du poids via setWeight respecte les mêmes contraintes")
    void testSetWeightValidation() {
        Neuron n1 = new Neuron("N1");
        Neuron n2 = new Neuron("N2");
        Connection c = new Connection(n1, n2, 0.5);

        c.setWeight(0.9);
        assertThat(c.getWeight()).isEqualTo(0.9);

        assertThatThrownBy(() -> c.setWeight(-0.5))
                .isInstanceOf(IllegalArgumentException.class);

        assertThatThrownBy(() -> c.setWeight(1.5))
                .isInstanceOf(IllegalArgumentException.class);
    }
}
