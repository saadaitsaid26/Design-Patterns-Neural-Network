package ma.enset.neuralnetwork.security;

/**
 * Enumeration of authorization roles within the neural network system.
 */
public enum Role {
    /**
     * Standard user role: permitted to perform predictions and query state.
     */
    USER,

    /**
     * Trainer role: permitted to invoke network training and optimization workflows.
     */
    TRAINER,

    /**
     * Administrative role: full privileges (construction, training, prediction, reconfiguration).
     */
    ADMIN
}
