package ma.enset.neuralnetwork.security;

/**
 * Thrown when an unauthorized user attempts to execute a protected operation.
 */
public class UnauthorizedAccessException extends SecurityException {

    private final String username;
    private final String methodSignature;

    public UnauthorizedAccessException(String message) {
        super(message);
        this.username = null;
        this.methodSignature = null;
    }

    public UnauthorizedAccessException(String username, String methodSignature, String message) {
        super(String.format("User '%s' denied access to '%s': %s", username, methodSignature, message));
        this.username = username;
        this.methodSignature = methodSignature;
    }

    public String getUsername() {
        return username;
    }

    public String getMethodSignature() {
        return methodSignature;
    }
}
