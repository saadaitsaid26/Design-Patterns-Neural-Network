package ma.enset.neuralnetwork.security;

import java.util.Objects;
import java.util.Set;

/**
 * Thread-local context holder for the currently authenticated principal.
 * Offers a safe scoped lifecycle using {@link AutoCloseable} for try-with-resources blocks.
 */
public final class SecurityContext {

    private static final ThreadLocal<AuthenticatedPrincipal> currentPrincipal = new ThreadLocal<>();

    private SecurityContext() {
    }

    /**
     * Sets the current principal.
     *
     * @param principal the principal
     */
    public static void setPrincipal(AuthenticatedPrincipal principal) {
        currentPrincipal.set(principal);
    }

    /**
     * Returns the currently authenticated principal, or {@code null} if unauthenticated.
     *
     * @return current principal
     */
    public static AuthenticatedPrincipal getPrincipal() {
        return currentPrincipal.get();
    }

    /**
     * Clears the current authentication context.
     */
    public static void clear() {
        currentPrincipal.remove();
    }

    /**
     * Authenticates a user within a try-with-resources block.
     * Automatically clears the context upon exit.
     *
     * @param username the username
     * @param roles the roles
     * @return an {@link AutoCloseable} scoped context
     */
    public static ScopedContext runAs(String username, Role... roles) {
        AuthenticatedPrincipal previous = currentPrincipal.get();
        AuthenticatedPrincipal current = new AuthenticatedPrincipal(username, roles);
        currentPrincipal.set(current);
        return new ScopedContext(previous);
    }

    /**
     * Scoped context that restores the previous principal upon close.
     */
    public static final class ScopedContext implements AutoCloseable {
        private final AuthenticatedPrincipal previous;

        private ScopedContext(AuthenticatedPrincipal previous) {
            this.previous = previous;
        }

        @Override
        public void close() {
            if (previous != null) {
                currentPrincipal.set(previous);
            } else {
                currentPrincipal.remove();
            }
        }
    }
}
