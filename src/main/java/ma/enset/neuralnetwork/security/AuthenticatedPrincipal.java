package ma.enset.neuralnetwork.security;

import java.util.Collections;
import java.util.HashSet;
import java.util.Objects;
import java.util.Set;

/**
 * Represents an authenticated user identity with associated authority roles.
 */
public final class AuthenticatedPrincipal {

    private final String username;
    private final Set<Role> roles;

    public AuthenticatedPrincipal(String username, Set<Role> roles) {
        this.username = Objects.requireNonNull(username, "Username cannot be null");
        if (username.isBlank()) {
            throw new IllegalArgumentException("Username cannot be blank");
        }
        Objects.requireNonNull(roles, "Roles cannot be null");
        this.roles = Collections.unmodifiableSet(new HashSet<>(roles));
    }

    public AuthenticatedPrincipal(String username, Role... roles) {
        this(username, Set.of(roles));
    }

    public String getUsername() {
        return username;
    }

    public Set<Role> getRoles() {
        return roles;
    }

    public boolean hasRole(Role role) {
        return roles.contains(role);
    }

    public boolean hasAnyRole(Role... requiredRoles) {
        if (requiredRoles == null || requiredRoles.length == 0) {
            return true;
        }
        for (Role r : requiredRoles) {
            if (roles.contains(r)) {
                return true;
            }
        }
        return false;
    }

    @Override
    public String toString() {
        return "AuthenticatedPrincipal[user='" + username + "', roles=" + roles + "]";
    }
}
