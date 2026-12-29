package com.absolutelynotxine.pac.core;

/** One currently accessible item of information in the global workspace. */
public record WorkspaceEntry(String concept, Experience.Kind source, double activation, long lastUpdated) {
}
