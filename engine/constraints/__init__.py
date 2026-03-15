"""
Cross-Constraint Dependency Engine.

Maps causal relationships between constraints to identify root causes.
Deterministic knowledge graph — no LLM, no I/O.
"""

from engine.constraints.dependency_graph import (
    ConstraintDependencyGraph,
    ConstraintNode,
    DependencyEdge,
    CONSTRAINT_NODES,
    DEPENDENCY_EDGES,
)

__all__ = [
    "ConstraintDependencyGraph",
    "ConstraintNode",
    "DependencyEdge",
    "CONSTRAINT_NODES",
    "DEPENDENCY_EDGES",
]
