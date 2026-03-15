"""
Cross-Constraint Dependency Graph.

Maps causal relationships between constraints.
When the system detects a constraint, it can trace upstream
to find the root cause and downstream to show the impact chain.

This is deterministic — the graph is a knowledge structure,
not AI-generated. It encodes diagnostic expertise.

Example chain:
    missing_schema -> poor_rich_results -> low_ctr -> weak_authority_signals

Example chain:
    thin_content -> weak_topical_authority -> poor_rankings -> low_traffic

Example chain:
    slow_lcp -> high_bounce_rate -> negative_ux_signals -> ranking_suppression

This module is pure:
- Frozen dataclasses only
- Standard library imports only
- No I/O, no side effects
- No cross-plane imports
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class ConstraintNode:
    """A single constraint in the dependency graph."""
    id: str
    label: str
    category: str
    description: str
    detection_signal: str
    severity_weight: float = 1.0


@dataclass(frozen=True)
class DependencyEdge:
    """A causal relationship between two constraints."""
    source: str
    target: str
    relationship: str
    strength: float
    explanation: str

    def __post_init__(self):
        if self.relationship not in ("causes", "amplifies", "blocks_resolution_of"):
            raise ValueError(
                f"Invalid relationship '{self.relationship}'. "
                "Must be 'causes', 'amplifies', or 'blocks_resolution_of'"
            )
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(
                f"Strength must be between 0.0 and 1.0, got {self.strength}"
            )


# ---------------------------------------------------------------------------
# Knowledge Graph — encodes diagnostic expertise
# ---------------------------------------------------------------------------

CONSTRAINT_NODES: Dict[str, ConstraintNode] = {
    # Content constraints
    "thin_content": ConstraintNode(
        "thin_content", "Thin Content", "content",
        "Pages averaging under 300 words", "avg_word_count < 300"),
    "missing_meta_descriptions": ConstraintNode(
        "missing_meta_descriptions", "Missing Meta Descriptions", "content",
        "Pages without meta descriptions", "meta_description_coverage < 0.8"),
    "duplicate_content": ConstraintNode(
        "duplicate_content", "Duplicate Content", "content",
        "Multiple pages with substantially similar content", "duplicate_ratio > 0.2"),
    "weak_topical_authority": ConstraintNode(
        "weak_topical_authority", "Weak Topical Authority", "content",
        "Insufficient content depth to establish expertise", "content_score < 60"),

    # Technical constraints
    "slow_lcp": ConstraintNode(
        "slow_lcp", "Slow LCP", "technical",
        "Largest Contentful Paint exceeding 2500ms", "lcp > 2500"),
    "missing_schema": ConstraintNode(
        "missing_schema", "Missing Schema Markup", "technical",
        "No structured data on pages", "schema_coverage == 0"),
    "poor_mobile": ConstraintNode(
        "poor_mobile", "Poor Mobile Experience", "technical",
        "Mobile PSI under 70", "mobile_psi < 70"),
    "crawl_errors": ConstraintNode(
        "crawl_errors", "Crawl Errors", "technical",
        "Pages returning errors during crawl", "error_pages > 0"),
    "poor_internal_linking": ConstraintNode(
        "poor_internal_linking", "Poor Internal Linking", "technical",
        "Orphan pages or shallow link depth", "orphan_count > 0"),

    # Authority constraints
    "low_backlinks": ConstraintNode(
        "low_backlinks", "Low Backlink Count", "authority",
        "Few referring domains", "referring_domains < 20"),
    "weak_domain_authority": ConstraintNode(
        "weak_domain_authority", "Weak Domain Authority", "authority",
        "Domain authority below industry average", "da < industry_avg"),
    "no_brand_signals": ConstraintNode(
        "no_brand_signals", "No Brand Signals", "authority",
        "No branded search presence", "brand_searches == 0"),

    # Conversion constraints
    "no_cta": ConstraintNode(
        "no_cta", "Missing CTAs", "conversion",
        "Pages without clear calls to action", "cta_count == 0"),
    "high_bounce_rate": ConstraintNode(
        "high_bounce_rate", "High Bounce Rate", "conversion",
        "Users leaving without interaction", "bounce_rate > 0.7"),
    "poor_conversion_flow": ConstraintNode(
        "poor_conversion_flow", "Poor Conversion Flow", "conversion",
        "No clear path from landing to conversion", "conversion_rate < 0.01"),

    # Cross-domain outcome constraints
    "low_traffic": ConstraintNode(
        "low_traffic", "Low Organic Traffic", "authority",
        "Below expected traffic for site size", "traffic < expected"),
    "poor_rankings": ConstraintNode(
        "poor_rankings", "Poor Rankings", "authority",
        "Not ranking for target keywords", "top10_keywords < 5"),
}


DEPENDENCY_EDGES: Tuple[DependencyEdge, ...] = (
    # Content -> downstream effects
    DependencyEdge("thin_content", "weak_topical_authority", "causes", 0.9,
        "Thin pages cannot establish topical expertise"),
    DependencyEdge("duplicate_content", "weak_topical_authority", "amplifies", 0.6,
        "Duplicate content dilutes topical signals across pages"),
    DependencyEdge("weak_topical_authority", "poor_rankings", "causes", 0.8,
        "Without topical authority, rankings are limited"),
    DependencyEdge("poor_rankings", "low_traffic", "causes", 0.9,
        "Poor rankings directly reduce organic traffic"),
    DependencyEdge("missing_meta_descriptions", "poor_rankings", "amplifies", 0.3,
        "Missing meta descriptions reduce CTR from search results"),

    # Technical -> downstream effects
    DependencyEdge("slow_lcp", "high_bounce_rate", "causes", 0.7,
        "Slow pages drive users away before content loads"),
    DependencyEdge("high_bounce_rate", "poor_rankings", "amplifies", 0.5,
        "High bounce rate sends negative engagement signals"),
    DependencyEdge("missing_schema", "poor_rankings", "amplifies", 0.4,
        "Missing schema reduces rich result eligibility"),
    DependencyEdge("crawl_errors", "poor_rankings", "causes", 0.8,
        "Uncrawlable pages cannot rank"),
    DependencyEdge("poor_internal_linking", "weak_topical_authority", "amplifies", 0.6,
        "Poor linking prevents PageRank distribution and topic clustering"),
    DependencyEdge("poor_mobile", "high_bounce_rate", "amplifies", 0.5,
        "Poor mobile experience increases bounce rate on mobile traffic"),

    # Authority -> downstream
    DependencyEdge("low_backlinks", "weak_domain_authority", "causes", 0.8,
        "Backlinks are the primary driver of domain authority"),
    DependencyEdge("weak_domain_authority", "poor_rankings", "causes", 0.7,
        "Low authority limits ranking potential for competitive terms"),
    DependencyEdge("no_brand_signals", "weak_domain_authority", "amplifies", 0.4,
        "Lack of brand signals contributes to low perceived authority"),

    # Conversion chain
    DependencyEdge("slow_lcp", "poor_conversion_flow", "amplifies", 0.5,
        "Slow pages reduce conversion before users reach CTAs"),
    DependencyEdge("no_cta", "poor_conversion_flow", "causes", 0.9,
        "Without CTAs, traffic cannot convert"),
    DependencyEdge("low_traffic", "poor_conversion_flow", "amplifies", 0.4,
        "Low traffic means insufficient data to optimize conversion"),
)


class ConstraintDependencyGraph:
    """Query and traverse the constraint dependency graph."""

    def __init__(
        self,
        nodes: Optional[Dict[str, ConstraintNode]] = None,
        edges: Optional[Tuple[DependencyEdge, ...]] = None,
    ):
        self.nodes = nodes if nodes is not None else CONSTRAINT_NODES
        self.edges = edges if edges is not None else DEPENDENCY_EDGES
        self._upstream: Dict[str, List[DependencyEdge]] = {}
        self._downstream: Dict[str, List[DependencyEdge]] = {}
        for edge in self.edges:
            self._downstream.setdefault(edge.source, []).append(edge)
            self._upstream.setdefault(edge.target, []).append(edge)

    def get_root_causes(
        self, constraint_id: str, max_depth: int = 5
    ) -> List[List[str]]:
        """
        Trace upstream to find root causes of a constraint.

        Returns list of chains, each chain is a list of constraint IDs
        from root cause to the given constraint.
        E.g. [["thin_content", "weak_topical_authority", "poor_rankings"]]
        """
        if constraint_id not in self.nodes:
            return []
        chains: List[List[str]] = []
        self._trace_upstream(constraint_id, [constraint_id], set(), chains, max_depth)
        return chains

    def _trace_upstream(
        self,
        current: str,
        path: List[str],
        visited: Set[str],
        chains: List[List[str]],
        remaining: int,
    ) -> None:
        if remaining <= 0:
            chains.append(list(reversed(path)))
            return

        upstream_edges = self._upstream.get(current, [])
        if not upstream_edges:
            # This is a root — no upstream causes
            chains.append(list(reversed(path)))
            return

        for edge in upstream_edges:
            if edge.source in visited:
                # Cycle detected — terminate this branch
                chains.append(list(reversed(path)))
                continue
            new_visited = visited | {edge.source}
            self._trace_upstream(
                edge.source,
                path + [edge.source],
                new_visited,
                chains,
                remaining - 1,
            )

    def get_downstream_effects(
        self, constraint_id: str, max_depth: int = 5
    ) -> List[List[str]]:
        """
        Trace downstream to show impact of a constraint.

        Returns list of effect chains, each starting from the given constraint.
        """
        if constraint_id not in self.nodes:
            return []
        chains: List[List[str]] = []
        self._trace_downstream(constraint_id, [constraint_id], set(), chains, max_depth)
        return chains

    def _trace_downstream(
        self,
        current: str,
        path: List[str],
        visited: Set[str],
        chains: List[List[str]],
        remaining: int,
    ) -> None:
        if remaining <= 0:
            chains.append(list(path))
            return

        downstream_edges = self._downstream.get(current, [])
        if not downstream_edges:
            chains.append(list(path))
            return

        for edge in downstream_edges:
            if edge.target in visited:
                chains.append(list(path))
                continue
            new_visited = visited | {edge.target}
            self._trace_downstream(
                edge.target,
                path + [edge.target],
                new_visited,
                chains,
                remaining - 1,
            )

    def get_dependency_chain(self, constraint_id: str) -> Optional[dict]:
        """
        Get full dependency context: root causes + downstream effects.

        Returns dict with constraint, root_causes, downstream_effects,
        and a human-readable explanation.
        Returns None if constraint_id is not in the graph.
        """
        if constraint_id not in self.nodes:
            return None

        node = self.nodes[constraint_id]
        root_causes = self.get_root_causes(constraint_id)
        downstream = self.get_downstream_effects(constraint_id)

        explanation = self._build_explanation(constraint_id, root_causes, downstream)

        return {
            "constraint": node,
            "root_causes": root_causes,
            "downstream_effects": downstream,
            "explanation": explanation,
        }

    def _build_explanation(
        self,
        constraint_id: str,
        root_causes: List[List[str]],
        downstream: List[List[str]],
    ) -> str:
        node = self.nodes[constraint_id]
        parts = []

        # Find unique root IDs (first element of each chain, excluding self)
        roots = set()
        for chain in root_causes:
            if chain and chain[0] != constraint_id:
                roots.add(chain[0])

        # Find unique leaf effects (last element of each chain, excluding self)
        effects = set()
        for chain in downstream:
            if chain and chain[-1] != constraint_id:
                effects.add(chain[-1])

        if roots:
            root_labels = [self.nodes[r].label for r in roots if r in self.nodes]
            parts.append(
                f"{node.label} is caused by: {', '.join(sorted(root_labels))}"
            )

        if effects:
            effect_labels = [self.nodes[e].label for e in effects if e in self.nodes]
            prefix = "It leads to" if parts else f"{node.label} leads to"
            parts.append(
                f"{prefix}: {', '.join(sorted(effect_labels))}"
            )

        if not parts:
            parts.append(f"{node.label} has no known dependencies")

        return ". ".join(parts) + "."

    def identify_root_constraint(
        self,
        detected_constraints: List[str],
        primary_hint: Optional[str] = None,
    ) -> Optional[str]:
        """
        Given multiple detected constraints, find the ROOT cause.

        If both "thin_content" and "poor_rankings" are detected,
        the root is "thin_content" because it causes poor_rankings.

        Args:
            detected_constraints: List of constraint IDs found in the audit.
            primary_hint: Optional constraint ID identified by C1 as the
                primary constraint. Used as a tie-breaker when multiple
                constraints have equal upstream reach — the graph topology
                still wins on clear differences.

        Returns the constraint ID that is upstream of the most other
        detected constraints, or None if the list is empty.
        """
        valid = [c for c in detected_constraints if c in self.nodes]
        if not valid:
            return None
        if len(valid) == 1:
            return valid[0]

        valid_set = set(valid)

        # Score each constraint: how many other detected constraints
        # does it appear upstream of?
        scores: Dict[str, int] = {c: 0 for c in valid}
        for candidate in valid:
            downstream_chains = self.get_downstream_effects(candidate)
            reachable: Set[str] = set()
            for chain in downstream_chains:
                reachable.update(chain)
            reachable.discard(candidate)
            scores[candidate] = len(reachable & valid_set)

        # Highest score = most upstream (root cause of the most symptoms)
        # Tie-break: prefer C1 primary hint, then severity_weight
        best = max(
            valid,
            key=lambda c: (
                scores[c],
                c == primary_hint,
                self.nodes[c].severity_weight,
            ),
        )

        return best

    def render_dependency_chain(self, constraint_id: str) -> str:
        """
        Render the longest dependency chain containing this constraint
        as a readable arrow string.

        Example: "Thin Content -> Weak Topical Authority -> Poor Rankings -> Low Traffic"
        """
        if constraint_id not in self.nodes:
            return ""

        # Find the longest chain from root causes through downstream effects
        root_chains = self.get_root_causes(constraint_id)
        downstream_chains = self.get_downstream_effects(constraint_id)

        # Pick the longest root-cause chain (path from a root to this node)
        best_upstream: List[str] = []
        for chain in root_chains:
            if len(chain) > len(best_upstream):
                best_upstream = chain

        # Pick the longest downstream chain
        best_downstream: List[str] = []
        for chain in downstream_chains:
            if len(chain) > len(best_downstream):
                best_downstream = chain

        # Merge: upstream already ends with constraint_id,
        # downstream starts with constraint_id
        if best_downstream and best_downstream[0] == constraint_id:
            full_chain = best_upstream + best_downstream[1:]
        else:
            full_chain = best_upstream

        if not full_chain:
            full_chain = [constraint_id]

        labels = [self.nodes[c].label for c in full_chain if c in self.nodes]
        return " -> ".join(labels)

    def render_root_cause_section(
        self,
        detected_constraints: List[str],
        primary_hint: Optional[str] = None,
    ) -> Optional[str]:
        """
        Render a complete Root Cause Analysis section for audit output.

        Args:
            primary_hint: Passed through to identify_root_constraint for
                tie-breaking.

        Returns Markdown string, or None if no dependency chains found.
        """
        valid = [c for c in detected_constraints if c in self.nodes]
        if not valid:
            return None

        root_id = self.identify_root_constraint(valid, primary_hint=primary_hint)
        if root_id is None:
            return None

        root_node = self.nodes[root_id]
        chain_text = self.render_dependency_chain(root_id)

        # Only render if there's actually a chain (not just a single node)
        if " -> " not in chain_text:
            return None

        lines = [
            "### Root Cause Analysis\n",
        ]

        # Find the symptom (furthest downstream detected constraint)
        downstream_chains = self.get_downstream_effects(root_id)
        symptoms = set()
        for chain in downstream_chains:
            for node_id in chain:
                if node_id in set(valid) and node_id != root_id:
                    symptoms.add(node_id)

        if symptoms:
            symptom_labels = sorted(
                self.nodes[s].label for s in symptoms if s in self.nodes
            )
            symptom_str = ", ".join(f"**{lbl}**" for lbl in symptom_labels)
            lines.append(
                f"Your detected symptoms include {symptom_str}. "
                "But these are downstream effects.\n"
            )

        lines.append("```")
        lines.append(chain_text)
        lines.append("```\n")

        lines.append(
            f"**Root cause: {root_node.label}** — fixing this "
            "resolves the entire chain."
        )

        # Add the explanation from the edge
        root_downstream = self._downstream.get(root_id, [])
        if root_downstream:
            lines.append(
                f"_{root_downstream[0].explanation}._"
            )

        lines.append("")
        return "\n".join(lines)

    def has_cycles(self) -> bool:
        """Check if the graph has any cycles."""
        visited: Set[str] = set()
        rec_stack: Set[str] = set()

        def _dfs(node_id: str) -> bool:
            visited.add(node_id)
            rec_stack.add(node_id)
            for edge in self._downstream.get(node_id, []):
                if edge.target not in visited:
                    if _dfs(edge.target):
                        return True
                elif edge.target in rec_stack:
                    return True
            rec_stack.discard(node_id)
            return False

        for node_id in self.nodes:
            if node_id not in visited:
                if _dfs(node_id):
                    return True
        return False

    def validate(self) -> List[str]:
        """Validate graph integrity. Returns list of error messages."""
        errors = []

        # Check all edges reference valid nodes
        for edge in self.edges:
            if edge.source not in self.nodes:
                errors.append(f"Edge source '{edge.source}' not in nodes")
            if edge.target not in self.nodes:
                errors.append(f"Edge target '{edge.target}' not in nodes")

        # Check for cycles
        if self.has_cycles():
            errors.append("Graph contains cycles")

        # Check no self-loops
        for edge in self.edges:
            if edge.source == edge.target:
                errors.append(f"Self-loop on '{edge.source}'")

        return errors
