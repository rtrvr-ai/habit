"""Habit by Retriever AI: Train agents on production traces."""

from .audit import CorpusAuditSummary, EpisodeAuditResult, audit_corpus, audit_episode, write_html_report
from .compiler import (
    Sim2RealDriftDetector,
    Sim2RealDriftReport,
    compile_episode_to_twin,
    load_twin,
    mine_cross_trace_invariants,
    save_twin,
)
from .ingest import load_traces
from .ir import ArtifactBlob, EpisodeIR, EventRecord, ForkHandle, HumanRescueDelta, StateSnapshot
from .router import InlineProductionTripwire, NonExchangeableACIRouter
from .scrub import ConstraintPreservingScrubber, verify_zero_pii_leak
from .sdk import TraceRecorder, trace_agent
from .security import (
    CryptoAgileAttestation,
    HashChainedAuditLogger,
    SecurityViolationError,
    resolve_confined_path,
    sanitize_untrusted_tool_text,
    sign_cnsa2_attestation,
    verify_cnsa2_attestation,
)
from .squeeze import export_squeeze_bundle, find_causal_pivot_cadd, run_four_rung_squeeze
from .twin import ForkableTwinEnv, TwinAction, TwinSpec
from .verifier import certify_verifier_ipt, verify_twin_episode

__version__ = "0.1.0"

__all__ = [
    "ArtifactBlob",
    "ConstraintPreservingScrubber",
    "CorpusAuditSummary",
    "CryptoAgileAttestation",
    "EpisodeAuditResult",
    "EpisodeIR",
    "EventRecord",
    "ForkHandle",
    "ForkableTwinEnv",
    "HashChainedAuditLogger",
    "HumanRescueDelta",
    "InlineProductionTripwire",
    "NonExchangeableACIRouter",
    "SecurityViolationError",
    "Sim2RealDriftDetector",
    "Sim2RealDriftReport",
    "StateSnapshot",
    "TraceRecorder",
    "TwinAction",
    "TwinSpec",
    "audit_corpus",
    "audit_episode",
    "certify_verifier_ipt",
    "compile_episode_to_twin",
    "export_squeeze_bundle",
    "find_causal_pivot_cadd",
    "load_traces",
    "load_twin",
    "mine_cross_trace_invariants",
    "resolve_confined_path",
    "run_four_rung_squeeze",
    "sanitize_untrusted_tool_text",
    "save_twin",
    "sign_cnsa2_attestation",
    "trace_agent",
    "verify_cnsa2_attestation",
    "verify_twin_episode",
    "verify_zero_pii_leak",
    "write_html_report",
]
