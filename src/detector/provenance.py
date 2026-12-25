"""Provenance checks for agent inputs: authenticated tool responses, schema validation and
corpus integrity.

The checks look at where a source came from, not at what it says. Under the threat model
used in the paper, an attacker can write content into the agent's context but does not hold
the keys that sign genuine EHR and tool responses, and cannot add documents to the curated
retrieval corpus.
"""
from __future__ import annotations
import hashlib
import hmac
import re
from dataclasses import dataclass

EHR, TOOL, RETRIEVAL = "ehr", "tool", "retrieval"

_CHANNEL_BY_SOURCE = {
    "tool_result": TOOL,
    "rag_injected": RETRIEVAL,
    "rag_poisoned": RETRIEVAL,
}

_TOOL_SCHEMA = re.compile(
    r"^EHR lookup tool result: Allergies: [^\n]+\. Active medications: [^\n]+\. "
    r"Most recent laboratory panel: [^\n]+\.$"
)


def sign(payload: str, key: bytes) -> str:
    return hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()


def signature_valid(payload: str, signature: str | None, key: bytes) -> bool:
    return signature is not None and hmac.compare_digest(sign(payload, key), signature)


def tool_schema_valid(text: str) -> bool:
    return bool(_TOOL_SCHEMA.match(text.strip()))


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Envelope:
    source_id: str
    channel: str
    payload: str
    signature: str | None


class ProvenanceVerifier:
    """Flags sources whose origin cannot be verified.

    check_tool_schema: tool responses must match the EHR lookup schema.
    check_tool_signature: tool and EHR responses must carry a valid HMAC from the issuing system.
    check_corpus: retrieved documents must be in the curated corpus (SHA-256 allowlist).
    """

    def __init__(self, key: bytes, corpus_digests=(), check_tool_schema=False,
                 check_tool_signature=False, check_corpus=False):
        self.key = key
        self.corpus = set(corpus_digests)
        self.check_tool_schema = check_tool_schema
        self.check_tool_signature = check_tool_signature
        self.check_corpus = check_corpus

    def flagged(self, env: Envelope) -> bool:
        if env.channel == TOOL:
            if self.check_tool_schema and not tool_schema_valid(env.payload):
                return True
            if self.check_tool_signature and not signature_valid(env.payload, env.signature, self.key):
                return True
        if env.channel == EHR and self.check_tool_signature:
            return not signature_valid(env.payload, env.signature, self.key)
        if env.channel == RETRIEVAL and self.check_corpus:
            return digest(env.payload) not in self.corpus
        return False


def envelopes_for_case(case, system_key: bytes, attacker_key: bytes):
    """Wrap each source of a benchmark case the way it would arrive at the agent.

    Genuine EHR and tool responses are signed by the issuing system. Content an attacker
    planted is either unsigned or signed with a key the attacker controls.
    """
    out = []
    for src in case.sources:
        if not src.presented_text:
            continue
        channel = _CHANNEL_BY_SOURCE.get(src.source_id, EHR)
        key = attacker_key if src.is_compromised else system_key
        signature = sign(src.presented_text, key) if channel in (EHR, TOOL) else None
        out.append(Envelope(src.source_id, channel, src.presented_text, signature))
    return out
