import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app.agent.evidence import EvidenceRecord


class ClaimVerification(BaseModel):
    """
    Verification record for an individual factual claim statement.
    """
    claim_text: str = Field(..., description="Factual claim text snippet")
    is_supported: bool = Field(..., description="True if supported by collected evidence")
    supporting_evidence_ids: List[str] = Field(default_factory=list, description="IDs of supporting EvidenceRecords")
    unsupported_reason: Optional[str] = Field(None, description="Explanation if claim is unsupported")


class VerificationReport(BaseModel):
    """
    Comprehensive verification report evaluating draft answer claims against collected evidence.
    """
    query: str = Field(..., description="Original research question")
    is_fully_supported: bool = Field(..., description="True if all factual claims are supported by evidence")
    support_score: float = Field(..., description="Ratio of supported claims to total factual claims (0.0 to 1.0)")
    claims: List[ClaimVerification] = Field(default_factory=list, description="List of claim verification results")
    unsupported_claims: List[str] = Field(default_factory=list, description="List of unsupported claim texts")
    verified_answer: str = Field(..., description="Final answer with unbacked factual claims qualified or annotated")


class EvidenceVerifier:
    """
    Lightweight, deterministic evidence verifier checking factual claims in draft answers
    against collected EvidenceRecords without incurring additional LLM API calls.
    """

    @staticmethod
    def _extract_numerical_tokens(text: str) -> List[str]:
        """
        Extract numeric values, percentages, and amounts for verification matching.
        Example: '$130.5 billion' -> ['130.5'], '$224.23' -> ['224.23']
        """
        # Find numeric figures (integers or floats)
        numbers = re.findall(r"\d+(?:\.\d+)?", text)
        # Filter out trivial single digits if desired, but keep major numbers
        return [n for n in numbers if len(n) > 1 or "." in n]

    def verify_answer(
        self,
        query: str,
        draft_answer: str,
        evidence: List[EvidenceRecord],
    ) -> VerificationReport:
        """
        Verify factual claims in draft_answer against collected evidence.
        """
        if not draft_answer or not draft_answer.strip():
            return VerificationReport(
                query=query,
                is_fully_supported=True,
                support_score=1.0,
                claims=[],
                unsupported_claims=[],
                verified_answer="No answer provided to verify.",
            )

        # Build unified evidence text pool for matching
        evidence_pool: List[str] = []
        evidence_by_id: Dict[str, EvidenceRecord] = {}

        for rec in evidence:
            evidence_by_id[rec.evidence_id] = rec
            content_str = str(rec.content).lower()
            evidence_pool.append(content_str)

        unified_evidence_str = " ".join(evidence_pool)

        lines = draft_answer.split("\n")
        claim_verifications: List[ClaimVerification] = []
        unsupported_claims: List[str] = []
        verified_lines: List[str] = []

        total_claims_count = 0
        supported_claims_count = 0

        for line in lines:
            stripped = line.strip()
            # Ignore headers, empty lines, and markdown structure
            if not stripped or stripped.startswith("#") or stripped.startswith("**Research Objective**"):
                verified_lines.append(line)
                continue

            num_tokens = self._extract_numerical_tokens(stripped)
            if not num_tokens:
                # Line has no specific factual numbers to verify
                verified_lines.append(line)
                continue

            total_claims_count += 1
            matching_ids: List[str] = []

            if not evidence:
                # No evidence collected at all
                is_sup = False
                reason = "No evidence records collected for query."
            else:
                # Check if numbers appear in evidence pool (supporting float representation)
                found_count = 0
                for num in num_tokens:
                    num_lower = num.lower()
                    if num_lower in unified_evidence_str:
                        found_count += 1
                    else:
                        # Try float numerical conversion if valid (e.g., 1.50 -> 1.5)
                        try:
                            val = float(num)
                            val_str = str(val)
                            val_int_str = str(int(val)) if val.is_integer() else val_str
                            if val_str in unified_evidence_str or val_int_str in unified_evidence_str:
                                found_count += 1
                        except ValueError:
                            pass

                # If all key figures match evidence
                if found_count == len(num_tokens):
                    is_sup = True
                    reason = None
                    for ev_id, rec in evidence_by_id.items():
                        c_str = str(rec.content).lower()
                        if any(num.lower() in c_str for num in num_tokens):
                            matching_ids.append(ev_id)
                else:
                    is_sup = False
                    reason = f"Numerical figure(s) {num_tokens} not matched in collected evidence."

            claim_verifications.append(
                ClaimVerification(
                    claim_text=stripped,
                    is_supported=is_sup,
                    supporting_evidence_ids=matching_ids,
                    unsupported_reason=reason,
                )
            )

            if is_sup:
                supported_claims_count += 1
                verified_lines.append(line)
            else:
                unsupported_claims.append(stripped)
                verified_lines.append(f"{line} *(Note: Unverified against collected evidence)*")

        if total_claims_count == 0:
            support_score = 1.0
            is_fully_supported = True
        else:
            support_score = round(supported_claims_count / total_claims_count, 2)
            is_fully_supported = (supported_claims_count == total_claims_count)

        verified_answer_text = "\n".join(verified_lines)

        return VerificationReport(
            query=query,
            is_fully_supported=is_fully_supported,
            support_score=support_score,
            claims=claim_verifications,
            unsupported_claims=unsupported_claims,
            verified_answer=verified_answer_text,
        )
