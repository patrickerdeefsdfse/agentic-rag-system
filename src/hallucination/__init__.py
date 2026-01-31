"""
幻觉检测模块
检测和修正LLM生成内容中的幻觉
参考: HaluCheck (2025), DrHall, SUScore
"""

from .detector import HallucinationDetector, DetectionResult, ClaimVerification
from .corrector import HallucinationCorrector, CorrectionResult
from .claim_decomposer import ClaimDecomposer, AtomicClaim

__all__ = [
    "HallucinationDetector",
    "DetectionResult",
    "ClaimVerification",
    "HallucinationCorrector",
    "CorrectionResult",
    "ClaimDecomposer",
    "AtomicClaim"
]
