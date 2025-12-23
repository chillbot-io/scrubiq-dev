"""Dictionary detector for context awareness (stubs for dictionary integration)."""

from pathlib import Path
from typing import List, Set, Optional, Dict
import logging

from ..types import Span, Tier
from .base import BaseDetector


logger = logging.getLogger(__name__)


# URLs for dictionary downloads
DICTIONARY_URLS: Dict[str, str] = {
    "drugs.txt": "https://example.com/openfda-ndc-drugs.txt",  # TODO: Real URL
    "diagnoses.txt": "https://example.com/icd10-diagnoses.txt",
    "facilities.txt": "https://example.com/cms-facilities.txt",
    "lab_tests.txt": "https://example.com/loinc-lab-tests.txt",
}


class DictionaryDetector(BaseDetector):
    """
    Context-only detector using medical dictionaries.
    
    Detects:
    - Drug names (OpenFDA NDC) - context-only
    - Diagnoses (ICD-10-CM) - context-only
    - Facilities (CMS provider data) - context-only
    - Lab tests (LOINC) - context-only
    - Payers - context-only
    - Professions (i2b2) - OUTPUT (not context-only)
    
    Context-only detections inform allowlist decisions but are 
    filtered before output. PROFESSION is a real PHI type.
    """

    name = "dictionary"
    tier = Tier.ML  # Lowest authority

    def __init__(self, dictionaries_dir: Optional[Path] = None):
        self.dictionaries_dir = dictionaries_dir
        self._drugs: Set[str] = set()
        self._diagnoses: Set[str] = set()
        self._facilities: Set[str] = set()
        self._lab_tests: Set[str] = set()
        self._payers: Set[str] = set()
        self._professions: Set[str] = set()
        self._loaded = False

        if dictionaries_dir:
            self.load()

    def is_available(self) -> bool:
        return self._loaded

    def load(self) -> bool:
        """
        Load dictionaries from files.
        
        Expected files in dictionaries_dir:
        - drugs.txt: One drug name per line
        - diagnoses.txt: One diagnosis per line
        - facilities.txt: One facility name per line
        - lab_tests.txt: One lab test per line
        
        Returns:
            True if at least one dictionary loaded
        """
        if not self.dictionaries_dir or not self.dictionaries_dir.exists():
            logger.debug(f"Dictionaries dir not found: {self.dictionaries_dir}")
            return False

        loaded_any = False

        # Load drugs
        drugs_file = self.dictionaries_dir / "drugs.txt"
        if drugs_file.exists():
            self._drugs = self._load_file(drugs_file)
            logger.info(f"Loaded {len(self._drugs)} drug names")
            loaded_any = True

        # Load diagnoses
        diagnoses_file = self.dictionaries_dir / "diagnoses.txt"
        if diagnoses_file.exists():
            self._diagnoses = self._load_file(diagnoses_file)
            logger.info(f"Loaded {len(self._diagnoses)} diagnoses")
            loaded_any = True

        # Load facilities
        facilities_file = self.dictionaries_dir / "facilities.txt"
        if facilities_file.exists():
            self._facilities = self._load_file(facilities_file)
            logger.info(f"Loaded {len(self._facilities)} facilities")
            loaded_any = True

        # Load lab tests
        lab_tests_file = self.dictionaries_dir / "lab_tests.txt"
        if lab_tests_file.exists():
            self._lab_tests = self._load_file(lab_tests_file)
            logger.info(f"Loaded {len(self._lab_tests)} lab tests")
            loaded_any = True

        # Load payers
        payers_file = self.dictionaries_dir / "payers.txt"
        if payers_file.exists():
            self._payers = self._load_file(payers_file)
            logger.info(f"Loaded {len(self._payers)} payers")
            loaded_any = True

        # Load professions (NOT context-only - real PHI per i2b2)
        professions_file = self.dictionaries_dir / "professions.txt"
        if professions_file.exists():
            self._professions = self._load_file(professions_file)
            logger.info(f"Loaded {len(self._professions)} professions")
            loaded_any = True

        self._loaded = loaded_any
        return loaded_any

    def _load_file(self, path: Path) -> Set[str]:
        """Load dictionary file (one term per line, lowercase)."""
        terms = set()
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    term = line.strip().lower()
                    if term and not term.startswith('#'):
                        terms.add(term)
        except Exception as e:
            logger.error(f"Failed to load {path}: {e}")
        return terms

    def _is_word_boundary(self, text: str, start: int, end: int) -> bool:
        """Check if match is at word boundaries (not in middle of word)."""
        # Check start boundary
        if start > 0:
            prev_char = text[start - 1]
            if prev_char.isalnum():
                return False
        
        # Check end boundary
        if end < len(text):
            next_char = text[end]
            if next_char.isalnum():
                return False
        
        return True

    def _find_terms(
        self,
        text: str,
        text_lower: str,
        terms: Set[str],
        entity_type: str
    ) -> List[Span]:
        """Find all occurrences of terms with word boundary checking."""
        spans = []
        
        for term in terms:
            pos = 0
            while True:
                idx = text_lower.find(term, pos)
                if idx == -1:
                    break
                
                end_idx = idx + len(term)
                
                # Only accept matches at word boundaries
                if self._is_word_boundary(text, idx, end_idx):
                    spans.append(Span(
                        start=idx,
                        end=end_idx,
                        text=text[idx:end_idx],
                        entity_type=entity_type,
                        confidence=0.80,
                        detector=self.name,
                        tier=self.tier,
                    ))
                
                pos = idx + 1
        
        return spans

    def detect(self, text: str) -> List[Span]:
        """
        Detect dictionary terms in text.
        
        Returns context-only spans (DRUG, DIAGNOSIS, FACILITY, LAB_TEST).
        These are filtered by merger before output.
        
        Only matches at word boundaries to avoid false positives
        like "cat" matching "category".
        """
        if not self._loaded:
            return []

        text_lower = text.lower()
        spans = []
        
        # TODO: Use Aho-Corasick for efficient multi-pattern matching
        # Context-only types (filtered before output)
        spans.extend(self._find_terms(text, text_lower, self._drugs, "DRUG"))
        spans.extend(self._find_terms(text, text_lower, self._diagnoses, "DIAGNOSIS"))
        spans.extend(self._find_terms(text, text_lower, self._facilities, "FACILITY"))
        spans.extend(self._find_terms(text, text_lower, self._lab_tests, "LAB_TEST"))
        spans.extend(self._find_terms(text, text_lower, self._payers, "PAYER"))
        
        # Real PHI types (not filtered)
        spans.extend(self._find_terms(text, text_lower, self._professions, "PROFESSION"))

        return spans

    @staticmethod
    def download_dictionaries(dest_dir: Path) -> Dict[str, bool]:
        """
        Download dictionary files.
        
        STUB: Implement actual downloads.
        
        Called by installer or CLI: `chief-resident download-dictionaries`
        
        Returns:
            Dict of filename -> success
        """
        dest_dir.mkdir(parents=True, exist_ok=True)
        results = {}

        for filename, url in DICTIONARY_URLS.items():
            dest_file = dest_dir / filename
            if dest_file.exists():
                logger.info(f"{filename}: Already exists, skipping")
                results[filename] = True
                continue

            try:
                # TODO: Implement actual download
                # import httpx
                # response = httpx.get(url)
                # response.raise_for_status()
                # dest_file.write_bytes(response.content)

                logger.info(f"{filename}: Download not implemented (stub)")
                results[filename] = False

            except Exception as e:
                logger.error(f"{filename}: Download failed: {e}")
                results[filename] = False

        return results
