"""
document_clean.py

Provides text-cleaning utilities for raw research paper content extracted from PDFs.
The main entry point is `research_text_cleaner()`, which returns a singleton
`ResearchTextCleaner` instance ready to use across the pipeline.
"""

##===========================
## Import Required Libraries
##===========================
import re
from typing import Optional

class ResearchTextCleaner:
    """
    Cleans raw text extracted from research papers.

    Applies a configurable pipeline of cleaning steps:
    - Fixes broken single-newline line breaks caused by PDF extraction.
    - Strips null bytes and collapses redundant whitespace.
    - Optionally removes the References / Bibliography section.
    - Optionally replaces inline citations and figure/table markers with
      standardised tokens ([CITATION], [FIGURE], [TABLE]).
    - Optionally removes consecutive duplicate lines.
    - Strips page numbers, URLs, and copyright lines (headers/footers).

    Parameters
    ----------
    remove_references : bool, default True
        Drop everything from the References/Bibliography heading onward
        when that heading appears in the last 40 % of the document.
    deduplicate : bool, default True
        Remove consecutive duplicate lines.
    replace_citation : bool, default True
        Normalise citation patterns and figure/table references to tokens.
    """

    def __init__(
        self,
        remove_references: bool = True,
        deduplicate: bool = True,
        replace_citation: bool = True
    ):
        """Initialise the cleaner and store the pipeline control flags."""

        self.remove_references= remove_references
        self.deduplicate=deduplicate
        self.replace_citation=replace_citation
    

    ##========================
    ## Public API
    ##========================
    def clean(self,text:str) -> str:
        """
        Run the full cleaning pipeline on *text* and return the result.

        Steps (in order):
        1. Fix single-newline line breaks.
        2. Basic clean (null bytes, redundant spaces).
        3. Remove references section (if ``remove_references`` is True).
        4. Replace citation / figure / table markers with tokens (if ``replace_citation`` is True).
        5. Deduplicate consecutive identical lines (if ``deduplicate`` is True).
        6. Strip header and footer lines.

        Returns an empty string when *text* is falsy.
        """

        if not text:
            return ""
        
        text=self._fix_line_breaks(text)
        text=self._basic_clean(text)

        #if self.remove_references:
            #text=self._remove_references(text)
        
        if self.replace_citation:
            text=self._replace_citation(text)
        
        if self.deduplicate:
            text=self._deduplicate_lines(text)
        
        #text=self._remove_headers_footers(text)
        

        return text.strip()
    
    ##===================
    ## Cleaning Steps
    ##===================

    def _basic_clean(self,text:str) -> str:
        """Remove null bytes (``\\x00``) and collapse runs of spaces/tabs to a single space."""
        text=text.replace("\x00","")
        text = re.sub(r"[ \t]+", " ", text)
        return text
    
    def _fix_line_breaks(self,text:str) -> str:
        """
        Replace single newlines (soft wraps) with a space while preserving
        paragraph breaks (double newlines).

        PDF extractors often insert a newline at each visual line boundary
        inside a paragraph. This step joins those fragments back into
        continuous sentences.
        """
        return re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    
    def _remove_headers_footers(self,text:str) -> str:
        """
        Remove lines that are typical PDF headers or footers.

        A line is dropped when it:
        - Matches the pattern ``page <number>`` (page numbers).
        - Contains ``http`` or ``www`` (URLs).
        - Contains ``copyright`` or ``all rights reserved`` (copyright notices).
        - Is shorter than 2 characters after stripping (isolated symbols / artefacts).
        """
        lines=text.split("\n")
        cleaned=[]

        for line in lines:
            line_strip=line.strip().lower()

            ## Remove page numbers
            if re.search(r"page \d+", line_strip):
                continue

            ## Remove URLs
            if "http" in line_strip or "www" in line_strip:
                continue

            ## Remove copyright / journal lines
            if "copyright" in line_strip or "all rights reserved" in line_strip:
                continue
            
            ## Remove very shor lines
            if len(line_strip) < 2:
                continue


            cleaned.append(line.strip())
        
        return "\n".join(cleaned)
    
    def _remove_references(self,text:str) -> str:
        """
        Truncate *text* at the References / Bibliography heading when it
        appears in the last 40 % of the document.

        The 60 % threshold prevents accidental truncation when the word
        "references" appears early in the body (e.g. "as referenced above").
        Returns the original *text* unchanged when no qualifying heading is found.
        """
        pattern = r"\b(references|bibliography|references and notes)\b"
        match = re.search(pattern,text,flags=re.IGNORECASE)

        if match and match.start() > len(text) * 0.6:
            return text[:match.start()]
        
        return text
    
    def _deduplicate_lines(self,text:str) -> str:
        """
        Remove consecutive duplicate lines (e.g. repeated headers caused by
        multi-column PDF extraction).

        Only *adjacent* duplicates are removed; non-adjacent identical lines
        are kept to avoid unintentional content loss.
        """
        lines=text.split("\n")
        cleaned=[]

        prev_line=None

        for line in lines:
            if line != prev_line:
                cleaned.append(line)
            prev_line=line
        
        return "\n".join(cleaned)
    
    def _replace_citation(self,text:str) -> str:
        """
        Normalise citation and cross-reference patterns to fixed tokens.

        Patterns replaced:
        - ``[1]``, ``[42]`` … → ``[CITATION]``
        - ``(Author et al., 2020)`` → ``[CITATION]``
        - ``(Author & Other, 2020)`` / ``(Author and Other, 2020)`` → ``[CITATION]``
        - ``(Author, 2020)`` → ``[CITATION]``
        - ``Figure 1`` / ``Fig. 2`` → ``[FIGURE]``
        - ``Table 3`` → ``[TABLE]``
        - Consecutive ``[CITATION]`` tokens are collapsed to one.
        - Redundant whitespace is normalised after substitution.
        """

        # Citations
        text = re.sub(r"\[\d+\]", "[CITATION]", text)
        text = re.sub(r"\([A-Za-z\s.,&]+et al\.,?\s*\d{4}\)", "[CITATION]", text)
        text = re.sub(r"\([A-Za-z\s.,&]+(?:&|and)[A-Za-z\s.,&]+,\s*\d{4}\)", "[CITATION]", text)
        text = re.sub(r"\([A-Za-z\s.,&]+,\s*\d{4}\)", "[CITATION]", text)

        # Figures & Tables
        text = re.sub(r"\b(Figure|Fig\.?)\s*\d+\b", "[FIGURE]", text, flags=re.IGNORECASE)
        text = re.sub(r"\bTable\s*\d+\b", "[TABLE]", text, flags=re.IGNORECASE)

        # Clean duplicates
        text = re.sub(r"(\[CITATION\]\s*){2,}", "[CITATION] ", text)

        # Normalize spaces
        text = re.sub(r"[ \t]+", " ", text)

        return text.strip()
    


## global cleaner instance
_text_cleaner_instance:Optional[ResearchTextCleaner] = None

def research_text_cleaner() -> ResearchTextCleaner:
    """
    Return the module-level singleton ``ResearchTextCleaner`` instance.

    Creates the instance with default settings on first call; subsequent
    calls return the same object, avoiding redundant initialisation across
    the pipeline.
    """
    global _text_cleaner_instance

    if _text_cleaner_instance is None:
        _text_cleaner_instance=ResearchTextCleaner()
    
    return _text_cleaner_instance

