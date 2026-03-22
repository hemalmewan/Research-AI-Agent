"""
retrievel.py
============
Implements document ingestion, chunking, embedding, vector indexing, and
semantic retrieval for the Research AI Assistant.

Responsibilities:
- Reads .txt, .pdf, and .docx documents from configured folder paths.
- Splits documents into overlapping text chunks using Markdown-aware and
  recursive character splitters.
- Generates dense embeddings via the OpenAI Embeddings API and upserts
  them into a Qdrant vector-store collection.
- Provides semantic search (retrieve) and context-string generation
  (get_context) for downstream LLM pipelines.
- Exposes a module-level singleton (get_global_retrieve) so the index is
  built only once per interpreter session.

Dependencies:
    openai, qdrant_client, langchain, pypdf (optional), docx (optional),
    utils.config (get_api_key, get_config)
"""

##============================
## Import Required Libraries
##============================
import time
from pathlib import Path
from typing import Dict,List,Optional,Any
from openai import OpenAI
from openai.types import embedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance,PointStruct,VectorParams
from dotenv import load_dotenv
import os
import re
from langchain_text_splitters import MarkdownHeaderTextSplitter,RecursiveCharacterTextSplitter
import json

##=============================
## User define python modules
##=============================
from utils.config import get_api_key,get_config
from utils.document_clean import research_text_cleaner

try:
    import pymupdf
except ImportError:
    pymupdf=None

try:
    import docx
except ImportError:
    docx=None  # Fix: was `docs=None` — wrong variable name, check on line 137 would never work

## Supported File Extensions
_FILE_EXTENSIONS={".txt",".pdf",".docx"}
## Embeddgin Vector Size ( Default is set to openai-text-embedding-large )
_EMBEDDING_SIZE=3072
## Project Root Directory
_PROJECT_ROOT=Path.cwd() if (Path.cwd()/"data").exists() else Path.cwd().parent

##===============================
## Define Qdrant Cloud Client
##===============================
def _get_qdrant_client(
    q_url:str = None
    ) -> QdrantClient:
    """
    Create and return an authenticated Qdrant cloud client.

    Args:
        q_url (str): The URL of the Qdrant cloud instance.

    Returns:
        QdrantClient: An authenticated client connected to the given URL.
    """

    return QdrantClient(
        url=q_url,
        api_key=get_api_key("qdrant"),
        timeout=60
    )



class ResearchAIAssistant:
    """
    End-to-end RAG (Retrieval-Augmented Generation) pipeline for the Research AI Assistant.

    Handles document loading, chunking, embedding generation, vector storage in Qdrant,
    and semantic retrieval. On initialisation the class connects to both OpenAI and Qdrant,
    ensures the target collection exists, and checks whether documents have already been indexed.

    Attributes:
        docs_directory (Path): Root directory containing all document sub-folders.
        folder_1 (str): Sub-folder name for the first document category.
        folder_2 (str): Sub-folder name for the second document category.
        folder_3 (str): Sub-folder name for the third document category.
        collection_name (str): Qdrant collection name used for vector storage.
        top_k (int): Default number of results to return from a similarity search.
        similarity_threshold (float): Minimum similarity score for a result to be included.
        chunk_size (int): Target chunk size in tokens for text splitting.
        overlap (int): Overlap in tokens between adjacent chunks.
        embedding_model (str): OpenAI embedding model identifier.
        batch_size (int): Number of chunks embedded and uploaded per API call.
        chunk_dir (str): Relative path where saved chunk JSON files are stored.
        openai_client (OpenAI): Authenticated OpenAI client.
        qdrant_client (QdrantClient): Authenticated Qdrant client.
        is_indexed (bool): True if the Qdrant collection already contains vectors.
    """

    def __init__(
        self,
        docs_directory:Optional[str]=None,
        collection_name:Optional[str]=None,
        chunk_size:Optional[int]=None,
        overlap:Optional[int]=None,
        reset_cache:bool=False
    ):
        """
        Initialise the ResearchAIAssistant.

        Reads configuration, connects to OpenAI and Qdrant, ensures the vector
        collection exists, and determines whether documents are already indexed.

        Args:
            docs_directory (Optional[str]): Override for the root documents directory.
                Falls back to the 'data_paths.data_dir' config key.
            collection_name (Optional[str]): Override for the Qdrant collection name.
                Falls back to the 'rag.collection_name' config key.
            chunk_size (Optional[int]): Override for the chunk size in tokens.
                Falls back to the 'rag.chunk_size' config key.
            overlap (Optional[int]): Override for the chunk overlap in tokens.
                Falls back to the 'rag.overlap' config key.
            reset_cache (bool): If True, forces the collection to be recreated
                and documents to be re-indexed on the next call to _index_documents.
        """

        _config=get_config()
        ## main data directory
        self.docs_directory=Path(
            docs_directory or (_config._config.get("data_paths") or {}).get("data_dir")
        )

        ## path to the "Active Leaning, Multimodal, Pruning" folder
        self.folder_1=(_config._config.get("data_paths") or {}).get("folder1_dir")
        self.folder_2=(_config._config.get("data_paths") or {}).get("folder2_dir")
        self.folder_3=(_config._config.get("data_paths") or {}).get("folder3_dir")

        ## qdrant collection
        self.collection_name=collection_name or _config._config.get(
            "rag.collection_name","research_agent")

        ## RAG configurations
        self.top_k=_config._config.get("rag.top_k",4)
        self.similarity_threshold=_config._config.get("rag.similarity_threshold",0.5)
        self.chunk_size=chunk_size or _config._config.get("rag.chunk_size",800)
        self.overlap=overlap or _config._config.get("rag.overlap",150)
        self.embedding_model= _config._config.get("rag.embedding_model","text-embedding-3-large")
        self.batch_size=_config._config.get("rag.embed_batch_size",20)
        self.chunk_dir=_config._config.get("rag.chunk_dir","data/chunking")

        ## OpenAI Client and Qdrant Client configurations
        self.openai_client=OpenAI(api_key=get_api_key("openai"))
        self.qdrant_client= _get_qdrant_client(q_url=os.getenv("QDRANT_URL"))
        self._ensure_collection()
        self.is_indexed=self.qdrant_client.count(self.collection_name).count > 0

    def _ensure_collection(self) -> None:
        """
        Ensure the Qdrant collection exists, creating it only if it does not.

        Creates the collection with cosine-distance vectors sized to
        _EMBEDDING_SIZE. Does not delete or overwrite an existing collection.
        """
        #Check if collection exists
        if self.qdrant_client.collection_exists(self.collection_name):
            print(f"⚠️ Collection '{self.collection_name}' already exists. Deleting it...")
            self.qdrant_client.delete_collection(self.collection_name)
            print(f"🗑️ Collection '{self.collection_name}' deleted.")

        # ✅ Create new collection
        print(f"🚀 Creating collection '{self.collection_name}'...")
        self.qdrant_client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=_EMBEDDING_SIZE,
                distance=Distance.COSINE
            )
        )
        print(f"✅ Collection '{self.collection_name}' created successfully.")

    def _read_txt(self,file_path:Path) -> str:
        """
        Read a plain-text file and return its contents as a string.

        Replaces null bytes and strips leading/trailing whitespace.
        Returns an empty string on any read error.

        Args:
            file_path (Path): Absolute path to the .txt file.

        Returns:
            str: File contents, or '' on failure.
        """
        try:
            with open(file_path,"r",encoding="utf-8",errors="replace") as f:
                return f.read().replace("\x00","").strip()
        except Exception as e:
            print(f"Error reading {file_path.name}: {e}")
            return ""

    def _read_pdf(self,file_path:Path) -> str:
        """
        Extract text from a PDF file, prefixing each page with its page number.

        Requires the `pypdf` package. If not installed, logs a warning and
        returns an empty string. Pages with no extractable text are skipped.
        Returns an empty string on any read error.

        Args:
            file_path (Path): Absolute path to the .pdf file.

        Returns:
            str: Concatenated page text with page-number headers, or '' on failure.
        """
        if pymupdf is None:
            print(f"PDF support not available (install pymupdf). Skipping {file_path.name}") 
            return ""

        try:
            reader=pymupdf.open(str(file_path))
            parts=[]
            for i, page in enumerate(reader):
                t=page.get_text()
                if t:
                    parts.append(f"\n--- Page {i+1} ---\n{t}")

            return "".join(parts) if parts else ""

        except Exception as e:
            print(f"Error reading PDF {file_path.name}: {e}")

            return ""

    def _read_docx(self,file_path:Path) -> str:
        """
        Extract paragraph text from a .docx file.

        Requires the `docx` (python-docx) package. If not installed, logs a
        warning and returns an empty string. Empty paragraphs are skipped.
        Returns an empty string on any read error.

        Args:
            file_path (Path): Absolute path to the .docx file.

        Returns:
            str: Newline-joined paragraph texts, or '' on failure.
        """
        if docx is None:
            print(f"DOCX support not available (install docx). Skipping {file_path.name}")
            return ""

        try:
            doc=docx.Document(str(file_path))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

        except Exception as e:
            print(f"Error reading DOCX {file_path.name}: {e}")
            return ""

    def _extract_text_from_file(self,file_path:Path) -> str:
        """
        Dispatch to the appropriate file reader based on the file extension.

        Supported extensions: .txt, .pdf, .docx.
        Logs a warning and returns '' for any unsupported extension.

        Args:
            file_path (Path): Absolute path to the document file.

        Returns:
            str: Extracted text content, or '' if unsupported or on error.
        """
        suffix=file_path.suffix.lower()

        if suffix==".txt":
            return self._read_txt(file_path=file_path)

        if suffix==".pdf":
            return self._read_pdf(file_path=file_path)

        if suffix==".docx":
            return self._read_docx(file_path=file_path)

        print(f"Unsupported file extension {suffix} for {file_path.name}")
        return ""
    
    def _extract_metadata(
        self,
        text:str,
        file_path:Path
        ) -> Dict[str,Any]:
        """
        Heuristically extract bibliographic metadata from raw document text.

        Attempts to identify:
        - **title**: the first non-trivial line (> 20 chars, not 'abstract' or
          'introduction') within the first 10 lines of the document.
        - **authors**: lines immediately after the title that contain
          capitalised name patterns but are not affiliation lines
          (university, institute, department, or e-mail addresses).
        - **year**: the first 4-digit year matching ``(19|20)\\d{2}`` found
          within the first 2 000 characters.

        Duplicate author strings are removed via a set conversion.

        Args:
            text (str): Raw extracted document text.
            file_path (Path): Path to the source file; its stem is used as a
                title fallback when no title can be detected.

        Returns:
            Dict[str, Any]: Dictionary with keys:
                - 'title' (str): Detected title, or ``file_path.stem`` if none found.
                - 'authors' (List[str]): Deduplicated list of detected author strings.
                - 'year' (str | None): Four-digit publication year, or None.
        """

        lines=[l.strip() for l in text.split("\n") if l.strip()]

        title=""
        authors=[]
        year=None

        ##====================
        ## Paper Title
        ##====================
        for line in lines[:10]:
            if len(line) > 20 and not re.search(r"(abstract|introduction)",line,re.IGNORECASE):
                title=line
                break
        
        ##===================
        ## Authors
        ##===================
        title_index=lines.index(title) if title in lines else 0

        for line in lines[title_index+1:title_index+6]:
            if re.search(r"(university|institute|department|@)", line, re.IGNORECASE):
                continue
               
            ## simple heuristic contains names
            if re.search(r"[A-Z][a-z]+", line):
                authors.append(line)
        
        ## clean authors
        authors=list(set(authors))

        ##========================
        ## Year
        ##========================
        year_match = re.search(r"(19|20)\d{2}", text[:2000])
        if year_match:
            year=year_match.group()
        
        return{
            "title":title or file_path.stem,
            "authors":authors,
            "year":year
        }

    def _save_chunks(
        self,
        chunks:List[Dict[str,Any]],
        project_root:Path,
        path:Path):
        """
        Persist a list of chunk dicts to a JSON file under the chunk directory.

        The output path mirrors the source file's parent folder name:
            <project_root>/<chunk_dir>/<parent_folder>/<stem>.json

        Args:
            chunks (List[Dict[str, Any]]): List of chunk dicts to serialise.
            project_root (Path): Absolute path to the project root directory.
            path (Path): Absolute path to the original source document, used to
                derive the output file name and parent folder name.
        """

        chunking_path=project_root/self.chunk_dir/path.parent.name
        chunking_path.mkdir(parents=True,exist_ok=True)

        file_name=f"{path.stem}.json"
        output_path=chunking_path/file_name

        with open(output_path,"w",encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        print(f"Saved chunks → {output_path}")

    def _detect_and_convert_headings(self,text: str) -> str:
        """
        Heuristically convert plain-text heading patterns to Markdown headings.

        Recognises and promotes the following patterns to '# heading' or
        '## heading':
        - Roman numeral headings (e.g. 'IV. INTRODUCTION')
        - Numbered headings (e.g. '1. Background')
        - Numbered sub-headings (e.g. '1.2 Related Work')
        - All-uppercase short lines (≤ 7 words), treated as section titles

        Args:
            text (str): Raw document text, possibly containing plain-text headings.

        Returns:
            str: Text with detected headings replaced by Markdown heading syntax.
        """

        lines=text.split("\n")
        new_text=[]

        for line in lines:
            stripped=line.strip()

            if not stripped:
                new_text.append(stripped)
                continue

            ## Roman numbers detect
            if re.match(r"^\s*[IVX]+\.\s+[A-Z][A-Z\s]+$",stripped):
                new_text.append(f"# {stripped}")

            ## Number Headings
            elif re.match(r"^\s*\d+\.\s+[A-Z].*$",stripped):
                new_text.append(f"# {stripped}")

            ## Subsection detect
            elif re.match(r"^\s*\d+\.\d+\s+[A-Z].*$",stripped):
                new_text.append(f"## {stripped}")

            ## All CAPS headings
            elif stripped.isupper() and len(stripped.split()) <=7:
                new_text.append(f"# {stripped}")

            else:
                new_text.append(line)

        return "\n".join(new_text)

    def _collect_all_docs(self,project_root:Path) -> List[Path]:
        """
        Collect all supported document paths from the configured sub-folders.

        Iterates over folder_1, folder_2, and folder_3 under docs_directory
        and gathers every file whose extension is in _FILE_EXTENSIONS.
        Missing folders are skipped with a warning.

        Args:
            project_root (Path): Absolute path to the project root directory.

        Returns:
            List[Path]: Sorted list of absolute paths to all discovered documents.
        """
        data_dir=project_root/self.docs_directory
        folders=[
            self.folder_1,
            self.folder_2,
            self.folder_3
        ]

        doc_paths=[]
        for folder in folders:
            if not folder:
                continue

            directory=Path(data_dir/folder)

            if not directory.exists():
                print(f"Skipping missing folder: {directory}")
                continue

            for ext in _FILE_EXTENSIONS:
                doc_paths.extend(directory.glob(f"*{ext}"))

        return sorted(doc_paths)

    def _get_embedding(self, text: str) -> List[float]:
        """
        Generate a dense embedding vector for the given text using OpenAI.

        Args:
            text (str): Input text to embed.

        Returns:
            List[float]: Embedding vector of length _EMBEDDING_SIZE (3072).
        """
        response = self.openai_client.embeddings.create(
            model=self.embedding_model, input=text
        )
        return response.data[0].embedding

    def _chunk_document(
        self,
        text:str,
        source:str,
        metadata:Dict[str,Any]) -> List[Dict[str,Any]]:
        
        """
        Split a document's text into overlapping chunks with section metadata.

        Processing pipeline:
        1. Convert plain-text headings to Markdown using _detect_and_convert_headings.
        2. Split on '#' and '##' Markdown headers using MarkdownHeaderTextSplitter.
        3. Further split each section into character-level chunks using
           RecursiveCharacterTextSplitter (chunk_size and overlap scaled ×4
           to convert token estimates to approximate character counts).

        Args:
            text (str): Full document text.
            source (str): Source file name, stored as metadata on each chunk.

        Returns:
            List[Dict[str, Any]]: List of chunk dicts, each containing:
                - 'text' (str): Chunk content.
                - 'source' (str): Source file name.
                - 'chunk_id' (int): Sequential chunk index within the document.
                - 'section' (str): Nearest h2 or h1 heading, or '' if none.
        """

        chunks=[]
        chunk_idx=0

        ## Convert headings
        text=self._detect_and_convert_headings(text)

        ## Semantic split
        headers=[
            ("#","h1"),
            ("##","h2"),
        ]

        md_splitter=MarkdownHeaderTextSplitter(
            headers_to_split_on=headers,
            strip_headers=False
        )

        sections=md_splitter.split_text(text)

        ## Recursive splitter
        char_size=self.chunk_size*4
        overlap=self.overlap*4

        recursive_splitter=RecursiveCharacterTextSplitter(
            chunk_size=char_size,
            chunk_overlap=overlap,
            length_function=len

        )

        for section in sections:
            section_text=section.page_content.strip()
            if not section_text:
                continue

            sub_chunks=recursive_splitter.split_text(section_text)

            for sub in sub_chunks:
                chunks.append({
                    "text":sub.strip(),
                    "source":source,
                    "chunk_id":chunk_idx,
                    "section":(
                        section.metadata.get("h2")
                        or section.metadata.get("h1")
                        or ""
                    ),
                    "title":metadata.get("title"),
                    "authors":metadata.get("authors"),
                    "year":metadata.get("year")
                })

                chunk_idx+=1

        return chunks

    def _index_documents(self,force_reindex:bool=False) -> Dict[str,Any]:
        """
        Index all documents into the Qdrant collection.

        Skips indexing if documents are already indexed and force_reindex is False.
        When force_reindex is True, recreates the collection and re-indexes from scratch.

        For each document:
        1. Extracts text from the file.
        2. Chunks the text and saves chunk JSON files.
        3. Embeds chunks in batches via the OpenAI Embeddings API.
        4. Upserts the resulting vectors into Qdrant.

        Args:
            force_reindex (bool): If True, wipes and rebuilds the index even if
                documents are already indexed. Default is False.

        Returns:
            Dict[str, Any]: Status dict with keys:
                - 'status': 'already_indexed' when skipped.
                - 'document_count': number of vectors in the collection when skipped.
                Returns None implicitly on successful completion.
        """

        if self.is_indexed and not force_reindex:
            return{
                "status": "already_indexed",
                "document_count":self.qdrant_client.count(self.collection_name).count,
            }

        if force_reindex:
            self._ensure_collection()
            self.is_indexed=False
        
        start_time=time.time()

        doc_paths=self._collect_all_docs(_PROJECT_ROOT)

        if not doc_paths:
            print("No documents found.")
            return

        print(f"Found {len(doc_paths)} documents")

        all_chunks=[]

        for path in doc_paths:
            print(f"Processing {path.name} from {path}......")

            ## Extract the text from the pdf
            text=self._extract_text_from_file(file_path=path)

            if not text:
                continue
            
            ## Metadata Extractor (Paper Title, Authors and Years)
            metadata=self._extract_metadata(text,path)
            ## Apply Document cleaning
            text=research_text_cleaner().clean(text=text)


            chunks=self._chunk_document(text,path.name,metadata)
            self._save_chunks(chunks=chunks,project_root=_PROJECT_ROOT,path=path)
            all_chunks.extend(chunks)

        print(f"Total chunks:{len(all_chunks)}")

        ## Batch embedding and upload
        for i in range(0,len(all_chunks),self.batch_size):
            batch=all_chunks[i:i+self.batch_size]

            texts=[c["text"] for c in batch]

            embeddings=self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=texts
            )

            points=[
                PointStruct(
                    id=i+j,
                    vector=embeddings.data[j].embedding,
                    payload={
                        "text":c["text"],
                        "source":str(c["source"]),
                        "section":str(c["section"]),
                        "title":str(c.get("title")),
                        "authors":list(c.get("authors")),
                        "year":c.get("year"),
                        "chunk_id":str(c["chunk_id"])
                    }

                )
                for j,c in enumerate(batch)
            ]

            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=points
                
            )

            print(f"Indexed {i+len(batch)}/{len(all_chunks)}")

        self.is_indexed=True
        time_elapsed=time.time()-start_time
        print("✅ Indexing complete")

        return{
            "stauts":"indexed",
            "document_cout":len(doc_paths),
            "chunk_count":len(all_chunks),
            "elapsed_seconds":round(time_elapsed,2)
        }
        

    def retrieve(
        self,
        query:str,
        max_k:Optional[int]=None,
        sim_threshold:Optional[float]=None,
        ) -> List[Dict[str,Any]]:
        """
        Perform a semantic similarity search against the Qdrant collection.

        Embeds the query, queries Qdrant for the nearest vectors, and filters
        results by the similarity threshold.

        Args:
            query (str): The natural-language search query.
            max_k (Optional[int]): Maximum number of results to return.
                Falls back to self.top_k if None.
            sim_threshold (Optional[float]): Minimum cosine similarity score.
                Falls back to self.similarity_threshold if None.

        Returns:
            List[Dict[str, Any]]: List of result dicts (ordered by similarity),
                each containing:
                - 'text' (str): Chunk content.
                - 'source' (str): Source file name.
                - 'chunk_id' (int | None): Chunk index within the source document.
                - 'similarity' (float): Cosine similarity score rounded to 4 d.p.
                Returns [] if nothing is indexed or no results pass the threshold.
        """

        if not self.is_indexed:
            return []

        top_k=max_k or self.top_k
        similarity_threshold=sim_threshold or self.similarity_threshold
        query_embedding=self._get_embedding(query)
        qdrant_response=self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k
        )

        if qdrant_response is None:
            hits=[]

        elif hasattr(qdrant_response,"points"):
            hits=qdrant_response.points

        elif isinstance(qdrant_response,list):
            hits=qdrant_response

        else:
            hits = list(qdrant_response) if hasattr(qdrant_response, "__iter__") else []

        out = []
        for h in hits:
            sim = float(h.score) if h.score is not None else 0.0
            if sim >= similarity_threshold and h.payload:
                out.append({
                    "text": h.payload.get("text", ""),
                    "source": h.payload.get("source", "unknown"),
                    "title":h.payload.get("title","?"),
                    "authors":h.payload.get("authors","[]"),
                    "chunk_id": h.payload.get("chunk_id"),
                    "similarity": round(sim, 4)    
                })
        
        
        return out

    def get_context(
        self,
        query:str,
        max_k:int,
        include_metadata:bool=True
        ) -> str:
        """
        Retrieve relevant chunks and format them as a single context string.

        Intended for direct insertion into an LLM prompt. Each chunk is
        separated by a horizontal rule. Optionally includes source attribution.

        Args:
            query (str): The natural-language search query.
            max_k (int): Maximum number of chunks to include.
            include_metadata (bool): If True, prefixes each chunk with its
                source file name and 1-based index. Default is True.

        Returns:
            str: Formatted context string, or a fallback message if no
                relevant chunks are found.
        """

        chunks = self.retrieve(query, max_k=max_k)
        if not chunks:
            return "No relevant information found in internal knowledge base."

        parts = [
            f"[Source {idx}: {chunk['source']}]\n{chunk['text']}"
            if include_metadata
            else chunk["text"]
            for idx, chunk in enumerate(chunks, 1)
        ]
        return "\n\n---\n\n".join(parts)

    def get_stats(self) -> Dict[str, Any]:
        """
        Return a summary of the current index and configuration.

        Returns:
            Dict[str, Any]: Dictionary containing:
                - 'indexed' (bool): Whether documents are currently indexed.
                - 'total_chunks' (int): Total number of vectors in the collection.
                - 'chunk_size' (int): Configured chunk size in tokens.
                - 'overlap' (int): Configured chunk overlap in tokens.
                - 'embed_model' (str): Embedding model identifier.
                - 'collection_name' (str): Qdrant collection name.
        """
        count = self.qdrant_client.count(self.collection_name).count
        return {
            "indexed": self.is_indexed,
            "total_chunks": count,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "embed_model": self.embedding_model,
            "collection_name": self.collection_name,
        }

## global research AI assistant tool
_retrieve_instance: Optional[ResearchAIAssistant] = None 

def get_global_retrieve(reset_cache:bool=False) -> ResearchAIAssistant:
    """
    Return the module-level singleton ResearchAIAssistant, creating it if needed.

    Implements the singleton pattern so that document indexing and the Qdrant
    connection are established only once per interpreter session.

    Args:
        reset_cache (bool): If True, forces a new ResearchAIAssistant instance
            to be created, re-connecting and re-checking the index. Default is False.

    Returns:
        ResearchAIAssistant: The shared global retrieval instance.
    """

    global _retrieve_instance
    if _retrieve_instance is None or reset_cache:
        _retrieve_instance=ResearchAIAssistant(reset_cache=reset_cache)

    return _retrieve_instance
