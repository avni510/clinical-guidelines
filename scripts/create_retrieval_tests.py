import argparse
import json
import logging
import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
import base64
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.llm_api import LLMClient
from src.llm_response_schemas import RetrievalTestCases
from src.document_processor import DocumentProcessor

def parse_args(args):
    parser = argparse.ArgumentParser(description="Generate retrieval test cases")
    parser.add_argument("--cache-db", default="llm_cache.db", help="Cache database path")
    parser.add_argument("--log-file", default="logs/retrieval_tests.log", help="Log file path")
    parser.add_argument("--prompt-path", help="Path to QA generator prompt file", default="prompts/retrieval_tests_gen.txt")
    parser.add_argument("--tests-dir", help="Directory to save test cases", default="tests/retrieval/")
    parser.add_argument("--docs-dir", help="Directory containing clinical documents", default="docs/")
    parser.add_argument("--pages-per-chunk", type=int, default=3, help="Number of pages to process per LLM call")
    parser.add_argument("--num-questions", type=int, default=3, help="Number of questions to generate per chunk")
    parsed_args = parser.parse_args(args)

    return parsed_args

def calculate_total_iterations(pdf_files, physician_types, pages_per_chunk, document_processor):
    """Calculate total number of LLM calls for progress tracking"""
    total_iterations = 0
    for pdf_file in pdf_files:
        total_pages = document_processor.get_total_pdf_pages(str(pdf_file))
        chunks_per_doc = (total_pages + pages_per_chunk - 1) // pages_per_chunk
        total_iterations += len(physician_types) * chunks_per_doc
    return total_iterations

def main(args):
    load_dotenv()
    args = parse_args(args)
    logging.basicConfig(
        filename=args.log_file,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    physician_types = [
        "Emergency Room physician",
        "Primary Care physician", 
        "Psychiatrist",
        "Addiction Medicine specialist",
        "Internal Medicine physician"
    ]

    llm_client = LLMClient(cache_db_path=args.cache_db)
    document_processor = DocumentProcessor()
    
    with open(args.prompt_path, "r") as f:
        prompt_template = f.read()
    
    tests_dir = Path(args.tests_dir)
    docs_dir = Path(args.docs_dir)
    
    # Get all PDF files
    pdf_files = list(docs_dir.glob("*.pdf"))
    
    # Calculate total iterations and initialize progress bar
    total_iterations = calculate_total_iterations(pdf_files, physician_types, args.pages_per_chunk, document_processor)
    pbar = tqdm(total=total_iterations, desc="Processing chunks")

    for pdf_file in pdf_files:
        doc_name = pdf_file.stem
        logging.info(f"Processing document: {doc_name}")
        
        # Get total page count
        total_pages = document_processor.get_total_pdf_pages(str(pdf_file))
        logging.info(f"Document {doc_name} has {total_pages} pages")
        
        for physician_type in physician_types:
            logging.info(f"Generating test cases for {physician_type} - {doc_name}")
            
            all_test_cases = []
            
            # Process PDF in chunks
            for start_page in range(1, total_pages + 1, args.pages_per_chunk):
                end_page = min(start_page + args.pages_per_chunk - 1, total_pages)
                logging.info(f"Processing pages {start_page}-{end_page}")
                
                # Convert PDF chunk to base64
                image_base64 = document_processor.convert_pdf_to_base64(
                    str(pdf_file), 
                    start_page=start_page, 
                    end_page=end_page
                )
                
                # Create prompt with page info
                prompt = prompt_template.format(
                    physician_type=physician_type,
                    num_questions=args.num_questions
                ) + f"\n\nNote: This is pages {start_page}-{end_page} of {total_pages} total pages."
                
                response = llm_client.make_llm_call(
                    prompt=prompt,
                    response_model=RetrievalTestCases,
                    image_base64=image_base64
                )
                
                # Aggregate results
                all_test_cases.extend(response.test_cases)
                logging.info(f"Generated {len(response.test_cases)} test cases from pages {start_page}-{end_page}")
                
                # Update progress bar
                pbar.update(1)
                pbar.set_postfix({
                    'doc': doc_name[:10],
                    'physician': physician_type.split()[0],
                    'pages': f"{start_page}-{end_page}"
                })
            
            # Save aggregated results
            aggregated_response = RetrievalTestCases(test_cases=all_test_cases)
            filename = f"{physician_type.lower().replace(' ', '_')}_{doc_name}_tests.json"
            output_path = tests_dir / filename
            
            with open(output_path, "w") as f:
                json.dump(aggregated_response.model_dump(), f, indent=2)
            
            logging.info(f"Saved {len(all_test_cases)} total test cases to {output_path}")
    
    pbar.close()

if __name__ == "__main__":
    main(sys.argv[1:])
